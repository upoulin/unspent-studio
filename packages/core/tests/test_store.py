import json
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from studio_core.errors import ConflictError, InvalidProjectError, NotFoundError
from studio_core.models import ImageModelChoice
from studio_core.schema import AssetState, Project, Review
from studio_core.store import LoadedProject, ProjectStore, slugify, write_atomic


def edit_file(loaded: LoadedProject, **changes: object) -> None:
    path = loaded.root / "project.json"
    data = json.loads(path.read_text())
    data.update(changes)
    path.write_text(json.dumps(data))


def test_ids_are_readable_and_unique(store: ProjectStore) -> None:
    for expected in ("cafe-at-night", "cafe-at-night-2"):
        created = store.create(
            lambda id_: Project(id=id_, title="Caf\u00e9 at night!"), title="Caf\u00e9 at night!"
        )
        assert created.project.id == expected
    assert slugify("\u65e5\u672c") == "project"


def test_an_edit_based_on_an_old_version_is_refused(
    store: ProjectStore, finished: LoadedProject
) -> None:
    store.edit("tide-pools", finished.etag, lambda p: setattr(p, "topic", "first"))
    with pytest.raises(ConflictError, match="Nothing was saved"):
        store.edit("tide-pools", finished.etag, lambda p: setattr(p, "topic", "second"))
    assert store.load("tide-pools").project.topic == "first"


def test_a_hand_edit_makes_open_forms_conflict(
    store: ProjectStore, finished: LoadedProject
) -> None:
    edit_file(finished, topic="typed in an editor")
    with pytest.raises(ConflictError):
        store.edit("tide-pools", finished.etag, lambda p: setattr(p, "topic", "from the UI"))
    loaded = store.load("tide-pools")
    assert loaded.project.topic == "typed in an editor"
    assert loaded.warnings == []


def test_a_hand_edit_invalidates_like_any_other_edit(
    store: ProjectStore, finished: LoadedProject
) -> None:
    data = json.loads((finished.root / "project.json").read_text())
    data["scenes"][0]["image_prompt"] = "Edited by hand"
    (finished.root / "project.json").write_text(json.dumps(data))
    scenes = store.load("tide-pools").project.scenes
    assert [s.image.state for s in scenes] == [AssetState.PENDING, AssetState.DONE, AssetState.DONE]


def test_an_outdated_hand_edit_is_merged_with_newer_changes(
    store: ProjectStore, finished: LoadedProject
) -> None:
    opened_in_editor = json.loads((finished.root / "project.json").read_text())
    opened_in_editor["scenes"][0]["video"] = {"state": "running"}
    opened_in_editor["title"] = "Edited title"
    newer = store.update("tide-pools", lambda p: setattr(p, "topic", "saved by the app"))
    (finished.root / "project.json").write_text(json.dumps(opened_in_editor))

    loaded = store.load("tide-pools")

    assert loaded.project.title == "Edited title"
    assert loaded.project.topic == "saved by the app"
    assert loaded.project.scenes[0].video.state is AssetState.DONE
    assert loaded.project.revision > newer.project.revision
    assert loaded.warnings == []


def test_a_real_conflict_keeps_the_hand_edit_and_a_backup(
    store: ProjectStore, finished: LoadedProject
) -> None:
    opened_in_editor = json.loads((finished.root / "project.json").read_text())
    opened_in_editor["topic"] = "typed in an editor"
    store.update("tide-pools", lambda p: setattr(p, "topic", "saved by the app"))
    (finished.root / "project.json").write_text(json.dumps(opened_in_editor))

    loaded = store.load("tide-pools")

    assert loaded.project.topic == "typed in an editor"
    assert "Both sides changed topic" in loaded.warnings[0]
    [backup] = (finished.root / "conflicts").iterdir()
    assert json.loads(backup.read_text())["topic"] == "saved by the app"
    assert store.load("tide-pools").warnings == []


def test_undoing_a_hand_edit_in_the_same_editor_works(
    store: ProjectStore, finished: LoadedProject
) -> None:
    path = finished.root / "project.json"
    original = path.read_text()
    edit_file(finished, topic="a bad idea")
    store.update("tide-pools", lambda p: setattr(p, "title", "Saved by the app"))
    path.write_text(original)
    project = store.load("tide-pools").project
    assert (project.title, project.topic) == ("Saved by the app", "")


def test_putting_an_old_version_back_is_explained(
    store: ProjectStore, finished: LoadedProject
) -> None:
    path = finished.root / "project.json"
    original = path.read_text()
    store.update("tide-pools", lambda p: setattr(p, "topic", "newer"))
    path.write_text(original)
    # A person is slower than the clock of the file system, which gives close writes the same time.
    later = path.stat().st_mtime_ns + 10**9
    os.utime(path, ns=(later, later))
    loaded = store.load("tide-pools")
    assert loaded.project.topic == "newer"
    assert "delete its `revision` line" in loaded.warnings[0]

    path.write_text(json.dumps({k: v for k, v in json.loads(original).items() if k != "revision"}))
    restored = store.load("tide-pools")
    assert restored.project.topic == ""
    assert list((finished.root / "conflicts").iterdir())


def test_a_hand_edit_saved_during_a_write_is_not_lost(
    store: ProjectStore, finished: LoadedProject
) -> None:
    saved_by_hand = False

    def change(project: Project) -> None:
        nonlocal saved_by_hand
        if not saved_by_hand:
            saved_by_hand = True
            edit_file(finished, title="Typed meanwhile")
        project.topic = "saved by the app"

    project = store.update("tide-pools", change).project
    assert (project.title, project.topic) == ("Typed meanwhile", "saved by the app")


def test_a_crash_halfway_through_a_write_loses_nothing(
    store: ProjectStore, finished: LoadedProject, monkeypatch: pytest.MonkeyPatch
) -> None:
    def crash_on_the_project_file(path: Path, data: bytes) -> None:
        if path.name == "project.json":
            raise KeyboardInterrupt
        write_atomic(path, data)

    with monkeypatch.context() as patch:
        patch.setattr("studio_core.store.write_atomic", crash_on_the_project_file)
        with pytest.raises(KeyboardInterrupt):
            store.update("tide-pools", lambda p: setattr(p, "topic", "just approved"))

    loaded = store.load("tide-pools")
    assert loaded.project.topic == "just approved"
    assert loaded.warnings == []


def test_a_project_copied_without_its_history_still_opens(
    store: ProjectStore, finished: LoadedProject
) -> None:
    shutil.rmtree(finished.root / ".studio")
    store.update("tide-pools", lambda p: setattr(p, "topic", "moved"))
    assert store.load("tide-pools").project.topic == "moved"


def test_concurrent_updates_are_all_kept(store: ProjectStore, finished: LoadedProject) -> None:
    def bump() -> None:
        for _ in range(10):
            store.update(
                "tide-pools", lambda p: setattr(p.export, "attempts", p.export.attempts + 1)
            )

    threads = [threading.Thread(target=bump) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert store.load("tide-pools").project.export.attempts == 40


def test_a_failed_write_leaves_the_previous_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "project.json"
    write_atomic(path, b"old")

    def fail(_: int) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("studio_core.store.os.fsync", fail)
    with pytest.raises(OSError, match="disk full"):
        write_atomic(path, b"new")
    assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]


def test_threads_can_write_the_same_file(tmp_path: Path) -> None:
    path = tmp_path / "shared.json"
    contents = [str(number).encode() * 5000 for number in range(4)]
    with ThreadPoolExecutor(len(contents)) as pool:
        for written in [pool.submit(write_atomic, path, data) for data in contents * 25]:
            written.result()
    assert path.read_bytes() in contents
    assert list(tmp_path.iterdir()) == [path]


def test_an_invalid_file_names_the_field(store: ProjectStore, finished: LoadedProject) -> None:
    edit_file(finished, language="klingon")
    with pytest.raises(InvalidProjectError, match="language"):
        store.load("tide-pools")


@pytest.mark.parametrize("path", ["/etc/passwd", "../secret", "assets/../../x"])
def test_asset_paths_cannot_leave_the_project(
    store: ProjectStore, finished: LoadedProject, path: str
) -> None:
    edit_file(finished, music={"path": path})
    with pytest.raises(InvalidProjectError, match="path"):
        store.load("tide-pools")


@pytest.mark.parametrize("project_id", ["missing", "..", "a/b", ""])
def test_unknown_projects_are_reported(store: ProjectStore, project_id: str) -> None:
    with pytest.raises(NotFoundError):
        store.load(project_id)


def test_placeholders_are_pending_again_for_a_real_provider(
    store: ProjectStore, finished: LoadedProject
) -> None:
    def simulate(project: Project) -> None:
        project.scenes[0].image.simulated = True
        project.scenes[0].video.simulated = True
        project.scenes[1].video.simulated = True

    project_id = finished.project.id
    assert store.update(project_id, simulate).project.export.state is AssetState.DONE

    real = ProjectStore(store.root, keep_simulated=False).load(project_id).project
    assert [scene.voice.state for scene in real.scenes] == [AssetState.DONE] * 3
    pending, done = AssetState.PENDING, AssetState.DONE
    assert [scene.image.state for scene in real.scenes] == [pending, done, done]
    assert real.scenes[0].image.review is Review.PENDING
    assert [scene.video.state for scene in real.scenes] == [pending, pending, done]
    assert real.export.state is pending


def test_a_project_with_a_picture_model_in_each_scene_still_opens(
    store: ProjectStore, finished: LoadedProject
) -> None:
    path = finished.root / "project.json"
    store.update("tide-pools", lambda p: setattr(p, "image_model", ImageModelChoice.FLUX2_KLEIN))
    current = store.load("tide-pools").project
    data = json.loads(path.read_text())
    del data["image_model"]
    for scene in data["scenes"]:
        scene["image_model"] = "flux2-klein-4b"
    path.write_text(json.dumps(data))
    assert store.load("tide-pools").project.scenes == current.scenes
    assert store.load("tide-pools").project.image_model is ImageModelChoice.FLUX2_KLEIN


def test_a_failed_project_creation_leaves_no_empty_folder(store: ProjectStore) -> None:
    with pytest.raises(ValueError):
        store.create(lambda id_: Project(id=id_, title="   "), title="   ")
    assert list(store.root.iterdir()) == []
