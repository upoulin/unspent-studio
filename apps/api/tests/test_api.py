import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from httpx import Response
from starlette.websockets import WebSocketDisconnect
from studio_api.app import create_app
from studio_core.compute.fake import FakeProvider
from studio_core.media import ffmpeg
from studio_core.schema import VoiceEngineId
from studio_pipeline.production import Production, ProductionState
from studio_pipeline.settings import ProviderId, Settings
from studio_pipeline.studio import Studio
from studio_testing import ToneVoice, hears_nothing

# The test client ignores its base URL for WebSockets.
EVENTS = "ws://localhost/api/events"

SCENES = [
    {"narration": "One short line here.", "image_prompt": "A pool"},
    {"narration": "And a second one.", "image_prompt": "A wave"},
]


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    studio = Studio(
        Settings(home=tmp_path, state=tmp_path / "state", provider=ProviderId.SIMULATED),
        FakeProvider(),
        {VoiceEngineId.KOKORO: ToneVoice()},
        transcriber=hears_nothing,
        poll_seconds=0.01,
    )
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<h1>Studio</h1>")
    with TestClient(create_app(studio, web), base_url="http://localhost") as client:
        yield client
    studio.close()


@pytest.fixture
def project(client: TestClient) -> dict[str, Any]:
    created = client.post("/api/projects", json={"title": "Tide pools"}).json()
    edit = {"etag": created["etag"], "scenes": SCENES}
    view: dict[str, Any] = client.patch("/api/projects/tide-pools", json=edit).json()
    return view


def run(client: TestClient, step: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    started = client.post(f"/api/projects/tide-pools/{step}", json=body)
    assert started.status_code == 202, started.text
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        job: dict[str, Any] = client.get("/api/projects/tide-pools/jobs").json()[0]
        if job["state"] != "running":
            assert job["state"] == "done", job
            return job
        time.sleep(0.05)
    raise AssertionError("the job did not finish")


def render(client: TestClient, kind: str) -> dict[str, Any]:
    quote = client.post("/api/projects/tide-pools/quote", json={"kind": kind}).json()
    body = {
        "kind": kind,
        "quote_id": quote["id"],
        "gpu": quote["gpu"],
        "max_units": quote["suggested_max_units"],
    }
    return run(client, "render", body)


@pytest.mark.media
def test_a_video_is_made_over_http(client: TestClient, project: dict[str, Any]) -> None:
    run(client, "voice")
    render(client, "keyframes")
    scenes = client.get("/api/projects/tide-pools").json()["project"]["scenes"]
    seen = {scene["id"]: scene["image"]["fingerprint"] for scene in scenes}
    unseen = {"keyframes": {"s1": "an older picture"}, "decision": "approved"}
    assert client.post("/api/projects/tide-pools/review", json=unseen).status_code == 409
    review = {"keyframes": seen, "decision": "approved"}
    assert client.post("/api/projects/tide-pools/review", json=review).status_code == 200
    job = render(client, "videos")
    assert job["session"]["simulated"]
    assert job["session"]["stopped"]
    run(client, "assemble")

    path = client.get("/api/projects/tide-pools").json()["project"]["export"]["path"]
    url = f"/api/projects/tide-pools/files/{path}"
    assert client.get(url).headers["content-type"] == "video/mp4"
    partial = client.get(url, headers={"Range": "bytes=0-99"})
    assert partial.status_code == 206
    [summary] = client.get("/api/projects").json()
    assert summary["exported"]
    assert summary["clips_done"] == 2


def test_a_stale_edit_is_a_conflict(client: TestClient, project: dict[str, Any]) -> None:
    edit = {"etag": "old", "settings": {"title": "New"}}
    response = client.patch("/api/projects/tide-pools", json=edit)
    assert response.status_code == 409
    assert response.json()["code"] == "ConflictError"
    assert "Reload" in response.json()["hint"]


def test_a_render_without_a_valid_quote_is_forbidden(
    client: TestClient, project: dict[str, Any]
) -> None:
    body = {"kind": "keyframes", "quote_id": "made-up", "gpu": "L4", "max_units": 50}
    response = client.post("/api/projects/tide-pools/render", json=body)
    assert response.status_code == 403
    assert client.get("/api/projects/tide-pools/jobs").json() == []


@pytest.mark.parametrize(
    "headers",
    [
        {"Host": "evil.example"},
        {"Host": "[::1"},
        {"Origin": "https://evil.example"},
        {"Origin": "null"},
        {"Origin": "file://localhost"},
        {"Origin": "http://[::1"},
        {"Sec-Fetch-Site": "cross-site"},
    ],
)
def test_other_web_sites_are_kept_out(client: TestClient, headers: dict[str, str]) -> None:
    assert client.get("/api/projects", headers=headers).status_code == 403
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(EVENTS, headers=headers),
    ):
        pass


@pytest.mark.parametrize(
    "path", ["project.json", ".studio/last-saved.json", "assets/../project.json", "assets/none"]
)
def test_only_media_files_are_served(
    client: TestClient, project: dict[str, Any], path: str
) -> None:
    encoded = path.replace("..", "%2e%2e")
    assert client.get(f"/api/projects/tide-pools/files/{encoded}").status_code == 404


def test_a_link_on_another_site_can_open_the_studio(client: TestClient) -> None:
    assert client.get("/", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 200


@pytest.mark.parametrize(
    ("name", "served_as"),
    [
        ("page.html", "application/octet-stream"),
        ("drawing.svg", "application/octet-stream"),
        ("no-extension", "application/octet-stream"),
        ("track.flac", "audio/flac"),
        ("track.MP3", "audio/mpeg"),
    ],
)
def test_a_file_from_someone_else_cannot_run_scripts(
    client: TestClient, project: dict[str, Any], tmp_path: Path, name: str, served_as: str
) -> None:
    folder = tmp_path / "projects" / "tide-pools" / "music"
    folder.mkdir()
    (folder / name).write_text("<script>alert(1)</script>")
    response = client.get(f"/api/projects/tide-pools/files/music/{name}")
    assert response.headers["content-type"] == served_as
    assert response.headers["x-content-type-options"] == "nosniff"


def test_changes_made_outside_the_api_are_pushed(
    client: TestClient, project: dict[str, Any], tmp_path: Path
) -> None:
    with client.websocket_connect(EVENTS) as socket:
        time.sleep(0.5)
        path = tmp_path / "projects" / "tide-pools" / "project.json"
        data = json.loads(path.read_text())
        data["title"] = "Edited by hand"
        path.write_text(json.dumps(data))
        event = socket.receive_json()
    assert event["type"] == "project"
    assert event["project_id"] == "tide-pools"
    assert event["etag"] != project["etag"]


@pytest.mark.media
def test_a_voice_is_only_cloned_with_consent(client: TestClient, tmp_path: Path) -> None:
    sample = tmp_path / "sample.wav"
    ffmpeg(["-f", "lavfi", "-i", "sine=d=4", str(sample)])
    form = {"name": "Me", "language": "en", "transcript": "Hello there.", "consent": "false"}

    def upload() -> Response:
        with sample.open("rb") as file:
            return client.post("/api/voices/clones", data=form, files={"file": file})

    assert upload().status_code == 403
    assert client.get("/api/voices/clones").json() == []
    form["consent"] = "true"
    voice_id = upload().json()["id"]
    assert voice_id.startswith("me-")
    assert client.delete(f"/api/voices/clones/{voice_id}").status_code == 204


@pytest.mark.media
def test_a_voice_can_be_previewed(client: TestClient) -> None:
    body = {"text": "Hello there", "language": "en", "voice": {"voice": "af-heart"}}
    response = client.post("/api/voices/preview", json=body)
    assert response.headers["content-type"] == "audio/wav"
    assert response.content.startswith(b"RIFF")


def test_the_web_ui_is_served_from_the_same_origin(client: TestClient) -> None:
    assert "Studio" in client.get("/").text
    assert client.get("/api/catalogue").json()["presets"][0]["name"] == "Cinematic"
    compute = client.get("/api/compute").json()
    assert compute["simulated"]
    assert compute["capacities"] == []


def test_an_assistant_is_told_how_to_start_this_studio(client: TestClient) -> None:
    server = client.get("/api/assistant").json()
    assert server["args"][-2:] == ["unspent", "mcp"]
    folder = Path(server["args"][server["args"].index("--directory") + 1])
    assert (folder / "start.sh").is_file()


@pytest.mark.media
def test_another_music_track_gets_another_address(
    client: TestClient, project: dict[str, Any], tmp_path: Path
) -> None:
    track = tmp_path / "track.wav"
    ffmpeg(["-f", "lavfi", "-i", "sine=d=1", str(track)])
    with track.open("rb") as file:
        saved = client.put("/api/projects/tide-pools/music", files={"file": file}).json()
    first = saved["project"]["music"]["path"]
    ffmpeg(["-f", "lavfi", "-i", "sine=f=900:d=1", str(track)])
    with track.open("rb") as file:
        saved = client.put("/api/projects/tide-pools/music", files={"file": file}).json()
    second = saved["project"]["music"]["path"]
    assert client.get(f"/api/projects/tide-pools/files/{first}").status_code == 404
    assert client.get(f"/api/projects/tide-pools/files/{second}").status_code == 200
    removed = client.delete("/api/projects/tide-pools/music").json()
    assert removed["project"]["music"] is None


def test_a_video_made_by_an_assistant_is_shown_live(client: TestClient, tmp_path: Path) -> None:
    client.post("/api/projects", json={"title": "Tide pools"})
    assert client.get("/api/projects/tide-pools/video").json() is None
    folder = tmp_path / "projects" / "tide-pools" / "production"
    folder.mkdir()
    ended = Production(max_units=2, state=ProductionState.FAILED, error="No GPU.")
    with client.websocket_connect(EVENTS) as events:
        time.sleep(0.5)  # Only changes made once it watches are sent.
        (folder / "latest.json").write_text(ended.model_dump_json())
        event = events.receive_json()
    assert (event["type"], event["project_id"]) == ("video", "tide-pools")
    assert event["video"]["error"] == "No GPU."
    assert client.get("/api/projects/tide-pools/video").json() == event["video"]
    assert client.post("/api/projects/tide-pools/video/cancel").status_code == 202


def test_stored_job_and_video_errors_never_expose_raw_colab_output(
    client: TestClient, tmp_path: Path
) -> None:
    client.post("/api/projects", json={"title": "Tide pools"})
    project_dir = tmp_path / "projects" / "tide-pools"
    secret = "ya29.leaked-token"
    raw = f"`colab upload` failed: Bearer {secret}\nHTTP 500"

    jobs_dir = project_dir / "jobs"
    jobs_dir.mkdir()
    (jobs_dir / "legacy1234.json").write_text(
        json.dumps(
            {
                "id": "legacy1234",
                "project_id": "tide-pools",
                "kind": "keyframes",
                "state": "failed",
                "total": 1,
                "message": "Failed",
                "error": raw,
                "started_at": "2026-12-28T00:00:00Z",
            }
        )
    )
    prod_dir = project_dir / "production"
    prod_dir.mkdir()
    (prod_dir / "latest.json").write_text(
        json.dumps(
            {
                "state": "failed",
                "message": "Failed",
                "max_units": 5,
                "error": raw,
                "started_at": "2026-12-28T00:00:00Z",
            }
        )
    )

    [job] = client.get("/api/projects/tide-pools/jobs").json()
    assert secret not in (job["error"] or "")
    assert "`colab upload` failed." in (job["error"] or "")
    assert secret not in (jobs_dir / "legacy1234.json").read_text()
    scrubbed_stamp = (jobs_dir / "legacy1234.json").stat().st_ino
    client.get("/api/projects/tide-pools/jobs")
    assert (jobs_dir / "legacy1234.json").stat().st_ino == scrubbed_stamp

    video = client.get("/api/projects/tide-pools/video").json()
    assert secret not in (video["error"] or "")
    assert "`colab upload` failed." in (video["error"] or "")
    assert secret not in (prod_dir / "latest.json").read_text()


def test_stored_vm_command_errors_never_expose_raw_ssh_output(
    client: TestClient, tmp_path: Path
) -> None:
    client.post("/api/projects", json={"title": "Tide pools"})
    project_dir = tmp_path / "projects" / "tide-pools"
    secret = "ya29.ssh-leaked-token"
    raw = f"A command failed on the VM: colab ssh Bearer {secret}\nConnection closed"

    jobs_dir = project_dir / "jobs"
    jobs_dir.mkdir()
    (jobs_dir / "legacy5678.json").write_text(
        json.dumps(
            {
                "id": "legacy5678",
                "project_id": "tide-pools",
                "kind": "keyframes",
                "state": "failed",
                "total": 1,
                "message": "Failed",
                "error": raw,
                "started_at": "2026-12-28T00:00:00Z",
            }
        )
    )
    prod_dir = project_dir / "production"
    prod_dir.mkdir()
    (prod_dir / "latest.json").write_text(
        json.dumps(
            {
                "state": "failed",
                "message": "Failed",
                "max_units": 5,
                "error": raw,
                "started_at": "2026-12-28T00:00:00Z",
            }
        )
    )

    [job] = client.get("/api/projects/tide-pools/jobs").json()
    assert secret not in (job["error"] or "")
    assert "A command failed on the VM." in (job["error"] or "")
    assert "unspent doctor" in (job["error"] or "")
    assert secret not in (jobs_dir / "legacy5678.json").read_text()
    scrubbed_stamp = (jobs_dir / "legacy5678.json").stat().st_ino
    client.get("/api/projects/tide-pools/jobs")
    assert (jobs_dir / "legacy5678.json").stat().st_ino == scrubbed_stamp

    video = client.get("/api/projects/tide-pools/video").json()
    assert secret not in (video["error"] or "")
    assert "A command failed on the VM." in (video["error"] or "")
    assert "unspent doctor" in (video["error"] or "")
    assert secret not in (prod_dir / "latest.json").read_text()


def test_blank_titles_are_rejected_without_a_server_error(
    client: TestClient, tmp_path: Path
) -> None:
    created = client.post("/api/projects", json={"title": "   "})
    assert created.status_code == 422
    assert client.get("/api/projects").json() == []
    assert not (tmp_path / "projects").exists() or list((tmp_path / "projects").iterdir()) == []

    project = client.post("/api/projects", json={"title": "Tide pools"}).json()
    edited = client.patch(
        "/api/projects/tide-pools",
        json={"etag": project["etag"], "settings": {"title": "   "}},
    )
    assert edited.status_code == 422
