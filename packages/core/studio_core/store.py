"""Reads and writes projects on disk without ever losing an edit.

Three writers can touch the same `project.json`: a person in the UI or the CLI, an assistant
through MCP, and someone with a text editor. The rules:

* writes are atomic and serialized by a file lock;
* a user edit presents the etag it was based on, and is refused when the file moved on;
* a render only updates its own asset, on a fresh copy read under the lock;
* a hand edit saved from an outdated copy is merged with what changed since that copy.

Every version is kept in `.studio/history` before it becomes `project.json`. That is what makes
the merge possible, and what tells an interrupted write from a hand edit.
"""

import hashlib
import os
import re
import secrets
import shutil
import unicodedata
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from filelock import FileLock
from pydantic import ValidationError

from studio_core.errors import ConflictError, InvalidProjectError, NotFoundError, StudioError
from studio_core.merge import merge_hand_edit
from studio_core.rules import reconcile
from studio_core.schema import Project, utc_now

PROJECT_FILE = "project.json"
_PRIVATE_DIR = ".studio"
_HISTORY = "history"
_KEPT_VERSIONS = 200
_CONFLICTS_DIR = "conflicts"
_WRITE_ATTEMPTS = 5
_LOCK_TIMEOUT_SECONDS = 15


@dataclass(frozen=True, slots=True)
class LoadedProject:
    project: Project
    etag: str
    root: Path
    warnings: list[str] = field(default_factory=list)


def write_atomic(path: Path, data: bytes) -> None:
    """Replace `path` in one step, so a crash leaves either the old or the new content."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique per call: threads of one process also write the same file at the same time.
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(6)}.tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class _ChangedMeanwhileError(Exception):
    """A text editor saved the file between our read and our write."""


def _etag(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:20]


def _parse(data: bytes, path: Path) -> Project:
    try:
        return Project.model_validate_json(data)
    except ValidationError as error:
        first = error.errors()[0]
        location = ".".join(str(part) for part in first["loc"]) or "file"
        raise InvalidProjectError(
            f"{path.parent.name}/{path.name} is not valid: {location}: {first['msg']}.",
            hint="Fix that field, or copy the latest file of .studio/history over it.",
        ) from error


def slugify(title: str) -> str:
    ascii_title = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_title.lower()).strip("-")
    return slug[:48].rstrip("-") or "project"


class ProjectStore:
    def __init__(self, root: Path, *, keep_simulated: bool = True) -> None:
        self.root = root
        self._keep_simulated = keep_simulated

    def folder(self, project_id: str) -> Path:
        folder = self.root / project_id
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", project_id) or not folder.is_dir():
            raise NotFoundError(
                f"There is no project named '{project_id}'.", hint="List projects to see their ids."
            )
        return folder

    def ids(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return sorted(path.parent.name for path in self.root.glob(f"*/{PROJECT_FILE}"))

    def create(self, build: Callable[[str], Project], *, title: str) -> LoadedProject:
        """Create a project under a free id derived from its title."""
        self.root.mkdir(parents=True, exist_ok=True)
        base = slugify(title)
        number = 1
        while True:
            project_id = base if number == 1 else f"{base}-{number}"
            folder = self.root / project_id
            try:
                folder.mkdir()
                break
            except FileExistsError:
                number += 1
        try:
            project = build(project_id)
            with self._locked(project_id) as locked:
                self._write(locked, project, replacing=None)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return self.load(project_id)

    def load(self, project_id: str) -> LoadedProject:
        return self._transact(project_id, lambda current: current)

    def edit(self, project_id: str, etag: str, change: Callable[[Project], None]) -> LoadedProject:
        """Apply a user edit based on the version identified by `etag`."""

        def check_and_change(current: LoadedProject) -> LoadedProject:
            if current.etag != etag:
                raise ConflictError(
                    f"Project '{project_id}' changed since you opened it. Nothing was saved.",
                    hint="Reload it, then apply your change again.",
                )
            return self._change(current, change)

        return self._transact(project_id, check_and_change)

    def update(self, project_id: str, change: Callable[[Project], None]) -> LoadedProject:
        """Apply a narrow change to whatever the current version is.

        Meant for render state and single-field actions, never for a form or a whole storyboard.
        `change` runs again if someone saves the file by hand at the same moment.
        """
        return self._transact(project_id, lambda current: self._change(current, change))

    def delete(self, project_id: str) -> None:
        shutil.rmtree(self.folder(project_id))

    def _transact(
        self, project_id: str, action: Callable[[LoadedProject], LoadedProject]
    ) -> LoadedProject:
        """Read, act and write under the lock. Text editors ignore the lock, so check for them."""
        with self._locked(project_id) as folder:
            for _ in range(_WRITE_ATTEMPTS):
                try:
                    return action(self._read(folder))
                except _ChangedMeanwhileError:
                    continue
        raise StudioError(f"{PROJECT_FILE} keeps changing.", hint="Close other programs using it.")

    @contextmanager
    def _locked(self, project_id: str) -> Iterator[Path]:
        folder = self.folder(project_id)
        private = folder / _PRIVATE_DIR
        private.mkdir(exist_ok=True)
        lock = FileLock(private / "project.lock", timeout=_LOCK_TIMEOUT_SECONDS)
        try:
            lock.acquire()
        except TimeoutError as error:
            raise StudioError(
                f"Project '{project_id}' is locked by another process.", hint="Try again shortly."
            ) from error
        try:
            yield folder
        finally:
            lock.release()

    def _change(self, current: LoadedProject, change: Callable[[Project], None]) -> LoadedProject:
        before = current.project.model_dump()
        change(current.project)
        reconcile(current.project, current.root, keep_simulated=self._keep_simulated)
        if current.project.model_dump() == before:
            return current
        etag = self._write(current.root, current.project, replacing=current.etag)
        return LoadedProject(current.project, etag, current.root, current.warnings)

    def _read(self, folder: Path) -> LoadedProject:
        path = folder / PROJECT_FILE
        try:
            data = path.read_bytes()
        except FileNotFoundError as error:
            raise NotFoundError(f"Project '{folder.name}' has no {PROJECT_FILE}.") from error
        project = _parse(data, path)
        if project.id != folder.name:
            raise InvalidProjectError(
                f"{folder.name}/{PROJECT_FILE} declares the id '{project.id}'.",
                hint="The id must match the folder name.",
            )
        before = project.model_dump()
        project, warnings = self._merge_outdated_copy(folder, data, project)
        reconcile(project, folder, keep_simulated=self._keep_simulated)
        etag = _etag(data)
        if project.model_dump() != before:
            etag = self._write(folder, project, replacing=etag)
        return LoadedProject(project, etag, folder, warnings)

    def _merge_outdated_copy(
        self, folder: Path, data: bytes, project: Project
    ) -> tuple[Project, list[str]]:
        """Bring a file based on an older version up to date with the latest one.

        That happens when someone saves a copy opened a while ago, and when the studio stopped
        halfway through a write: the file is then one version behind and has no edit of its own.
        """
        versions = _versions(folder)
        if not versions:
            return project, []
        latest_file = _version_file(folder, versions[-1])
        if project.revision == versions[-1]:
            if latest_file.read_bytes() != data:
                # A later save from the same editor is compared with this one, so undoing works.
                write_atomic(latest_file, data)
            return project, []
        latest = _parse(latest_file.read_bytes(), latest_file)
        base_file = _version_file(folder, project.revision)
        if not base_file.is_file():
            # The revision number was edited or is too old to be compared with anything.
            base_file, conflicts = latest_file, ["every text"]
        else:
            conflicts = []
        if base_file.read_bytes() == data:
            return latest, _explain_old_version(folder / PROJECT_FILE, latest_file, project)
        merged = merge_hand_edit(_parse(base_file.read_bytes(), base_file), project, latest)
        if base_file != latest_file:
            write_atomic(base_file, data)
        conflicts += merged.conflicts
        if not conflicts:
            return merged.project, []
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        backup = Path(_CONFLICTS_DIR) / f"project-r{latest.revision}-{stamp}.json"
        write_atomic(folder / backup, latest_file.read_bytes())
        return merged.project, [
            f"{PROJECT_FILE} was edited by hand from an older copy. Both sides changed "
            f"{', '.join(conflicts)}: your hand edit was kept, and the other version is in "
            f"{backup.as_posix()}."
        ]

    def _write(self, folder: Path, project: Project, *, replacing: str | None) -> str:
        project.revision = max([project.revision, *_versions(folder)[-1:]]) + 1
        project.updated_at = utc_now()
        data = (project.model_dump_json(indent=2) + "\n").encode()
        path = folder / PROJECT_FILE
        version = _version_file(folder, project.revision)
        write_atomic(version, data)
        # As late as possible: a text editor does not wait for our lock.
        if replacing is not None and _etag(path.read_bytes()) != replacing:
            version.unlink()
            raise _ChangedMeanwhileError
        write_atomic(path, data)
        for old in _versions(folder)[:-_KEPT_VERSIONS]:
            _version_file(folder, old).unlink(missing_ok=True)
        return _etag(data)


def _explain_old_version(path: Path, latest_file: Path, project: Project) -> list[str]:
    """An old version put back on purpose is newer on disk than our last write."""
    if path.stat().st_mtime_ns <= latest_file.stat().st_mtime_ns:
        return []
    return [
        f"{PROJECT_FILE} was replaced by its version {project.revision}, unchanged, so the latest "
        "one was kept. To go back to the old one, delete its `revision` line and save it again."
    ]


def _version_file(folder: Path, revision: int) -> Path:
    return folder / _PRIVATE_DIR / _HISTORY / f"{revision}.json"


def _versions(folder: Path) -> list[int]:
    """Saved revisions, oldest first."""
    files = (folder / _PRIVATE_DIR / _HISTORY).glob("*.json")
    return sorted(int(path.stem) for path in files if path.stem.isdigit())
