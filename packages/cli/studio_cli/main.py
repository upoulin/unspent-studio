"""The `unspent` command."""

import json
import os
import signal
import socket
import sys
import threading
import time
import webbrowser
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from types import FrameType
from typing import Annotated

import typer
import uvicorn
from pydantic import TypeAdapter, ValidationError
from rich.table import Table
from studio_api.app import WEB_BUILD, create_app
from studio_core.compute.base import Gpu
from studio_core.errors import StudioError
from studio_core.models import ImageModelChoice
from studio_core.schema import (
    MAX_TITLE_LENGTH,
    AssetState,
    CaptionStyle,
    Language,
    PresetId,
    Project,
    ProjectSettings,
    Review,
    SceneDraft,
)
from studio_core.timing import is_too_long, longest_scene_seconds, scene_seconds
from studio_mcp.server import create_server
from studio_pipeline.background import DetachedLauncher, Reply, Request, begin
from studio_pipeline.capacity import SHORT_SECONDS
from studio_pipeline.demo import DEMO_STORYBOARD, DEMO_TITLE, DEMO_TOPIC
from studio_pipeline.jobs import JobState
from studio_pipeline.quotes import RenderKind
from studio_pipeline.settings import ProviderId, Settings
from studio_pipeline.studio import Studio

from studio_cli.console import approve, console, explained_errors, follow, open_studio
from studio_cli.doctor import Status, run_checks
from studio_cli.setup import connect_project, ensure_ffmpeg, prepare_google
from studio_cli.voices import voices_app

app = typer.Typer(
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
    help="Turn unspent Colab compute units into captioned vertical videos.",
)
app.add_typer(voices_app, name="voices")

_WORKER = ("-c", "from studio_cli.main import app; app()", "worker")

ProjectId = Annotated[str, typer.Argument(metavar="PROJECT", help="Project id, see `list`.")]
Yes = Annotated[bool, typer.Option("--yes", "-y", help="Approve the estimate without asking.")]
MaxUnits = Annotated[
    float | None, typer.Option(help="Stop at this many units. Default: 1.5 times the estimate.")
]
OpenNotebook = Annotated[
    bool,
    typer.Option(
        "--open-notebook", help="Use the GPU you opened on the Colab page, and stop it at the end."
    ),
]
Port = Annotated[int, typer.Option(min=1024, max=65535)]
Browser = Annotated[bool, typer.Option(help="Open the page in the default browser.")]
GpuChoice = Annotated[
    Gpu | None, typer.Option(help="Default: L4 for keyframes, A100 for Wan clips.")
]


@app.command()
def demo() -> None:
    """Make a complete short with placeholder pictures. No account, no GPU, no units."""
    settings = replace(Settings.from_environment(), provider=ProviderId.SIMULATED)
    with open_studio(settings) as studio:
        created = studio.create_project(DEMO_TITLE, topic=DEMO_TOPIC)
        project_id = created.project.id
        studio.edit(project_id, created.etag, scenes=DEMO_STORYBOARD)
        console.print("The first run downloads two small speech models (about 290 MB).")
        follow(studio, studio.start_voice(project_id))
        _render(studio, project_id, RenderKind.KEYFRAMES, yes=True)
        console.print("[dim]The demo approves its keyframes. In a real project, you do.[/]")
        scenes = studio.store.load(project_id).project.scenes
        shown = {scene.id: scene.image.fingerprint or "" for scene in scenes}
        studio.review_keyframes(project_id, shown, Review.APPROVED)
        _render(studio, project_id, RenderKind.VIDEOS, yes=True)
        _export(studio, project_id)


@app.command()
def new(
    title: str,
    topic: Annotated[str, typer.Option(help="What the video is about.")] = "",
    language: Annotated[Language, typer.Option()] = Language.ENGLISH,
    preset: Annotated[PresetId, typer.Option()] = PresetId.CINEMATIC,
) -> None:
    """Create a project."""
    with open_studio() as studio:
        created = studio.create_project(title, topic=topic, language=language, preset=preset)
        console.print(f"Created [bold]{created.project.id}[/]")


@app.command(name="list")
def list_projects() -> None:
    """List projects."""
    with open_studio() as studio:
        ids = studio.store.ids()
        if not ids:
            console.print("No projects yet. Create one with `unspent new`.")
        for project_id in ids:
            project = studio.store.load(project_id).project
            console.print(f"[bold]{project.id}[/]  {project.title}  ({len(project.scenes)} scenes)")


@app.command()
def show(project_id: ProjectId) -> None:
    """Show the state of every scene."""
    with open_studio() as studio:
        # Closes a job left behind by a crash, so that its scenes do not look queued forever.
        studio.jobs(project_id)
        loaded = studio.store.load(project_id)
        for warning in loaded.warnings:
            console.print(f"[yellow]{warning}[/]")
        table = Table("#", "id", "Narration", "Length", "Voice", "Keyframe", "Review", "Clip")
        for scene in loaded.project.scenes:
            seconds = scene_seconds(scene)
            table.add_row(
                str(scene.order),
                scene.id,
                scene.narration,
                f"{seconds:.1f} s" if seconds else "-",
                scene.voice.state.value,
                scene.image.state.value,
                scene.image.review.value,
                scene.video.state.value,
            )
        console.print(table)
        _warn_about_lengths(loaded.project)
        export = loaded.project.export
        if export.state is AssetState.DONE and export.path:
            console.print(f"Export: {loaded.root / export.path}")


@app.command()
def storyboard(
    project_id: ProjectId,
    file: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="JSON scene list.")],
) -> None:
    """Replace the storyboard with the scenes of a JSON file."""
    with open_studio() as studio:
        try:
            drafts = TypeAdapter(list[SceneDraft]).validate_json(file.read_bytes())
        except ValidationError as error:
            problem = error.errors()[0]
            location = ".".join(str(part) for part in problem["loc"])
            raise StudioError(f"{file.name} is not valid: {location} {problem['msg']}.") from error
        loaded = studio.store.load(project_id)
        saved = studio.edit(project_id, loaded.etag, scenes=drafts)
        console.print(f"Saved {len(saved.project.scenes)} scenes.")


@app.command()
def settings(
    project_id: ProjectId,
    *,
    title: Annotated[str | None, typer.Option()] = None,
    language: Annotated[Language | None, typer.Option()] = None,
    preset: Annotated[PresetId | None, typer.Option()] = None,
    image_model: Annotated[
        ImageModelChoice | None, typer.Option(help="Model that draws the keyframes.")
    ] = None,
    captions: Annotated[CaptionStyle | None, typer.Option()] = None,
    voice: Annotated[str | None, typer.Option(help="Voice id, see `voices list`.")] = None,
    speed: Annotated[float | None, typer.Option(min=0.7, max=1.4)] = None,
) -> None:
    """Change the voice, look or other settings. Only affected files are made again."""
    with open_studio() as studio:
        loaded = studio.store.load(project_id)
        try:
            changes = ProjectSettings(
                title=title,
                language=language,
                preset=preset,
                image_model=image_model,
                captions=captions,
            )
        except ValidationError as error:
            problem = error.errors()[0]
            field = ".".join(str(part) for part in problem["loc"])
            hint = (
                f"Give the project a non-empty title of at most {MAX_TITLE_LENGTH} characters."
                if field == "title"
                else ""
            )
            raise StudioError(f"Invalid {field}: {problem['msg']}.", hint=hint) from error
        if voice is not None or speed is not None:
            changes.voice = studio.adjust_voice(loaded.project.voice, voice, speed)
        studio.edit(project_id, loaded.etag, settings=changes)
        console.print("Saved.")


@app.command()
def voice(project_id: ProjectId) -> None:
    """Record the narration, on this machine."""
    with open_studio() as studio:
        follow(studio, studio.start_voice(project_id))
        _warn_about_lengths(studio.store.load(project_id).project)


def _warn_about_lengths(project: Project) -> None:
    """Before any picture is paid for: a scene that is too long cannot become a clip."""
    for scene in project.scenes:
        if is_too_long(scene):
            console.print(
                f"[yellow]Scene {scene.order} is too long for one clip, which covers "
                f"{longest_scene_seconds(scene):.1f} s at most. Split it or shorten it before "
                "rendering its keyframe.[/]"
            )


@app.command()
def keyframes(
    project_id: ProjectId,
    gpu: GpuChoice = None,
    max_units: MaxUnits = None,
    yes: Yes = False,
    open_notebook: OpenNotebook = False,
) -> None:
    """Render the missing keyframes."""
    with open_studio() as studio:
        _render(
            studio,
            project_id,
            RenderKind.KEYFRAMES,
            gpu=gpu,
            max_units=max_units,
            yes=yes,
            open_notebook=open_notebook,
        )
        console.print(f"Look at them, then run `unspent review {project_id}`.")


@app.command()
def review(
    project_id: ProjectId,
    approve_keys: Annotated[
        list[str] | None, typer.Option("--approve", help="A keyframe printed by --list.")
    ] = None,
    reject_keys: Annotated[
        list[str] | None, typer.Option("--reject", help="A keyframe printed by --list.")
    ] = None,
    show_list: Annotated[bool, typer.Option("--list", help="Only print the keyframes.")] = False,
) -> None:
    """Approve or reject keyframes. Only approved ones are turned into clips."""
    with open_studio() as studio:
        if approve_keys or reject_keys:
            approved, rejected = (_parse_keyframes(keys) for keys in (approve_keys, reject_keys))
            studio.review_keyframes(project_id, approved, Review.APPROVED)
            studio.review_keyframes(project_id, rejected, Review.REJECTED)
            console.print(f"Approved {len(approved)}, rejected {len(rejected)}.")
            return
        loaded = studio.store.load(project_id)
        waiting = [
            scene
            for scene in loaded.project.scenes
            if scene.image.state is AssetState.DONE and scene.image.review is Review.PENDING
        ]
        if not waiting:
            console.print("No keyframe is waiting for review.")
        for scene in waiting:
            fingerprint = scene.image.fingerprint or ""
            console.print(f"\nScene {scene.order}: {scene.image_prompt}")
            typer.echo(loaded.root / (scene.image.path or ""))
            if show_list:
                typer.echo(f"{scene.id}={fingerprint}")
                continue
            good = typer.confirm("Approve?", default=None)
            decision = Review.APPROVED if good else Review.REJECTED
            studio.review_keyframes(project_id, {scene.id: fingerprint}, decision)


@app.command()
def videos(
    project_id: ProjectId,
    gpu: GpuChoice = None,
    max_units: MaxUnits = None,
    yes: Yes = False,
    open_notebook: OpenNotebook = False,
) -> None:
    """Render clips for the approved keyframes."""
    with open_studio() as studio:
        _render(
            studio,
            project_id,
            RenderKind.VIDEOS,
            gpu=gpu,
            max_units=max_units,
            yes=yes,
            open_notebook=open_notebook,
        )


@app.command()
def export(project_id: ProjectId) -> None:
    """Assemble clips, narration, music and captions into one MP4."""
    with open_studio() as studio:
        _export(studio, project_id)


@app.command()
def music(
    project_id: ProjectId,
    file: Annotated[
        Path | None, typer.Argument(exists=True, dir_okay=False, help="Omit to remove the music.")
    ] = None,
    gain_db: Annotated[float, typer.Option(min=-40, max=0)] = -20.0,
) -> None:
    """Set the background track. Only use music you have the rights to."""
    with open_studio() as studio:
        studio.set_music(project_id, file, gain_db)
        console.print("Music set." if file else "Music removed.")


@app.command()
def account() -> None:
    """Show the unit balance and the running Colab sessions."""
    with open_studio() as studio:
        state = studio.account()
        if not state.connected:
            raise StudioError(state.problem or "The account is not reachable.")
        if studio.provider.simulated:
            console.print("Simulated provider: no account is used.")
        if state.balance is not None:
            console.print(f"Balance: {state.balance:g} units")
        for capacity in studio.capacities(state):
            console.print(
                f"Enough for about {capacity.video_seconds} s of video with clips on an "
                f"{capacity.clips_gpu}, in {SHORT_SECONDS} s shorts without second takes."
            )
        console.print(f"Running: {', '.join(state.active_sessions) or 'nothing'}")


@app.command()
def connect(
    project: Annotated[
        str | None, typer.Argument(help="Id of a Google Cloud project. Default: choose in a list.")
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask for confirmation.")] = False,
    sign_in: Annotated[
        bool, typer.Option("--sign-in", help="Sign in again, for example with another account.")
    ] = False,
) -> None:
    """Sign in to Google and let the studio ask for GPUs through the Colab API. Needed once."""
    with open_studio() as studio:
        if not connect_project(studio.settings, project, yes=yes, new_sign_in=sign_in):
            raise typer.Exit(1)


@app.command()
def stop() -> None:
    """Release the Colab machine of this studio, if one is still running."""
    with open_studio() as studio:
        studio.stop_compute()
        console.print("Confirmed: no machine started by this studio is running.")


@app.command()
def doctor() -> None:
    """Check that everything the studio needs is in place."""
    marks = {
        Status.OK: "[green]ok[/]",
        Status.OPTIONAL: "[yellow]--[/]",
        Status.MISSING: "[red]no[/]",
    }
    with open_studio() as studio:
        checks = run_checks(studio)
        for check in checks:
            console.print(f"{marks[check.status]}  [bold]{check.name}[/]  {check.detail}")
            if check.fix:
                console.print(f"    {check.fix}")
        if any(check.status is Status.MISSING for check in checks):
            raise typer.Exit(1)


def _require_free_port(port: int) -> None:
    with socket.socket() as probe:
        # As the server does: a port that was just released is free.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as error:
            raise StudioError(
                f"Port {port} is already in use.",
                hint=f"Close the other studio, or add `--port {port + 1}`.",
            ) from error


@app.command()
def start(port: Port = 8420, browser: Browser = True) -> None:
    """Prepare what is missing, then open the studio. `./start.sh` runs this."""
    settings = Settings.from_environment()
    # Signing in and choosing a project happen before the studio exists: nothing to release yet.
    with explained_errors():
        ensure_ffmpeg()
        if settings.provider is ProviderId.COLAB:
            settings = prepare_google(settings)
    _serve(settings, port, browser=browser)


@app.command()
def ui(port: Port = 8420, browser: Browser = True) -> None:
    """Open the studio in the browser. Only reachable from this machine."""
    _serve(None, port, browser=browser)


def _serve(settings: Settings | None, port: int, *, browser: bool) -> None:
    with open_studio(settings) as studio:
        if not WEB_BUILD.is_dir():
            raise StudioError(
                "The web interface is not built.",
                hint="Run `pnpm -C apps/web install` and `pnpm -C apps/web build`.",
            )
        _require_free_port(port)
        url = f"http://localhost:{port}"
        console.print(f"Unspent Studio runs on {url}. Press Ctrl+C to stop it.")
        if browser:
            opener = threading.Timer(1, webbrowser.open, [url])
            opener.daemon = True
            opener.start()
        _Server(
            uvicorn.Config(
                create_app(studio),
                host="127.0.0.1",
                port=port,
                log_level="warning",
                # Open tabs hold a connection. The machine must still be released promptly.
                timeout_graceful_shutdown=2,
            )
        ).run()


@app.command()
def mcp() -> None:
    """Serve the studio to an assistant over MCP, on standard input and output."""
    # Standard output belongs to the protocol.
    console.stderr = True
    try:
        with open_studio() as studio:
            log = studio.settings.state / "background.log"
            create_server(studio, DetachedLauncher(_WORKER, log)).run("stdio")
    except typer.Exit as stopped:
        # The machine is released by now. A normal exit would wait for the SDK's thread, which
        # stays blocked reading standard input until the client closes it.
        os._exit(stopped.exit_code)


@app.command(hidden=True)
def worker() -> None:
    """Do the work described on standard input. The MCP server starts this in the background."""
    console.stderr = True
    request = Request.model_validate_json(sys.stdin.read())
    # The server reads one line, then closes its end. What a library or a child process prints must
    # not get into that line, nor end the work with a broken pipe later: it goes to the log.
    answer = os.fdopen(os.dup(sys.stdout.fileno()), "w")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    with open_studio() as studio:
        try:
            reply = Reply(job=begin(studio, request))
        except StudioError as error:
            reply = Reply(error=error.message, hint=error.hint)
        # The server may already be gone: the work goes on without it.
        with suppress(BrokenPipeError), answer:
            answer.write(reply.model_dump_json() + "\n")
        studio.finish()


@app.command()
def cancel(project_id: ProjectId) -> None:
    """Stop the work an assistant started for a project, and release its machine."""
    with open_studio() as studio:
        ended = {job.id for job in studio.jobs(project_id) if job.state is not JobState.RUNNING}
        if not studio.cancel_everything(project_id):
            console.print("Nothing is running for this project.")
            return
        console.print("Stopping. Waiting until the machine is released...")
        while studio.is_busy(project_id):
            time.sleep(1)
        for job in studio.jobs(project_id):
            if job.id not in ended and job.session is not None and not job.session.stopped:
                raise StudioError(
                    job.error or "The machine may still be running.",
                    hint="Run `uv run unspent stop` to release it.",
                )
        console.print("Stopped. Finished files were kept.")


@app.command()
def schema() -> None:
    """Print the JSON Schema of a storyboard file."""
    typer.echo(json.dumps(TypeAdapter(list[SceneDraft]).json_schema(), indent=2))


def _render(
    studio: Studio,
    project_id: str,
    kind: RenderKind,
    *,
    yes: bool,
    gpu: Gpu | None = None,
    max_units: float | None = None,
    open_notebook: bool = False,
) -> None:
    quote = studio.quote(project_id, kind, gpu)
    approval = approve(quote, yes=yes, max_units=max_units, open_notebook=open_notebook)
    follow(studio, studio.start_render(project_id, kind, approval))


def _export(studio: Studio, project_id: str) -> None:
    follow(studio, studio.start_assembly(project_id))
    loaded = studio.store.load(project_id)
    # Plain output: a path must never be wrapped, so that it can be copied or piped.
    typer.echo(loaded.root / (loaded.project.export.path or ""))


class _Server(uvicorn.Server):
    """Ends in order however often it is told to. The default drops connections the second time."""

    def run(self, sockets: list[socket.socket] | None = None) -> None:
        signal.signal(signal.SIGHUP, self.handle_exit)
        super().run(sockets)

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        del sig, frame
        self.should_exit = True


def _parse_keyframes(keys: list[str] | None) -> dict[str, str]:
    """`s1=FINGERPRINT`: names the exact picture, which may have been replaced since."""
    keyframes = dict(key.partition("=")[::2] for key in keys or [])
    if not all(keyframes.values()):
        raise StudioError(
            "Name the exact keyframe, as in s1=FINGERPRINT.",
            hint="`unspent review PROJECT --list` prints them.",
        )
    return keyframes
