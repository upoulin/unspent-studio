"""The questions `unspent start` asks the first time."""

from dataclasses import replace

import typer
from studio_colab.api import CloudProject, RuntimeApi, list_projects, load_api, save_project
from studio_colab.cli import ColabCli
from studio_colab.signin import is_signed_in, sign_in
from studio_core.errors import StudioError
from studio_pipeline.settings import ProviderId, Settings

from studio_cli import ffmpeg_build
from studio_cli.console import console

_NEW_PROJECT_URL = "https://console.cloud.google.com/projectcreate"


def ensure_ffmpeg() -> None:
    ffmpeg_build.use_own_build()
    if ffmpeg_build.find_problem() is None:
        return
    console.print("Downloading FFmpeg for the studio (40 to 140 MB, once)...")
    ffmpeg_build.install()
    problem = ffmpeg_build.find_problem()
    if problem is not None:
        raise StudioError(
            f"The downloaded FFmpeg does not work here. {problem}",
            hint="Install FFmpeg yourself, with libx264 and libass.",
        )


def prepare_google(settings: Settings) -> Settings:
    """Connect Google if needed. The studio opens in any case, with less when this fails."""
    try:
        if not _offer_google():
            return replace(settings, provider=ProviderId.SIMULATED)
        if load_api(settings.state) is None and not connect_project(settings, None, yes=False):
            console.print(
                "The studio can still ask for GPUs, less reliably. `uv run unspent connect` "
                "changes that."
            )
    except StudioError as error:
        console.print(f"[yellow]Google is not connected:[/] {error.message} {error.hint}")
        console.print("Opening the studio anyway. `uv run unspent connect` tries again.")
    return settings


def _offer_google() -> bool:
    """Sign in if needed. False when the user prefers to look around first."""
    if is_signed_in():
        return True
    console.print(
        "\nReal videos are rendered on Google Colab, with the compute units of your paid plan.\n"
        "Without an account, the studio opens with placeholder pictures."
    )
    if not typer.confirm("Connect your Google account now?", default=True):
        return False
    _sign_in()
    return True


def connect_project(
    settings: Settings, project: str | None, *, yes: bool, new_sign_in: bool = False
) -> bool:
    """Let the studio ask for GPUs through the Colab API of a project. False when declined."""
    if new_sign_in or not is_signed_in():
        _sign_in()
    project = project or _choose_project()
    console.print(
        f"This enables the Colab API in the Google Cloud project '{project}' and changes "
        "nothing else in it. Billing is not touched."
    )
    if not yes and not typer.confirm("Continue?", default=True):
        return False
    account = ColabCli(log_file=settings.state / "colab-cli.log").usage()
    RuntimeApi(project).enable()
    save_project(settings.state, project)
    console.print(f"Connected. Balance: {account.balance:g} units.")
    if account.balance <= 0:
        console.print("[yellow]Rendering needs compute units, which come with a paid plan.[/]")
    return True


def _sign_in() -> None:
    if not sign_in():
        console.print(
            "This system has no keyring, so the sign-in is kept in a file only you can read."
        )


def _choose_project() -> str:
    projects = list_projects()
    while not projects:
        console.print(
            "\nColab needs a Google Cloud project to count requests. It costs nothing.\n"
            f"Create one, with any name: {_NEW_PROJECT_URL}"
        )
        typer.prompt("Press Enter when it exists", default="", show_default=False)
        projects = list_projects()
    if len(projects) == 1:
        return projects[0].id
    console.print("\nWhich Google Cloud project should count the requests? Any of them works.")
    for number, project in enumerate(projects, start=1):
        console.print(f"  {number}. {_label(project)}")
    while True:
        choice: int = typer.prompt("Number", type=int, default=1)
        if 1 <= choice <= len(projects):
            return projects[choice - 1].id
        console.print(f"Choose a number between 1 and {len(projects)}.")


def _label(project: CloudProject) -> str:
    return project.id if project.name == project.id else f"{project.name} ({project.id})"
