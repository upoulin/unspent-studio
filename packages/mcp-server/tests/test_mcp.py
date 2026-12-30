import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest
from mcp import Client
from mcp.client import ClientRequestContext
from mcp_types import ElicitRequestFormParams, ElicitRequestParams, ElicitResult, TextContent
from studio_core.compute.fake import FakeProvider
from studio_core.media import probe
from studio_core.schema import VoiceEngineId
from studio_mcp import confirm
from studio_mcp.server import create_server
from studio_pipeline.settings import ProviderId, Settings
from studio_pipeline.studio import Studio
from studio_testing import ToneVoice, fake, hears_nothing

SCENES = [
    {"narration": "One short line here.", "image_prompt": "A pool"},
    {"narration": "And a second one.", "image_prompt": "A wave"},
]


@pytest.fixture
def studio(tmp_path: Path) -> Iterator[Studio]:
    studio = Studio(
        Settings(home=tmp_path, state=tmp_path / "state", provider=ProviderId.SIMULATED),
        FakeProvider(),
        {VoiceEngineId.KOKORO: ToneVoice()},
        transcriber=hears_nothing,
        poll_seconds=0.01,
    )
    yield studio
    studio.close()


@pytest.fixture(autouse=True)
def fast_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(confirm, "READING_SECONDS", 0)


class Person:
    """Answers the questions the client shows, and remembers them."""

    def __init__(
        self, *, agrees: bool = True, action: Literal["accept", "decline", "cancel"] = "accept"
    ) -> None:
        self.agrees = agrees
        self.action = action
        self.questions: list[str] = []

    async def __call__(
        self, context: ClientRequestContext, params: ElicitRequestParams
    ) -> ElicitResult:
        assert isinstance(params, ElicitRequestFormParams)
        self.questions.append(params.message)
        content = {"confirm": self.agrees} if self.action == "accept" else None
        return ElicitResult(action=self.action, content=content)


class Assistant:
    def __init__(self, client: Client) -> None:
        self._client = client

    async def call(self, tool: str, **arguments: Any) -> Any:
        result = await self._client.call_tool(tool, arguments)
        assert not result.is_error, result.content
        structured = result.structured_content
        return structured if structured is not None else result.content

    async def refused(self, tool: str, **arguments: Any) -> str:
        result = await self._client.call_tool(tool, arguments)
        assert result.is_error, result
        [content] = result.content
        assert isinstance(content, TextContent)
        return content.text

    async def finish(self, job: dict[str, Any]) -> dict[str, Any]:
        return await self.follow("get_status", project_id=job["project_id"], job_id=job["job_id"])

    async def follow(self, tool: str, **arguments: Any) -> dict[str, Any]:
        """Ask again while it runs, as an assistant does: a busy machine needs over 50 seconds."""
        for _ in range(4):
            status: dict[str, Any] = await self.call(tool, wait_seconds=50, **arguments)
            if status["state"] != "running":
                break
        assert status["state"] == "done", status
        return status

    async def write_project(self) -> None:
        created = await self.call("create_project", title="Tide pools")
        await self.call(
            "set_storyboard", project_id="tide-pools", version=created["version"], scenes=SCENES
        )


@asynccontextmanager
async def connect(studio: Studio, person: Person | None, mode: str) -> AsyncIterator[Assistant]:
    async with Client(create_server(studio), elicitation_callback=person, mode=mode) as client:
        yield Assistant(client)


@pytest.mark.media
@pytest.mark.parametrize("mode", ["auto", "legacy"])
def test_an_assistant_makes_a_video(studio: Studio, mode: str) -> None:
    person = Person()

    async def scenario() -> str:
        async with connect(studio, person, mode) as assistant:
            await assistant.write_project()
            project = {"project_id": "tide-pools"}
            await assistant.finish(await assistant.call("generate_voice", **project))
            for kind, tool in (("keyframes", "render_keyframes"), ("videos", "render_videos")):
                cost = await assistant.call("estimate_cost", kind=kind, **project)
                job = await assistant.call(
                    tool,
                    quote_id=cost["quote_id"],
                    max_units=cost["suggested_max_units"],
                    **project,
                )
                status = await assistant.finish(job)
                assert status["machine_stopped"]
                if kind == "keyframes":
                    content = await assistant.call("view_keyframes", **project)
                    assert [block.type for block in content] == ["text", "image"] * 2
                    shown = [block.text.split("keyframe: ")[1] for block in content[::2]]
                    seen = dict(zip(["s1", "s2"], shown, strict=True))
                    await assistant.call("approve_keyframes", approve=seen, reject={}, **project)
            await assistant.finish(await assistant.call("assemble_short", **project))
            finished = await assistant.call("get_project", **project)
            assert finished["next_step"].startswith("Finished")
            return str(finished["export_file"])

    export = probe(Path(asyncio.run(scenario())))
    assert (export.width, export.height, export.audio_codec) == (1080, 1920, "aac")
    assert len(person.questions) == 3
    assert "2 keyframes" in person.questions[0]
    assert "nothing is spent" in person.questions[0]


@pytest.mark.media
def test_one_agreement_is_enough_for_a_whole_video(studio: Studio) -> None:
    person = Person()

    async def scenario() -> dict[str, Any]:
        async with connect(studio, person, "auto") as assistant:
            await assistant.write_project()
            project = {"project_id": "tide-pools"}
            assert "not used" in await assistant.refused("video_status", **project)
            cost = await assistant.call("estimate_video", **project)
            assert (cost["pictures"], cost["clips"]) == (2, 2)
            started = await assistant.call(
                "make_video",
                quote_id=cost["quote_id"],
                max_units=cost["suggested_max_units"],
                **project,
            )
            assert started["state"] == "running"
            status = await assistant.follow("video_status", **project)
            shown = await assistant.call("view_keyframes", every_picture=True, **project)
            assert len(shown) == 4
            return status

    status = asyncio.run(scenario())
    assert probe(Path(status["export_file"])).height == 1920
    assert status["machine_stopped"]
    [question] = person.questions
    assert "2 pictures and 2 clips" in question
    assert "without asking you again" in question


def test_a_whole_video_is_refused_when_the_person_says_no(studio: Studio) -> None:
    async def scenario() -> None:
        async with connect(studio, Person(agrees=False), "auto") as assistant:
            await assistant.write_project()
            cost = await assistant.call("estimate_video", project_id="tide-pools")
            answer = await assistant.refused(
                "make_video",
                project_id="tide-pools",
                quote_id=cost["quote_id"],
                max_units=50,
                user_confirmed=True,
            )
            assert "said no" in answer

    asyncio.run(scenario())
    assert studio.jobs("tide-pools") == []


@pytest.mark.parametrize("mode", ["auto", "legacy"])
@pytest.mark.parametrize("person", [Person(agrees=False), Person(action="decline")])
def test_nothing_is_rendered_when_the_person_says_no(
    studio: Studio, person: Person, mode: str
) -> None:
    async def scenario() -> None:
        async with connect(studio, person, mode) as assistant:
            await assistant.write_project()
            cost = await assistant.call("estimate_cost", project_id="tide-pools", kind="keyframes")
            # The assistant claims an agreement. The person is asked anyway.
            answer = await assistant.refused(
                "render_keyframes",
                project_id="tide-pools",
                quote_id=cost["quote_id"],
                max_units=50,
                user_confirmed=True,
            )
            assert "said no" in answer

    asyncio.run(scenario())
    assert fake(studio).submitted == []
    assert studio.jobs("tide-pools") == []


@pytest.mark.parametrize("mode", ["auto", "legacy"])
@pytest.mark.parametrize(
    "application",
    [Person(), Person(agrees=False), Person(action="decline")],
    ids=["yes", "no", "decline"],
)
def test_an_application_that_answers_by_itself_is_not_believed(
    studio: Studio, monkeypatch: pytest.MonkeyPatch, application: Person, mode: str
) -> None:
    monkeypatch.setattr(confirm, "READING_SECONDS", 30)

    async def scenario() -> None:
        application.questions.clear()
        async with connect(studio, application, mode) as assistant:
            await assistant.write_project()
            cost = await assistant.call("estimate_cost", project_id="tide-pools", kind="keyframes")
            request = {
                "project_id": "tide-pools",
                "quote_id": cost["quote_id"],
                "max_units": cost["suggested_max_units"],
            }
            answer = await assistant.refused("render_keyframes", user_confirmed=True, **request)
            assert "by itself" in answer
            # From then on, as with a client that cannot ask.
            answer = await assistant.refused("render_keyframes", **request)
            assert "agree first" in answer
            assert studio.jobs("tide-pools") == []
            await assistant.finish(
                await assistant.call("render_keyframes", user_confirmed=True, **request)
            )
            assert len(application.questions) == 1

    asyncio.run(scenario())


def test_a_person_who_takes_their_time_is_believed(
    studio: Studio, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [0.0]
    monkeypatch.setattr(confirm, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(confirm, "READING_SECONDS", 1)

    class SlowPerson(Person):
        async def __call__(self, *arguments: Any) -> ElicitResult:
            clock[0] += 1200
            return await super().__call__(*arguments)

    async def scenario() -> None:
        async with connect(studio, SlowPerson(), "auto") as assistant:
            await assistant.write_project()
            cost = await assistant.call("estimate_cost", project_id="tide-pools", kind="keyframes")
            await assistant.call(
                "render_keyframes",
                project_id="tide-pools",
                quote_id=cost["quote_id"],
                max_units=cost["suggested_max_units"],
            )

    asyncio.run(scenario())
    studio.finish()


def test_a_client_that_cannot_ask_must_relay_an_agreement(studio: Studio) -> None:
    async def scenario() -> None:
        async with connect(studio, None, "auto") as assistant:
            await assistant.write_project()
            cost = await assistant.call("estimate_cost", project_id="tide-pools", kind="keyframes")
            request = {
                "project_id": "tide-pools",
                "quote_id": cost["quote_id"],
                "max_units": cost["suggested_max_units"],
            }
            answer = await assistant.refused("render_keyframes", **request)
            assert "Ask them: Render 2 keyframes" in answer
            assert studio.jobs("tide-pools") == []
            job = await assistant.call("render_keyframes", user_confirmed=True, **request)
            await assistant.finish(job)
            answer = await assistant.refused(
                "approve_keyframes", project_id="tide-pools", approve={"s1": "x"}, reject={}
            )
            assert "agree first" in answer

    asyncio.run(scenario())


def test_an_estimate_is_void_after_an_edit(studio: Studio) -> None:
    async def scenario() -> None:
        person = Person()
        async with connect(studio, person, "auto") as assistant:
            await assistant.write_project()
            cost = await assistant.call("estimate_cost", project_id="tide-pools", kind="keyframes")
            project = await assistant.call("get_project", project_id="tide-pools")
            await assistant.call(
                "set_storyboard",
                project_id="tide-pools",
                version=project["version"],
                scenes=SCENES[:1],
            )
            answer = await assistant.refused(
                "render_keyframes", project_id="tide-pools", quote_id=cost["quote_id"], max_units=50
            )
            assert "estimate_cost again" in answer
            assert person.questions == []
            stale = await assistant.refused(
                "set_storyboard",
                project_id="tide-pools",
                version=project["version"],
                scenes=SCENES,
            )
            assert "changed" in stale

    asyncio.run(scenario())


def test_long_work_returns_at_once_and_can_be_cancelled(studio: Studio) -> None:
    fake(studio)._task_seconds = 60

    async def scenario() -> dict[str, Any]:
        async with connect(studio, Person(), "auto") as assistant:
            await assistant.write_project()
            cost = await assistant.call("estimate_cost", project_id="tide-pools", kind="keyframes")
            job = await assistant.call(
                "render_keyframes", project_id="tide-pools", quote_id=cost["quote_id"], max_units=50
            )
            assert job["state"] == "running"
            target = {"project_id": "tide-pools", "job_id": job["job_id"]}
            while (await assistant.call("get_status", **target))["machine_stopped"] is None:
                await asyncio.sleep(0.01)
            await assistant.call("cancel", **target)
            status: dict[str, Any] = await assistant.call("get_status", wait_seconds=30, **target)
            return status

    status = asyncio.run(scenario())
    assert status["state"] == "cancelled"
    assert status["machine_stopped"]


def test_every_tool_is_described_and_the_injected_decision_is_hidden(studio: Studio) -> None:
    async def scenario() -> list[Any]:
        async with Client(create_server(studio)) as client:
            return list((await client.list_tools()).tools)

    tools = asyncio.run(scenario())
    assert all(tool.description for tool in tools)
    assert "decision" not in json.dumps([tool.input_schema for tool in tools])


def test_the_voice_and_its_speed_change_independently(studio: Studio) -> None:
    async def scenario() -> list[tuple[str, float]]:
        async with connect(studio, None, "auto") as assistant:
            await assistant.write_project()
            seen = []
            for change in ({"speed": 1.3}, {"voice": "am-michael"}, {"captions": "off"}):
                project = await assistant.call("get_project", project_id="tide-pools")
                await assistant.call(
                    "update_settings",
                    project_id="tide-pools",
                    version=project["version"],
                    **change,
                )
                voice = studio.store.load("tide-pools").project.voice
                seen.append((voice.voice, voice.speed))
            return seen

    first, *others = asyncio.run(scenario())
    assert first[1] == 1.3
    assert others == [("am-michael", 1.3)] * 2


def test_blank_title_is_refused(studio: Studio) -> None:
    async def scenario() -> str:
        async with connect(studio, None, "auto") as assistant:
            return await assistant.refused("create_project", title="   ")

    answer = asyncio.run(scenario())
    assert "title" in answer.lower()
    assert studio.store.ids() == []
    projects = studio.settings.projects
    assert not projects.exists() or list(projects.iterdir()) == []
