# Drive it from an assistant

`unspent mcp` serves the studio over MCP on standard input and output. The assistant writes the script with the plan you already have, so no model API key is needed.

Run `./start.sh` once first, to connect your account.

**From the studio**: choose **Connect an AI** at the top of any page. It gives the command for Claude Code and Codex, a link that adds the studio to Cursor or VS Code, and the configuration for other clients, with the right folder already filled in. Windows is not supported directly; if you try it through WSL2 (untested), the assistant must run inside WSL2 too.

**Claude Code, without any command**: open the repository folder and accept the `unspent-studio` server. It is declared in [`.mcp.json`](../.mcp.json).

**Antigravity**, or any client with a JSON configuration:

```json
{
  "mcpServers": {
    "unspent-studio": {
      "command": "uv",
      "args": ["run", "--quiet", "--no-dev", "--directory", "/path/to/unspent-studio", "unspent", "mcp"]
    }
  }
}
```

To try it without spending anything, set `UNSPENT_PROVIDER=simulated` in the server's environment. Its placeholder pictures and clips never count as real ones: once on Colab, those scenes are pending again.

Then ask for something like: *Make a 35 second video about why tide pools are worth a second look.*

You agree once, to a cost and a unit limit for the whole video. The narration, pictures, clips and assembly then run in a separate process: you can close the assistant, and ask later how far it is. If Colab has no GPU, it tries again every 10 minutes for an hour. If the connection to a machine is lost, it replaces that machine once, within the same limit.

The pictures are used without being shown to you first. Say that you want to choose them, and the assistant goes step by step instead. Afterwards, you can ask it to redo a single scene: only what changed is paid for.

## On a server

A server that stays on suits this better than a laptop, which loses its machine when it sleeps. It needs no screen, and no GPU of its own.

1. Clone the repository there and connect your account over SSH. The sign-in gives a link to open on any device, and a code to paste back.

   ```bash
   uv run unspent connect
   uv run unspent doctor
   ```

2. Run your assistant on the server too, in the repository folder or with the configuration above.
3. Ask for a video. It ends up in `projects/<name>/exports/`.

`uv run unspent cancel <name>` stops a video from a terminal. To see the studio of a server in your browser, open a tunnel with `ssh -L 8420:localhost:8420 your-server`, then run `uv run unspent ui --no-browser` there.

## Tools

| Tool | What it does | Spends units |
|---|---|---|
| `create_project`, `list_projects`, `get_project` | Create and read projects. `get_project` names the next step | |
| `set_storyboard`, `update_settings` | Write scenes; choose the look, picture model, voice, language and captions | |
| `estimate_video` | GPU, minutes and units for everything that is left | |
| `make_video` | Do everything that is left, up to the MP4, in the background | yes |
| `video_status` | Follow it, and get the path of the MP4 | |
| `generate_voice` | Record the narration on your machine | |
| `estimate_cost` | GPU, minutes and units for the missing keyframes or clips | |
| `render_keyframes`, `render_videos` | Render on Colab | yes |
| `view_keyframes`, `approve_keyframes` | Show pictures, record your decision on exactly those | |
| `get_status`, `cancel` | Follow a single step; stop a step or a whole video | |
| `assemble_short` | Build the final MP4 on your machine | |

## Who decides

A paid tool needs the id of a current estimate and a unit limit. If your client supports MCP elicitation, the studio asks **you** directly before spending and before recording your choice of pictures, whatever the assistant claims. Other clients cannot show that question, and some applications answer it by themselves without showing it. The studio notices both: the assistant must then ask you in the conversation and state that you agreed. Keep manual tool approval on for the paid tools in that case.

Work runs outside the MCP server. Closing the client does not stop it: ask the assistant to cancel, or run `unspent cancel`. The VM is released at the end in every case, and [releases itself](architecture.md#the-vm-always-stops) if your computer disappears. The log is in `~/.local/state/unspent-studio/background.log`.
