# Changelog

This project follows [Semantic Versioning](https://semver.org).

## Unreleased

- Voice cloning: stop the whole worker process group on shutdown, force-kill on timeout, and handle broken or non-JSON replies cleanly.
- Colab errors: keep raw `colab` and SSH output out of stored job files and API responses, appending failure details to a private log file instead.
- Project titles: reject whitespace-only titles with a clear validation error in the API, CLI and MCP server instead of failing with a server error.
- Documentation: state consistently across the README and docs that Windows through WSL2 has not been tested.

## 0.1.0 (2026-12-28)

First version: storyboard, local narration and voice cloning, keyframe approval, resumable renders on Colab with approved costs, captioned vertical export. Usable from the browser, the command line or an assistant over MCP.
