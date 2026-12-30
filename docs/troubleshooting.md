# Troubleshooting

Start with `uv run unspent doctor`. It checks FFmpeg, SSH, disk space and your Colab account, and says how to fix what is missing.

**"Stop not confirmed"**
Run `uv run unspent stop`. If it still fails, run `uv run colab sessions`, then `uv run colab stop -s NAME`. The VM also releases itself after a few minutes without contact.

**"Colab has no A100 for this account right now"**
GPUs are not guaranteed, even on a paid plan, and an L4 can be missing too. This costs nothing. Try again later: the wait can be a few minutes or much longer. If you have not run `uv run unspent connect` yet, do it first: [it makes requests more reliable](colab.md#google-cloud-project).

**"The VM did not answer" or "The watchdog did not start"**
Two new Colab machines in a row could not be used, or your limits did not allow a second one. They were released, and used a few minutes of units. Run the step again. The message gives the file with the details. It can hold access tokens: read it before you share it.

**"`colab ...` failed" or "A command failed on the VM"**
The message points to `colab-cli.log` inside your state folder (`~/.local/state/unspent-studio`) for the raw command output. It can hold access tokens: read it before you share it.

**"The work changed since this cost was approved"**
Someone edited the storyboard after the estimate. Ask for a new one.

**A render was interrupted**
Run the same command again, or ask your assistant to make the video again. Finished scenes are kept. If your laptop went to sleep, keep its lid open next time.

**The units shown differ from your balance**
The studio multiplies the time spent by the hourly rate. `uv run unspent account` shows the balance Colab reports, which is the one that counts.

**"This build cannot draw captions"**
Your FFmpeg lacks libass. Run `./start.sh`: it downloads a complete build for the studio and leaves yours alone.

**Captions are slightly early or late**
Words are timed by a small speech model. The text always comes from your script. If the recording cannot be matched to it, words are spread evenly instead.

**Voice cloning stops or is very slow**
Qwen3-TTS runs on your processor and needs about 4 GB of free memory. Kokoro voices are much faster.

**Windows**
Windows is not supported directly. [WSL2](https://learn.microsoft.com/windows/wsl/install) may work, but has not been tested: if you try it, run every command inside WSL2 and keep the repository in the Linux file system, not under `/mnt/c`.

**Remove everything**
Delete the repository, `~/.cache/unspent-studio` (speech models, FFmpeg) and `~/.local/state/unspent-studio` (SSH key, measurements, logs). To remove the Google sign-in too, see [Sign in](colab.md#sign-in).

**Google does not accept the sign-in**
Run `uv run unspent connect --sign-in`, tick every permission and copy the whole code.
