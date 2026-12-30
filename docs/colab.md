# Colab setup

Rendering uses Google Colab compute units. You need a paid Colab balance, for example from a Google AI plan that includes units. The free tier does not allow this kind of session, and the studio refuses to start without a positive balance.

`./start.sh` does everything on this page the first time. To do it again, or without the web interface:

```bash
uv run unspent connect    # signs in to Google, then lets you choose a project
uv run unspent connect --sign-in    # changes the Google account
uv run unspent account    # shows your balance and running sessions
```

## Sign in

The link opens the sign-in of Google's official `colab` tool, and gives a code to paste back. The studio never sees your password. The resulting token stays in the keyring of your system. When there is none, as on many Linux servers and in WSL2 (untested), it is kept in `~/.config/colab-cli/token.json`, readable only by you.

Google's page asks for more than Colab alone: the tool requests access to your Google Cloud projects, to the Drive files it creates, and to your name and e-mail address. The studio needs the Colab and Google Cloud permissions, and uses the second one to list your projects and enable the Colab API. It does not use Drive.

To sign out, run `uv run colab logout`. You can also withdraw the access itself among the [connections of your Google account](https://myaccount.google.com/connections).

## Google Cloud project

Colab counts GPU requests against a Google Cloud project, so the studio asks which one to use. Any project you own works. [Create one](https://console.cloud.google.com/projectcreate) if you have none: it costs nothing and needs no billing account. The studio enables the Colab API in it and changes nothing else.

Without this step, the studio asks for GPUs the way the `colab` tool does. That often fails, even when the Colab page has GPUs to offer. You can then open the GPU yourself: connect a notebook to it on the [Colab page](https://colab.research.google.com), and add `--open-notebook` to `unspent keyframes` or `unspent videos`. The studio takes that session over and releases it at the end. If a request just failed, wait 10 minutes first: see [Other notebooks](#other-notebooks).

When Colab has no GPU, try again later. Do not retry in a loop: Google may restrict accounts that do.

## What a session does

1. Checks the balance, then asks for the GPU. If an A100 is refused, it falls back to an L4 with smaller clips, within the limit you approved.
2. Starts the watchdog before anything else.
3. Opens the private tunnel, installs ComfyUI and downloads the models from Hugging Face at pinned versions.
4. Renders one file at a time and downloads each one immediately.
5. Releases the VM and checks that it is gone.

| Model | Download on the VM | Default GPU |
|---|---|---|
| Qwen-Image 2512 (keyframes) | 31 GB | L4 |
| FLUX.2 klein 4B (keyframes) | 16 GB | L4 |
| Wan 2.2 I2V 14B (clips) | 38 GB | A100, or L4 at 480x832 |
| LTX-2.5 (clips) | 40 GB | L4 |

These downloads happen on Google's network, not yours, but the VM costs units while they run. Batching all your scenes in one render is cheaper than rendering them one by one.

## Other notebooks

You can keep your own Colab notebooks open: the studio only stops the VM it started, which it recognizes by name. There is one exception, when the Colab API is not connected. If a request for a GPU then times out, Colab may still create the VM, without a name. For the next 10 minutes, the studio stops any new unnamed session with that GPU, so do not open one meanwhile.

## Picture models

The studio picks one model per video, the one that suits its look:

| Look | Model |
|---|---|
| Cinematic, Horror / Mystery, Product / UGC | Qwen-Image 2512 |
| Immersive POV, Anime | FLUX.2 klein 4B |

The choice comes from giving both the same ten prompts, one try each, so take it as a starting point. Qwen-Image followed long descriptions more closely and drew the same character from one scene to the next. FLUX.2 klein is faster, costs about 0.1 to 0.2 units less per video, and did better with first-person hands and flat drawings.

Change it under **Picture model** in the storyboard, or with `uv run unspent settings PROJECT --image-model flux2-klein-4b`. The keyframes and their clips are then made again.

## Cost

Estimates start from reference values and are labeled as such. Google does not publish hourly rates, and they change. After your first session, the studio uses the rate and speeds it measured on your account.

You approve each render with a unit limit. The VM enforces it even if your computer is off.

Measured on one account in December 2026, with Wan 2.2:

| | L4 | A100 |
|---|---|---|
| Units per hour | 2.73 | 9.59 |
| Preparing the VM, before the first picture | 2.5 min with FLUX.2 klein, 3 min with Qwen-Image | - |
| Preparing the VM, before the first clip | 4 to 9 min | 3 min |
| One picture, FLUX.2 klein | 8 s | - |
| One picture, Qwen-Image | 13 s | - |
| One second of clip | 25 s at 480x832 | 28 s at 720x1280 |

On an L4, the first clip of a session takes about 80 s more, while the model loads, and the first Qwen-Image picture about 100 s more. An A100 gives sharper clips, but for the same length it costs about four times as much, and Colab often has none.

The home page and `uv run unspent account` turn your balance into seconds of video. They count whole 30-second shorts of seven scenes: one session for the pictures on an L4, then one for the clips. Second takes are not included. Before your first session, the count uses reference values, which are more cautious than the speeds above. That is the difference between the low and high figures in the README.

## LTX-2.5

Its weights are behind a license you accept yourself:

1. Accept the terms on the [model page](https://huggingface.co/Lightricks/LTX-2.5).
2. Create a read-only Hugging Face token and set it in `HF_TOKEN` before starting the studio.

The token is sent to the VM through the tunnel and is never written to disk or logs. Read [the license notes](licenses.md) first.

## Google's rules

Colab forbids deepfakes, and restricts remote access and web interfaces to accounts with a positive balance. Voice cloning therefore never runs on Colab. Read the [Colab FAQ](https://research.google.com/colaboratory/faq.html): your account is your responsibility.

This project is not affiliated with Google.
