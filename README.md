# Turbo MLX: AI Image, Video, Music & 3D for Apple Silicon

**[⬇ Download the latest version](https://github.com/rinste/turbo-mlx/releases/latest)**: for Macs
with Apple silicon (M1 or later) and macOS 15 or later.

Turbo MLX turns a few words into images, short videos with sound and songs, right on your Mac.
There is nothing else to install: no Terminal, no Python, no account. Pick a model, the app
downloads it once, and you can start. Everything runs on the Mac's own graphics chip, so your
prompts and pictures never leave it.

[![Watch the video on YouTube: Creative Local MLX AI Image & Video Models for macOS](docs/video-cover.webp)](https://www.youtube.com/watch?v=qjuIjDraq10)

*Click the picture to watch the video on YouTube.*

![Turbo MLX: settings on the left, the image with its zoom controls and metadata on the right, the history below](docs/screenshot.webp)

## What's new in 1.13

- **LTX-2.5 picks the length of the clip.** *Duration from the prompt* now works: the model's
  download left out a file it needs, so clips came out at the longest length set. If you already
  have LTX-2.5, the button downloads that file alone (3.8 MB) before the first such clip.

### New in 1.12

- **AI assistants can use the app.** Turn on Claude, Codex, Cursor, Windsurf or Gemini CLI in
  Settings → Agents and ask for images, clips, songs, sounds or 3D objects. What they make lands
  in your history, where each result now has a number to name it by: *"animate 12"*. See
  [Agents](#agents).
- **`turbo`, a command line** for scripts and coding agents, with a plugin that teaches agents to
  use it. See [Command line](#command-line).
- **Ideogram 4.6:** posters, logos and signs with exact lettering, and edits that leave the rest
  of the picture untouched, pixel for pixel.
- **Start from a picture** with Z-Image Turbo, Qwen-Image and FLUX.2 Klein: the new image keeps
  its layout and colors, and *Change* sets how far it may move away.
- **Several reference images** for FLUX.2 Klein, FLUX 3 Image Klein, Ideogram 4.6 and Qwen-Image
  Edit (*"the person from the first picture in the jacket from the second"*), and ⌘V pastes one.
- **A prompt from a picture:** *Describe* writes the prompt that would make that picture again.
- **LM Studio writes your prompts:** *Write* turns a few words, in any language, into a full
  prompt for the model you chose.
- **Draw Things in the model picker:** its models and its LoRAs make the image, which lands in
  your history. See [how to connect both](#connect-lm-studio-and-draw-things).
- **Up to three LoRAs together**, a person and a style for instance, and LoRAs for MOSS-Image.
- **Before and after:** compare an edit or an upscale with the picture it came from (⌥⌘C).
- **Favorites and search:** star the results you want to find again (⌘D), and search the history
  by prompt, model, LoRA or number.
- **Bigger clips:** 1080p, 1440p and 4K for LTX (experimental, and slow) and a size of your own.
- **A light appearance**, in Settings → General, and a *What's New* window after each update.
- **Sturdier downloads:** every file is checked against Hugging Face's own fingerprint of it, and
  free space is read correctly on ExFAT disks.

Earlier versions: [release notes](https://github.com/rinste/turbo-mlx/releases).

## What you can do

- **Create images** from a description: photos, posters, graphic design, text inside the picture.
- **Edit a picture** by saying what to change ("make it winter"): the rest stays as it was.
- **Start from a picture**: a new image that keeps its layout and colors, as far from it as you like.
- **Make short videos with sound**, from a description or starting from a picture.
- **Upscale** a picture 2, 3 or 4 times, with sharper detail.
- **Let an AI assistant use it:** Claude, Codex, Cursor or another MCP client can make images,
  clips, songs and sounds with the models you downloaded, and get the files.

## Getting started

1. [Download the disk image](https://github.com/rinste/turbo-mlx/releases/latest), open it and
   drag Turbo MLX to Applications.
2. Open the app, pick a model at the bottom left and click **Download and Generate**. Not sure
   which one? *Z-Image Turbo* runs on any Mac with 16 GB; *FLUX.2 Klein* is the fastest with 24 GB.
3. Describe what you want to see and press **Generate** (⌘↩).

Each model downloads only once and stays on the Mac: 5 to 38 GB, depending on the model (see
[Models](#models)). A download that stops picks up where it left off, and the Mac stays awake
until it is done. To free the space again, use *Move to Trash…* in the ⋯ menu next to the model.

**You need** a Mac with Apple silicon, macOS 15 or later, at least 16 GB of memory (the bigger
models want more, see the table) and room on the disk for the models you pick.

### Connect LM Studio and Draw Things

Both are separate apps, and optional: [LM Studio](https://lmstudio.ai) writes your prompts,
[Draw Things](https://drawthings.ai) makes images with its own models. Turn on the server in the
other app, then open **Settings → Apps** (⌘,) in Turbo MLX: its *Status* turns green. With
everything on the same Mac there is no address to type.

**LM Studio**

1. In LM Studio, download a language model. One that reads pictures can also write a prompt from a
   picture (*Describe*).
2. Open *Developer* and turn on *Start server*.
3. In Turbo MLX, Settings → Apps now says *Running* and lists your language models. If not, click
   *Refresh*.
4. Type a few words in the prompt, in any language, and click **Write**, next to *Prompt*. Its menu
   picks which model writes; ⌘Z brings your words back.

**Draw Things**

1. In Draw Things' settings, turn on *API Server* and choose its *Protocol*:
   - **gRPC**, the better choice: leave *Transport Layer Security* on and turn on *Enable Model
     Browsing*. You pick any of its models and LoRAs in Turbo MLX, and see each step as it goes.
   - **HTTP**: the image is made with the model, the LoRAs and the settings selected in Draw Things.
2. In Turbo MLX, Settings → Apps now says *Running, over gRPC* (or *HTTP*). If not, click *Refresh*.
3. Open the model picker, at the bottom left, choose a model under *Draw Things* and press
   **Generate**. The image lands in your history.

**On another Mac of your network:** let its server answer other computers (*Serve on Local Network*
in LM Studio; *IP* at *0.0.0.0* in Draw Things), then type its address in *Address*, for instance
`192.168.1.20:1234` for LM Studio, `192.168.1.20:7859` for Draw Things over gRPC or `:7860` over
HTTP. If macOS asks, let Turbo MLX reach the local network. Your prompt and reference picture then go
to that Mac.

*API token* and *Shared secret* stay empty unless you turned on *Require Authentication* in LM Studio
or set a *Shared Secret* in Draw Things. They are kept in the keychain.

## Using the app

The window has two columns. On the left is what to make: the prompt, written in blocks, the
shape and size, a reference picture for the models that take one, LoRAs, and at the bottom the
model and **Generate**. On the right are the results, with the history along the bottom: click an
earlier one and its prompt and settings come back, ready for a variation. Every control is
described in [AGENTS.md](AGENTS.md#the-interface-control-by-control).

### Agents

Settings → Agents lets an AI assistant on this Mac use the app through MCP, the Model Context
Protocol: one switch each for Claude Desktop, Claude Code, Codex, Cursor, Windsurf and Gemini CLI
adds the app to that assistant's own settings (restart the assistant afterwards), and *Other
agents* shows the command to give any other MCP client. The assistant then has eight tools:

- `list_models`: the models, which are downloaded, what each makes and needs, whether it fits
  this Mac.
- `generate`: an image, a clip, a song, a sound or a 3D object, with every control the left column
  has for the model: the prompt, in blocks if it likes, the format or the exact size, steps,
  guidance, seed, count, the clip's mode, duration and frame rate, lyrics, up to three of your
  LoRAs (those `list_models` lists for the model, with their trigger words) and so on. A
  reference picture (or several, for the models that read them) can be a file on the Mac or an
  earlier result; `save_to` copies the result to a file or folder of the assistant's choosing.
- `get_job`, `cancel_job`, `list_history`: follow a generation (with a small preview of the
  picture), stop it, look back at earlier ones and read all they were made with.
- `list_queue`, `move_jobs`, `clear_queue`: how many generations are running and waiting, yours
  included, who asked for each and about how long they will take; change their order; take out
  the assistant's own or, when you ask, all of them.

Name a result by the number under it in the history: *"take the prompt of image 3 and make it
with FLUX.2 Klein"*, *"animate 12"*. Or ask about the queue: *"how many are left?"*, *"do the clip
first"*, *"clear the queue"*.

What an assistant asks for queues after what is already waiting, and while it runs the left column
says who asked and for what; your prompt and settings stay as you left them. The result lands in
the history like anything else: click it for its prompt, model and settings. An assistant never
downloads a model: a missing one is yours to download. When the app is closed, the first request
opens it.

### Command line

The app carries `turbo`, a command line for the same models, folder and engine: for scripts,
batch jobs, and coding agents that work in a terminal. Unlike what an assistant asks of the app
above, it runs with the app closed and writes the files where you say, not in the history. Put it
on your PATH once (Settings → Agents has the command to copy):

```bash
"/Applications/Turbo MLX.app/Contents/MacOS/turbo" link    # links ~/.local/bin/turbo
```

```bash
turbo models --installed                      # what is downloaded, what fits this Mac
turbo download z-image-turbo-mflux-q4         # resumable, into the app's models folder
turbo generate z-image-turbo-mflux-q4 "a lighthouse at dusk, film photo" --aspect 3:2 --seed 7
turbo generate qwen-image-edit "make it winter" --image photo.png --out winter.png
turbo generate z-image-turbo-mflux-q4 "an oil painting" --image photo.png --strength 0.6
turbo generate z-image-turbo-mflux-q4 "a portrait" --lora person.safetensors --lora style.safetensors --lora-scale 0.6
turbo generate ltx-2.3-mlx-q4 "waves at sunset, gulls" --duration 5 --json
turbo upscale photo.png --scale 2
turbo doctor
```

The paths of the files it makes go to stdout (one JSON object per file with `--json`), progress
and the seed to stderr, and the exit code says what happened (3: model not downloaded, 4: not
enough memory, 6: the app is generating…); `turbo help generate` lists every option. The app and
`turbo` never generate at the same time: the app waits for `turbo`, and `turbo` says the app is
busy, or waits for it with `--wait`. The sealed build, sandboxed throughout, does not carry it.

For coding agents there is a plugin, [plugins/turbo-mlx](plugins/turbo-mlx), with a skill that
teaches them to check the Mac, ask before downloading a model, generate and report the seed. In
Claude Code:

```bash
claude plugin marketplace add rinste/turbo-mlx
claude plugin install turbo-mlx@turbo-mlx
```

Codex, GitHub Copilot, Cursor, Antigravity, the Gemini CLI and others: see
[plugins/turbo-mlx/README.md](plugins/turbo-mlx/README.md).

## Models

*Minimum RAM* is the memory your Mac needs for the model; *Download* is the space it takes on
the disk.

| Model | Minimum RAM | Download | Good for |
|---|---|---|---|
| [Ming-Image 0.1 Design](https://huggingface.co/joeynyc/Ming-Image-0.1-Design-mflux-q8-te5) | 24 GB | 19.3 GB | graphic design and typography, PNG with a transparent background · 12 steps · MIT |
| [Z-Image Turbo](https://huggingface.co/mflux-community/z-image-turbo-mflux-q4) | 16 GB | 5.9 GB | photorealism, text in the image · 4-bit · 9 steps · Apache 2.0 |
| [Z-Image Turbo](https://huggingface.co/mflux-community/z-image-turbo-mflux-q8) | 24 GB | 11 GB | the 8-bit version, closer to the original |
| [FLUX.2 Klein 4B](https://huggingface.co/mflux-community/flux2-klein-4b-mflux-q4) | 24 GB | 4.6 GB | the fastest: 4 steps; also edits a picture as the prompt says · Apache 2.0 |
| [FLUX 3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) | 16 GB | 20.3 GB | Black Forest Labs' newest: photos and legible text in 16 steps; also edits a picture as the prompt says · 5.6B, 8-bit on loading · FLUX Kommunity (free commercial use below $5M yearly revenue), gated: accept its terms on Hugging Face |
| [MOSS-Image](https://huggingface.co/mlx-community/MOSS-Image-SFT-bf16) | 16 GB | 27.2 GB | long text in English and Chinese, line breaks kept; layouts from JSON prompts with boxes · 5B + Qwen3.5-9B, 8-bit on loading · 50 steps · Apache 2.0 |
| [Ideogram 4.6](https://huggingface.co/mlx-community/Ideogram-4.6-dev-8bit) | 16 GB | 18.8 GB | posters, logos and signs with exact lettering, and photos; also edits a picture as the prompt says and leaves the rest of it untouched · 9.3B + Qwen3-VL-8B, 8-bit · 12 steps · Ideogram Non-Commercial: free for personal and other non-commercial use, and for commercial use with revenue below US$1M a year ([what it allows](#ideogram-46s-licence)) |
| [Qwen-Image 2512](https://huggingface.co/mflux-community/qwen-image-2512-mflux-q4) | 32 GB | 27.6 GB | rich scenes and long text · 20B, 4-bit · 20 steps · Apache 2.0 |
| [Qwen-Image Edit 2511](https://huggingface.co/mflux-community/qwen-image-edit-2511-mflux-q4) | 32 GB | 29 GB | changes a picture as the prompt says and keeps the rest · 20B, 4-bit · 20 steps · Apache 2.0 |
| [SenseNova-U1.5](https://huggingface.co/mlx-community/SenseNova-U1.5-8B-MoT-8step-4bit) | 16 GB | 11.8 GB | photos, posters and infographics with legible text; also edits a picture as the prompt says · 8B + 8B, 4-bit · 8 steps · Apache 2.0 |
| [LTX-2.3](https://huggingface.co/dgrauet/ltx-2.3-mlx-q4) | 32 GB | 28.5 GB | video with sound, from a prompt or from pictures as the first and last frames · 22B, 4-bit · LTX-2 Community |
| [LTX-2.3](https://huggingface.co/dgrauet/ltx-2.3-mlx-q8) | 64 GB | 37.8 GB | the 8-bit version, closer to the original |
| [LTX-2.5](https://huggingface.co/dgrauet/ltx-2.5-mlx-q4) | 32 GB | 28.8 GB | Lightricks' newer model: video with sound, several shots in one prompt, from a prompt or pictures as the first and last frames · 22B, 4-bit · LTX-2 Community, gated: accept its terms on Hugging Face |
| [SeedVR2 Upscaler 3B](https://huggingface.co/numz/SeedVR2_comfyUI) | 16 GB | 7.3 GB | enlarges a picture 2–4× with sharper, faithful detail, up to 4096 × 4096, no prompt · Apache 2.0 |
| [MiniMax-Music3 4-bit](https://huggingface.co/mlx-community/MiniMax-Music3-4bit) | 16 GB | 9.2 GB | MiniMax's music model: a description of the music and its lyrics become a complete song with vocals, up to six minutes, a 44.1 kHz stereo WAV · 8B + 2.4B, 4-bit · MiniMax-Music3 Community License: show the model's name where you use it, no songs that imitate artists or infringe others' rights |
| [MiniMax-Music3 8-bit](https://huggingface.co/mlx-community/MiniMax-Music3-8bit) | 24 GB | 14.2 GB | the 8-bit version, closer to the original |
| [MOSS-SoundEffect](https://huggingface.co/mlx-community/MOSS-SoundEffect-v2.0-bf16) | 16 GB | 8.4 GB | OpenMOSS's sound-effect model: a description becomes up to 30 seconds of sound, from footsteps and doors to rain, engines and crowds (no music or speech), a 48 kHz mono WAV · 1.3B + Qwen3-1.7B · 100 steps · Apache 2.0 |
| [Idol](https://huggingface.co/ddalcu/Idol-MLX-Serve-8bit) | 16 GB | 3 GB | a 3D object from one picture of one object, its sides and back invented, as a GLB · 1.8B, 8-bit · 50 steps, no prompt · Apache 2.0, its DINOv3 encoder under Meta's DINOv3 License |
| [Qwen2.5-VL 7B](https://huggingface.co/mlx-community/Qwen2.5-VL-7B-Instruct-4bit) | 16 GB | 5.6 GB | not one to generate with: *Describe Image* runs it to write a prompt from a picture, and downloads it the first time · 7B, 4-bit · Apache 2.0 |

**Which one?** For a first try, Z-Image Turbo (4-bit) or SenseNova-U1.5, which both run on 16 GB
(so does FLUX 3 Image Klein, more slowly).
For quick ideas, FLUX.2 Klein; for the finest photos and lettering in a couple of minutes, FLUX 3
Image Klein. For logos, layouts and lettering, Ming-Image; for long text, Chinese included, or a
layout given box by box, MOSS-Image, slow (its 50 steps run the model twice each). For a poster or a
sign whose words must come out right, Ideogram 4.6, if its licence suits what you do. For crowded scenes
and long text, Qwen-Image 2512, if you have time to wait. To edit a picture: FLUX.2 Klein in
seconds, SenseNova-U1.5, or Qwen-Image Edit, the slowest but the one that touches the least
besides what you asked; Ideogram 4.6 keeps the pixels it did not change exactly as they were. For video, LTX-2.5. For a 3D object, Idol: a picture of one object on a
plain background, a render or a photo. For a song, MiniMax-Music3: describe the genre, the voice and
the instruments, write the lyrics with tags such as [verse] and [chorus] on lines of their own, or turn on
*Instrumental* for a song without words (the model may still add wordless vocals). For a sound effect or
an ambience, MOSS-SoundEffect: describe what makes the sound, where, and how it changes, in English or Chinese.

More checkpoints of the same families can be added from **⋯ → Add Model…** (a Hugging Face
repository or a local folder; for Klein you can pick the 4B, 9B or base variant).

### Ideogram 4.6's licence

Ideogram 4.6 comes under the Ideogram Non-Commercial Model Agreement, which is downloaded with the
model (`LICENSE`) and which its [page](https://huggingface.co/mlx-community/Ideogram-4.6-dev-8bit) links.
In short, and not in its place: personal, research and other non-commercial use is free; commercial use, of
the model or of the images, is allowed only while your yearly revenue (your company's and its
affiliates', whatever it comes from) is under US$1 million, and never to offer the model as a service;
above that you need an agreement with Ideogram. Whatever you make must follow
[Ideogram's usage policy](https://ideogram.ai/legal/usage-policy). Turbo MLX adds no content filter of
its own to this or any other model: what you ask for and what you do with it is up to you. Like every
file the app makes, the images are marked as made by AI in their metadata.

## How fast is it?

Times on the author's Mac, an **M1 Max with 64 GB**, from runs already made: the engine's
benchmark of 30 September 2026 and the app's own history. They count from *Generate* to the
finished picture, with the model already loaded (the first generation after choosing a model
adds a few seconds to load it).

| Model | What | Time |
|---|---|---|
| FLUX.2 Klein 4B | image, 512 × 512 | 9 s |
| FLUX.2 Klein 4B | image, 1024 × 1024 | 27 s |
| FLUX.2 Klein 4B | edit a 640 × 512 picture | 17 s |
| FLUX 3 Image Klein | image, 512 × 512 | 32 s |
| FLUX 3 Image Klein | image, 1024 × 1024 | 2⅓ min |
| FLUX 3 Image Klein | edit a 600 × 450 picture into 768 × 576 | 1¾ min |
| Ideogram 4.6 | image, 512 × 512 | 43 s |
| Ideogram 4.6 | image, 1024 × 1024 | 3 min |
| Ideogram 4.6 | edit a 640 × 512 picture | 1 min |
| MOSS-Image | image, 512 × 512 | 4 min |
| MOSS-Image | image, 1024 × 1024 | 16½ min |
| Z-Image Turbo 4-bit | image, 1024 × 1024, *Save memory* | 1½ min |
| Z-Image Turbo 8-bit | image, 768 × 768 | 52 s |
| Ming-Image 0.1 Design | image, 512 × 512, *Save memory* | 37 s |
| Qwen-Image 2512 | image, 1024 × 1024, *Save memory* | 10 min |
| Qwen-Image Edit 2511 | edit a 512 × 512 picture | 4½ min |
| SenseNova-U1.5 | image, 1024 × 1024 | 28 s |
| SenseNova-U1.5 | image, 2048 × 2048 | 2½ min |
| SenseNova-U1.5 | edit a 1024 × 1024 picture | 33 s |
| LTX-2.3 4-bit | 5-second clip with sound, 768 × 512, *Save memory* | 3½ min |
| LTX-2.3 8-bit | 5-second clip with sound, 768 × 512 | 4 min |
| LTX-2.5 | 5-second clip with sound, 768 × 512, *Save memory* | 3¾ min |
| LTX-2.5 | 10-second clip with sound, 1024 × 576, from a picture | 13 min |
| SeedVR2 Upscaler | 640 × 512 → 1280 × 1024 | 11 s |
| SeedVR2 Upscaler | 768 × 768 → 3072 × 3072 | 1 min 10 s |
| MiniMax-Music3 | 10-second song, 30 steps | 2 min |
| MiniMax-Music3 | 1-minute song, 30 steps | 14 min |
| MOSS-SoundEffect | sound effect of any length up to 30 s, 100 steps | 2¾ min |
| Idol | 3D object from a picture, 262,144 Gaussians, 50 steps | 5 min |
| Idol | the same in 25 steps | 2½ min |

Newer chips (M3, M4, M5) and Max or Ultra ones with more graphics cores are faster; a base M1 or
M2 is slower. The estimate on the *Generate* button learns from your own Mac after a few images.

## Privacy and updates

Prompts, images and videos never leave the Mac. Besides downloading the models from Hugging
Face, the app only asks GitHub whether a newer version is out (1.12 also for its page of news).
LM Studio and Draw Things are asked on this Mac, unless Settings → Apps gives the address of
another computer: then the prompt and the reference image go to it. The agents' server (Settings → Agents) runs only while an
assistant is connected, answers this Mac alone (127.0.0.1) and asks for a key made anew at
every launch.

New versions install themselves: once a day the app looks for one and, when you agree, downloads
it, checks its signature and restarts with it. Settings → About can let it do so without asking,
or turn the checks off; *Turbo MLX → Check for Updates* looks at any time. Versions before 1.1
only point to the download page.

*What's New* opens once after each update and tells what is new; *Turbo MLX → What's New* opens
it at any time.

Every image and clip says in its metadata that it was made with AI, as the EU AI Act asks of
generated media: *Created using Generative AI* when it came from a prompt, *Edited using
Generative AI* when a picture was changed, animated or upscaled (unless that picture was itself
made with AI). It is stored in the form machines read, IPTC's Digital Source Type in XMP: in a
PNG next to the prompt and settings, in an MP4 in an XMP box.

## Technical details

### Measurements

Peak memory with *Save memory* on, the default below 64 GB, measured on an M1 Max, and what each
model's output was checked against. How each one was measured is in
[AGENTS.md](AGENTS.md#measurements-in-detail).

| Model | Peak memory | Checked against |
|---|---|---|
| Ming-Image 0.1 Design | 14.7 GB at 1024 px (~35 GB without *Save memory*) | mflux |
| Z-Image Turbo 4-bit / 8-bit | 8.5 GB / ~13.6 GB at 1024 px | mflux |
| FLUX.2 Klein 4B | 14.1 GB at 1024 px with mflux, 10.1 GB with the native engine | mflux |
| FLUX 3 Image Klein | 11.2 GB at 1024 px (14.8 GB without *Save memory*), 30 GB at 2048 px | mflux 0.23, to 37–45 dB |
| MOSS-Image | 9.1 GB at 1024 px (17.1 GB without *Save memory*), 24 GB at 2048 px | OpenMOSS's PyTorch pipeline, to 30–32 dB |
| Ideogram 4.6 | 11.4 GB up to 1536 px, 15.2 GB at 2048 (22.4 GB at 1024 without *Save memory*) | Ideogram's PyTorch code on a small checkpoint, to 1e-5; mflux's fork on the real weights |
| Qwen-Image 2512 | 21.3 GB at 1024 px (~43 GB without *Save memory*) | mflux |
| Qwen-Image Edit 2511 | 33 GB at 672 × 880, without *Save memory* | mflux, to 68 dB |
| SenseNova-U1.5 | 11.6 GB at 1024 px, 6.9 GB with *Save memory* | SenseTime's PyTorch code, to 29–44 dB |
| LTX-2.3 4-bit / 8-bit | 18 GB / 37 GB (768 × 512, 5 s) | dgrauet's ltx-2-mlx |
| LTX-2.5 | 19 GB (768 × 512, 5 s); 34 GB at 640 × 640 without *Save memory* | dgrauet's ltx-2-mlx |
| SeedVR2 Upscaler 3B | 11 GB to 2304 × 2304, 18 GB to 4096 × 4096 | mflux, to 57–62 dB |
| MiniMax-Music3 4-bit / 8-bit | 9.6 / 14.4 GB with *Save memory* (12.7 / 17.8–18.8 GB without), a little more for long songs | mlx-audio, every stage as close to float32 as its own |
| Idol | 8.3–8.9 GB whatever the picture and the detail, 6.8 GB with *Save memory* | Sperid Labs' PyTorch code (idol-sdk), the same object from the same noise |
| MOSS-SoundEffect | 7.0 GB to 10 s, 8.7 GB for 30 s with *Save memory* (10.2 / 11.9 GB without) | OpenMOSS's PyTorch code (its float32 goldens), to 1e-6 in float32 |
| Qwen2.5-VL 7B (*Describe Image*) | 6.5–7.1 GB, the weights 5.7 of it (on an M5 Ultra) | mlx-vlm, the same words on six pictures of eight |

### Where the models go

Models download from Hugging Face into `~/.cache/huggingface`, where mflux and other tools find
them too. Settings → Models can keep them in another folder, on an external disk for instance,
and also has *Move to Trash…*. A transfer the network cuts off is tried again by itself.

### Development

Requirements: an Apple silicon Mac, macOS 15 or later, Xcode 26.

```bash
open TurboMLX.xcodeproj
```

Then ⌘R in Xcode. The app's build also builds the native engine from `Engine/` and embeds it: the
first build takes a few minutes, the next ones seconds. Builds are signed ad hoc unless
`Signing.local.xcconfig`, next to `Signing.xcconfig`, names your team.

```bash
cd Engine && swift test
```

runs the tests of the engine's package. Signing, the sealed build, checking a model against its
reference, adding a model family and publishing a version are in
[AGENTS.md](AGENTS.md#development).

### How it works

```
SwiftUI ── JSON lines (stdin/stdout) ──▶ turbo-engine serve ──▶ MLX Swift (GPU)
```

The app starts `turbo-engine`, a Swift executable inside its own bundle, and every model runs
there on [MLX Swift](https://github.com/ml-explore/mlx-swift): no Python, nothing installed at the
first launch. Each model is a port of its reference code ([mflux](https://github.com/mflux-community/mflux)
for most image models), checked against it stage by stage. The app runs in the App Sandbox:
outside its container it reaches only the Hugging Face cache, or the models folder you choose.

**[AGENTS.md](AGENTS.md)** is the long version of this page, written for language models and
coding agents: every control of the interface, the code file by file, the measurements in detail,
and how to build, check and release the app.

## Troubleshooting

- **Engine Log** (⌥⌘L): what the engine prints, warnings included.
- Settings (⌘,) → Engine: the engine's versions and executable, restart.

## Supporting the project

Turbo MLX is free. If you would like to support it, have a look at
[Node Composer](https://apps.apple.com/app/apple-store/id6829220474?pt=576681&ct=Youtube_Sten&mt=8),
a Mac app by the same author, for a more complete and professional experience: images, videos and
AI models, on your Mac or in the cloud, connected on one visual canvas. It is free to start, and a
one-time purchase unlocks the rest.

[![The page of Node Composer, Local or Cloud AI Workflows: its canvas, its library of projects and its timeline](docs/node-composer.webp)](https://apps.apple.com/app/apple-store/id6829220474?pt=576681&ct=Youtube_Sten&mt=8)

## License

Turbo MLX is released under the [MIT License with the Commons Clause](LICENSE): you are free to
use it, read its code, change it and share it, but not to sell it, nor a product or service whose
value comes substantially from it. Versions up to 1.11 were released under the MIT License alone.

The models the app downloads come with their own licenses, listed in the table above and in
Settings → About; the libraries built into the app and the projects its engine follows, in
Settings → About → Acknowledgements.
