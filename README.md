# Turbo MLX: AI Image & Video Generation for Apple Silicon

**[⬇ Download the latest version](https://github.com/rinste/turbo-mlx/releases/latest)**: for Macs
with Apple silicon (M1 or later) and macOS 15 or later.

Turbo MLX turns a few words into images, short videos with sound and songs, right on your Mac.
There is nothing else to install: no Terminal, no Python, no account. Pick a model, the app
downloads it once, and you can start. Everything runs on the Mac's own graphics chip, so your
prompts and pictures never leave it.

[![Watch the video on YouTube: Creative Local MLX AI Image & Video Models for macOS](docs/video-cover.webp)](https://www.youtube.com/watch?v=qjuIjDraq10)

*Click the picture to watch the video on YouTube.*

![Turbo MLX: settings on the left, the image with its zoom controls and metadata on the right, the history below](docs/screenshot.webp)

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

## Using the app

### On the left: what to make

- **The prompt.** You write it in blocks, *Subject* and *Style* to start with, which join into
  one text. Add more, rename them, resize them, drag them into another order. Under them, the
  models whose guidance can use one (Qwen-Image, Qwen-Image Edit, FLUX.2 Klein base) have a
  *Negative Prompt*: what to keep out of the picture.
- **Shape and size.** The aspect ratio and the resolution (a bigger picture takes longer) and,
  for the models that use it, *Guidance*: how closely the picture follows the prompt.
- **A starting picture.** Models that can use one show a *Reference Image* box above the prompt:
  drop a picture there from Finder or from the history, or paste one. Image models change it as the prompt
  says; video models use it as the first frame of the clip, and LTX also takes a last frame: give
  it both and the prompt says how the clip gets from one to the other. Qwen-Image Edit always
  needs one. FLUX.2 Klein, FLUX 3 Image Klein, Ideogram 4.6 and Qwen-Image Edit read several (up to
  4, 10, 10 and 3): once one is in, a box for the next appears under it, and the prompt names them by their
  order, "the person from the first picture in the jacket from the second". Ideogram 4.6 leaves what
  the edit does not change exactly as it was, pixel for pixel, when the format is the picture's:
  *Match Picture* sets it.
- **Image to image.** Z-Image Turbo and Qwen-Image take a *Starting Image* (FLUX.2 Klein too, with
  *Start from It* instead of *Edit It*): the new image grows out of the picture's layout and
  colors, and the prompt says what it becomes. *Change* sets how far it may move away, as the
  denoising strength of other apps: at 75% it keeps the composition, at 30% it only touches the
  details, and the steps it keeps are skipped, so it is also faster. The picture is stretched to
  the format; *Use Its Proportions* gives the format the picture's.
- **A prompt from a picture.** *Describe* (the text-under-a-picture button next to a reference image), or *Describe Image* in the
  menu of an image in the history (*Describe First Frame* for a clip) writes the prompt that would
  make that picture again: the subject, the setting, the composition, the light, the colors and the
  style, any text in it in quotes. It takes the prompt's place as it is written, in a second or two;
  *Stop* ends it, and ⌘Z brings back the prompt you had. LM Studio writes it while its server runs
  with a model that reads pictures; otherwise Turbo MLX does, downloading the model for it the first
  time, Qwen2.5-VL 7B (5.6 GB). *Describe Image uses*, in Settings › Apps, picks one.
- **Videos.** Choose the duration and the frame rate, or let LTX-2.5 pick the length the prompt
  describes. *Fast* runs the distilled model (8 steps, a few minutes for 5 seconds); *Quality*
  runs the full model with guidance and a *Negative Prompt* (30 steps of four passes each, about
  ten times longer), often truer to the prompt and with fewer flaws. Quality downloads the full
  model's transformer the first time (11 GB for the 4-bit models, 21 GB for the 8-bit one).
  *Resolution* also has *1080p*, *1440p* and *4K*, **experimental**: far larger than the sizes LTX
  was made for, so very slow (a second at 1080p takes about four minutes on an M1 Max with 64 GB;
  the larger ones have not been tried), and *Custom size*, for a width and height of your own.
- **Upscaling.** With the SeedVR2 upscaler there is no prompt: pick the picture, the scale and,
  for a noisy or over-sharpened picture, some *Softness*. *Upscale…*, in the menu of any image,
  sets it up for you.
- **Advanced**, for when you want more control: a custom size, the number of steps (more is
  slower, often finer), the seed (random by default), several images at once, a transparent or white background, *Save memory*, the
  *Live preview* (the image shown as it forms) and *16-bit precision* for Z-Image and Qwen-Image
  (an experiment: different details, no faster on an M1).
- **LoRAs**, under the model, for Z-Image Turbo, FLUX.2 Klein, FLUX 3 Image Klein, MOSS-Image, Ideogram 4.6, Qwen-Image,
  Qwen-Image Edit, LTX-2.3 and LTX-2.5: a small add-on file (`.safetensors`) trained to bring a person, an object,
  a style or, for the video models, a kind of motion into the model's images and clips. Choose *Add LoRA File…* in its menu, or drop the file on it; the app keeps a
  copy, so it is there next time, and remembers each model's. Up to three apply together, a
  person and a style for instance: once one is chosen, the *Add LoRA* row under it takes the
  next, and a file dropped on the rows goes after the others; *None* in a LoRA's menu takes it
  off. Each has its slider for how strongly it applies (1 as trained; their effects add up, so
  several often want less than 1 each), and its *trigger word*, when the file names one, goes
  into the prompt with a click. One that makes its model need only a few steps (MOSS-Image has several, for 8 or 4)
  wants that many *Steps*, under *Advanced*, and usually *Guidance* at 1. The memory check counts every LoRA's file. A LoRA made for
  another model (FLUX.1, Stable Diffusion) is turned away with a word on why.
- **LM Studio writes the prompt.** With [LM Studio](https://lmstudio.ai) and its server running,
  *Write*, next to *Prompt*, turns what the blocks say, in any language, into a full English
  prompt for the model chosen, word by word; ⌘Z brings your blocks back. Its menu picks which
  of LM Studio's models writes; one that sees pictures also looks at the reference images.
- **Draw Things makes the image.** With the API Server of [Draw Things](https://drawthings.ai)
  on, it appears in the model picker: the prompt, the size, the seed, the reference image (with
  a *Strength*) and, when set, the steps go from here, the model and its other settings are
  those chosen in Draw Things, and the image lands in the history. Over gRPC, with Enable Model
  Browsing on, each of its models can be picked here and each step shows as it goes, and the
  *LoRA* rows under the model offer the LoRAs downloaded in Draw Things, those made for the
  model's family, up to three together (each family keeps its own, another starts at None), each
  with a strength and its trigger words (a Lightning or Hyper LoRA runs at its few steps, without guidance); over HTTP
  the LoRAs selected in Draw Things apply. When it
  runs on this Mac and the Mac has less than 64 GB, the app first frees the memory its own
  model holds.
- **Settings → General** sets the look of the app: dark, as it starts, light, or the same as macOS.
- **Settings → Apps** shows whether LM Studio and Draw Things answer, and sets their addresses
  (another Mac of the network works too), LM Studio's API token and Draw Things' shared secret,
  kept in the keychain.
- **Model and Generate**, at the bottom. The model picker groups upscale, image and video models
  and shows how much memory each one needs; an icon marks the ones that take a picture, a small
  arrow the ones not downloaded yet. The big button tells how long the next generation should
  take on your Mac, judged from your earlier ones: *Generate (~4 min · ⌘↩)*. *Reset*, next to the
  model or as the arrow at the top of the column, goes back to the default settings with a single
  empty prompt block; ⌘Z undoes it.

### On the right: the results

- **The picture or the clip**, with its prompt and details underneath. A clip plays in a loop
  while the app is in front; click it or press Space to pause. Transparent images sit on a
  checkerboard.
- **Before and after.** A picture made from another one (an edit, an upscale, an image started
  from it) can be compared with it, the first one when there were several: click the split square
  by the zoom controls (⌥⌘C) and drag the line across it, the original on its left. Zoomed in, the
  line stays where it is while the picture moves under it.
- **While it generates:** progress, time left and, with *Live preview*, the image taking shape.
- **The history**, a strip along the bottom: oldest on the left, newest on the right, or in your
  own order (drag a picture where you want it; the menu next to *History* switches between the
  two). Waiting generations queue up after it. The number under each item stays its own, whatever
  the order and whatever is deleted: it is how to name it to an AI assistant (see *Agents*).
- **Favorites and search.** Star the ones you want to find again, with the star next to their
  number or the one at the top right, next to *Copy* (yellow on your favorites), from their menu
  or with ⌘D. The search field above the strip, on the right, keeps the items whose prompt,
  negative prompt, lyrics, LoRA or model has the words you type, or the one whose number you type,
  as *#3* (Escape clears it), and the star beside it shows only your favorites. ← → then step
  through what is left, and what you generate meanwhile shows there too. *Clear History* never
  takes your favorites.
- **Going back to an earlier one:** click it (or use ← →) to see it again. Its prompt, model and
  settings return to the left column, with a new seed, so you can make variations; ⌘Z restores
  what you had there before.
- **The + at the end of the strip** is the next generation you are preparing. What you change
  there is kept, even after quitting, while you look through the history.
- **Taking a picture out:** drag it to Finder or another app, or copy it.

### Keyboard and mouse

| To | Do |
|---|---|
| Generate | ⌘↩ |
| See the previous or next item | ← → or ⌘[ ⌘] |
| Add to or remove from the favorites | ⌘D |
| Pause or play a clip | Space, or click it |
| Zoom | pinch, mouse wheel, ⌘-scroll, ⌘+ ⌘−, the − % + controls |
| Zoom in on a point and back | double-click |
| Actual size / fit to the window | ⌘0 / ⌘9 |
| Move around a zoomed picture | drag, two-finger scroll (⌥-wheel with a mouse) |
| Compare a picture with the one it was made from | ⌥⌘C, then drag the line |
| Undo a change to the settings | ⌘Z |
| Paste a picture as a reference image | ⌘V, the pointer over its box or after a click on it |
| Settings / Engine Log | ⌘, / ⌥⌘L |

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
Face, the app only asks GitHub whether a newer version is out and for the page of the *What's
New* window. LM Studio and Draw Things are
asked on this Mac, unless Settings → Apps gives the address of another computer: then the prompt
and the reference image go to it. The agents' server (Settings → Agents) runs only while an
assistant is connected, answers this Mac alone (127.0.0.1) and asks for a key made anew at
every launch.

New versions install themselves: once a day the app looks for one and, when you agree, downloads
it, checks its signature and restarts with it. Settings → About can let it do so without asking,
or turn the checks off; *Turbo MLX → Check for Updates* looks at any time. Versions before 1.1
only point to the download page.

The *What's New* window opens once after each update and tells what is new; *Turbo MLX → What's
New* opens it at any time. If it tells about a version newer than yours, the update is offered
there and then.

Every image and clip says in its metadata that it was made with AI, as the EU AI Act asks of
generated media: *Created using Generative AI* when it came from a prompt, *Edited using
Generative AI* when a picture was changed, animated or upscaled (unless that picture was itself
made with AI). It is stored in the form machines read, IPTC's Digital Source Type in XMP: in a
PNG next to the prompt and settings, in an MP4 in an XMP box.

## Technical details

### Measurements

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

Measured on an M1 Max with mflux 0.20, the Python reference the native engine is checked against
(the 8-bit Z-Image peak adds its larger weights to the measured 4-bit one); LTX and SenseNova-U1.5
with the native engine. Peaks are with *Save memory* on, the default below 64 GB. A model is listed
under the smallest common Mac memory size it peaks under 80% of. The model stays loaded between
images.

- **mflux's timings**, for comparison: FLUX.2 Klein ~30 s at 1024 × 1024 (editing a picture about
  40 s at 1024 × 640: its tokens join the image's), Z-Image Turbo 4-bit ~100 s, Ming-Image 76 s at
  1024 × 576.
- **FLUX 3 Image Klein** is measured with the native engine against mflux 0.23, both reading BFL's
  bf16 checkpoint and quantizing it to 8 bits: 512 × 512 in 32 s (mflux 41 s), 1024 × 1024 in 140 s
  (mflux 146 s), at 39.5 and 37 dB from mflux's images; edits 41–45 dB. Its activations reach
  millions, where bf16 rounds to thousands, so the two engines' builds of MLX part a little in
  every block: against mflux run in float32, mflux is at 40.6 dB and the native engine at 38.2.
  The engine decodes FLUX 3's final latents from bf16, as Klein's (mflux decodes them in float32):
  at 2048 × 2048 the peak is 31 GB instead of 43–49, the image 47–48 dB from a float32 decode.
- **MOSS-Image** is measured against OpenMOSS's own pipeline (`pipeline_moss_image.py`, PyTorch on
  the Mac's GPU in bf16, as OpenMOSS ships it) on the same checkpoint and starting noise: 512 × 512
  in 50 steps took 248 s (the reference 257 s), 1024 × 1024 16½ minutes. Its images match the
  reference's to 31.6 dB in bf16 and 30.4 dB in the 8 bits the app loads it in, the lettering the
  same; both engines' bf16 text encoders are as far from Qwen3.5 run in float32 (1.2% RMS), and from
  the reference's own prompt states the rest of the engine lands at 43 dB. Every step runs the
  transformer twice (guidance, its negative pass skipping block 22).
- **Ideogram 4.6** is checked against Ideogram's own PyTorch code in float32 on a small checkpoint with
  random weights: every stage within 1e-5, an edit the same byte for byte. Its original weights (35 GB)
  were not run here. On the 8-bit pack, against the fork of mflux it was made with: an edit 48.9 dB from the
  fork's, half of its pixels exactly the picture's in both; an image from a prompt 20.7 dB, the two builds of
  MLX rounding 16-bit activations apart (both as far from float32), the lettering the same. 1024 × 1024 takes
  175 s in 12 steps. The autoencoder runs layer by layer, its large convolutions and the transformer's
  attention in bands, which gives the same image with far less memory: 15.2 GB at 2048 × 2048 instead of 27.
- **Idol** is measured against Sperid Labs' own code ([idol-sdk](https://github.com/speridlabs/idol-sdk), PyTorch on
  the Mac's GPU) on the same 8-bit pack: an object of 262,144 Gaussians in 50 steps takes 300 s here against 530–607 s
  there, 153 s in 25 steps; picture, encoders and decoders take 6 s of it, the rest is the denoiser's guided steps.
  Every stage matches the reference's (the picture's cutout and crop byte for byte from the same alpha; the 16-bit
  encoders and decoders as close to float32 as the reference's own), and from the reference's own noise the engine
  makes the reference's object. The engine draws its own noise, so a seed gives another object of the same picture.
  The object is a Gaussian splat written as a GLB of small opaque discs, which any viewer draws: fine for fur, fabric
  and matte surfaces, speckled on smooth dark or glossy ones, where the splat's faint layers cannot blend.
- **MiniMax-Music3** is measured against [mlx-audio](https://github.com/Blaizzy/mlx-audio)'s MLX port of it, on the
  same 8-bit pack, and its prompt against MiniMax's own integration in diffusers: 6 seconds take 53 s in both, 10
  seconds 116 s, a minute 14 minutes (3 to write it frame by frame, 11 to make its sound window by window). The prompt and
  its tokens are the reference's exactly, and every stage after them is as close to float32 as mlx-audio's own run;
  the two builds of MLX round apart now and then, which can tip a near tie in the model's draws, so a seed gives
  another song than mlx-audio's from the same prompt. The 4-bit version, checked the same way on its own pack, takes
  as long (20 seconds of song in about 4 minutes, like the 8-bit one) in 5 GB less; its flow lands 17% from the
  8-bit pack's float32 after a window's 30 steps (2.7% for the 8-bit pack itself), so a seed gives another song.
- **MOSS-SoundEffect** is checked against OpenMOSS's own pipeline (MOSS-TTS, PyTorch) through the float32 tensors
  captured from it by xocialize's MLX port, and against transformers for its text encoder: in float32 every stage is
  the reference's (the prompt's text and tokens exactly, the velocities and ten guided steps to 1e-6, the decode
  exactly); the bf16 pack lands 1% from float32 after ten steps. Like the reference, it makes every sound as 30 s and
  keeps the length asked for, so 100 steps take 2¾ minutes on an M1 Max whatever the length; the engine draws its own
  noise, so a seed gives another sound than OpenMOSS's from the same prompt.
- **Describe Image** runs Qwen2.5-VL 7B as [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) runs it, on
  mlx-community's 4-bit pack, the picture read at 256 to 1280 tokens and the words chosen greedily: on
  eight pictures, six descriptions came out word for word as mlx-vlm's, the two others parting at
  exact ties (971 of 1,085 tokens the same). On an M5 Ultra a description takes 1 to 2.5 s (the model
  loaded in 0.3 s, the picture read in half a second at most, 140 tokens written a second). The image
  model stays loaded beside it when both fit in the GPU's memory, and is let go first otherwise; the
  describer goes once the description is written.
- **LTX-2.3** is measured with the native engine against dgrauet's
  [ltx-2-mlx](https://github.com/dgrauet/ltx-2-mlx), with *Save memory*: a 5-second 768 × 512 clip
  with sound takes 206 s, a 3-second one from an image 122 s; the 8-bit version, without *Save
  memory* as on a 64 GB Mac, 219 s for the same 5 seconds. LTX-2.5, checked the same way, takes
  197 s with *Save memory* for that clip (216 s for 640 × 640 without it).
- **Qwen-Image Edit** reads the picture's tokens next to the image's in both passes of every step:
  a 672 × 880 edit in 20 steps took 12.4 minutes with mflux and about 15 with the native engine
  (measured while the Mac was busy building), whose image matched mflux's to 68 dB.
- **Image to image** (Z-Image, Qwen-Image, FLUX.2 Klein) is mflux's `--image-strength`: the picture,
  resized with Lanczos to the image's size and encoded by the model's VAE (Z-Image's encoder, ported
  for it, loads the first time a picture is encoded; with *Save memory*, in 512-pixel tiles, as
  mflux's low-RAM mode encodes it), is mixed with the seed's noise at the sigma of the step the loop
  starts from, `max(1, ⌊steps × (1 − Change)⌋)`. Against mflux 0.23 on MLX 0.32.2, on the same
  picture and seed (stretched from 640 × 480 to 512 × 512, or in its proportions at 768 × 576):
  Z-Image 38.3 dB at 60% Change and 47.6 dB at 30% (its text-to-image 30.9 dB on this Mac),
  Qwen-Image 43.9 dB at 50%, FLUX.2 Klein 34.9 dB at 75% and 40.8 dB at 50% (its text-to-image
  34.2 dB); in tiles, Z-Image 51.8 dB at 1536 × 1152 and Qwen-Image 48.8 dB at 1024 × 1024. On the
  fixture the encoder is mflux's to the bit. The result is decoded from 16 bits, as a text-to-image's
  (mflux decodes the float32 latents its mix leaves), so it peaks as one does, plus the encoder's
  activations without *Save memory*: Z-Image at 2048 px 8.9 GB with it, 30.2 GB without (an M5 Ultra).
- **SenseNova-U1.5** is measured against SenseTime's own PyTorch code, run on the same weights:
  1024 × 1024 in 28–31 s, 512 × 512 in 7 s, 2048 × 2048 in 2½ minutes, with images that match the
  reference's to 37 dB at 512 px and 29 dB at 1024 px (a model this sensitive drifts as far from
  itself when its noise changes by 0.2%). An edit reads the picture with the prompt, at about the
  image's size: 34 s at 1024 × 1024, matching the reference's to 37 dB (44 dB at 512 px).
- **SeedVR2** encodes and decodes the picture in tiles and runs its transformer once, attending
  within windows: 672 × 880 to 1344 × 1760 takes 29 s (mflux 51 s, peaking at 18 GB), 768 × 768 to
  2304 × 2304 41 s at 11 GB, to 4096 × 4096 about 2 minutes at 18 GB.
- **Ming-Image** comes in one version (te5): at 1024 px its memory peak is set by the DiT, which is
  the same in every conversion, and te6/te8 give the same images as te5 with more memory.
- **Qwen-Image 3.0** has no public weights (it only runs on Alibaba's platform), so Qwen-Image 2512
  is the latest Qwen model here, with Qwen-Image-Edit 2511 for editing; Qwen-Image 2.1 is newer
  but licensed for non-commercial use only.

Before a generation starts, the app compares what it should need with this Mac's memory (less
2.5 GB for macOS and the app), from peaks measured for every model at several sizes and clip
lengths (`TurboMLX/Models/MemoryEstimate.swift`): one that cannot fit is refused, with what would
make it fit (*Save memory*, a smaller size or a shorter clip, another model), instead of starting
and taking the engine down when the GPU runs out.

The fuller benchmark tables, with the seconds of each phase, are in
[docs/swift-engine-plan.md](docs/swift-engine-plan.md) (Status); `turbo-engine bench` makes new
ones (`Engine/README.md`, "Timing the catalog").

### Where the models go

Models download from Hugging Face into `~/.cache/huggingface`, where mflux and other tools find
them too. Settings → Models can keep them in another folder, on an external disk for instance,
and also has *Move to Trash…*. A transfer the network cuts off is tried again by itself.

### Development

Requirements: an Apple silicon Mac, macOS 15 or later, Xcode 26.

```bash
open TurboMLX.xcodeproj
```

Then ⌘R in Xcode. The app's build also builds the native engine from `Engine/` and embeds it
(the *Embed turbo-engine* phase, `scripts/embed-engine.sh`): the first build takes a few minutes
for MLX's C++ core and Metal kernels, the next ones seconds, since the engine is only rebuilt when
`Engine/` changed. The app cannot generate without it, so when the engine does not build, neither
does the app.

Builds are signed ad hoc unless `Signing.local.xcconfig`, a file next to `Signing.xcconfig` that
git ignores, names a team and its certificate (`DEVELOPMENT_TEAM`, `CODE_SIGN_IDENTITY =
Developer ID Application`). With a Developer ID every build keeps the app's data: the sandbox ties
the container to the signature, and an ad hoc one changes with every build, so macOS may keep a
new build out of the data an older one left. The script that builds a release,
`scripts/release.sh`, explains in its header how to set up notarization and publish a version.

The project has a second target, *TurboMLX Sealed*: the same sources compiled with `SEALED`, a
build that does not update itself (no Sparkle) and has no sandbox exception
(`TurboMLX-Sealed.entitlements`), with an Info.plist of its own and its models in the app's
container unless Settings → Models points it to another folder, `~/.cache/huggingface` included.
Both builds carry `Resources/PrivacyInfo.xcprivacy`.

To try the first-run experience without touching your real history, point the app at an empty
data folder in its container (`~` is the container's home there, hence the quotes):

```bash
open -n --env TURBO_MLX_HOME='~/first-run' "path/to/Turbo MLX.app"
```

### How it works

```
SwiftUI ── JSON lines (stdin/stdout) ──▶ turbo-engine serve ──▶ MLX Swift (GPU)
```

- **Engine.** `Engine/` is a Swift package that runs every family of the catalog (FLUX.2 Klein,
  FLUX 3 Image Klein from BFL's own checkpoint, MOSS-Image from OpenMOSS's (checked against its PyTorch pipeline), Ideogram 4.6 from mlx-community's pack (checked against Ideogram's PyTorch code), Z-Image Turbo, Qwen-Image 2512 and Qwen-Image-Edit 2511, Ming-Image from mflux's checkpoints,
  SenseNova-U1.5 from mlx-community's, LTX-2.3 and LTX-2.5 from dgrauet's, the SeedVR2 upscaler from its
  original one, Idol from mlx-serve's pack of Sperid Labs' release, checked against idol-sdk, MiniMax-Music3 from
  mlx-community's 4-bit and 8-bit packs, checked against mlx-audio, MOSS-SoundEffect from mlx-community's pack,
  checked against OpenMOSS's pipeline; and Describe Image's Qwen2.5-VL 7B from mlx-community's pack, checked against
  mlx-vlm) on MLX Swift. The app's
  build embeds its `turbo-engine` binary in the bundle (`Contents/MacOS`, signed with the app),
  and every model runs there: nothing is installed on first launch, the engine starts in an
  instant, and no Python process sits between the app and the GPU. The engine keeps the
  selected model in memory, loads it as soon as a prompt is being written, encodes the prompts
  of the queued images while the text encoder is in memory, reports phases, per-step progress
  and the seconds each phase took (shown when hovering the time of an image), shows the image as
  it forms (the model's prediction decoded small every few steps), and stops a generation at the
  next step. See `Engine/README.md` and
  [docs/native-engine.md](docs/native-engine.md).
- **mflux is the reference.** The ports follow [mflux](https://github.com/mflux-community/mflux)
  (Python + MLX) module for module: `Engine/Fixtures` builds the references `verify` compares
  each stage against, and `Engine/Reference/turbo_worker.py`, the Python engine the app used to
  ship, runs a real checkpoint through mflux behind the same protocol, to compare the images.
  Neither is part of the app. SenseNova-U1.5, which mflux does not run, follows SenseTime's own
  PyTorch code the same way (`Engine/Fixtures/make_sensenova_fixture.py`,
  `Engine/Reference/sensenova_reference.py`).
- **Save memory.** Frees the text encoder of Ming-Image, Qwen-Image and Qwen-Image Edit (and the
  half of SenseNova-U1.5 that reads the prompt) once the prompt is read (a new prompt reloads
  only the text side, with the transformer released first, so the two are never in memory
  together), decodes the image in tiles where the VAE allows it (not FLUX.2, whose tiles would
  show seams), and keeps MLX's buffer cache small.
- **Downloads.** The app downloads models itself (`Services/HubDownloader.swift`) into the
  Hugging Face cache, in the same layout huggingface_hub uses, so mflux and other tools share
  them. Each catalog model comes at the commit it was checked with (`revision` in
  `Models/ModelCatalog.swift`), so a change upstream never reaches the app untested: move a
  revision forward only after generating with the model at the new commit. An interrupted
  download resumes; a transfer the network cuts off is tried again for about two minutes before
  the download fails; each file is checked against its checksum on the hub, and deleted if it
  differs; the Mac stays awake while a download or the generation queue runs
  (`Services/KeepAwake.swift`). A download first checks the disk has room for what is still
  missing, and fails aloud when the files that arrived are not a complete model. No engine is
  needed to download. A gated or private repository uses the token the Hugging Face CLI saved
  (`hf auth login`).
- **Updates.** [Sparkle](https://sparkle-project.org) (`Services/AppUpdater.swift`) reads the
  `appcast.xml` attached to the latest GitHub release (`SUFeedURL` in `TurboMLX-Info.plist`). An
  update is installed only if its EdDSA signature matches the public key in that file,
  `SUPublicEDKey`, and it is signed with the same Developer ID; Sparkle's installer service, which
  the sandbox lets the app reach through two `mach-lookup` exceptions in `TurboMLX.entitlements`,
  replaces the app and relaunches it. `scripts/release.sh` writes each release's feed with
  `scripts/make-appcast.sh`, signing it with the private key that Sparkle's `generate_keys` put in
  the maintainer's keychain. Keep a copy of that key (`generate_keys -x <file>`, then somewhere
  safe): an update signed with any other key is refused by every copy of the app already out there.
  Sparkle compares build numbers, so `CURRENT_PROJECT_VERSION` must grow with every release.
- **What's New.** The window shows `news/index.html`, read when it opens from the `main` branch on
  GitHub (`Services/NewsBoard.swift`, `Views/NewsView.swift`): editing that file changes what
  every copy of the app shows within about five minutes, with no release. It is a plain page
  with its style inside and its pictures next to it; scripts do not run and links open in the
  browser. The window opens by itself at the first launch of each new build (`CFBundleVersion`),
  not of a new copy; offline, or with the file empty, it stays shut and the news wait for the next
  launch. When the page's `<h1>` names a version newer than the app's (“Turbo MLX 1.12”), Sparkle
  looks for it silently and offers it if the feed has it, so news pushed ahead of their release
  offer nothing. Since a push to `main` is public at once, push the news of a version right before
  publishing it. `TURBO_MLX_NEWS` shows another page, to try one before the push: serve the
  folder (`python3 -m http.server --bind 127.0.0.1 --directory news`) and open the app with
  `open -n --env TURBO_MLX_NEWS=http://127.0.0.1:8000/index.html "path/to/Turbo MLX.app"`.
- **Agents (MCP).** `Agents/MCPServer.swift` answers MCP's Streamable HTTP on 127.0.0.1, at a
  port picked at launch, to requests carrying a bearer token made anew each time it starts; port
  and token go to `~/.cache/turbo-mlx/mcp.json` (readable by the user alone, removed on quit),
  the tools' list (`Agents/MCPTools.swift`) to `mcp-tools.json` beside it. Assistants start
  `Contents/MacOS/turbo-mlx-mcp` (`Helpers/turbo-mlx-mcp/`, built and signed by
  `scripts/embed-engine.sh`, with no sandbox: it runs with the assistant's permissions), which
  passes stdio to that server, answers `initialize` and `tools/list` itself while the app is
  closed and opens it at the first call, sends the pictures it is given by path, and copies
  results to `save_to`. `Agents/MCPClients.swift` writes the entry into each assistant's file,
  keeping the file as it was in the app's `Agent files` folder first. `TURBO_MLX_MCP=1` starts
  the server with no assistant connected; `TURBO_MLX_MCP_FOLDER` moves its files. The sealed
  build has none of it.
- **Sandbox.** The app runs in the App Sandbox (`TurboMLX.entitlements`): its history and
  settings live in its container, and outside it the app reaches only `~/.cache/huggingface`,
  the folder the Hugging Face CLI and mflux use by default, through an entitlement for that path
  (an `HF_HOME` elsewhere is not followed), and, for Settings → Agents, `~/.cache/turbo-mlx`
  and the assistants' settings files. The engine inherits the sandbox. A folder picked for
  a local model is kept with a security-scoped bookmark (`Services/FolderAccess.swift`), opened
  before the engine starts so it can read it too. The first sandboxed launch moved the history
  and the settings from their old places into the container
  (`Resources/container-migration.plist`). The entitlement for `~/.cache/huggingface` is a
  temporary exception; the sealed build (`TurboMLX-Sealed.entitlements`) has none and keeps its
  models in the container instead, or in a folder the user picks, reached like a local model's
  through a security-scoped bookmark (`Services/ModelFolder.swift`), which the GitHub build can
  use too. The Hugging Face token, for gated repositories only, can be saved in Settings →
  Models, in the keychain; the GitHub build also reads the one the huggingface CLI saved.

| What | Where |
|---|---|
| History (PNGs, MP4s + `history.json`, the items' numbers in `numbers.json`) | `~/Library/Containers/io.github.rinste.TurboMLX/Data/Library/Application Support/TurboMLX/History` |
| Models | `~/.cache/huggingface/hub`, or the folder chosen in Settings → Models; sealed build: `…/Containers/io.github.rinste.TurboMLX/Data/Library/Application Support/TurboMLX/Models/hub` |

```
TurboMLX/
  App/        entry point, AppModel (queue, engine events, selection, persistence)
  Agents/     the MCP server, its tools, the assistants' settings files
  Models/     catalog and families, settings, jobs, history items
  Services/   the engine process, downloads, Hugging Face cache, history
  Views/      left column, output, history, settings, log
Engine/       the engine (Swift package: turbo-engine, TurboEngineCore), its fixtures, the
              mflux reference worker and the licenses of the projects its ports follow (Licenses/)
scripts/      release.sh, embed-engine.sh, build-engine.sh, ExportOptions.plist, make-icon.swift
              (draws the app icon at every size into the asset catalog), make-acknowledgements.swift
              (the licenses Settings → About shows: Resources/Acknowledgements.txt), make-appcast.sh
              (a release's Sparkle feed)
Helpers/      turbo-mlx-mcp, the stdio bridge MCP clients start (built by embed-engine.sh)
news/         the page of the What's New window, read by the app from GitHub
TurboMLX.entitlements   the app's sandbox (the engine's: Engine/turbo-engine.entitlements)
Signing.xcconfig        how local builds are signed (the team goes in Signing.local.xcconfig)
TurboMLX-Info.plist     the Info.plist keys Xcode cannot generate: Sparkle's feed and public key
```

The project uses Xcode's synchronized folders: files added under `TurboMLX/` join the target on
their own.

**Adding a model family:** a case in `ModelFamily` (`Models/ModelCatalog.swift`: download
patterns, components, steps, guidance), a `FamilyModel` under `Engine/Sources/TurboEngineCore/Families/`
with its fixture and `verify` stage (see `Engine/README.md`), and an adapter in `FAMILIES` in
`Engine/Reference/turbo_worker.py` to compare real images with mflux.

**Where this is going:** [docs/native-engine.md](docs/native-engine.md) is the case for the
native engine, what is checked so far, and what comes next.
[docs/generation-performance.md](docs/generation-performance.md) ranks the ways to make generation
faster, with the measurements that decide each one.
[docs/swift-engine-plan.md](docs/swift-engine-plan.md) takes stock of the native engine (where it
loses time, what still needs Python, its dependencies) and plans what follows: efficiency, fewer
dependencies, a sealed build.

## Troubleshooting

- **Engine Log** (⌥⌘L): what the engine prints, warnings included.
- Settings (⌘,) → Engine: the engine's versions and executable, restart.

## License

Turbo MLX is released under the [MIT License](LICENSE). The models it downloads come with their
own licenses, listed in the table above and in Settings → About; the libraries built into the app
and the projects its engine follows, in Settings → About → Acknowledgements.
