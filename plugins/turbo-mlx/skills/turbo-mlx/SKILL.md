---
name: turbo-mlx
description: Generates images, short videos with sound, songs, sound effects, 3D objects (GLB) and upscales locally on the user's Mac with the Turbo MLX `turbo` command-line tool (MLX on Apple silicon, nothing leaves the machine). Also lists, downloads and removes its models. Use when the user asks for a picture, illustration, icon, hero image, placeholder art, photo edit, video clip, music, sound effect, 3D model or upscale made on their own Mac, or mentions Turbo MLX or turbo.
license: MIT with the Commons Clause (LICENSE at https://github.com/rinste/turbo-mlx)
compatibility: macOS 15+ on Apple silicon (M1 or later) with the Turbo MLX app installed (it ships the turbo tool); models need 16–64 GB of memory and 3–38 GB of disk each.
metadata:
  homepage: https://github.com/rinste/turbo-mlx
---

# Turbo MLX: images, video, music and 3D on this Mac

`turbo` is the command line of Turbo MLX, a native macOS app. It runs the same models as the
app, on the Mac's GPU, from the same models folder: a model downloaded in the app works here and
the other way round. Prompts and pictures never leave the Mac.

The contract that matters for an agent:

- **stdout carries only results**: one output path per line, or one JSON object per line with
  `--json`. Progress, the seed and every message go to **stderr**.
- **Exit codes**: `0` done · `1` failed · `2` bad arguments · `3` model unknown or not downloaded ·
  `4` not enough memory · `5` gated model or token needed · `6` busy (another generation is
  running) · `130` interrupted.
- **Nothing is interactive**: no prompts, no dialogs. Anything risky needs an explicit flag.

If the Turbo MLX app's MCP server is connected (tools `list_models`, `generate`, `get_job`), prefer
it while the app is open: what it makes also lands in the app's history. `turbo` needs no app open,
and writes the files where you say.

## 1. Find the tool

```bash
turbo --version 2>/dev/null | grep "Turbo MLX" || ls "/Applications/Turbo MLX.app/Contents/MacOS/turbo"
```

Check that it says *Turbo MLX*: Turborepo's CLI is called `turbo` too. If `turbo` is not on the
PATH (or is another program) but the app is installed, either call it by its full path
(`"/Applications/Turbo MLX.app/Contents/MacOS/turbo"`, quoted because of the space) or, with the
user's agreement, link it once:

```bash
"/Applications/Turbo MLX.app/Contents/MacOS/turbo" link    # creates ~/.local/bin/turbo
```

If neither exists, Turbo MLX is not installed: tell the user it is a free download from
https://github.com/rinste/turbo-mlx/releases/latest (macOS 15+, Apple silicon) and stop. Do not
try to build it.

## 2. Preflight: what this Mac has and can run

```bash
turbo doctor --json
turbo models --installed --json
```

`doctor` reports the memory (`memory_gb`), the models folder and its free space, the models
already downloaded (`installed`) and those that fit this Mac (`fits`), and whether a generation is
running (`busy`). `turbo models --json` lists the whole catalog; each entry has `id`, `media`
(image, video, song, sound, model3d), `ram_gb`, `size_bytes`, `installed`, `fits`, its `inputs`
(prompt, image required/optional, how many pictures `max_images`, `strength`, last image, how many
LoRAs `max_loras`, lyrics…) and its `defaults` (steps, step range, guidance, guidance range). Read it instead of guessing what a
model accepts.

Model ids: the full Hugging Face id or the part after the slash (`z-image-turbo-mflux-q4`) both
work, in any case; any fragment that names a single model works too (`seedvr2`).

**Choose a model** that is installed and fits; if none fits the task, propose one and ask before
downloading (see the table in [references/models.md](references/models.md)):

| Task | Model (id) | Memory |
|---|---|---|
| Photo, general image, text in the image | `z-image-turbo-mflux-q4` | 16 GB |
| Fast drafts, quick edits of a picture | `flux2-klein-4b-mflux-q4` | 24 GB |
| Best photos and lettering, edits | `flux-3-image-klein` (gated) | 16 GB |
| Logos, layouts, transparent PNG | `Ming-Image-0.1-Design-mflux-q8-te5` | 24 GB |
| Posters and signs with exact lettering; edits that leave the rest untouched | `Ideogram-4.6-dev-8bit` (non-commercial licence) | 16 GB |
| Posters, infographics, edits | `SenseNova-U1.5-8B-MoT-8step-4bit` | 16 GB |
| Edit a picture, touching only what is asked | `qwen-image-edit-2511-mflux-q4` | 32 GB |
| Video with sound | `ltx-2.5-mlx-q4` (gated) or `ltx-2.3-mlx-q4` | 32 GB |
| Song with vocals or instrumental | `MiniMax-Music3-4bit` | 16 GB |
| Sound effect or ambience (no music, no speech) | `MOSS-SoundEffect-v2.0-bf16` | 16 GB |
| Upscale 2–4× | `SeedVR2_comfyUI` (via `turbo upscale`) | 16 GB |
| 3D object (GLB) from one picture | `Idol-MLX-Serve-8bit` | 16 GB |

## 3. Guardrails

- **Never download a model without the user's OK.** Models are 3–38 GB. Say which model, its size
  (`size_bytes`) and why, then run `turbo download <id>` (or add `--yes` to `generate`). Without
  `--yes`, `generate` refuses a missing model with exit 3 and the exact download command.
- **Gated models** (FLUX 3 Image Klein, LTX-2.5) need the user to accept the terms on
  huggingface.co and a Hugging Face token (`HF_TOKEN`, or `hf auth login`). Exit 5 means exactly
  that: tell the user, never accept terms or create tokens for them.
- **Respect the licences** the catalog lists (`license`, and `license_terms` where it has limits, in
  `turbo models --json`); MiniMax-Music3
  asks to credit the model and forbids songs that imitate real artists; Ideogram 4.6 is for
  non-commercial use, or commercial use by those with revenue under US$1 million a year: ask before
  using it for a business.
- **One generation at a time.** Never start two `turbo generate` in parallel; batch with `--count`
  instead. Exit 6 means the app (or another turbo) is generating: wait and retry, or pass `--wait`.
- **Never remove a model** unless the user asks; `turbo remove <id> --yes` deletes it from the
  folder the app uses too.
- **Report back** the output path(s) and the seed of each file, so the user can reproduce or
  vary it (same model + prompt + seed + options = same result).

## 4. Generate

```bash
# Text to image: the path is printed on stdout, the seed on stderr
turbo generate z-image-turbo-mflux-q4 "a lighthouse at dusk, 35mm film photo" --aspect 3:2 --seed 7

# Exact size, a chosen file, JSON result (path, seed, width, height, steps, seconds…)
turbo generate z-image-turbo-mflux-q4 "flat vector icon of a paper plane, white background" \
  --size 1024x1024 --out assets/icon.png --json

# Several variations: consecutive seeds, one line (or JSON object) per file
turbo generate flux2-klein-4b-mflux-q4 "isometric cozy reading nook, soft light" --count 4 --out-dir drafts

# Transparent PNG (Ming-Image only)
turbo generate Ming-Image-0.1-Design-mflux-q8-te5 "logo of a fox head, two colors" --transparent --out logo.png

# Negative prompt and guidance, where the model has guidance (qwen-image, moss-image…)
turbo generate qwen-image-2512-mflux-q4 "a crowded night market in Taipei" --negative "blurry, watermark" --guidance 4

# Edit a picture as the prompt says
turbo generate qwen-image-edit-2511-mflux-q4 "make it winter, snow on the roofs" --image photo.png --out winter.png
turbo generate Ideogram-4.6-dev-8bit "change the sign to read CLOSED" --image shop.png --out closed.png
turbo generate flux2-klein-4b-mflux-q4 "put the cat from the second picture on the sofa" --image room.png --image cat.png

# Start from a picture instead of editing it: the prompt describes the whole new image, --strength
# how far it may go from the picture (0.05-0.95; 0.3 changes details, 0.75 keeps layout and colors)
turbo generate z-image-turbo-mflux-q4 "an oil painting of a harbor at dawn" --image photo.png --strength 0.6

# LoRAs, up to 3 together, each with its own scale (Z-Image, FLUX.2/3 Klein, MOSS-Image, Ideogram, Qwen-Image, LTX)
turbo generate z-image-turbo-mflux-q4 "portrait of an astronaut" --lora ~/loras/style.safetensors --lora-scale 0.8
turbo generate z-image-turbo-mflux-q4 "portrait of an astronaut" \
  --lora ~/loras/person.safetensors --lora-scale 1 --lora ~/loras/style.safetensors --lora-scale 0.6
```

Ideogram gives back the pixels its edit did not change exactly as they were when the image has the
picture's own size or proportions, as it does without `--size` and `--aspect`: leave them out.

A LoRA is made for one model: ask the user which file goes with which, and for its trigger words,
which belong in the prompt.

Defaults come from the model (steps, guidance; 1024² for images, 640² for clips, in the shape of
`--image` when there is one and neither `--size` nor `--aspect` is given). `--steps`
outside the model's range, and `--guidance` outside 1–7 or on a distilled model that has none,
are refused with the reason (exit 2): read `defaults` in `turbo models --json` (LTX's `--quality`
mode has its own, under `defaults.quality`). Below 64 GB, *Save memory* is on by default (`--no-save-memory` to turn it
off where the memory allows).

### Video, songs, sound effects, 3D, upscales

```bash
# A clip with sound (1–10 s, 24/25/30 fps): an MP4 plus a poster PNG
turbo generate ltx-2.3-mlx-q4 "waves rolling onto a beach at sunset, gulls crying" --aspect 16:9 --duration 5 --json

# From a first (and optionally a last) frame
turbo generate ltx-2.3-mlx-q4 "the camera slowly pushes in" --image start.png --last-image end.png --duration 4

# LTX-2.5 picks the clip's length itself; --quality runs LTX's slower, guided pipeline
turbo generate ltx-2.5-mlx-q4 "a chef flips a pancake, kitchen sounds" --auto-duration
turbo generate ltx-2.3-mlx-q4 "a red kite over green hills" --quality --yes

# 1080p, 1440p and 4K (--resolution 1080, 1440, 2160: the short side) are experimental: minutes for one
# second at 1080, far longer above. Only when the user asks for them, starting from 1 second
turbo generate ltx-2.5-mlx-q4 "a lighthouse in a storm" --resolution 1080 --aspect 16:9 --duration 1

# A song (WAV, 44.1 kHz stereo): a description plus lyrics with [verse]/[chorus] tags, or instrumental
turbo generate MiniMax-Music3-4bit "upbeat indie pop, female vocals, guitars" --lyrics-file song.txt --duration 90
turbo generate MiniMax-Music3-4bit "lo-fi piano, rain, mellow" --instrumental --duration 60

# A sound effect (WAV, 48 kHz mono, 0.5–30 s)
turbo generate MOSS-SoundEffect-v2.0-bf16 "heavy wooden door creaks open in a stone hall" --duration 4

# Upscale 2, 3 or 4 times (SeedVR2; at most 16.8 MP out)
turbo upscale photo.png --scale 2 --out photo-2x.png

# A 3D object (GLB) from one picture of one object
turbo generate Idol-MLX-Serve-8bit --image toy.png --object-mode real --out toy.glb
```

## 5. Long jobs

Images take seconds to a few minutes; clips, songs and the first run of a model (loading it)
take minutes. Run long jobs in the background, keep stdout for the result, and wait for the exit
code instead of polling files:

```bash
turbo generate ltx-2.3-mlx-q4 "a timelapse of clouds over mountains" --duration 8 --json > clip.json 2> clip.log
```

Read `clip.json` once the command has exited with 0. stderr shows the phases (loading, encoding,
denoising, decoding) and the step count: useful to tell the user how far along it is. Ctrl-C (or
SIGINT) stops the generation at the next step and exits 130.

## 6. When something fails

| Exit | Meaning | What to do |
|---|---|---|
| 2 | A flag or value the model does not take | Read the message (it names the valid range or option); check `turbo help generate` |
| 3 | Model unknown or not downloaded | `turbo models` for ids; ask the user, then `turbo download <id>` |
| 4 | Not enough memory | The message names the fix (`--save-memory`, a smaller size, another model, or quitting the Turbo MLX app, whose engine keeps its last model loaded) |
| 5 | Gated model or token needed | Ask the user to accept the terms on huggingface.co and sign in (`hf auth login`) |
| 6 | Busy | Wait for the other generation, or rerun with `--wait` |
| 1 | The generation or download failed | Report the message; a download resumes when run again |

More: [references/troubleshooting.md](references/troubleshooting.md).

## 7. Downloads and the models folder

```bash
turbo download z-image-turbo-mflux-q4          # resumable; progress on stderr; prints the folder
turbo download ltx-2.3-mlx-q4 --quality        # the extra file LTX's --quality needs
turbo models --installed
turbo remove z-image-turbo-mflux-q8 --yes      # only when the user asks
```

The folder is the app's (Settings → Models), by default `~/.cache/huggingface/hub`, shared with
other Hugging Face tools. `--models-dir <folder>` or `TURBO_MLX_MODELS_DIR` points `turbo` at
another one.
