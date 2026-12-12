# The catalog

`turbo models --json` is the source of truth (ids, memory, sizes, inputs, defaults); this page
says what each model is good at, from the Turbo MLX README.

| Model id (`turbo …`) | Makes | Min. RAM | Download | Good for |
|---|---|---|---|---|
| `Ming-Image-0.1-Design-mflux-q8-te5` | image | 24 GB | 19.3 GB | graphic design and typography, PNG with a transparent background (`--transparent`) |
| `z-image-turbo-mflux-q4` | image | 16 GB | 5.9 GB | photorealism, text in the image; the first choice on 16 GB; starts from a picture with `--strength` |
| `z-image-turbo-mflux-q8` | image | 24 GB | 11 GB | the same, 8-bit, closer to the original |
| `flux2-klein-4b-mflux-q4` | image, edit | 24 GB | 4.6 GB | the fastest (4 steps); edits a picture, up to four references (`--image` twice), or starts from one with `--strength` |
| `flux-3-image-klein` | image, edit | 16 GB | 20.3 GB | the finest photos and legible text; **gated**: accept its terms on Hugging Face |
| `MOSS-Image-SFT-bf16` | image | 16 GB | 27.2 GB | long text in English and Chinese, layouts from JSON prompts; slow (50 steps) |
| `Ideogram-4.6-dev-8bit` | image, edit | 16 GB | 18.8 GB | posters, logos and signs with exact lettering; edits that leave the rest of the picture untouched, up to ten references; non-commercial licence (commercial below US$1M yearly revenue) |
| `qwen-image-2512-mflux-q4` | image | 32 GB | 27.6 GB | rich scenes and long text; slow; starts from a picture with `--strength` |
| `qwen-image-edit-2511-mflux-q4` | edit | 32 GB | 29 GB | changes a picture as asked and keeps the rest; needs `--image` |
| `SenseNova-U1.5-8B-MoT-8step-4bit` | image, edit | 16 GB | 11.8 GB | photos, posters, infographics with legible text |
| `ltx-2.3-mlx-q4` | video + sound | 32 GB | 28.5 GB | clips from a prompt, or from first/last frames |
| `ltx-2.3-mlx-q8` | video + sound | 64 GB | 37.8 GB | the same, 8-bit |
| `ltx-2.5-mlx-q4` | video + sound | 32 GB | 28.8 GB | newer: several shots in one prompt, `--auto-duration`; **gated** |
| `SeedVR2_comfyUI` | upscale | 16 GB | 7.3 GB | 2–4× with sharper, faithful detail (`turbo upscale`) |
| `MiniMax-Music3-4bit` | song | 16 GB | 9.2 GB | complete songs with vocals up to 6 min, or `--instrumental`; credit the model |
| `MiniMax-Music3-8bit` | song | 24 GB | 14.2 GB | the same, 8-bit |
| `MOSS-SoundEffect-v2.0-bf16` | sound | 16 GB | 8.4 GB | up to 30 s of sound effects or ambience (no music, no speech) |
| `Idol-MLX-Serve-8bit` | 3D (GLB) | 16 GB | 3 GB | a 3D object from one picture of one object on a plain background |

## Which one

- First try, 16 GB: `z-image-turbo-mflux-q4` or `SenseNova-U1.5-8B-MoT-8step-4bit`.
- Quick ideas: `flux2-klein-4b-mflux-q4`. Best photos and lettering: `flux-3-image-klein`.
- Exact lettering on posters and signs, or an edit that must not touch the rest of the picture:
  `Ideogram-4.6-dev-8bit` (minutes, not seconds; non-commercial licence).
- Logos, layouts, lettering, transparency: `Ming-Image-0.1-Design-mflux-q8-te5`.
- Long text or Chinese, layouts box by box: `MOSS-Image-SFT-bf16` (slow).
- Edits: `flux2-klein-4b-mflux-q4` in seconds, `SenseNova-U1.5-8B-MoT-8step-4bit`, or
  `qwen-image-edit-2511-mflux-q4`, the slowest but the one that changes the least besides the request.
- Video: `ltx-2.5-mlx-q4` (gated) or `ltx-2.3-mlx-q4`.
- Songs: describe the genre, the voice and the instruments; lyrics with `[verse]`, `[chorus]` tags
  on lines of their own.
- Sound effects: describe what makes the sound, where, and how it changes.

## Prompts that work

- Say the subject first, then the style, the light, the framing: "a red fox in fresh snow, golden
  hour, telephoto, shallow depth of field".
- Text to render goes in quotes inside the prompt: `a poster that says "OPEN LATE" in neon`.
- For edits, say only what changes: "make it night", "replace the sky with storm clouds".
- For clips, describe the motion and the sound: "waves crash on rocks, spray, wind howling".
