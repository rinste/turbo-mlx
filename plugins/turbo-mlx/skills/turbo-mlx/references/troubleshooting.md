# Troubleshooting

## `turbo` is not found

The tool ships inside the app, at `/Applications/Turbo MLX.app/Contents/MacOS/turbo` (or under
`~/Applications`). `turbo link` puts a link in `~/.local/bin`; `turbo link /usr/local/bin` puts it
there instead. It never replaces another program called `turbo` (Turborepo's): it says so and stops. The link follows the app's updates. The tool comes with the GitHub release of
Turbo MLX; the sealed build, sandboxed throughout, does not carry it.

## Exit 3: not downloaded

```bash
turbo models --installed --json
turbo download z-image-turbo-mflux-q4
```

A model the app downloaded is found only if both use the same folder. `turbo doctor` shows the
folder `turbo` reads and where it came from (`models_dir_source`: the app's settings, its default,
`TURBO_MLX_MODELS_DIR` or `--models-dir`).

*--auto-duration needs one more file*: copies of LTX-2.5 downloaded up to version 1.12 lack it.
`turbo download ltx-2.5-mlx-q4` fetches that file alone (4 MB); the rest stays as it is.

## Exit 4: not enough memory

The message names the change that makes the request fit, in this order of preference:
`--save-memory`, a smaller `--size`/`--resolution` (or a shorter `--duration` for clips), a
smaller `--scale` for upscales, or another model. `turbo doctor --json` lists the models that fit
this Mac at all (`fits`). The Turbo MLX app's engine keeps its last model in memory between
generations: when that is what is in the way, the message says to quit the app.

## Exit 5: gated model or token

FLUX 3 Image Klein and LTX-2.5 are gated on Hugging Face. The user must:

1. open the model's page on huggingface.co while signed in and accept its terms;
2. give `turbo` a token: `hf auth login` (saved in `~/.cache/huggingface/token`) or `HF_TOKEN`.

Then run the download again; it resumes.

## Exit 6: busy

Only one generation runs at a time on a Mac, whether from the app or from `turbo`. Wait for the
other one, or rerun with `--wait` to queue behind it. The app also waits while `turbo` generates.

## A download stopped

Run the same `turbo download` again: finished files are kept and partial ones resume. Downloads
come from the exact commit the app was tested with; when a publisher rewrites a repository the
message asks to update Turbo MLX.

## The first run is slow

The first generation with a model loads it from disk (seconds to a minute); later runs in the same
`turbo` process reuse it. Each `turbo` command loads the model again, so batch with `--count`
rather than calling `turbo` in a loop.

## Reproducing a result

The seed is printed on stderr (and in `--json`); PNGs also carry their settings in the PNG
description (model, prompt, seed, steps, guidance, size). The same model, prompt, seed and options
give the same picture.
