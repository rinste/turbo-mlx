#!/usr/bin/env python3
"""mflux's Ideogram 4.6 (felix-ab/mflux, branch ideogram-4.6, commit 9bd12de: the code the mlx-community pack
was converted with) on a checkpoint's own weights, recorded for `turbo-engine verify`: the token ids, the
prompt's features, the starting noise, the first step's velocity, the final latents, the decoded image (mflux
decodes in float32) and, for an edit, the pictures and the finished one.

Ideogram's PyTorch code is what the port is held to (Engine/Fixtures/make_ideogram_fixture.py), but it reads the
35 GB of the original weights; this compares two implementations on the pack's 8 bits instead.

In a venv with that commit of mflux installed:
  $PY Engine/Reference/ideogram_reference.py <snapshot> <out-dir> --prompt "…" [--width W --height H] \\
      [--image a.png]... [--steps 12] [--seed 42]
Without a size, an edit is made at its first picture's own. Then: build/bin/turbo-engine verify <out-dir>
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mflux.models.ideogram4_6.ideogram4_6 import Ideogram46
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--image", type=Path, action="append", default=[])
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    model = Ideogram46(model_path=str(args.snapshot))
    refs = {}
    pictures = [Image.open(path).convert("RGB") for path in args.image]
    for index, picture in enumerate(pictures):
        refs[f"picture_{index}"] = mx.array(np.array(picture))

    # What the pipeline computes on the way, kept as it passes.
    encode_text, decode = model.encode_text, model.decode

    def keep_text(inputs, prompt):
        features = encode_text(inputs, prompt)
        refs["ids"] = inputs["token_ids"][:, : features.shape[1]].astype(mx.int32)
        refs["features"] = features
        keep_text.inputs = inputs
        return features

    def keep_image(z, grid_h, grid_w):
        image = decode(z, grid_h, grid_w)
        refs["latents"], refs["decoded"] = z, mx.array(np.array(image))
        keep_image.size = (grid_w * 16, grid_h * 16)
        return image

    model.encode_text, model.decode = keep_text, keep_image
    image = model.generate_image(
        args.prompt, seed=args.seed, reference_images=pictures, width=args.width, height=args.height, num_steps=args.steps)
    image.save(args.out / "mflux.png")
    refs["image"] = mx.array(np.array(image))

    # The noise again, from the same seed, and the first step's velocity from it.
    from mflux.models.ideogram4_6.ideogram4_6 import schedule_for_resolution

    inputs, (width, height) = keep_text.inputs, keep_image.size
    mx.random.seed(args.seed)
    refs["noise"] = mx.random.normal(refs["latents"].shape, dtype=mx.float32)
    text = refs["features"]
    embedded = model.transformer.embed_llm(text, inputs["indicator"][:, : text.shape[1]])
    rest = inputs["token_ids"].shape[1] - text.shape[1]
    start = schedule_for_resolution(height, width, mu=1.25, std=2.25, alpha=0.25)(np.ones(1, dtype=np.float32))
    refs["velocity"] = model.transformer(
        llm_embedding=mx.concatenate([embedded, mx.zeros((1, rest, embedded.shape[-1]), dtype=embedded.dtype)], axis=1),
        x=mx.concatenate([mx.zeros((1, inputs["cond_len"], refs["noise"].shape[-1])), refs["noise"]], axis=1),
        ref_latents=inputs["ref_latents"], t=mx.full((1,), float(start[0]), dtype=mx.float32), position_ids=inputs["position_ids"],
        segment_ids=inputs["segment_ids"], indicator=inputs["indicator"])[:, inputs["cond_len"] :]

    mx.save_safetensors(str(args.out / "references.safetensors"),
                        {k: v.astype(mx.float32) if v.dtype == mx.bfloat16 else v for k, v in refs.items()})
    size = (args.width, args.height) if args.width else pictures[0].size
    (args.out / "fixture.json").write_text(json.dumps({
        "family": "ideogram-4.6", "pack": str(args.snapshot), "prompt": args.prompt, "width": size[0], "height": size[1],
        "steps": args.steps, "seed": args.seed, "pictures": len(pictures), "output": str((args.out / "engine.png").resolve()),
        "reference": "felix-ab/mflux @ 9bd12de",
    }, indent=2))
    print(f"wrote {args.out}: {width} × {height}, {refs['ids'].shape[1]} prompt tokens, {inputs['num_ref_tokens']} reference tokens")


if __name__ == "__main__":
    main()
