#!/usr/bin/env python3
"""Builds a small Ideogram 4.6 checkpoint with random weights in the layout of
`ideogram-ai/Ideogram-4.6-dev` (diffusers folders: transformer/, text_encoder/ with a Qwen3-VL vision
tower nobody reads, vae/), and what Ideogram's own pipeline computes from it in float32. The native
engine's `verify` reads the same folders, so the keys, the thirteen interleaved hidden states, the
schedule, the positions, the transformer, the reference pictures' encoding, the loop, the decode and the
snapback are checked at once.

The reference is https://github.com/ideogram-oss/ideogram4.6 (Apache 2.0, commit 8d4685d), PyTorch, in a
venv with Engine/Fixtures/requirements-ideogram.txt:
  $PY Engine/Fixtures/make_ideogram_fixture.py <ideogram4.6 clone> <out-dir>

Everything is tiny except the VAE, whose widths the engine's FLUX.2 VAE fixes; the text encoder keeps its
36 layers so that the thirteen it is read at exist, the transformer its 256-wide heads so that the rotary
frequencies are the real ones.
"""

import json
import sys
import types
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLFlux2
from PIL import Image
from safetensors.torch import save_file
from transformers import Qwen3VLConfig, Qwen3VLModel

# Token ids of the template's last turn, which an edit leaves out (any three will do).
ASSISTANT = [501, 502, 503]

CONFIG = {
    "family": "ideogram-4.6",
    "transformer": {
        "num_layers": 3, "num_attention_heads": 2, "attention_head_dim": 256, "intermediate_size": 1024, "adaln_dim": 64,
        "in_channels": 128, "ref_in_channels": 512, "llm_features_dim": 64 * 13, "rope_theta": 5_000_000,
        "mrope_section": [24, 20, 20], "norm_eps": 1e-5,
    },
    "text_encoder": {
        "vocab_size": 512, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 36, "num_attention_heads": 2,
        "num_key_value_heads": 1, "head_dim": 128, "rms_norm_eps": 1e-6, "max_position_embeddings": 4096,
        "rope_parameters": {"rope_type": "default", "rope_theta": 5000000.0, "mrope_section": [24, 20, 20], "mrope_interleaved": True},
    },
    "prompt_length": 23,
    "width": 320,
    "height": 256,
    "steps": 4,
    # Two reference pictures, neither side of them a multiple of 32; the first is the one edited at its own size.
    "pictures": [[333, 290], [262, 301]],
    "time": 0.37,
    "schedules": [[1, 512, 512], [4, 320, 256], [12, 1024, 1024], [12, 1536, 1024], [20, 2048, 2048], [24, 256, 1536]],
    "seed": 7,
}


def randomize(module: torch.nn.Module, seed: int, scale: float) -> None:
    """Small normal weights, the norms near their identity."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, value in module.named_parameters():
            noise = torch.randn(value.shape, generator=generator)
            if "norm" in name and value.ndim == 1:
                value.copy_((0.0 if name.endswith("bias") else 1.0) + 0.1 * noise)
            else:
                fan_in = value[0].numel() if value.ndim > 1 else value.shape[0]
                value.copy_(noise * scale / np.sqrt(max(fan_in, 1)))


def published_keys(state: dict) -> dict:
    """The transformer's tensors under the names of the published checkpoint (diffusers'): the fused query,
    key and value projection as three layers, the output as `to_out.0`."""
    out = {}
    for key, value in state.items():
        if key.endswith("attention.qkv.weight"):
            for name, part in zip(("to_q", "to_k", "to_v"), value.chunk(3, dim=0)):
                out[key.replace("qkv", name)] = part
        else:
            out[key.replace("attention.o.weight", "attention.to_out.0.weight")] = value
    return out


class Tokenizer:
    """Stands in for the tokenizer: the prompt is a list of ids, the template's last turn three more."""

    def __call__(self, text, **_):
        ids = json.loads(text.split("<|im_start|>user\n")[1].split("<|im_end|>")[0])
        return {"input_ids": torch.tensor([ids + (ASSISTANT if text.endswith("<|im_start|>assistant\n") else [])])}


def picture(width: int, height: int, seed: int) -> Image.Image:
    """A smooth picture with some detail: colour waves and a few hard edges."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    channels = []
    for _ in range(3):
        a, b, c = rng.uniform(0.01, 0.06, 2).tolist() + [rng.uniform(0, 6)]
        channels.append(127 + 70 * np.sin(a * x + b * y + c))
    image = np.stack(channels, -1)
    for _ in range(4):
        left, top = rng.integers(0, width - 40), rng.integers(0, height - 40)
        image[top : top + rng.integers(12, 40), left : left + rng.integers(12, 40)] = rng.uniform(0, 255, 3)
    return Image.fromarray(image.clip(0, 255).astype(np.uint8))


def main(clone: Path, out: Path) -> None:
    # The package's own __init__ brings in the prompt writer and the CUDA quantizer, neither of which the
    # pipeline runs here: its modules are read one by one, with nothing behind `bitsandbytes`.
    package = types.ModuleType("ideogram4")
    package.__path__ = [str(clone / "src" / "ideogram4")]
    sys.modules["ideogram4"] = package
    sys.modules["bitsandbytes"] = types.ModuleType("bitsandbytes")
    import ideogram4.pipeline_ideogram4_6 as reference
    from ideogram4.autoencoder import AutoEncoder, AutoEncoderParams, convert_diffusers_state_dict
    from ideogram4.modeling_ideogram4_6 import Ideogram4_6Config, Ideogram4_6Transformer
    from ideogram4.scheduler import get_schedule_for_resolution, make_step_intervals
    from ideogram4.snapback import diff_snapback

    cfg = CONFIG
    out.mkdir(parents=True, exist_ok=True)

    # The transformer, saved under the published names.
    t = cfg["transformer"]
    transformer = Ideogram4_6Transformer(Ideogram4_6Config(
        emb_dim=t["num_attention_heads"] * t["attention_head_dim"], num_layers=t["num_layers"], num_heads=t["num_attention_heads"],
        intermediate_size=t["intermediate_size"], adanln_dim=t["adaln_dim"], in_channels=t["in_channels"],
        ref_in_channels=t["ref_in_channels"], llm_features_dim=t["llm_features_dim"], rope_theta=t["rope_theta"],
        mrope_section=tuple(t["mrope_section"]), norm_eps=t["norm_eps"])).float().eval()
    randomize(transformer, 1, 1.0)
    (out / "transformer").mkdir(exist_ok=True)
    save_file({k: v.contiguous().clone() for k, v in published_keys(transformer.state_dict()).items()},
              str(out / "transformer" / "diffusion_pytorch_model.safetensors"))
    (out / "transformer" / "config.json").write_text(json.dumps({"_class_name": "Ideogram46Transformer2DModel", **t}, indent=2))

    # Qwen3-VL with a small vision tower, saved as the repository has it (language_model.*, visual.*).
    text = cfg["text_encoder"]
    encoder_config = Qwen3VLConfig(
        text_config=text,
        vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2, "out_hidden_size": text["hidden_size"],
                       "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2, "num_position_embeddings": 64,
                       "deepstack_visual_indexes": [0]},
    )
    encoder_config._attn_implementation = "sdpa"
    encoder = Qwen3VLModel(encoder_config).float().eval()
    randomize(encoder, 2, 1.0)
    encoder.save_pretrained(out / "text_encoder", safe_serialization=True)

    # FLUX.2's VAE, in diffusers' layout; the reference reads it into its own.
    vae = AutoencoderKLFlux2().float().eval()
    randomize(vae, 3, 0.3)  # milder than 1: a random decoder at full scale turns bf16 rounding into 2% of the image
    vae.save_pretrained(out / "vae", safe_serialization=True)

    def autoencoder(dtype):
        model = AutoEncoder(AutoEncoderParams())
        model.load_state_dict(convert_diffusers_state_dict(vae.state_dict()), strict=False)
        return model.to(dtype).eval()

    def pipeline(dtype, device):
        # `dtype` is the VAE's here: the rest runs in its weights' float32.
        return reference.Ideogram4_6Pipeline(
            conditional_transformer=transformer, text_encoder=encoder, text_tokenizer=Tokenizer(),
            autoencoder=autoencoder(dtype).to(device), config=reference.Ideogram4_6PipelineConfig(),
            device=torch.device(device), dtype=dtype)

    # The bf16 one only encodes and decodes, on the GPU: PyTorch's bf16 convolutions take minutes each on a Mac's CPU.
    pipe, pipe16 = pipeline(torch.float32, "cpu"), pipeline(torch.bfloat16, "mps")
    refs = {}
    generator = torch.Generator().manual_seed(cfg["seed"])
    prompt = json.dumps(torch.randint(0, 500, (cfg["prompt_length"],), generator=generator).tolist())
    width, height, steps = cfg["width"], cfg["height"], cfg["steps"]

    # 1. The schedules, as the loop reads them.
    for count, w, h in cfg["schedules"]:
        schedule = get_schedule_for_resolution((h, w), known_mean=1.25, std=2.25, alpha=0.25)
        intervals = make_step_intervals(count)
        refs[f"times_{count}_{w}x{h}"] = torch.stack([schedule(intervals[i].unsqueeze(0))[0] for i in range(count, -1, -1)])

    pictures = [picture(w, h, seed) for seed, (w, h) in enumerate(cfg["pictures"])]
    for index, image in enumerate(pictures):
        refs[f"picture_{index}"] = torch.from_numpy(np.array(image))

    with torch.no_grad():
        # 2. Per mode: the sequence, the prompt's features, the rotary table, one pass.
        noise = torch.randn((1, (height // 16) * (width // 16), 128), generator=generator)
        refs["noise"] = noise
        for mode, images in (("image", []), ("edit", pictures)):
            inputs = pipe._build_inputs([prompt], [images], height=height, width=width)
            cond = inputs["cond_len"]
            features = pipe._encode_text(inputs["token_ids"], inputs["text_position_ids"], inputs["indicator"])
            text_tokens = int((inputs["indicator"] == reference.LLM_TOKEN_INDICATOR).sum())
            refs[f"{mode}_ids"] = inputs["token_ids"][:, :text_tokens].to(torch.int32)
            refs[f"{mode}_features"] = features[:, :text_tokens]
            refs[f"{mode}_positions"] = inputs["position_ids"][0].to(torch.int32)
            refs[f"{mode}_cos"], refs[f"{mode}_sin"] = transformer.rotary_emb(inputs["position_ids"])
            if images:
                refs["edit_references"] = inputs["ref_latents"][:, text_tokens:cond]
                refs["edit_references_bf16"] = pipe16._encode_reference_images(images)[0][None].cpu()
            refs[f"{mode}_velocity"] = transformer(
                llm_features=features, x=torch.cat([torch.zeros(1, cond, 128), noise], dim=1), ref_latents=inputs["ref_latents"],
                t=torch.full((1,), cfg["time"]), position_ids=inputs["position_ids"], segment_ids=inputs["segment_ids"],
                indicator=inputs["indicator"])[:, cond:]

        # 3. The whole pipeline: from the prompt, from both pictures at that size, and the first picture edited at
        # its own size (resized, then snapped back), with the latents each ends on and the noise each starts from.
        def run(tag, images, **size):
            finals = []
            decode = pipe._decode
            pipe._decode = lambda z, **grid: (finals.append((z, grid)), decode(z, **grid))[1]
            image = pipe(prompt, reference_images=[images] if images else None, num_steps=steps, seed=cfg["seed"], **size)[0]
            pipe._decode = decode
            z, grid = finals[0]
            refs[f"{tag}_noise"] = torch.randn(z.shape, generator=torch.Generator().manual_seed(cfg["seed"]))
            refs[f"{tag}_latents"] = z
            refs[f"{tag}_image"] = torch.from_numpy(np.array(image))
            # The same decode with the VAE in bf16, as the engine runs it: what rounding alone moves.
            refs[f"{tag}_decoded"] = torch.from_numpy(np.array(decode(z, **grid)[0]))
            refs[f"{tag}_decoded_bf16"] = torch.from_numpy(np.array(pipe16._decode(z.to("mps"), **grid)[0]))

        run("image", [], width=width, height=height)
        run("edit", pictures, width=width, height=height)
        run("own", pictures[:1])

    # 4. The snapback alone: a picture with a patch changed and every colour shifted a little, as an edit through
    # the autoencoder comes back; a second one nothing changed in but the shift.
    original = np.array(picture(400, 300, 9))
    edited = original.astype(np.float64) * 0.97 + np.array([4.0, 2.0, -3.0])
    subtle = np.random.default_rng(1).normal(0, 2, edited.shape)
    untouched = (edited + subtle).clip(0, 255).round().astype(np.uint8)
    edited[90:170, 120:230] = [220, 40, 60]
    edited[110:140, 150:200] = [20, 200, 90]
    edited = (edited + subtle).clip(0, 255).round().astype(np.uint8)
    refs["snapback_picture"] = torch.from_numpy(original)
    for tag, image in (("edited", edited), ("untouched", untouched)):
        refs[f"snapback_{tag}"] = torch.from_numpy(image)
        refs[f"snapback_{tag}_result"] = torch.from_numpy(np.array(diff_snapback(Image.fromarray(image), Image.fromarray(original))))

    save_file({k: v.detach().contiguous().float() if v.dtype.is_floating_point else v.contiguous() for k, v in refs.items()},
              str(out / "references.safetensors"))
    (out / "fixture.json").write_text(json.dumps({**cfg, "reference": "ideogram-oss/ideogram4.6 @ 8d4685d"}, indent=2))
    print(f"wrote {out}: {len(refs)} references")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
