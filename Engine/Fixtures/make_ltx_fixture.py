"""References for `turbo-engine verify` on LTX-2.3 and LTX-2.5 (the ltx-2 family).

Unlike the image families' fixtures (small random-weight checkpoints saved from mflux's
modules), this one runs the reference, dgrauet's ltx-2-mlx (the revision in
requirements-ltx.txt), on a real pack at a tiny size: its distilled two-stage pipeline, unchanged,
with the stages recorded on the way (hooks around its own functions), then its decoders. The pack
is read in place, so the fixture holds only the recorded tensors and names the pack it came from.

    $PY Engine/Fixtures/make_ltx_fixture.py <pack> <out> [--gemma folder] [--image picture.png]
        [--last-image picture.png]

<pack>: a dgrauet/ltx-2.3-mlx-q4 / -q8 or ltx-2.5-mlx-q4 / -q8 snapshot folder; --gemma: for 2.3,
mlx-community/gemma-3-12b-it-4bit (2.5 packs carry their own Gemma 4). With --image, the clip starts
from the picture (image-to-video) and the encoder's tokens for both stages are recorded as well.
With --last-image, the clip ends on that picture, which the pipeline binds to the last frame as a
keyframe (`VideoConditionByKeyframeIndex`: its tokens appended after the clip's, at their own
positions); its tokens and positions are recorded too. --crf 0 (the default) skips the image's
H.264 round trip, as the port does, but keeps the crop to even sizes it begins with. On 2.5 both
stages run the ancestral sampler, each on its own seed: their noise draws are recorded too.

With --lora <fixture>/lora, the run stops at the first transformer pass instead, after writing two
random LoRA files there (blocks 0, 1 and the last, and the layers around them), one keyed as
Lightricks and ComfyUI key theirs, one as Kohya's (lora_down / lora_up, with an alpha), and the
pass with each applied as the engine applies them (each layer adds scale · (x·A)·B to its output),
plus the pass with ltx-2-mlx's own fusion of the first (the deltas baked into the weights, which
are quantized again), which `verify` shows for comparison. Run it with the arguments of an
existing fixture: `verify` takes the pass's inputs from that fixture.

With --quality <fixture>/quality, the full pipeline instead (`TI2VidTwoStagesPipeline`, which the
app's Quality mode runs; the pack needs `transformer-dev.safetensors`): --quality-steps guided
steps of the dev transformer at half resolution, with the default negative prompt, then stage 2
on the distilled transformer (the reference's own low-memory path, which `verify` mirrors). It
records the schedule, both prompts' contexts, every step's input and its four passes (the prompt,
the negative prompt, STG's perturbed self-attention, the isolated modalities) with what the
guiders made of them, both stages' outputs and the latents the decoders get.

With --ic <fixture>/ic --reference-video clip.mp4, an IC-LoRA run instead (`ICLoraPipeline`, no LoRA:
its reference conditioning alone, which is what the port adds): in one pass at the size asked
(--ic-passes none, `single_stage`, the default) or in two (plain). It records the clip's frames as
ffmpeg decodes them, the reference's pixels, tokens and positions, every stage's state before its
loop and after it, and every pass's inputs and velocities. Make the clip the shape of the size asked
(nothing cut): the port pads where the reference crops.

With --retake <fixture>/retake --source-video clip.mp4 --retake-window 1 2, a distilled retake instead
(`RetakePipeline(distilled=True)`): latent frames [1, 2) of the clip made again at its own size. With
--extend <fixture>/extend --source-video clip.mp4 --extend-frames 2, a distilled extension
(`ExtendDistilledPipeline`): two latent frames (16 pixel frames) appended; the clip needs at least 25
frames, 8k + 1 of them (the reference drops the rest from its end, the port from its start) and
sides that are multiples of 64. Both record the clip's pixels and latents as the reference encodes
them, its sound (the waveform at 16 kHz, the mel, the audio latent), every stage's states before
its loop and after it, every pass's inputs and velocities, the ancestral draws, and the result.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map

import ltx_core_mlx.components.diffusion_steps as diffusion_steps
import ltx_core_mlx.text_encoders.gemma.encoders.base_encoder as base_encoder
import ltx_core_mlx.text_encoders.gemma.encoders.gemma4_encoder as gemma4_encoder
import ltx_core_mlx.model.transformer.model as transformer_model
import ltx_pipelines_mlx.distilled as distilled
import ltx_pipelines_mlx.utils._orchestration as orchestration
import ltx_pipelines_mlx.utils.media_io as media_io
from ltx_core_mlx.conditioning.types.keyframe_cond import VideoConditionByKeyframeIndex
from ltx_pipelines_mlx.utils.args import ImageConditioningInput
from ltx_pipelines_mlx.utils.blocks import DurationPredictor, PromptEncoder, seconds_to_clamped_num_frames

refs: dict[str, mx.array] = {}
# Every Gemma state, to check the connector on its own (gemma_states.safetensors, ~385 MB).
gemma_states: dict[str, mx.array] = {}


def record(name: str, value) -> None:
    if name in refs or value is None:
        return
    mx.eval(value)
    refs[name] = value


class LoRADone(Exception):
    """The LoRA references are written: the rest of the run is not needed."""


class UnbakedLoRA(nn.Module):
    """A linear layer plus scale · (x·down)·up, as the engine's LoRALinear computes it."""

    def __init__(self, base, down, up, scale):
        super().__init__()
        self.base, self.down, self.up, self.scale = base, down, up, scale
        self.weight = base.weight  # read by the adaLN deduplication's signature

    def __call__(self, x):
        return self.base(x) + self.scale * ((x @ self.down) @ self.up)


# Lightricks' (and ComfyUI's) names for the module paths ltx-2-mlx (and the port) use: the inverse
# of LTXV_LORA_COMFY_RENAMING_MAP.
COMFY_NAMES = [(".to_out.", ".to_out.0."), (".audio_ff.proj_in.", ".audio_ff.net.0.proj."),
               (".audio_ff.proj_out.", ".audio_ff.net.2."), (".ff.proj_in.", ".ff.net.0.proj."),
               (".ff.proj_out.", ".ff.net.2."), (".linear1.", ".linear_1."), (".linear2.", ".linear_2.")]


def comfy_path(path: str) -> str:
    dotted = "." + path + "."
    for ours, theirs in COMFY_NAMES:
        dotted = dotted.replace(ours, theirs)
    return dotted[1:-1]


def module_at(root, path: str):
    module = root
    for part in path.split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


def put(root, path: str, layer) -> None:
    *parents, last = path.split(".")
    parent = module_at(root, ".".join(parents)) if parents else root
    if last.isdigit():
        parent[int(last)] = layer
    else:
        setattr(parent, last, layer)


def lora_references(model, call, out: Path, scale: float = 0.8, rank: int = 16) -> None:
    """Writes the LoRA files and the passes with them (see the module's docstring)."""
    from ltx_core_mlx.loader.fuse_loras import apply_loras
    from ltx_core_mlx.loader.primitives import LoraStateDictWithStrength, StateDict
    from ltx_core_mlx.loader.sd_ops import LTXV_LORA_COMFY_RENAMING_MAP
    from ltx_core_mlx.loader.sft_loader import SafetensorsStateDictLoader

    out.mkdir(parents=True, exist_ok=True)
    last = len(model.transformer_blocks) - 1
    blocks = ("transformer_blocks.0.", "transformer_blocks.1.", f"transformer_blocks.{last}.")
    targets = {}
    for path, layer in tree_flatten(model.leaf_modules(), is_leaf=lambda m: isinstance(m, nn.Module)):
        if not isinstance(layer, (nn.Linear, nn.QuantizedLinear)):
            continue
        if path.startswith("transformer_blocks.") and not path.startswith(blocks):
            continue
        outputs, inputs = layer.weight.shape
        if isinstance(layer, nn.QuantizedLinear):
            inputs = inputs * 32 // layer.bits
        targets[path] = (layer, inputs, outputs)

    key = mx.random.key(2026)
    comfy, kohya, matrices = {}, {}, {}
    for path, (layer, inputs, outputs) in sorted(targets.items()):
        name = comfy_path(path)
        renamed = LTXV_LORA_COMFY_RENAMING_MAP.apply_to_key(f"diffusion_model.{name}.lora_A.weight")
        assert renamed == f"{path}.lora_A.weight", (path, renamed)
        key, a_key, b_key = mx.random.split(key, 3)
        a = (mx.random.normal((rank, inputs), key=a_key) / inputs ** 0.5).astype(mx.bfloat16)
        b = (0.5 * mx.random.normal((outputs, rank), key=b_key) / rank ** 0.5).astype(mx.bfloat16)
        comfy[f"diffusion_model.{name}.lora_A.weight"] = a
        comfy[f"diffusion_model.{name}.lora_B.weight"] = b
        # Kohya's: the same delta, its up matrix doubled and an alpha of half the rank.
        underscored = "lora_unet_" + name.replace(".", "_")
        kohya[f"{underscored}.lora_down.weight"] = a
        kohya[f"{underscored}.lora_up.weight"] = (b * 2).astype(mx.bfloat16)
        kohya[f"{underscored}.alpha"] = mx.array(rank / 2, dtype=mx.float32)
        matrices[path] = (a, b)
    mx.save_safetensors(str(out / "comfy.safetensors"), comfy)
    mx.save_safetensors(str(out / "kohya.safetensors"), kohya)

    results = {}
    for form in ("comfy", "kohya"):
        for path, (a, b) in matrices.items():
            # Kohya's up matrix times alpha / rank, as the engine scales it.
            up = b if form == "comfy" else (b * 2).astype(mx.bfloat16) * ((rank / 2) / rank)
            put(model, path, UnbakedLoRA(targets[path][0], a.T, up.T, scale))
        video, audio = call()
        mx.eval(video, audio)
        results[f"video_{form}"], results[f"audio_{form}"] = video, audio
        for path, (layer, _, _) in targets.items():
            put(model, path, layer)

    # ltx-2-mlx's own way: the deltas fused into the weights, quantized again.
    plain = dict(tree_flatten(model.parameters()))
    lora_sd = SafetensorsStateDictLoader().load(str(out / "comfy.safetensors"), sd_ops=LTXV_LORA_COMFY_RENAMING_MAP)
    fused = apply_loras(StateDict(sd=plain, size=0, dtype=set()), [LoraStateDictWithStrength(lora_sd, scale)])
    model.load_weights(list(fused.sd.items()))
    video, audio = call()
    mx.eval(video, audio)
    results["video_comfy_baked"], results["audio_comfy_baked"] = video, audio
    model.load_weights(list(plain.items()))

    plain_video, plain_audio = call()
    for name, value in results.items():
        base = plain_video if name.startswith("video") else plain_audio
        change = float(mx.abs(value.astype(mx.float32) - base.astype(mx.float32)).max() / mx.abs(base).max())
        print(f"{name}: differs from the plain pass by {change:.2f} of its scale")
    mx.save_safetensors(str(out / "references.safetensors"), results)
    (out / "lora.json").write_text(json.dumps([
        {"format": "comfy", "file": "comfy.safetensors", "scale": scale, "layers": len(matrices)},
        {"format": "kohya", "file": "kohya.safetensors", "scale": scale, "layers": len(matrices)},
    ], indent=2))
    print(f"LoRA references written to {out} ({len(matrices)} layers)")


def quality_references(args) -> None:
    """The full pipeline's references (see the module's docstring)."""
    import ltx_core_mlx.components.guiders as guiders
    import ltx_pipelines_mlx.ti2vid_two_stages as two_stages
    from ltx_core_mlx.utils.weights import load_split_safetensors

    out = Path(args.quality)
    out.mkdir(parents=True, exist_ok=True)
    found: dict[str, mx.array] = {}

    def keep(name, value):
        if value is not None and name not in found:
            mx.eval(value)
            found[name] = value

    schedule = two_stages.ltx2_schedule

    def schedule_hook(steps, num_tokens=4096, **kwargs):
        sigmas = schedule(steps, num_tokens=num_tokens, **kwargs)
        found["sigmas"] = mx.array(sigmas, dtype=mx.float32)
        found["schedule_tokens"] = mx.array(num_tokens)
        (out / "sigmas.json").write_text(json.dumps(sigmas))
        return sigmas

    two_stages.ltx2_schedule = schedule_hook

    calls = {"count": 0}
    calculate = guiders.MultiModalGuider.calculate

    def calculate_hook(self, cond, uncond_text, uncond_perturbed, uncond_modality):
        result = calculate(self, cond, uncond_text, uncond_perturbed, uncond_modality)
        step, modality = divmod(calls["count"], 2)
        calls["count"] += 1
        name = "video" if modality == 0 else "audio"
        for label, value in (("cond", cond), ("uncond", uncond_text), ("perturbed", uncond_perturbed),
                             ("isolated", uncond_modality), ("guided", result)):
            keep(f"step{step}_{name}_{label}", value)
        return result

    guiders.MultiModalGuider.calculate = calculate_hook

    model_call = transformer_model.LTXModel.__call__
    passes = {"count": 0}

    def model_hook(self, video_latent, audio_latent, timestep, **kwargs):
        index = passes["count"]
        passes["count"] += 1
        if index % 4 == 0 and calls["count"] < 2 * args.quality_steps:
            step = index // 4
            keep(f"step{step}_video_in", video_latent)
            keep(f"step{step}_audio_in", audio_latent)
            keep(f"step{step}_sigma", timestep)
            keep("video_positions", kwargs.get("video_positions"))
            keep("audio_positions", kwargs.get("audio_positions"))
        return model_call(self, video_latent, audio_latent, timestep, **kwargs)

    transformer_model.LTXModel.__call__ = model_hook

    guided_loop = two_stages.guided_denoise_loop

    def guided_hook(**kwargs):
        keep("stage1_video_init", kwargs["video_state"].latent)
        keep("stage1_audio_init", kwargs["audio_state"].latent)
        output = guided_loop(**kwargs)
        keep("stage1_video_out", output.video_latent)
        keep("stage1_audio_out", output.audio_latent)
        return output

    two_stages.guided_denoise_loop = guided_hook

    pipe = two_stages.TI2VidTwoStagesPipeline(model_dir=args.pack, gemma_model_id=args.gemma, low_memory=True)
    encode = pipe._encode_text_with_negative

    def encode_hook(prompt, negative_prompt=None):
        result = encode(prompt, negative_prompt)
        for name, value in zip(("video_embeds", "audio_embeds", "negative_video_embeds", "negative_audio_embeds"), result):
            keep(name, value)
        return result

    pipe._encode_text_with_negative = encode_hook

    # Stage 2 on the distilled transformer, as the reference does in its low-memory mode (the
    # distilled weights are the dev ones with the distilled LoRA fused at strength 1).
    def swap_to_distilled(dit):
        path = pipe._resolve_safetensors(pipe.model_dir, "transformer-distilled")
        dit.load_weights(list(load_split_safetensors(path, prefix="transformer.").items()))
        print(f"stage 2 on {path.name}")

    pipe._fuse_distilled_lora = swap_to_distilled

    video_latent, audio_latent = pipe.generate_two_stage(
        args.prompt, args.height, args.width, args.frames, frame_rate=args.fps, seed=args.seed,
        stage1_steps=args.quality_steps,
    )
    keep("video_latent", video_latent)
    keep("audio_latent", audio_latent)
    mx.save_safetensors(str(out / "references.safetensors"), found)
    (out / "quality.json").write_text(json.dumps({"steps": args.quality_steps, "guidance": 3.0}, indent=2))
    print(f"quality references written to {out} ({len(found)} tensors, {calls['count'] // 2} guided steps)")


def ic_references(args) -> None:
    """An IC-LoRA run's references (see the module's docstring)."""
    import numpy as np

    import ltx_pipelines_mlx.ic_lora as ic_lora
    import ltx_pipelines_mlx.iclora_utils as iclora_utils
    from ltx_core_mlx.conditioning.types.reference_video_cond import VideoConditionByReferenceLatent

    out = Path(args.ic)
    out.mkdir(parents=True, exist_ok=True)
    found: dict[str, mx.array] = {}

    def keep(name, value):
        if value is not None and name not in found:
            mx.eval(value)
            found[name] = value

    decode = iclora_utils.decode_video_by_frame
    preprocess = iclora_utils.video_preprocess
    reads = {"count": 0}

    def decode_hook(path, starting_frame=0, frame_cap=None):
        frames = list(decode(path, starting_frame=starting_frame, frame_cap=frame_cap))
        keep(f"pass{reads['count'] + 1}_clip_frames", mx.array(np.stack(frames)))
        return iter(frames)

    def preprocess_hook(frames, height, width):
        pixels = preprocess(frames, height, width)
        reads["count"] += 1
        keep(f"pass{reads['count']}_reference_pixels", pixels)
        return pixels

    iclora_utils.decode_video_by_frame = decode_hook
    iclora_utils.video_preprocess = preprocess_hook

    reference_init = VideoConditionByReferenceLatent.__init__
    references = {"count": 0}

    def reference_hook(self, reference_latent, reference_positions=None, downscale_factor=1, strength=1.0):
        references["count"] += 1
        keep(f"pass{references['count']}_reference_tokens", reference_latent)
        keep(f"pass{references['count']}_reference_positions", reference_positions)
        reference_init(self, reference_latent, reference_positions, downscale_factor, strength)

    VideoConditionByReferenceLatent.__init__ = reference_hook

    model_call = transformer_model.LTXModel.__call__
    passes = {"count": 0}

    def model_hook(self, video_latent, audio_latent, timestep, **kwargs):
        video_v, audio_v = model_call(self, video_latent, audio_latent, timestep, **kwargs)
        index = passes["count"]
        passes["count"] += 1
        keep(f"step{index}_video_in", video_latent)
        keep(f"step{index}_audio_in", audio_latent)
        keep(f"step{index}_sigma", timestep)
        keep(f"step{index}_video_timesteps", kwargs.get("video_timesteps"))
        keep(f"step{index}_video_velocity", video_v)
        keep(f"step{index}_audio_velocity", audio_v)
        keep(f"step{index}_video_positions", kwargs.get("video_positions"))
        keep(f"step{index}_audio_positions", kwargs.get("audio_positions"))
        keep(f"step{index}_video_keyframes_mask", kwargs.get("video_keyframes_mask"))
        return video_v, audio_v

    transformer_model.LTXModel.__call__ = model_hook

    loop = ic_lora.denoise_loop
    loops = {"count": 0}

    def loop_hook(**kwargs):
        loops["count"] += 1
        stage = loops["count"]
        video_state, audio_state = kwargs["video_state"], kwargs["audio_state"]
        keep(f"stage{stage}_video_init", video_state.latent)
        keep(f"stage{stage}_video_clean", video_state.clean_latent)
        keep(f"stage{stage}_video_mask", video_state.denoise_mask)
        keep(f"stage{stage}_audio_init", audio_state.latent)
        found[f"stage{stage}_sigmas"] = mx.array(kwargs["sigmas"], dtype=mx.float32)
        output = loop(**kwargs)
        keep(f"stage{stage}_video_out", output.video_latent)
        keep(f"stage{stage}_audio_out", output.audio_latent)
        return output

    ic_lora.denoise_loop = loop_hook

    pipe = ic_lora.ICLoraPipeline(model_dir=args.pack, gemma_model_id=args.gemma, low_memory=True)
    encode = pipe._encode_text

    def encode_hook(prompt):
        video, audio = encode(prompt)
        keep("video_embeds", video)
        keep("audio_embeds", audio)
        return video, audio

    pipe._encode_text = encode_hook
    video_latent, audio_latent = pipe.generate(
        args.prompt, [(args.reference_video, args.ic_strength)], height=args.height, width=args.width,
        num_frames=args.frames, frame_rate=args.fps, seed=args.seed, single_stage=args.ic_passes == "none",
    )
    keep("video_latent", video_latent)
    keep("audio_latent", audio_latent)
    mx.save_safetensors(str(out / "references.safetensors"), found)
    (out / "ic.json").write_text(json.dumps({
        "clip": str(Path(args.reference_video).resolve()),
        "strength": args.ic_strength,
        "passes": args.ic_passes,
        "width": args.width,
        "height": args.height,
        "frames": args.frames,
        "fps": args.fps,
        "seed": args.seed,
        "prompt": args.prompt,
        "ltx_2_mlx": importlib.metadata.version("ltx-pipelines-mlx"),
    }, indent=2))
    print(f"IC references written to {out} ({len(found)} tensors, {passes['count']} passes)")
    for name, value in sorted(found.items()):
        print(f"  {name:32} {str(value.dtype):16} {tuple(value.shape)}")


def edit_references(args) -> None:
    """A retake's or an extension's references (see the module's docstring)."""
    import ltx_pipelines_mlx.extend_distilled as extend_distilled
    import ltx_pipelines_mlx.retake as retake
    from ltx_core_mlx.model.audio_vae import AudioProcessor

    out = Path(args.retake or args.extend)
    out.mkdir(parents=True, exist_ok=True)
    found: dict[str, mx.array] = {}

    def keep(name, value):
        if value is not None and name not in found:
            mx.eval(value)
            found[name] = value

    # The clip's pixels and latents, in the order the pipeline encodes them (an extension: full
    # size, then half).
    module = extend_distilled if args.extend else retake
    load_frames = module.load_video_frames
    encode_video = module.encode_video_tensor
    encodes = {"frames": 0, "latents": 0}

    def frames_hook(video_path, height, width, num_frames):
        pixels = load_frames(video_path, height, width, num_frames)
        encodes["frames"] += 1
        keep(f"source{encodes['frames']}_pixels", pixels)
        return pixels

    def encode_video_hook(encoder, video_tensor):
        latent = encode_video(encoder, video_tensor)
        encodes["latents"] += 1
        keep(f"source{encodes['latents']}_latent", latent)
        return latent

    module.load_video_frames = frames_hook
    module.encode_video_tensor = encode_video_hook

    # The sound: `encode_source_audio_latent` lives in retake for both.
    load_audio = retake.load_audio

    def audio_hook(path, target_sample_rate=16000, start_time=0.0, max_duration=None, mono=False):
        data = load_audio(path, target_sample_rate=target_sample_rate, start_time=start_time, max_duration=max_duration, mono=mono)
        if data is not None:
            keep("waveform", data.waveform)
        return data

    retake.load_audio = audio_hook
    to_mel = AudioProcessor.waveform_to_mel

    def mel_hook(self, waveform):
        mel = to_mel(self, waveform)
        keep("mel", mel)
        return mel

    AudioProcessor.waveform_to_mel = mel_hook
    encode_audio = retake.encode_audio

    def encode_audio_hook(waveform, sample_rate, encoder, processor=None):
        latent = encode_audio(waveform, sample_rate, encoder, processor)
        keep("sound_latent", latent)
        return latent

    retake.encode_audio = encode_audio_hook

    model_call = transformer_model.LTXModel.__call__
    passes = {"count": 0}

    def model_hook(self, video_latent, audio_latent, timestep, **kwargs):
        video_v, audio_v = model_call(self, video_latent, audio_latent, timestep, **kwargs)
        index = passes["count"]
        passes["count"] += 1
        keep(f"step{index}_video_in", video_latent)
        keep(f"step{index}_audio_in", audio_latent)
        keep(f"step{index}_sigma", timestep)
        keep(f"step{index}_video_timesteps", kwargs.get("video_timesteps"))
        keep(f"step{index}_audio_timesteps", kwargs.get("audio_timesteps"))
        keep(f"step{index}_video_velocity", video_v)
        keep(f"step{index}_audio_velocity", audio_v)
        keep(f"step{index}_video_positions", kwargs.get("video_positions"))
        keep(f"step{index}_audio_positions", kwargs.get("audio_positions"))
        keep(f"step{index}_video_keyframes_mask", kwargs.get("video_keyframes_mask"))
        return video_v, audio_v

    transformer_model.LTXModel.__call__ = model_hook

    loops = {"count": 0}

    def loop_hook(loop):
        def hook(**kwargs):
            loops["count"] += 1
            stage = loops["count"]
            video_state, audio_state = kwargs["video_state"], kwargs["audio_state"]
            keep(f"stage{stage}_video_init", video_state.latent)
            keep(f"stage{stage}_video_clean", video_state.clean_latent)
            keep(f"stage{stage}_video_mask", video_state.denoise_mask)
            keep(f"stage{stage}_video_keyframes_mask", getattr(video_state, "keyframes_mask", None))
            keep(f"stage{stage}_audio_init", audio_state.latent)
            keep(f"stage{stage}_audio_clean", audio_state.clean_latent)
            keep(f"stage{stage}_audio_mask", audio_state.denoise_mask)
            found[f"stage{stage}_sigmas"] = mx.array(kwargs["sigmas"], dtype=mx.float32)
            if "noise_seed" in kwargs:
                found[f"stage{stage}_noise_seed"] = mx.array(kwargs["noise_seed"])
            output = loop(**kwargs)
            keep(f"stage{stage}_video_out", output.video_latent)
            keep(f"stage{stage}_audio_out", output.audio_latent)
            return output
        return hook

    retake.denoise_loop = loop_hook(retake.denoise_loop)
    distilled.denoise_loop = loop_hook(distilled.denoise_loop)
    distilled.euler_ancestral_denoising_loop = loop_hook(distilled.euler_ancestral_denoising_loop)

    ancestral_step = diffusion_steps.EulerAncestralDiffusionStep.step
    draws: dict[int, int] = {}

    def ancestral_hook(self, sample, denoised_sample, sigmas, step_index, noise=None):
        if noise is not None:
            stage = loops["count"]
            index = draws.get(stage, 0)
            keep(f"stage{stage}_ancestral_noise_{index}", noise)
            draws[stage] = index + 1
        return ancestral_step(self, sample, denoised_sample, sigmas, step_index, noise=noise)

    diffusion_steps.EulerAncestralDiffusionStep.step = ancestral_hook

    if args.extend:
        pipe = extend_distilled.ExtendDistilledPipeline(model_dir=args.pack, gemma_model_id=args.gemma, low_memory=True)
        upsample = pipe._upsample_latent

        def upsample_hook(video_half, upsampler=None):
            keep("upsample_in", video_half)
            result = upsample(video_half, upsampler)
            keep("upsample_out", result)
            return result

        pipe._upsample_latent = upsample_hook
        encode = pipe.prompt_encoder.encode

        def encode_hook(prompt):
            video, audio = encode(prompt)
            keep("video_embeds", video)
            keep("audio_embeds", audio)
            return video, audio

        pipe.prompt_encoder.encode = encode_hook
        video_latent, audio_latent = pipe.extend_from_video(
            args.prompt, args.source_video, args.extend_frames, seed=args.seed,
        )
        settings = {"extend_frames": args.extend_frames}
    else:
        pipe = retake.RetakePipeline(model_dir=args.pack, gemma_model_id=args.gemma, low_memory=True, distilled=True)
        encode = pipe._encode_prompts

        def encode_hook(*prompts):
            encoded = encode(*prompts)
            keep("video_embeds", encoded[0][0])
            keep("audio_embeds", encoded[0][1])
            return encoded

        pipe._encode_prompts = encode_hook
        start, end = args.retake_window
        video_latent, audio_latent = pipe.retake_from_video(
            args.prompt, args.source_video, start, end, seed=args.seed, num_steps=8,
        )
        settings = {"window": [start, end]}
    keep("video_latent", video_latent)
    keep("audio_latent", audio_latent)
    mx.save_safetensors(str(out / "references.safetensors"), found)
    (out / "edit.json").write_text(json.dumps({
        "mode": "extend" if args.extend else "retake",
        "clip": str(Path(args.source_video).resolve()),
        **settings,
        "fps": pipe.source_frame_rate,
        "seed": args.seed,
        "prompt": args.prompt,
        "ltx_2_mlx": importlib.metadata.version("ltx-pipelines-mlx"),
    }, indent=2))
    print(f"{'extend' if args.extend else 'retake'} references written to {out} ({len(found)} tensors, {passes['count']} passes)")
    for name, value in sorted(found.items()):
        print(f"  {name:32} {str(value.dtype):16} {tuple(value.shape)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pack")
    parser.add_argument("out")
    parser.add_argument("--gemma", default="mlx-community/gemma-3-12b-it-4bit")
    parser.add_argument("--prompt", default="A red fox walks through fresh snow in a quiet pine forest at dawn, soft light.")
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--frames", type=int, default=9)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image")
    parser.add_argument("--last-image", help="the picture the clip ends on (a keyframe at the last frame)")
    parser.add_argument("--crf", type=int, default=0,
                        help="H.264 round trip of the image before encoding (upstream: 33 before LTX-2.4, 18 from 2.4; "
                             "0 compares the ports on the same pixels)")
    parser.add_argument("--lora", help="write LoRA references to this folder and stop after the first pass")
    parser.add_argument("--quality", help="write the full pipeline's references to this folder instead")
    parser.add_argument("--quality-steps", type=int, default=4, help="the full pipeline's guided steps (default 4)")
    parser.add_argument("--ic", help="write an IC-LoRA run's references (on --reference-video) to this folder instead")
    parser.add_argument("--reference-video", help="the clip the IC run reads")
    parser.add_argument("--ic-strength", type=float, default=1.0)
    parser.add_argument("--ic-passes", default="none", choices=["none", "plain"],
                        help="none: one pass at full size (--single-stage); plain: the two-stage pipeline")
    parser.add_argument("--retake", help="write a distilled retake's references (on --source-video) to this folder instead")
    parser.add_argument("--retake-window", type=int, nargs=2, default=[1, 2], metavar=("START", "END"),
                        help="the latent frames made again, [START, END)")
    parser.add_argument("--extend", help="write a distilled extension's references (on --source-video) to this folder instead")
    parser.add_argument("--extend-frames", type=int, default=2, help="the latent frames appended (8 pixel frames each)")
    parser.add_argument("--source-video", help="the clip a retake or an extension works on")
    args = parser.parse_args()
    if args.retake or args.extend:
        edit_references(args)
        return
    if args.quality:
        quality_references(args)
        return
    if args.ic:
        ic_references(args)
        return
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # --- Hooks: the pipeline runs unchanged, these only look. ---

    # Gemma 3 (2.3) or the pack's Gemma 4 (2.5), whichever the pipeline picks.
    def hidden_states_hook(get_all_hidden_states):
        def hook(self, token_ids, attention_mask=None):
            record("token_ids", token_ids)
            record("attention_mask", attention_mask)
            states = get_all_hidden_states(self, token_ids, attention_mask=attention_mask)
            for layer in (0, 1, 24, len(states) - 1):
                record(f"gemma_state_{layer}", states[layer])
            if not gemma_states:
                mx.eval(states)
                gemma_states.update({f"state_{i}": state for i, state in enumerate(states)})
            return states
        return hook

    base_encoder.GemmaLanguageModel.get_all_hidden_states = hidden_states_hook(base_encoder.GemmaLanguageModel.get_all_hidden_states)
    gemma4_encoder.Gemma4TextEncoder.get_all_hidden_states = hidden_states_hook(gemma4_encoder.Gemma4TextEncoder.get_all_hidden_states)

    model_call = transformer_model.LTXModel.__call__
    passes = {"count": 0}

    def model_hook(self, video_latent, audio_latent, timestep, **kwargs):
        video_v, audio_v = model_call(self, video_latent, audio_latent, timestep, **kwargs)
        index = passes["count"]
        if args.lora and index == 0:
            lora_references(self, lambda: model_call(self, video_latent, audio_latent, timestep, **kwargs), Path(args.lora))
            raise LoRADone
        passes["count"] += 1
        # Every pass's input and output, to see where two loops part.
        record(f"step{index}_video_in", video_latent)
        record(f"step{index}_audio_in", audio_latent)
        record(f"step{index}_sigma", timestep)
        record(f"step{index}_video_velocity", video_v)
        record(f"step{index}_audio_velocity", audio_v)
        if index in (0, 8):  # the first pass of each stage
            stage = 1 if index == 0 else 2
            record(f"pass{stage}_video_in", video_latent)
            record(f"pass{stage}_audio_in", audio_latent)
            record(f"pass{stage}_sigma", timestep)
            record(f"pass{stage}_video_timesteps", kwargs.get("video_timesteps"))
            record(f"pass{stage}_video_keyframes_mask", kwargs.get("video_keyframes_mask"))
            record(f"pass{stage}_video_positions", kwargs.get("video_positions"))
            record(f"pass{stage}_audio_positions", kwargs.get("audio_positions"))
            record(f"pass{stage}_video_velocity", video_v)
            record(f"pass{stage}_audio_velocity", audio_v)
        return video_v, audio_v

    transformer_model.LTXModel.__call__ = model_hook

    # Both loops (2.5's stage 1 is the ancestral one), counted together.
    loops = {"count": 0}

    def loop_hook(loop):
        def hook(**kwargs):
            stage = loops["count"] + 1
            loops["count"] += 1
            video_state, audio_state = kwargs["video_state"], kwargs["audio_state"]
            record(f"stage{stage}_video_init", video_state.latent)
            record(f"stage{stage}_audio_init", audio_state.latent)
            record(f"stage{stage}_video_clean", video_state.clean_latent)
            record(f"stage{stage}_video_mask", video_state.denoise_mask)
            record(f"stage{stage}_audio_clean", audio_state.clean_latent)
            record(f"stage{stage}_audio_mask", audio_state.denoise_mask)
            record(f"stage{stage}_video_keyframes_mask", getattr(video_state, "keyframes_mask", None))
            if "noise_seed" in kwargs:
                refs[f"stage{stage}_noise_seed"] = mx.array(kwargs["noise_seed"])
            output = loop(**kwargs)
            record(f"stage{stage}_video_out", output.video_latent)
            record(f"stage{stage}_audio_out", output.audio_latent)
            return output
        return hook

    distilled.denoise_loop = loop_hook(distilled.denoise_loop)
    distilled.euler_ancestral_denoising_loop = loop_hook(distilled.euler_ancestral_denoising_loop)

    # The ancestral noise, drawn video then audio at every step but the last: stage 1's as
    # ancestral_noise_<n>, stage 2's (2.5, since 0.16.1) as stage2_ancestral_noise_<n>.
    ancestral_step = diffusion_steps.EulerAncestralDiffusionStep.step
    draws: dict[str, int] = {}

    def ancestral_hook(self, sample, denoised_sample, sigmas, step_index, noise=None):
        if noise is not None:
            prefix = "" if loops["count"] <= 1 else f"stage{loops['count']}_"
            index = draws.get(prefix, 0)
            record(f"{prefix}ancestral_noise_{index}", noise)
            draws[prefix] = index + 1
        return ancestral_step(self, sample, denoised_sample, sigmas, step_index, noise=noise)

    diffusion_steps.EulerAncestralDiffusionStep.step = ancestral_hook

    # Without the H.264 round trip (--crf 0, as the port), the crop to even sizes it makes first
    # (libx264's 4:2:0) is kept: the port crops the same way.
    preprocess = media_io.preprocess

    def preprocess_hook(image, crf):
        if crf == 0:
            return image[: image.shape[0] // 2 * 2, : image.shape[1] // 2 * 2]
        return preprocess(image, crf)

    media_io.preprocess = preprocess_hook

    load_image = media_io.load_image_and_preprocess
    images = {"count": 0}
    # The pictures each stage loads, in order: the first frame's, then the last frame's.
    slots = (["image"] if args.image else []) + (["last_image"] if args.last_image else [])

    def image_hook(image_path, height, width, crf=media_io.DEFAULT_IMAGE_CRF):
        tensor = load_image(image_path, height, width, crf=args.crf)
        stage, slot = divmod(images["count"], len(slots))
        images["count"] += 1
        record(f"stage{stage + 1}_{slots[slot]}_pixels", tensor)
        return tensor

    media_io.load_image_and_preprocess = image_hook

    combined = orchestration.combined_image_conditionings
    encodes = {"count": 0}

    def conditioning_hook(images, **kwargs):
        items = combined(images, **kwargs)
        stage = encodes["count"] + 1
        encodes["count"] += 1
        for item in items:
            if isinstance(item, VideoConditionByKeyframeIndex):
                record(f"stage{stage}_last_image_tokens", item.keyframe_latent)
                record(f"stage{stage}_last_image_positions", item.keyframe_positions)
            else:
                record(f"stage{stage}_image_tokens", item.clean_latent)
        return items

    orchestration.combined_image_conditionings = conditioning_hook

    # --- The pipeline. ---

    pipe = distilled.DistilledPipeline(model_dir=args.pack, gemma_model_id=args.gemma, low_memory=True)
    upsample = pipe._upsample_latent

    def upsample_hook(video_half, upsampler=None):
        record("upsample_in", video_half)
        result = upsample(video_half, upsampler)
        record("upsample_out", result)
        return result

    pipe._upsample_latent = upsample_hook

    encode = pipe.prompt_encoder.encode

    def encode_hook(prompt):
        video, audio = encode(prompt)
        record("video_embeds", video)
        record("audio_embeds", audio)
        return video, audio

    pipe.prompt_encoder.encode = encode_hook

    # A last image goes with the first (if any) as the pipeline's multi-image input, the last at
    # the clip's last pixel frame; without one, the single-image shorthand as before.
    inputs = None
    if args.last_image:
        inputs = ([ImageConditioningInput(args.image, 0, 1.0)] if args.image else []) + [
            ImageConditioningInput(args.last_image, args.frames - 1, 1.0)
        ]
    try:
        video_latent, audio_latent = pipe.generate_two_stage(
            args.prompt, args.height, args.width, args.frames, frame_rate=args.fps, seed=args.seed,
            image=None if inputs else args.image, images=inputs,
        )
    except LoRADone:
        return
    record("video_latent", video_latent)
    record("audio_latent", audio_latent)

    # --- The decoders, untiled at this size. ---

    pipe.dit = None
    decoder = pipe.video_decoder_block.load()
    pixels = decoder.decode(video_latent)
    record("pixels", pixels)
    audio_decoder, vocoder = pipe.audio_decoder_block.load()
    mel = audio_decoder.decode(audio_latent)
    record("mel", mel)
    record("waveform", vocoder(mel))

    # The encoder and decoder again with float32 weights: in bfloat16 their convolutions follow
    # the MLX version's conv3d kernels, in float32 only the math shows.
    decoder.update(tree_map(lambda p: p.astype(mx.float32), decoder.parameters()))
    pixels_f32 = decoder.decode(video_latent.astype(mx.float32))
    mx.eval(pixels_f32)
    mx.save_safetensors(str(out / "pixels_f32.safetensors"), {"pixels_f32": pixels_f32})
    if slots:
        encoder = pipe.image_conditioner.load()
        encoder.update(tree_map(lambda p: p.astype(mx.float32), encoder.parameters()))
        tokens = {}
        for stage in (1, 2):
            for slot in slots:
                pixels = refs[f"stage{stage}_{slot}_pixels"].astype(mx.float32)[:, :, None]
                latent = encoder.encode(pixels)
                tokens[f"stage{stage}_{slot}_tokens_f32"] = latent.transpose(0, 2, 3, 4, 1).reshape(1, -1, 128)
        mx.eval(tokens)
        mx.save_safetensors(str(out / "image_tokens_f32.safetensors"), tokens)
    mx.save_safetensors(str(out / "gemma_states.safetensors"), gemma_states)

    # The connector alone in float32 on the recorded states: in bfloat16 its outputs follow rounding
    # (2.5's move by about 1 in 20 between the two precisions), in float32 only the math shows.
    prompt_encoder = PromptEncoder(args.pack, gemma_model_id=args.gemma)
    prompt_encoder._text_encoder = object()  # the connector only
    prompt_encoder.load()
    connector = prompt_encoder._feature_extractor
    connector.update(tree_map(lambda p: p.astype(mx.float32), connector.parameters()))
    states = [gemma_states[f"state_{i}"].astype(mx.float32) for i in range(len(gemma_states))]
    video_f32, audio_f32 = connector(states, attention_mask=refs["attention_mask"])
    mx.eval(video_f32, audio_f32)
    mx.save_safetensors(str(out / "connector_f32.safetensors"), {"video_embeds_f32": video_f32, "audio_embeds_f32": audio_f32})

    # 2.5: the DurationHead's seconds on the recorded contexts, and the seconds-to-frames rule on
    # a table of durations (clamped to 1–10 s at 24 and 25 fps).
    predictor = DurationPredictor.from_checkpoint(Path(args.pack))
    if predictor is not None:
        seconds = predictor._head(video_tokens=refs["video_embeds"], audio_tokens=refs["audio_embeds"])
        record("duration_seconds", seconds.astype(mx.float32))
        table = []
        for fps in (24.0, 25.0):
            for value in (0.2, 0.9, 1.0, 1.02, 2.5, 3.3125, 4.99, 5.0, 7.7, 9.99, 10.0, 12.0, 30.0):
                frames = seconds_to_clamped_num_frames(value, frame_rate=fps, min_frames=round(fps), max_frames=round(10 * fps))
                table.append([fps, value, frames])
        refs["duration_frames_table"] = mx.array(table, dtype=mx.float32)

    mx.save_safetensors(str(out / "references.safetensors"), refs)
    (out / "fixture.json").write_text(json.dumps({
        "family": "ltx-2",
        "pack": str(Path(args.pack).resolve()),
        "gemma": None if (Path(args.pack) / "text_encoder.safetensors").exists() else str(Path(args.gemma).resolve()),
        "prompt": args.prompt,
        "width": args.width,
        "height": args.height,
        "frames": args.frames,
        "fps": args.fps,
        "seed": args.seed,
        "image": str(Path(args.image).resolve()) if args.image else None,
        "last_image": str(Path(args.last_image).resolve()) if args.last_image else None,
        "crf": args.crf,
        "mlx": mx.__version__,
        "ltx_2_mlx": importlib.metadata.version("ltx-pipelines-mlx"),
    }, indent=2))
    print(f"saved {len(refs)} references to {out}")
    for name, value in sorted(refs.items()):
        print(f"  {name:28} {str(value.dtype):16} {tuple(value.shape)}")


if __name__ == "__main__":
    main()
