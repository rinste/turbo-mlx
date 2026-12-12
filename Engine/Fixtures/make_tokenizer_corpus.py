"""References for `turbo-engine verify-tokenizers`: what the reference tokenizers make of a corpus of
prompts, for every family's prompt pipeline, so the engine's own tokenizer (`Tokenizer/`) can be
checked without Python.

    $PY Engine/Fixtures/make_tokenizer_corpus.py Engine/Fixtures/tokenizers.json [--only <pipeline> …]

It reads the tokenizers of the catalog's checkpoints from the Hugging Face cache (the commits the
catalog names) with `transformers`' fast tokenizers, which mflux and ltx-2-mlx call, and records,
for each pipeline, the folder it read and the ids of every prompt, built as the families build
them: FLUX.2 Klein and Z-Image with Qwen3's chat template (thinking off and on), FLUX 3 with Qwen3-VL's,
MOSS-Image with Qwen3.5's (thinking on), Ideogram with Qwen3-VL's (what it reads for an image, and without the last
turn for an edit), Qwen-Image and
Qwen-Image Edit with their templates around the prompt, Ming-Image with its template and no
special tokens, LTX-2's Gemma 3 with `<bos>` and the prompt stripped, SenseNova-U1.5 with its
"neo1_0" generation query (and the unconditional one, the same for every prompt), and its edit
query with 16 picture tokens (and the picture-only one), MiniMax Music 3 with each prompt as the description and as
the lyrics, assembled by the official functions (Engine/Reference/music3_reference.py), MOSS-SoundEffect with each
prompt as a 10 s clip's text, cleaned as OpenMOSS's `WanPrompter` does (ftfy, html, regex) and cut to 512. SenseNova's
reference is the tokenizer SenseTime's code builds from `vocab.json` and `merges.txt` (the original
checkpoint has no `tokenizer.json`): the MLX pack's `tokenizer.json`, which the engine reads, was
made from them by the pack's author, so it is left out here and checked against them.
"""

import tempfile

import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Reference"))
from music3_reference import assemble as music3_assemble  # noqa: E402

HUB = Path.home() / ".cache/huggingface/hub"

QWEN_IMAGE_TEMPLATE = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
    "spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
MING_TEMPLATE = (
    "<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off<|role_end|><role>HUMAN</role>{}"
    "<|role_end|><role>ASSISTANT</role>"
)


SENSENOVA_SYSTEM = (
    "You are an image generation and editing assistant that accurately understands and executes "
    "user intent.\n\nYou support two modes:\n\n1. Think Mode:\nIf the task requires reasoning, you "
    "MUST start with a <think></think> block. Put all reasoning inside the block using plain text. "
    "DO NOT include any image tags. Keep it reasonable and directly useful for producing the final "
    "image.\n\n2. Non-Think Mode:\nIf no reasoning is needed, directly produce the final image.\n\n"
    "Task Types:\n\nA. Text-to-Image Generation:\n"
    "- Generate a high-quality image based on the user's description.\n"
    "- Ensure visual clarity, semantic consistency, and completeness.\n"
    "- DO NOT introduce elements that contradict or override the user's intent.\n\n"
    "B. Image Editing:\n"
    "- Use the provided image(s) as input or reference for modification or transformation.\n"
    "- The result can be an edited image or a new image based on the reference(s).\n"
    "- Preserve all unspecified attributes unless explicitly changed.\n\n"
    "General Rules:\n"
    "- For any visible text in the image, follow the language specified for the rendered text in "
    "the user's description, not the language of the prompt. If no language is specified, use the "
    "user's input language."
)


def sensenova_query(prompt: str) -> str:
    """`_build_t2i_query` with `SYSTEM_MESSAGE_FOR_GEN`, thinking off, up to `<img>`."""
    return (f"<|im_start|>system\n{SENSENOVA_SYSTEM}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n<img>")


SENSENOVA_UNCONDITIONAL = "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<img>"
SENSENOVA_EDIT_UNCONDITIONAL = "<|im_start|>user\n<image><|im_end|>\n<|im_start|>assistant\n<img>"


def sensenova_picture(query: str, image_tokens: int) -> str:
    """`it2i_generate`'s replacement of the first `<image>` with the picture's tokens."""
    return query.replace("<image>", "<img>" + "<IMG_CONTEXT>" * image_tokens + "</img>", 1)


def sensenova_edit_prompt(prompt: str) -> str:
    """`it2i_generate`'s placeholder for one picture, unless the prompt has one."""
    return prompt if "<image>" in prompt else "<image>\n" + prompt


def edit_text(prompt: str, image_tokens: int) -> str:
    return (
        "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, "
        "background), then explain how the user's text instruction should alter or modify the image. Generate a new "
        "image that meets the user's requirements while maintaining consistency with the original input where "
        "appropriate.<|im_end|>\n<|im_start|>user\n<|vision_start|>" + "<|image_pad|>" * image_tokens
        + f"<|vision_end|>{prompt}<|im_end|>\n<|im_start|>assistant\n"
    )


# (name, repo, commit, sub-folder)
PIPELINES = [
    ("qwen3-chat-no-thinking", "mflux-community/flux2-klein-4b-mflux-q4", "794cd159538149ad9830848508c31f0ea7088e58", "tokenizer"),
    ("qwen3-chat-thinking", "mflux-community/z-image-turbo-mflux-q4", "f427e257d8e6ffa03edd4d9ac554a05809da456c", "tokenizer"),
    # FLUX 3's Qwen3-VL template (BFL's text_encoder/ holds Qwen3-VL-4B-Instruct's tokenizer files, blob for blob).
    ("qwen3-vl-chat", "black-forest-labs/flux-3-image-klein", "337337621b8526e120f2275d250242f4a6bedd75", "text_encoder"),
    # MOSS-Image's Qwen3.5 template with thinking on (it opens the think block), as `encode_prompt` renders it.
    ("qwen35-chat-thinking", "mlx-community/MOSS-Image-SFT-bf16", "ea698e99312015505884559ebad94b4a5a0d0753", "tokenizer"),
    # Ideogram 4.6's Qwen3-VL-8B template, for an image and for an edit (`Ideogram4_6Pipeline._tokenize`).
    ("ideogram", "mlx-community/Ideogram-4.6-dev-8bit", "0c3fda15552f1982fbce85be07587392c4f08814", "tokenizer"),
    ("ideogram-edit", "mlx-community/Ideogram-4.6-dev-8bit", "0c3fda15552f1982fbce85be07587392c4f08814", "tokenizer"),
    ("qwen-image", "mflux-community/qwen-image-2512-mflux-q4", "ec35d366eeb701838007c1720c3d80f2f7fbf9f4", "tokenizer"),
    ("qwen-image-edit", "mflux-community/qwen-image-edit-2511-mflux-q4", "720ad94d982b3dc22f9122ee96af31221d542d47", "tokenizer"),
    ("ming", "joeynyc/Ming-Image-0.1-Design-mflux-q8-te5", "3adb8aaef779f9b3fa4621acebeba97bb4010d42", "mllm"),
    ("gemma3", "mlx-community/gemma-3-12b-it-4bit", "86cc6a8dedbc456dd0e4af01a9d09f396f77e558", ""),
    ("sensenova", "mlx-community/SenseNova-U1.5-8B-MoT-8step-4bit", "ff6d0c2dfe21b19891ae4551e11fcc99f6aa82ae", ""),
    ("sensenova-unconditional", "mlx-community/SenseNova-U1.5-8B-MoT-8step-4bit", "ff6d0c2dfe21b19891ae4551e11fcc99f6aa82ae", ""),
    ("sensenova-edit", "mlx-community/SenseNova-U1.5-8B-MoT-8step-4bit", "ff6d0c2dfe21b19891ae4551e11fcc99f6aa82ae", ""),
    ("sensenova-edit-unconditional", "mlx-community/SenseNova-U1.5-8B-MoT-8step-4bit", "ff6d0c2dfe21b19891ae4551e11fcc99f6aa82ae", ""),
    ("minimax-music3", "mlx-community/MiniMax-Music3-8bit", "10aa4ca578d04c6f5256c1bc22fc8405a09602b5", "tokenizer"),
    ("moss-soundeffect", "mlx-community/MOSS-SoundEffect-v2.0-bf16", "71a08a420dcac61b73fc1f721d56ac41078973bf", "tokenizer"),
]

PROMPTS = [
    "",
    " ",
    "a cat",
    "A cozy reading nook with a cat asleep on a pile of books, warm afternoon light, photo",
    "A lighthouse on a rocky coast at sunset, a wooden sign that says 'TURBO MLX', photo",
    "Make it winter: snow on the street and on the car",
    "  leading and trailing spaces  ",
    "tabs\tand\ttabs\t\t",
    "line one\nline two\n\nline four\n\n\n",
    "windows\r\nline\r\nendings\r\n",
    "trailing spaces before a newline   \nnext",
    "\n\nstarts with newlines",
    "multiple     spaces     between     words",
    "It's, IT'S, it's, we'LL, you'RE, they've, I'm, she'd, don't, CAN'T",
    "'s 't 're 've 'm 'll 'd alone",
    "Numbers: 0 1 12 123 1234 12345 123456 3.14159 1,000,000 1e10 -42 +7 50% 1/2",
    "Dates 2026-09-29, times 21:30:05, phones +39 02 1234 5678",
    "Punctuation!!! ??? ... --- ___ *** ### @@@ $$$ %%% ^^^ &&& ((( ))) [[[ ]]] {{{ }}}",
    "Quotes: “curly” ‘single’ «guillemets» „low“ 'straight' \"double\" `backtick`",
    "Una gatta bianca che dorme su una poltrona di velluto verde, luce del pomeriggio, foto",
    "Perché è così? Più città, università, caffè, però, già, là, giù, così è",
    "Ä Ö Ü ä ö ü ß straße Größe",
    "Élégant café à Paris, crème brûlée, garçon, naïve, cœur",
    "El niño español, mañana, pingüino, ¿qué? ¡sí!",
    "Português: ação, coração, não, pão",
    "Polski: zażółć gęślą jaźń; Čeština: příliš žluťoučký kůň",
    "Русский текст: съешь же ещё этих мягких французских булок",
    "Ελληνικά: γαζέες καὶ μυρτιὲς",
    "中文提示词：一只在雪地里奔跑的红色狐狸，清晨的柔和光线。",
    "海報上寫著「繁體中文」四個字",
    "日本語のプロンプト：桜の木の下で本を読む少女、カタカナとひらがな",
    "한국어 프롬프트: 서울의 밤거리, 네온사인",
    "العربية: قطة تنام على الأريكة",
    "עברית: חתול ישן על הספה",
    "हिन्दी: बारिश में भीगता हुआ शहर",
    "ภาษาไทย: แมวนอนหลับบนโซฟา",
    "Tiếng Việt: con mèo ngủ trên ghế sô-pha",
    "Emoji 😀 😃 🐱 🚀 ❤️ 👍🏽 👨‍👩‍👧‍👦 🏳️‍🌈 🇮🇹 🇯🇵",
    "Math ∑ ∫ √ ∞ ≈ ≠ ≤ ≥ ± × ÷ π µ Ω °C €100 £50 ¥1000 ₿",
    "Arrows → ← ↑ ↓ ⇒ and boxes ■ □ ▲ ● ★ ☆ ✓ ✗",
    "Combining: é à ñ ö (decomposed accents)",
    "Precomposed: é à ñ ö",
    "Zero width​space, joiner‍, non-breaking space, soft­hyphen",
    "BOM﻿ inside and control \u0007 bell",
    "Private use  and surrogates-free text \U0001f600",
    "URL https://github.com/rinste/turbo-mlx?tab=readme#install and email someone@example.com",
    "Code: def f(x): return x ** 2  # comment\n    if x > 0: print(f'{x=}')",
    "JSON {\"key\": [1, 2, 3], \"nested\": {\"a\": null}}",
    "HTML <div class=\"a\">text</div> &amp; &lt;tag&gt;",
    "Special tokens typed by hand: <|im_start|> <|im_end|> <|endoftext|> <think> </think>",
    "More: <|vision_start|><|image_pad|><|vision_end|> <bos> <eos> <pad> <unk>",
    "Ming's own: <role>HUMAN</role> <|role_end|>",
    "Almost special: <|im_start> <im_end|> < | im_start | >",
    "UPPERCASE PROMPT WITH SHOUTING AND ACRONYMS LIKE NASA, HTTP, MLX, GPU",
    "camelCase snake_case kebab-case PascalCase SCREAMING_SNAKE",
    "hyphenated-words, well-known, state-of-the-art, 8-bit, 4K, 16:9, f/1.8, 50mm",
    "Photo, 85mm lens, shallow depth of field, bokeh, golden hour, cinematic lighting, 8k, ultra detailed",
    "masterpiece, best quality, (detailed:1.2), [background], {style}, <lora:foo:0.8>",
    "a" * 300,
    "word " * 200,
    "日本" * 150,
    "🐱" * 60,
    " ".join(f"token{i}" for i in range(400)),
    "A very long prompt. " + "It describes a scene in painstaking detail, with many clauses, colors and objects; " * 30,
]


def moss_soundeffect_text(prompt: str) -> str:
    """`MossSoundEffectPipeline`'s text for a 10 s clip, then `HuggingfaceTokenizer._clean` with clean='whitespace'."""
    import html

    import ftfy
    import regex

    text = ftfy.fix_text(f"{prompt.strip()} duration: 10.0s")
    text = html.unescape(html.unescape(text)).strip()
    return regex.sub(r"\s+", " ", text).strip()


def pipeline_ids(name: str, tokenizer, prompt: str) -> list[int]:
    if name == "qwen3-chat-no-thinking":
        text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        return tokenizer(text, add_special_tokens=False)["input_ids"]
    if name == "qwen3-chat-thinking":
        text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=True)
        return tokenizer(text, add_special_tokens=False)["input_ids"]
    if name == "qwen35-chat-thinking":
        text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=True)
        return tokenizer(text)["input_ids"]
    if name == "qwen3-vl-chat":
        # Flux3PromptEncoder.tokenize: the chat template, then the tokenizer's defaults.
        text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        return tokenizer(text)["input_ids"]
    if name in ("ideogram", "ideogram-edit"):
        # `Ideogram4_6Pipeline._tokenize`, with `add_generation_prompt` only where there is no reference picture.
        text = f"<|im_start|>user\n{prompt}<|im_end|>\n" + ("<|im_start|>assistant\n" if name == "ideogram" else "")
        return tokenizer(text, add_special_tokens=False)["input_ids"]
    if name == "qwen-image":
        return tokenizer(QWEN_IMAGE_TEMPLATE.format(prompt), add_special_tokens=True)["input_ids"]
    if name == "qwen-image-edit":
        return tokenizer(edit_text(prompt, 16), add_special_tokens=True)["input_ids"]
    if name == "ming":
        return tokenizer(MING_TEMPLATE.replace("{}", prompt), add_special_tokens=False)["input_ids"]
    if name == "gemma3":
        return tokenizer(prompt.strip(), add_special_tokens=True)["input_ids"]
    if name == "sensenova":
        return tokenizer(sensenova_query(prompt))["input_ids"]
    if name == "sensenova-unconditional":
        return tokenizer(SENSENOVA_UNCONDITIONAL)["input_ids"]
    if name == "sensenova-edit":
        return tokenizer(sensenova_picture(sensenova_query(sensenova_edit_prompt(prompt)), 16))["input_ids"]
    if name == "sensenova-edit-unconditional":
        return tokenizer(sensenova_picture(SENSENOVA_EDIT_UNCONDITIONAL, 16))["input_ids"]
    if name == "minimax-music3":
        return tokenizer(music3_assemble(prompt, prompt))["input_ids"]
    if name == "moss-soundeffect":
        return tokenizer(moss_soundeffect_text(prompt), truncation=True, max_length=512)["input_ids"]
    raise ValueError(name)


def load_tokenizer(name: str, folder: Path):
    """The pipeline's reference tokenizer; for SenseNova, the one built from the original's files
    (the vocabulary, the merges and the tokenizer's configuration, not `tokenizer.json`)."""
    if not name.startswith("sensenova"):
        return AutoTokenizer.from_pretrained(str(folder))
    with tempfile.TemporaryDirectory() as original:
        for file in ["vocab.json", "merges.txt", "tokenizer_config.json", "added_tokens.json", "special_tokens_map.json"]:
            (Path(original) / file).symlink_to((folder / file).resolve())
        return AutoTokenizer.from_pretrained(original)


def main() -> None:
    out = Path(sys.argv[1])
    # `--only name …` redoes those pipelines in an existing corpus (the others' checkpoints may be gone).
    only = sys.argv[sys.argv.index("--only") + 1:] if "--only" in sys.argv else None
    corpus = {"prompts": PROMPTS, "pipelines": []}
    if only:
        corpus = json.loads(out.read_text())
        assert corpus["prompts"] == PROMPTS, "the corpus's prompts changed: make it again whole"
    for name, repo, commit, sub in PIPELINES:
        if only and name not in only:
            continue
        folder = HUB / f"models--{repo.replace('/', '--')}" / "snapshots" / commit / sub
        tokenizer = load_tokenizer(name, folder)
        ids = [pipeline_ids(name, tokenizer, p) for p in PROMPTS]
        entry = {"name": name, "repo": repo, "commit": commit, "folder": sub, "ids": ids}
        names = [p["name"] for p in corpus["pipelines"]]
        if name in names:
            corpus["pipelines"][names.index(name)] = entry
        else:
            # In PIPELINES' order among the ones already there.
            order = [p[0] for p in PIPELINES]
            at = next((i for i, p in enumerate(corpus["pipelines"]) if order.index(p["name"]) > order.index(name)), len(names))
            corpus["pipelines"].insert(at, entry)
        print(f"{name:24} {sum(map(len, ids)):7d} ids  ({type(tokenizer).__name__})")
    out.write_text(json.dumps(corpus, ensure_ascii=False, separators=(",", ":")))
    print("wrote", out, f"{out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
