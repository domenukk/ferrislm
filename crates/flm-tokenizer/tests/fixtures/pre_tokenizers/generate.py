"""Regenerate the pre-tokenizer fixtures with the Hugging Face `tokenizers` library.

    pip install tokenizers==0.23.3
    python generate.py

Writes `metaspace.json`, `unigram.json` and `tekken.json` (small tokenizers trained on the text below) and
`golden.json`, the ids the library gives for every prompt under every variant. Unigram training is
not reproducible, so the files belong together: always commit all of them.
"""

import json
from pathlib import Path

from tokenizers import Regex, Tokenizer, models, pre_tokenizers, trainers

HERE = Path(__file__).parent
SPECIAL = ["<unk>", "<s>", "</s>", "<|user|>"]
ADDED = ["<tool>"]
TEXT = [
    "The capital of France is Paris. The capital of Spain is Madrid.",
    "def fibonacci(n):\n    return n if n < 2 else fibonacci(n - 1) + fibonacci(n - 2)",
    "They don't say what we'll do, and it's what they've always done.",
    "getHTTPResponse parseURL iPhone JSONParser 2024 1234567 a/b//c",
    "  two  spaces   and\n\n  new lines  \n",
] * 4
PROMPTS = [
    "",
    " ",
    "The capital of France is",
    " The capital",
    "  two  spaces   and\n\n  new lines  \n",
    "\nThe",
    "▁The▁capital",
    "a▁b",
    "def fibonacci(n):",
    "don't we'll 'tis",
    "getHTTPResponse parseURL iPhone",
    "2024 1234567",
    "a/b//c /// ./",
    "naïve 你好 😀",
    "नमस्ते",
    "<s>The capital",
    "<s> The capital",
    "The<|user|>The capital<|user|>\nThe",
    "<s><|user|>The",
    "The<tool>The<tool> The",
    " <|user|> ",
]
TEKKEN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
METASPACE_VARIANTS = [
    {"prepend_scheme": scheme, "split": split}
    for scheme in ("first", "always", "never")
    for split in (True, False)
] + [{"add_prefix_space": True}, {}]


def metaspace_base():
    tok = Tokenizer(models.BPE(unk_token="<unk>", fuse_unk=True, byte_fallback=True))
    # Unsplit training text gives merges that cross word boundaries, which `split` must rule out.
    tok.pre_tokenizer = pre_tokenizers.Metaspace(prepend_scheme="never", split=False)
    bytes_ = [f"<0x{b:02X}>" for b in range(256)]
    tok.train_from_iterator(
        TEXT,
        trainers.BpeTrainer(vocab_size=520, special_tokens=SPECIAL + bytes_, show_progress=False),
    )
    spec = json.loads(tok.to_str())
    spec["added_tokens"] = [t for t in spec["added_tokens"] if t["content"] not in bytes_]
    return spec


def unigram_base():
    tok = Tokenizer(models.Unigram())
    tok.pre_tokenizer = pre_tokenizers.Metaspace(prepend_scheme="always")
    tok.train_from_iterator(
        TEXT,
        trainers.UnigramTrainer(
            vocab_size=160, special_tokens=SPECIAL, unk_token="<unk>", show_progress=False
        ),
    )
    return json.loads(tok.to_str())


def tekken_base():
    tok = Tokenizer(models.BPE(ignore_merges=True))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(TEKKEN), "isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.train_from_iterator(
        TEXT,
        trainers.BpeTrainer(
            vocab_size=440,
            special_tokens=SPECIAL,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    spec = json.loads(tok.to_str())
    # A whole word no merge leads to: only `ignore_merges` finds it.
    spec["model"]["vocab"]["Ġiq"] = len(spec["model"]["vocab"])
    return spec


def with_added(spec):
    tok = Tokenizer.from_str(json.dumps(spec))
    tok.add_tokens(ADDED)
    return json.loads(tok.to_str())


def encode(spec, prompts):
    tok = Tokenizer.from_str(json.dumps(spec))
    return [{"text": p, "ids": tok.encode(p, add_special_tokens=False).ids} for p in prompts]


def write(name, value):
    (HERE / name).write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n")


metaspace = with_added(metaspace_base())
unigram = with_added(unigram_base())
tekken = with_added(tekken_base())
cases = []
# The library merges neighbouring unknown characters into one <unk> and flm-tokenizer does not, so
# the Unigram cases leave out the prompts whose characters the small vocabulary lacks.
KNOWN = [p for p in PROMPTS if p.isascii() or "▁" in p]
for name, spec, prompts in (
    ("metaspace.json", metaspace, PROMPTS),
    ("unigram.json", unigram, KNOWN),
):
    for fields in METASPACE_VARIANTS:
        step = {"type": "Metaspace", "replacement": "▁", **fields}
        cases.append(
            {
                "tokenizer": name,
                "pre_tokenizer": step,
                "encodings": encode({**spec, "pre_tokenizer": step}, prompts),
            }
        )
cases.append(
    {
        "tokenizer": "tekken.json",
        "pre_tokenizer": tekken["pre_tokenizer"],
        "encodings": encode(tekken, PROMPTS + ["an iq test"]),
    }
)
write("metaspace.json", metaspace)
write("unigram.json", unigram)
write("tekken.json", tekken)
write(
    "golden.json",
    {
        "_golden_header": {
            "generator": "crates/flm-tokenizer/tests/fixtures/pre_tokenizers/generate.py",
            "upstream_commit": "5efab5107",
            "command": "python3 crates/flm-tokenizer/tests/fixtures/pre_tokenizers/generate.py",
        },
        "cases": cases,
    },
)
