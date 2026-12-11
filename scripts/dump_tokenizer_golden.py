#!/usr/bin/env python3
"""Dumps BPE and WordPiece golden tokenization records from Hugging Face tokenizers.

Generates:
- `crates/flm-tokenizer/tests/corpus_golden.json` (BPE corpus golden)
- `crates/flm-tokenizer/tests/corpus_wordpiece_golden.json` (WordPiece corpus golden)
"""

import json
import sys
from pathlib import Path
from tokenizers import Tokenizer, normalizers, pre_tokenizers, models, decoders, processors, AddedToken

# Canonical BERT vocabulary covering all golden sentences
VOCAB_TOKENS = [
    "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
    # English vocabulary
    "hello", "world", "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog",
    "it", "'", "s", "don", "t", "won", "they", "re", "we", "ll", "i", "d", "m", "isn", "aren",
    "numbers", ":", "1234567890", "3", ".", "1415926535", "1", ",", "000", "0xdeadbeef", "192", "168",
    "punctuation", "!", "@", "#", "$", "%", "^", "&", "*", "(", ")", "_", "+", "~", "`", "|", "}", "{", "]", "[", ";", "?", ">", "<", "/", "-", "=",
    "upper", "and", "lower", "repeated", "letters",
    "cafe", "resume", "naive", "uber", "facade", "pinata",
    # CJK vocabulary
    "你", "好", "，", "世", "界", "！", "这", "是", "一个", "基于", "和", "的", "高效", "语言", "模型", "推理", "引擎",
    "深度", "求索", "与", "阿里巴巴", "开源", "了", "高性能", "支持", "长", "文本", "理解", "复杂", "逻辑",
    "こ", "ん", "に", "ち", "は", "日本語", "テスト", "文章", "で", "す", "混合", "中", "英文", "标", "点", "are", "you", "okay", "完成",
    # Subwords
    "un", "##aff", "##able", "pre", "##fill", "##ing", "token", "##ization",
    "some", "in", "sentence",
    # Single letters
    "a", "b", "c", "e", "f", "g", "h", "j", "k", "n", "o", "p", "q", "r", "u", "v", "w", "x", "y", "z"
]


def dump_bpe_golden():
    model_tok_path = Path("models/edge0-8b/tokenizer.json")
    if not model_tok_path.exists():
        return
    tok = Tokenizer.from_file(str(model_tok_path))
    corpus = [
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "It's, don't, won't, they're, we'll, I'd, I'm, isn't, aren't.",
        "Numbers: 1234567890, 3.1415926535, 1,000,000, 0xDEADBEEF, 192.168.1.1.",
        "Punctuation: !@#$%^&*()_+~`|}{[]:;?><,./-=",
        "Upper and lower: ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstuvwxyz.",
        "Repeated letters: aaaaaaaaaaa bbbbbbb ccccccc.",
        "你好，世界！这是一个基于 Rust 和 Vulkan 的高效语言模型推理引擎。",
        "深度求索与阿里巴巴开源了高性能模型，支持长文本理解与复杂逻辑推理。",
        "こんにちは、世界！これは日本語のテスト文章です。",
        "東京特許許可局局長。本日は晴天なり。",
        "ferrisLM-8b 是一个拥有 80 亿参数的 Mixture-of-Experts (MoE) 模型。",
        "混合中英文标点：Hello 世界！Are you okay？测试完成。",
        "🚀🎉🔥✨🤖",
        "👨‍👩‍👧‍👦",
        "🇨🇦🇯🇵🇺🇸",
        "👋🏽👍🏿",
        "Rust is blazingly fast! 🦀🚀 Super happy! 😄❤️",
        "Accented letters: café, résumé, naïve, über, façade, piñata.",
        "def fibonacci(n: int) -> int:\n    if n <= 1:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n",
        "pub struct Engine {\n        state: SessionState,\n}\n",
        "    4 spaces\n        8 spaces\n   3 spaces\n     5 spaces\n",
        "multiple    spaces   inside   sentence",
        "Trailing whitespace test   \nline 2   \nline 3\n",
        "Consecutive newlines:\n\n\n\r\n\r\nEnd of test.",
        "<role>SYSTEM</role>detailed thinking on<|role_end|><role>HUMAN</role>Hello, ferrisLM!<|role_end|><role>ASSISTANT</role>\n<think>",
        "<role>SYSTEM</role>detailed thinking off<|role_end|><role>HUMAN</role>Solve 2+2<|role_end|><role>ASSISTANT</role>\n<think></think>4<|role_end|>",
        "<|startoftext|>Prefix text<|role_end|><|endoftext|>",
    ]
    golden_records = []
    for text in corpus:
        enc = tok.encode(text)
        dec = tok.decode(enc.ids)
        dec_no_skip = tok.decode(enc.ids, skip_special_tokens=False)
        golden_records.append({
            "text": text,
            "tokens": enc.tokens,
            "ids": enc.ids,
            "decoded": dec,
            "decoded_no_skip": dec_no_skip,
        })
    out_path = Path("crates/flm-tokenizer/tests/corpus_golden.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(golden_records, f, ensure_ascii=False, indent=2)
    print(f"Generated {len(golden_records)} BPE golden records at {out_path}!")


def build_tokenizer(strip_accents=True):
    vocab = {tok: idx for idx, tok in enumerate(VOCAB_TOKENS)}
    tok = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]", max_input_chars_per_word=100))
    tok.add_special_tokens([
        AddedToken("[PAD]", special=True),
        AddedToken("[UNK]", special=True),
        AddedToken("[CLS]", special=True),
        AddedToken("[SEP]", special=True),
        AddedToken("[MASK]", special=True),
    ])
    tok.normalizer = normalizers.BertNormalizer(
        clean_text=True,
        handle_chinese_chars=True,
        strip_accents=strip_accents,
        lowercase=True,
    )
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
    )
    tok.decoder = decoders.WordPiece(prefix="##", cleanup=True)
    return tok, vocab

def main():
    dump_bpe_golden()
    tok, vocab = build_tokenizer(strip_accents=True)

    corpus = [
        # ASCII & English
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "It's, don't, won't, they're, we'll, I'd, I'm, isn't, aren't.",
        "Numbers: 1234567890, 3.1415926535, 1,000,000, 0xDEADBEEF, 192.168.1.1.",
        "Punctuation: !@#$%^&*()_+~`|}{[]:;?><,./-=",
        "Upper and lower: ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstuvwxyz.",
        "Repeated letters: aaaaaaaaaaa bbbbbbb ccccccc.",
        # Accents
        "café, résumé, naïve, über, façade, piñata.",
        # CJK
        "你好，世界！这是一个基于 Rust 和 Vulkan 的高效语言模型推理引擎。",
        "深度求索与阿里巴巴开源了高性能模型，支持长文本理解与复杂逻辑推理。",
        "こんにちは、世界！これは日本語のテスト文章です。",
        "混合中英文标点：Hello 世界！Are you okay？测试完成。",
        # Subwords
        "unaffable",
        "prefilling",
        "tokenization",
        # Out-of-vocabulary
        "some unknownwordhere in sentence",
        "qwertyuiopasdfghjklzxcvbnmxyz123",
        # Long words exceeding max_input_chars_per_word (100)
        "a" * 105,
        "supercalifragilisticexpialidocious" * 4,
    ]

    golden_records = []
    for text in corpus:
        enc_special = tok.encode(text, add_special_tokens=True)
        enc_plain = tok.encode(text, add_special_tokens=False)
        dec = tok.decode(enc_special.ids, skip_special_tokens=True)
        dec_no_skip = tok.decode(enc_special.ids, skip_special_tokens=False)

        golden_records.append({
            "text": text,
            "tokens_special": enc_special.tokens,
            "ids_special": enc_special.ids,
            "tokens_plain": enc_plain.tokens,
            "ids_plain": enc_plain.ids,
            "decoded": dec,
            "decoded_no_skip": dec_no_skip,
        })

    out_data = {
        "vocab": vocab,
        "records": golden_records,
    }

    out_path = Path("crates/flm-tokenizer/tests/corpus_wordpiece_golden.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_data, f, ensure_ascii=False, indent=2)

    print(f"Generated {len(golden_records)} WordPiece golden records at {out_path}!")

if __name__ == "__main__":
    main()
