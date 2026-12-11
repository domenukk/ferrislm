// verification-level: V5
//! `StreamingMarkdown`: property test across random split points plus targeted cases.
#![cfg(test)]

use std::num::NonZeroUsize;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_markdown::{MdBlock, StreamingMarkdown, parse};

const SPLIT_SEED: u64 = 0x57EA_A11E_D000_0001;
const RANDOM_SPLIT_ROUNDS: usize = 40;
const MAX_DELTA_CHARS: usize = 7;

/// A corpus exercising every construct the streamer must keep intact across deltas.
const CORPUS: &[&str] = &[
    "# Title\n\nIntro paragraph with *em* and `code`.\n\n```rust\nfn main() {\n\n    println!(\"hi\");\n}\n```\n\nAfter code.\n",
    "- one\n- two\n  - nested\n\n- loose\n\n  continuation\n\nTail paragraph\n\n1. first\n\n2. second\n\n---\n\nEnd\n",
    "> quote line one\n> line two\n\n> separate quote\n\n| a | b |\n|:--|--:|\n| 1 | 2 |\n\n    indented code\n\n    still code\n\nplain\n",
    "text before fence\n\n~~~py\nprint(1)\n\n# blank inside\nprint(2)\n~~~\n\n```\nunterminated fence never closes\n\nstill code\n",
    "<pre>\nraw html\n\nstill raw\n</pre>\n\n<!-- comment\n\nstill comment -->\n\nafter html\n\n<div>\n\n</div>\n",
    "- [x] done task\n- [ ] open task\n\n\n\nmany blank lines above\n\n\n- another list\n\n  with para\n- and item\n\n\n\n2) ordered\n3) more\n",
    "Setext\n======\n\npara ending without newline",
    "\n\n\nleading blanks\n\n* star\n\n+ plus\n\n-\n\n1.\n\ntext\n",
    "Equation $x_1 + x_2 = y_1 * y_2$ and \\(a_i * b_i\\).\n\n$$\n\\begin{pmatrix}\n1 & 0 \\\\\n0 & 1\n\\end{pmatrix}\n$$\n\n+-------+   +-------+\n| Input |-->| Model |\n+-------+   +-------+\n\nAfter diagram.\n",
];

fn assert_stream_matches(full: &str, deltas: &[String]) {
    let mut stream = StreamingMarkdown::new();
    let mut seen = String::new();
    for delta in deltas {
        stream.push(delta);
        seen.push_str(delta);
        let committed = stream.committed().len();
        let expected_prefix = parse(&seen);
        assert!(
            committed <= expected_prefix.blocks.len(),
            "committed more blocks than the prefix parse has\nseen={seen:?}"
        );
        let expected_slice = expected_prefix.blocks.get(..committed).unwrap_or(&[]);
        assert_eq!(
            stream.committed(),
            expected_slice,
            "committed blocks diverge from a full parse of the text seen so far\nseen={seen:?}"
        );
    }
    assert_eq!(seen, full);
    assert_eq!(
        stream.finish(),
        parse(full),
        "finish() must equal parse(full)\ndeltas={deltas:?}"
    );
}

fn random_deltas(full: &str, rng: &mut RomuDuoJrRand) -> Vec<String> {
    let chars: Vec<char> = full.chars().collect();
    let max_delta = NonZeroUsize::MIN.saturating_add(MAX_DELTA_CHARS - 1);
    let mut deltas = Vec::new();
    let mut cursor = 0usize;
    while cursor < chars.len() {
        let take = (rng.below(max_delta) + 1).min(chars.len() - cursor);
        let slice = chars.get(cursor..cursor + take).unwrap_or(&[]);
        deltas.push(slice.iter().collect());
        cursor += take;
    }
    deltas
}

#[test]
fn finish_equals_full_parse_for_random_split_points() {
    let mut rng = RomuDuoJrRand::with_seed(SPLIT_SEED);
    for full in CORPUS {
        for _ in 0..RANDOM_SPLIT_ROUNDS {
            let deltas = random_deltas(full, &mut rng);
            assert_stream_matches(full, &deltas);
        }
    }
}

#[test]
fn finish_equals_full_parse_for_every_single_split_point() {
    for full in CORPUS {
        let boundaries: Vec<usize> = full.char_indices().map(|(index, _)| index).collect();
        for split in boundaries {
            let (head, tail) = full.split_at(split);
            assert_stream_matches(full, &[head.to_owned(), tail.to_owned()]);
        }
    }
}

#[test]
fn per_character_and_whole_message_deltas_agree() {
    for full in CORPUS {
        let per_char: Vec<String> = full.chars().map(String::from).collect();
        assert_stream_matches(full, &per_char);
        assert_stream_matches(full, &[(*full).to_owned()]);
    }
}

#[test]
fn fence_split_across_deltas_is_never_committed_early() {
    let mut stream = StreamingMarkdown::new();
    stream.push("Intro\n\n``");
    assert_eq!(stream.committed().len(), 1, "intro paragraph is stable");
    stream.push("`rust\nfn a() {}\n\n");
    assert_eq!(
        stream.committed().len(),
        1,
        "blank line inside the fence is not a boundary"
    );
    stream.push("fn b() {}\n``");
    assert_eq!(stream.committed().len(), 1);
    stream.push("`\n\nOutro");
    assert_eq!(stream.committed().len(), 2, "closed fence commits");
    assert!(matches!(stream.committed()[1], MdBlock::CodeBlock { .. }));
    let tail = stream.tail();
    assert_eq!(tail.blocks.len(), 1);
    assert!(matches!(tail.blocks[0], MdBlock::Paragraph { .. }));
    assert_eq!(stream.pending_text(), "Outro");
    assert_eq!(
        stream.finish(),
        parse("Intro\n\n```rust\nfn a() {}\n\nfn b() {}\n```\n\nOutro")
    );
}

#[test]
fn committed_blocks_are_stable_under_further_pushes() {
    let mut stream = StreamingMarkdown::new();
    stream.push("first\n\nsecond\n\nthird");
    let snapshot = stream.committed().to_vec();
    assert_eq!(snapshot.len(), 2);
    stream.push(" continues\n\n- list\n\n- more");
    assert_eq!(&stream.committed()[..2], &snapshot[..]);
    assert_eq!(stream.committed().len(), 3);
    stream.push("\n\nend");
    assert_eq!(stream.committed().len(), 4);
    assert!(matches!(stream.committed()[3], MdBlock::List { items: ref i, .. } if i.len() == 2));
}

#[test]
fn empty_pushes_and_empty_finish() {
    let mut stream = StreamingMarkdown::new();
    stream.push("");
    assert_eq!(stream.committed().len(), 0);
    assert!(stream.tail().is_empty());
    assert!(stream.finish().is_empty());
}
