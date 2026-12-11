#![forbid(unsafe_code)]
//! In-process coverage-guided `LibAFL` (`HitcountsMapObserver<StdMapObserver>` + `MaxMapFeedback`)
//! fuzz harness for `flm_markdown::linkify_blocks` (`L94.D.1`, `L182.A`).
//!
//! Verifies UTF-8 boundary safety (zero panics on arbitrary multi-byte UTF-8 inputs),
//! idempotency (`linkify(linkify(ast)) == linkify(ast)`), and structural preservation of
//! existing Markdown links and images.

use flm_markdown::{
    LinkifierConfig, MdBlock, MdInline, WorkspaceFileSet, linkify_blocks, parse_raw,
};
use libafl::{executors::ExitKind, inputs::BytesInput};

use crate::coverage::{
    CorpusGrowthReport, CoverageRecorder, acquire_non_inproc_test_guard,
    run_coverage_guided_bytes_campaign,
};

/// Summary report of a `linkify_blocks` fuzzing campaign (`L94.D.1`, `L182.A`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkifierFuzzReport {
    /// Total adversarial inputs evaluated across `LibAFL` mutational stages.
    pub inputs_evaluated: usize,
    /// Number of idempotency checks verified (`linkify(linkify(ast)) == linkify(ast)`).
    pub idempotency_verified: usize,
    /// Number of existing Markdown link/image trees verified unchanged.
    pub links_preserved_verified: usize,
}

fn extract_links_and_images(
    blocks: &[MdBlock],
    out: &mut Vec<MdInline>,
    cov: Option<&CoverageRecorder>,
) {
    for block in blocks {
        match block {
            MdBlock::Paragraph { inlines } => {
                if let Some(rec) = cov {
                    rec.record_branch(1, 0);
                }
                extract_inlines(inlines, out, cov);
            }
            MdBlock::Heading { inlines, .. } => {
                if let Some(rec) = cov {
                    rec.record_branch(1, 1);
                }
                extract_inlines(inlines, out, cov);
            }
            MdBlock::BlockQuote { blocks: nested } => {
                if let Some(rec) = cov {
                    rec.record_branch(1, 2);
                }
                extract_links_and_images(nested, out, cov);
            }
            MdBlock::List { items, .. } => {
                if let Some(rec) = cov {
                    rec.record_branch(1, 3);
                }
                for item in items {
                    extract_links_and_images(&item.blocks, out, cov);
                }
            }
            MdBlock::Table { header, rows, .. } => {
                if let Some(rec) = cov {
                    rec.record_branch(1, 4);
                }
                for cell in header {
                    extract_inlines(cell, out, cov);
                }
                for row in rows {
                    for cell in row {
                        extract_inlines(cell, out, cov);
                    }
                }
            }
            MdBlock::CodeBlock { .. } => {
                if let Some(rec) = cov {
                    rec.record_branch(1, 5);
                }
            }
            MdBlock::Math { .. } | MdBlock::ThematicBreak | MdBlock::Html { .. } => {
                if let Some(rec) = cov {
                    rec.record_branch(1, 6);
                }
            }
        }
    }
}

fn extract_inlines(inlines: &[MdInline], out: &mut Vec<MdInline>, cov: Option<&CoverageRecorder>) {
    for inline in inlines {
        match inline {
            MdInline::Link { .. } => {
                if let Some(rec) = cov {
                    rec.record_branch(2, 0);
                }
                out.push(inline.clone());
            }
            MdInline::Image { .. } => {
                if let Some(rec) = cov {
                    rec.record_branch(2, 1);
                }
                out.push(inline.clone());
            }
            MdInline::Emphasis(children)
            | MdInline::Strong(children)
            | MdInline::Strikethrough(children) => {
                if let Some(rec) = cov {
                    rec.record_branch(2, 2);
                }
                extract_inlines(children, out, cov);
            }
            MdInline::ResourceLink { .. } => {
                if let Some(rec) = cov {
                    rec.record_branch(2, 3);
                }
            }
            MdInline::Code(_) => {
                if let Some(rec) = cov {
                    rec.record_branch(2, 4);
                }
            }
            MdInline::Text(_)
            | MdInline::Math { .. }
            | MdInline::SoftBreak
            | MdInline::HardBreak
            | MdInline::TaskMarker(_) => {}
        }
    }
}

/// Runs the coverage-guided in-process `LibAFL` fuzz campaign for `flm_markdown::linkify_blocks`
/// and returns both [`LinkifierFuzzReport`] and [`CorpusGrowthReport`] (`L94.D.1`, `L182.A`).
///
/// # Errors
/// Returns an error if the `LibAFL` executor fails to initialize or run.
///
/// # Panics
/// Panics if linkifier idempotency, link preservation, or coverage growth invariants fail.
pub fn run_libafl_linkifier_fuzzer_with_growth(
    seed: u64,
    iterations: usize,
) -> Result<(LinkifierFuzzReport, CorpusGrowthReport), Box<dyn std::error::Error>> {
    let ws = WorkspaceFileSet::from_paths(["crates/flm-agent/src/lib.rs", "file.rs", "a.py"])
        .with_workspace_root("/workspace");
    let cfg = LinkifierConfig::new().with_workspace_files(ws);
    let mut evaluated = 0usize;

    let growth = run_coverage_guided_bytes_campaign(
        seed,
        vec![BytesInput::new(b"plain text seed".to_vec())],
        iterations.max(16),
        |input: &BytesInput, cov: &CoverageRecorder| {
            let bytes = input.as_ref();
            let lossy = String::from_utf8_lossy(bytes);
            let selector = (match bytes.first() {
                Some(&val) => val,
                None => 0,
            }) % 4;
            cov.record_branch(3, usize::from(selector));
            let suffix = match selector {
                0 => "",
                1 => " crates/flm-agent/src/lib.rs:42:10 [keep](https://example.com) 🦀",
                2 => " https://en.wikipedia.org/wiki/Rust_(programming_language)!) #b_12 #call_3",
                _ => "\n> quote a.py:7\n- item `code` file.rs:1",
            };
            let markdown = format!("{lossy}{suffix}");
            let raw_doc = parse_raw(&markdown);
            cov.record_value_bucket(
                4,
                match u64::try_from(raw_doc.blocks.len()).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                },
            );
            let mut before_links = Vec::new();
            extract_links_and_images(&raw_doc.blocks, &mut before_links, Some(cov));

            let mut once = raw_doc.blocks;
            linkify_blocks(&mut once, &cfg);
            let mut probe = Vec::new();
            extract_links_and_images(&once, &mut probe, Some(cov));

            let mut twice = once.clone();
            linkify_blocks(&mut twice, &cfg);
            assert_eq!(twice, once);

            let mut after_links = Vec::new();
            extract_links_and_images(&once, &mut after_links, None);
            assert_eq!(after_links, before_links);
            cov.record_value_bucket(
                5,
                match u64::try_from(after_links.len()).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                },
            );

            evaluated = evaluated.saturating_add(1);
            ExitKind::Ok
        },
    )?;

    {
        let _assert_guard = acquire_non_inproc_test_guard();
        assert!(growth.nonzero_map_edges > 0);
        if iterations >= 16 {
            assert!(
                growth.corpus_grew(),
                "linkifier_fuzz must grow corpus under MaxMapFeedback: {growth:?}"
            );
        }
    }

    Ok((
        LinkifierFuzzReport {
            inputs_evaluated: evaluated,
            idempotency_verified: evaluated,
            links_preserved_verified: evaluated,
        },
        growth,
    ))
}

/// Runs the in-process coverage-guided `LibAFL` fuzz campaign for `flm_markdown::linkify_blocks` (`L94.D.1`, `L182.A`).
///
/// # Errors
/// Returns an error if the `LibAFL` executor fails to initialize or run.
///
/// # Panics
/// Panics if linkifier idempotency, link preservation, or coverage growth invariants fail.
pub fn run_libafl_linkifier_fuzzer(
    seed: u64,
    iterations: usize,
) -> Result<LinkifierFuzzReport, Box<dyn std::error::Error>> {
    run_libafl_linkifier_fuzzer_with_growth(seed, iterations).map(|(report, _)| report)
}
