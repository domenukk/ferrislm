//! Names of speculative-decoding methods whose files hold a draft head, not a standalone model.
//!
//! Repository search and GGUF file selection both read these lists.

/// Draft methods published in numbered generations (`dflash2`, `dspine2`), matched as prefixes.
pub(crate) const DRAFT_METHOD_PREFIXES: &[&str] = &["dflash", "dspark", "dspine"];
/// Draft methods matched as whole words.
pub(crate) const DRAFT_METHOD_NAMES: &[&str] = &["eagle3"];

/// Returns `true` when one delimited lowercase word of a file name or path names a draft method.
pub(crate) fn is_draft_method_token(lower_token: &str) -> bool {
    DRAFT_METHOD_NAMES.contains(&lower_token)
        || DRAFT_METHOD_PREFIXES
            .iter()
            .any(|prefix| lower_token.starts_with(prefix))
}
