//! Cheap, process-local identity of a [`Template`]'s inputs and memoized fragment headers.
//!
//! Compiling the same shader twice should cost a hash-map probe, not a re-expansion. Runtime
//! callers therefore key their kernel caches on [`TemplateKey`] *before* expanding: the key
//! hashes `'static` text (everything the generated `Params::template` embeds with
//! `include_str!`) by address and length, and only owned, run-time text by content, so it is
//! `O(number of includes)` regardless of how much WGSL the template pulls in.
//!
//! The key is valid within one process only. Two templates with equal keys expand to the same
//! shader; two keys that differ may still expand to the same shader (for example the same text
//! held once borrowed and once owned), which costs a cache miss, never a wrong result.

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap},
    hash::{DefaultHasher, Hash, Hasher},
    sync::{Arc, Mutex, OnceLock, PoisonError},
};

use crate::{
    header::{Header, include_stem},
    param::ScalarValue,
    template::Template,
};

/// Process-local identity of a template's source, includes, bindings and precompiled point.
///
/// Two templates with equal keys expand to the same shader (up to a 64-bit hash collision).
/// Two keys that differ may still expand to the same shader, for example the same text held
/// once borrowed and once owned; that costs a cache miss, never a wrong result. `'static`
/// text is hashed by address, so a key is only meaningful within one process.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TemplateKey(u64);

impl TemplateKey {
    /// The raw 64-bit identity, for callers that fold it into a larger key.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// How a template text participates in a [`TemplateKey`].
#[derive(Clone, Copy)]
enum TextIdentity<'a> {
    /// `'static` text (e.g. `include_str!`), hashed by address and length.
    Static(&'static str),
    /// Run-time text, hashed by content.
    Owned(&'a str),
}

impl<'a> From<&'a Cow<'static, str>> for TextIdentity<'a> {
    fn from(text: &'a Cow<'static, str>) -> Self {
        match text {
            Cow::Borrowed(s) => Self::Static(s),
            Cow::Owned(s) => Self::Owned(s),
        }
    }
}

/// Hashes borrowed `'static` text by identity and owned text by content.
fn hash_text(text: TextIdentity<'_>, state: &mut impl Hasher) {
    match text {
        TextIdentity::Static(s) => {
            0u8.hash(state);
            s.as_ptr().hash(state);
            s.len().hash(state);
        }
        TextIdentity::Owned(s) => {
            1u8.hash(state);
            s.hash(state);
        }
    }
}

fn hash_scalar(value: ScalarValue, state: &mut impl Hasher) {
    match value {
        ScalarValue::U32(v) => (0u8, v).hash(state),
        ScalarValue::I32(v) => (1u8, v).hash(state),
        ScalarValue::F32(v) => (2u8, v.to_bits()).hash(state),
        ScalarValue::Bool(v) => (3u8, v).hash(state),
        ScalarValue::F16(v) => (4u8, v.to_bits()).hash(state),
    }
}

impl Template {
    /// Returns this template's [`TemplateKey`] without expanding it.
    ///
    /// ```rust
    /// use wgsl_tmpl::Template;
    ///
    /// const SRC: &str = "/*! ---\nname: k\ndescription: d\n--- */\nfn f() {}\n";
    /// let a = Template::new(SRC).define_u32("N", 4);
    /// let b = Template::new(SRC).define_u32("N", 4);
    /// let c = Template::new(SRC).define_u32("N", 8);
    /// assert_eq!(a.key(), b.key());
    /// assert_ne!(a.key(), c.key());
    /// ```
    #[must_use]
    pub fn key(&self) -> TemplateKey {
        let mut state = DefaultHasher::new();
        hash_text(self.source_text().into(), &mut state);
        let includes = self.include_texts();
        includes.len().hash(&mut state);
        for (name, source) in includes {
            hash_text(name.into(), &mut state);
            hash_text(source.into(), &mut state);
        }
        let arguments = self.argument_bindings();
        arguments.types.len().hash(&mut state);
        for (name, ty) in &arguments.types {
            name.hash(&mut state);
            ty.hash(&mut state);
        }
        arguments.struct_types.len().hash(&mut state);
        for (name, st) in &arguments.struct_types {
            name.hash(&mut state);
            st.hash(&mut state);
        }
        arguments.enums.len().hash(&mut state);
        for (name, var) in &arguments.enums {
            name.hash(&mut state);
            var.hash(&mut state);
        }
        arguments.values.len().hash(&mut state);
        for (name, value) in &arguments.values {
            name.hash(&mut state);
            hash_scalar(*value, &mut state);
        }
        self.default_dialect().hash(&mut state);
        match self.precompiled_point() {
            Some(point) => {
                1u8.hash(&mut state);
                point.vulkan_source.as_ptr().hash(&mut state);
                point.vulkan_source.len().hash(&mut state);
                point.webgpu_source.as_ptr().hash(&mut state);
                point.webgpu_source.len().hash(&mut state);
                if let Some(wesl) = point.wesl_source {
                    1u8.hash(&mut state);
                    wesl.as_ptr().hash(&mut state);
                    wesl.len().hash(&mut state);
                } else {
                    0u8.hash(&mut state);
                }
                if let Some(msl) = point.msl_source {
                    1u8.hash(&mut state);
                    msl.as_ptr().hash(&mut state);
                    msl.len().hash(&mut state);
                } else {
                    0u8.hash(&mut state);
                }
                if let Some(glsl) = point.glsl_source {
                    1u8.hash(&mut state);
                    glsl.as_ptr().hash(&mut state);
                    glsl.len().hash(&mut state);
                } else {
                    0u8.hash(&mut state);
                }
                point.has_push_constants.hash(&mut state);
            }
            None => 0u8.hash(&mut state),
        }
        TemplateKey(state.finish())
    }
}

/// Upper bound on memoized include DAGs; generated crates register one set per shader
/// directory, so this bound only ever evicts ad-hoc run-time template sets.
const MAX_MEMOIZED_INCLUDE_SETS: usize = 64;

type HeaderMap = BTreeMap<String, Header>;

/// Memoized include-DAG entry holding both parsed fragment headers and direct `//!include`
/// dependency edges (`stem -> direct included stems`) for one include set.
#[derive(Debug)]
pub(crate) struct MemoizedIncludeDag {
    /// Parsed headers keyed by fragment stem.
    pub(crate) headers: Arc<HeaderMap>,
    /// Direct `//!include` targets per fragment stem (comment-stripped).
    pub(crate) edges: Arc<BTreeMap<String, Vec<String>>>,
}

fn header_memo() -> &'static Mutex<HashMap<u64, MemoizedIncludeDag>> {
    static MEMO: OnceLock<Mutex<HashMap<u64, MemoizedIncludeDag>>> = OnceLock::new();
    MEMO.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Extracts every direct `//!include` stem referenced outside block comments starting at
/// zero-based line `body_start_line` (typically [`Header::end_line`]).
pub(crate) fn extract_direct_includes_from_body(
    source: &str,
    body_start_line: usize,
) -> Vec<String> {
    let mut out = Vec::new();
    let mut comments = crate::comment::CommentState::new();
    for line in source.lines().skip(body_start_line) {
        if !comments.in_block_comment()
            && let Some(Ok(crate::directive::Directive::Include { target, .. })) =
                crate::directive::Directive::parse(line)
        {
            let stem = include_stem(target).to_owned();
            if !out.contains(&stem) {
                out.push(stem);
            }
        }
        comments.advance(line);
    }
    out
}

/// Parses every include's header using a bounded fixed-point retry pass so forward
/// `<stem>.<Type>` domain references succeed regardless of alphabetical stem order,
/// and builds the include-DAG adjacency map.
fn build_include_dag(
    includes: &BTreeMap<Cow<'static, str>, Cow<'static, str>>,
) -> MemoizedIncludeDag {
    let mut known = BTreeMap::new();
    let mut pending: Vec<(&str, &str)> = includes
        .iter()
        .map(|(name, source)| (name.as_ref(), source.as_ref()))
        .collect();

    while !pending.is_empty() {
        let mut next_pending = Vec::new();
        let mut last_errors = Vec::new();
        let mut progressed = false;

        for (name, source) in pending {
            let stem = include_stem(name);
            match Header::parse_with_known(name, source, &known) {
                Ok(hdr) => {
                    known.insert(stem.to_owned(), hdr);
                    progressed = true;
                }
                Err(err) => {
                    next_pending.push((name, source));
                    last_errors.push((name, err));
                }
            }
        }

        if !progressed {
            for (name, err) in last_errors {
                tracing::trace!(
                    error = %err,
                    include = %name,
                    "failed parsing header for include"
                );
            }
            break;
        }
        pending = next_pending;
    }

    let mut edges: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (name, source) in includes {
        let stem = include_stem(name.as_ref());
        let body_start = known.get(stem).map_or_else(
            || crate::header::frontmatter_end_line(source.as_ref()),
            |hdr| hdr.end_line,
        );
        edges.insert(
            stem.to_owned(),
            extract_direct_includes_from_body(source.as_ref(), body_start),
        );
    }

    MemoizedIncludeDag {
        headers: Arc::new(known),
        edges: Arc::new(edges),
    }
}

/// Computes a deterministic memoization key for an include set: pointer/length identity when
/// all entries are `'static`, or exact raw source bytes when owned (preserving `/*! --- */`
/// frontmatter and `//!` directives that [`crate::source_fingerprint`] intentionally strips).
fn include_set_memo_id(includes: &BTreeMap<Cow<'static, str>, Cow<'static, str>>) -> u64 {
    let all_static = includes
        .iter()
        .all(|(name, source)| matches!((name, source), (Cow::Borrowed(_), Cow::Borrowed(_))));
    let mut state = DefaultHasher::new();
    all_static.hash(&mut state);
    includes.len().hash(&mut state);
    for (name, source) in includes {
        if all_static {
            hash_text(name.into(), &mut state);
            hash_text(source.into(), &mut state);
        } else {
            name.as_ref().hash(&mut state);
            source.as_ref().hash(&mut state);
        }
    }
    state.finish()
}

/// Returns the parsed headers of `includes`, memoized via the include-DAG cache across
/// both `'static` fragment sets and content-fingerprinted owned sets.
pub(crate) fn include_headers(
    includes: &BTreeMap<Cow<'static, str>, Cow<'static, str>>,
) -> Arc<HeaderMap> {
    let id = include_set_memo_id(includes);
    if let Some(hit) = header_memo()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&id)
    {
        return Arc::clone(&hit.headers);
    }
    let dag = build_include_dag(includes);
    let headers = Arc::clone(&dag.headers);
    let mut memo = header_memo().lock().unwrap_or_else(PoisonError::into_inner);
    if memo.len() >= MAX_MEMOIZED_INCLUDE_SETS {
        memo.clear();
    }
    let entry = memo.entry(id).or_insert(dag);
    let _edge_count = entry.edges.len();
    drop(memo);
    headers
}

/// Returns the memoized direct include-DAG adjacency list (`stem -> included stems`)
/// for `includes`.
#[must_use]
pub fn include_dag_edges(
    includes: &BTreeMap<Cow<'static, str>, Cow<'static, str>>,
) -> Arc<BTreeMap<String, Vec<String>>> {
    let id = include_set_memo_id(includes);
    if let Some(hit) = header_memo()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&id)
    {
        return Arc::clone(&hit.edges);
    }
    let dag = build_include_dag(includes);
    let edges = Arc::clone(&dag.edges);
    let mut memo = header_memo().lock().unwrap_or_else(PoisonError::into_inner);
    if memo.len() >= MAX_MEMOIZED_INCLUDE_SETS {
        memo.clear();
    }
    memo.entry(id).or_insert(dag);
    drop(memo);
    edges
}
