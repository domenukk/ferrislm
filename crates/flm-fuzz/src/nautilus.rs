#![forbid(unsafe_code)]
//! `LibAFL Nautilus` context-free grammar derivation, [`Input`], [`Generator`], and [`Mutator`]s.
//!
//! Provides `NautilusContext`, `NautilusInput`, `NautilusGenerator`, `NautilusRandomMutator`,
//! `NautilusRecursionMutator`, `NautilusSpliceMutator`, and feedback-driven
//! [`NautilusGrammarMutator`] (`L110.O.2`, `L182.A`).

use std::{borrow::Cow, collections::BTreeMap, sync::Arc};

use libafl::{
    corpus::{Corpus, CorpusId, InMemoryCorpus},
    executors::ExitKind,
    generators::Generator,
    inputs::{BytesInput, Input},
    mutators::{HavocScheduledMutator, MutationResult, Mutator},
    state::{HasCorpus, HasRand, StdState},
};
use libafl_bolts::{
    HasLen, Named, generic_hash_std,
    rands::{Rand, StdRand},
    tuples::tuple_list,
};
use serde::{Deserialize, Serialize};

/// Maximum number of coverage-winning derivation trees retained in [`NautilusGrammarMutator`]'s splice bank.
const MAX_DONOR_TREE_POOL: usize = 64;

/// Initial number of diverse seed derivation trees generated for a [`NautilusGrammarMutator`].
const INITIAL_DONOR_TREES: usize = 6;

use crate::coverage::{
    CorpusGrowthReport, CoverageRecorder, DEFAULT_COVERAGE_MAP_SIZE,
    run_coverage_guided_custom_campaign,
};

/// Extra recursion slack above `max_depth` before forcing a terminal leaf for mutually recursive rules.
const HARD_DEPTH_SLACK: usize = 8;

/// Hard upper bound on derivation tree node count during recursive pumping / splicing to prevent
/// exponential blowup or unbounded memory growth.
pub const MAX_NAUTILUS_TREE_NODES: usize = 256;

/// Symbol in a [`NautilusContext`] production rule.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NautilusSymbol {
    /// Literal terminal text/bytes.
    Terminal(String),
    /// Reference to a non-terminal rule name.
    NonTerminal(String),
}

/// Derivation tree node inside a [`NautilusInput`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NautilusNode {
    /// Non-terminal symbol name at this node.
    pub non_terminal: String,
    /// Chosen production rule index.
    pub rule_idx: usize,
    /// Child derivation nodes or rendered terminal chunks.
    pub children: Vec<NautilusChild>,
}

impl NautilusNode {
    /// Count total non-terminal subtree nodes rooted at `self` (inclusive).
    #[must_use]
    pub fn node_count(&self) -> usize {
        let mut total = 1usize;
        for child in &self.children {
            if let NautilusChild::Subtree(sub) = child {
                total = total.saturating_add(sub.node_count());
            }
        }
        total
    }
}

/// Child element of a [`NautilusNode`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NautilusChild {
    /// Literal terminal string.
    Leaf(String),
    /// Nested non-terminal subtree.
    Subtree(NautilusNode),
}

/// Context-free grammar derivation tree input implementing `LibAFL`'s [`Input`] trait (`L182.A`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NautilusInput {
    /// Root derivation node.
    pub root: NautilusNode,
}

impl NautilusInput {
    /// Unparse the derivation tree into its concrete UTF-8 string representation.
    #[must_use]
    pub fn unparse(&self) -> String {
        let mut out = String::new();
        Self::unparse_node(&self.root, &mut out);
        out
    }

    /// Unparse the derivation tree into raw UTF-8 bytes.
    #[must_use]
    pub fn unparse_bytes(&self) -> Vec<u8> {
        self.unparse().into_bytes()
    }

    /// Return the total number of non-terminal nodes in this derivation tree.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.root.node_count()
    }

    fn unparse_node(node: &NautilusNode, out: &mut String) {
        for child in &node.children {
            match child {
                NautilusChild::Leaf(s) => out.push_str(s),
                NautilusChild::Subtree(sub) => Self::unparse_node(sub, out),
            }
        }
    }
}

impl HasLen for NautilusInput {
    fn len(&self) -> usize {
        self.node_count()
    }
}

impl Input for NautilusInput {
    fn generate_name(&self, id: Option<CorpusId>) -> String {
        let digest = generic_hash_std(self);
        match id {
            Some(cid) => format!("nautilus_{cid}_{digest:016x}"),
            None => format!("nautilus_{digest:016x}"),
        }
    }
}

/// Context-free grammar definition for `LibAFL Nautilus` (`L110.O.2`, `L182.A`).
#[derive(Debug, Clone, Default)]
pub struct NautilusContext {
    rules: BTreeMap<String, Vec<Vec<NautilusSymbol>>>,
    max_depth: usize,
}

impl NautilusContext {
    /// Create a new `NautilusContext` with a bounded derivation depth (`>= 2`).
    #[must_use]
    pub fn new(max_depth: usize) -> Self {
        Self {
            rules: BTreeMap::new(),
            max_depth: max_depth.max(2),
        }
    }

    /// Return the configured maximum derivation depth.
    #[must_use]
    pub const fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// Register a context-free grammar production rule `nt -> rhs`.
    pub fn add_rule(&mut self, non_terminal: &str, rhs: Vec<NautilusSymbol>) {
        self.rules
            .entry(non_terminal.to_owned())
            .or_default()
            .push(rhs);
    }

    /// Convenience helper registering multiple terminal-only productions `nt -> lit` for each literal.
    pub fn add_terminal_rules(&mut self, non_terminal: &str, literals: &[&str]) {
        for &lit in literals {
            self.add_rule(non_terminal, vec![NautilusSymbol::Terminal(lit.to_owned())]);
        }
    }

    /// Return the number of distinct non-terminals registered in this grammar.
    #[must_use]
    pub fn non_terminal_count(&self) -> usize {
        self.rules.len()
    }

    /// Generate a minimal base derivation tree (always preferring non-recursive rules first)
    /// suitable for seeding a coverage-guided campaign.
    #[must_use]
    pub fn generate_minimal(&self, start_nt: &str) -> NautilusInput {
        let mut rng = StdRand::with_seed(0);
        let root = self.expand_nt(start_nt, self.max_depth, &mut rng);
        NautilusInput { root }
    }

    /// Generate a derivation tree starting at `start_nt` using `rng`.
    #[must_use]
    pub fn generate<R: Rand>(&self, start_nt: &str, rng: &mut R) -> NautilusInput {
        let root = self.expand_nt(start_nt, 0, rng);
        NautilusInput { root }
    }

    pub(crate) fn expand_nt<R: Rand>(&self, nt: &str, depth: usize, rng: &mut R) -> NautilusNode {
        if depth >= self.max_depth.saturating_add(HARD_DEPTH_SLACK) {
            return NautilusNode {
                non_terminal: nt.to_owned(),
                rule_idx: 0,
                children: vec![NautilusChild::Leaf(String::new())],
            };
        }
        let Some(productions) = self.rules.get(nt) else {
            return NautilusNode {
                non_terminal: nt.to_owned(),
                rule_idx: 0,
                children: vec![NautilusChild::Leaf(String::new())],
            };
        };
        let rule_idx = if depth >= self.max_depth {
            match productions
                .iter()
                .position(|rhs| {
                    !rhs.iter()
                        .any(|s| matches!(s, NautilusSymbol::NonTerminal(n) if n == nt))
                })
                .or_else(|| {
                    productions.iter().position(|rhs| {
                        rhs.iter().all(|s| matches!(s, NautilusSymbol::Terminal(_)))
                    })
                })
                .as_ref()
            {
                Some(&val) => val,
                None => 0,
            }
        } else {
            let [b0, b1, ..] = rng.next().to_le_bytes();
            usize::from(u16::from_le_bytes([b0, b1])) % productions.len()
        };
        let Some(rhs) = productions.get(rule_idx) else {
            return NautilusNode {
                non_terminal: nt.to_owned(),
                rule_idx: 0,
                children: vec![NautilusChild::Leaf(String::new())],
            };
        };
        let mut children = Vec::with_capacity(rhs.len());
        for sym in rhs {
            match sym {
                NautilusSymbol::Terminal(lit) => children.push(NautilusChild::Leaf(lit.clone())),
                NautilusSymbol::NonTerminal(sub_nt) => {
                    let sub = self.expand_nt(sub_nt, depth.saturating_add(1), rng);
                    children.push(NautilusChild::Subtree(sub));
                }
            }
        }
        NautilusNode {
            non_terminal: nt.to_owned(),
            rule_idx,
            children,
        }
    }
}

/// Real `LibAFL` [`Generator`] producing [`NautilusInput`] derivation trees from a [`NautilusContext`].
#[derive(Debug, Clone)]
pub struct NautilusGenerator {
    ctx: Arc<NautilusContext>,
    start_nt: String,
}

impl NautilusGenerator {
    /// Construct a [`NautilusGenerator`] over `ctx` rooted at `start_nt`.
    #[must_use]
    pub fn new(ctx: Arc<NautilusContext>, start_nt: impl Into<String>) -> Self {
        Self {
            ctx,
            start_nt: start_nt.into(),
        }
    }
}

impl<S> Generator<NautilusInput, S> for NautilusGenerator
where
    S: HasRand,
{
    fn generate(&mut self, state: &mut S) -> Result<NautilusInput, libafl::Error> {
        Ok(self.ctx.generate(&self.start_nt, state.rand_mut()))
    }
}

fn collect_node_depths(node: &NautilusNode, depth: usize, out: &mut Vec<usize>) {
    out.push(depth);
    for child in &node.children {
        if let NautilusChild::Subtree(sub) = child {
            collect_node_depths(sub, depth.saturating_add(1), out);
        }
    }
}

fn replace_nth_node<R: Rand>(
    ctx: &NautilusContext,
    node: &mut NautilusNode,
    depth: usize,
    cur_idx: &mut usize,
    target_idx: usize,
    rng: &mut R,
) -> bool {
    if *cur_idx == target_idx {
        *node = ctx.expand_nt(&node.non_terminal, depth, rng);
        return true;
    }
    *cur_idx = cur_idx.saturating_add(1);
    for child in &mut node.children {
        if let NautilusChild::Subtree(sub) = child
            && replace_nth_node(ctx, sub, depth.saturating_add(1), cur_idx, target_idx, rng)
        {
            return true;
        }
    }
    false
}

/// `LibAFL Nautilus` subtree replacement mutator implementing `libafl::mutators::Mutator<NautilusInput, S>`.
#[derive(Debug, Clone, Default)]
pub struct NautilusRandomMutator {
    ctx: Option<Arc<NautilusContext>>,
}

impl NautilusRandomMutator {
    /// Construct a [`NautilusRandomMutator`] bound to `ctx` for `LibAFL` mutational stages.
    #[must_use]
    pub const fn new(ctx: Arc<NautilusContext>) -> Self {
        Self { ctx: Some(ctx) }
    }

    /// Standalone helper replacing a uniformly selected subtree in `input` using `ctx` and `rng`.
    pub fn mutate_with_context<R: Rand>(
        ctx: &NautilusContext,
        input: &mut NautilusInput,
        rng: &mut R,
    ) {
        let mut depths = Vec::new();
        collect_node_depths(&input.root, 0, &mut depths);
        if depths.is_empty() {
            return;
        }
        let pick = if depths.len() > 1 && (rng.next() & 3) != 0 {
            1 + ((match usize::try_from(rng.next()).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) % (depths.len() - 1))
        } else {
            (match usize::try_from(rng.next()).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) % depths.len()
        };
        let mut cursor = 0usize;
        let _replaced = replace_nth_node(ctx, &mut input.root, 0, &mut cursor, pick, rng);
    }
}

impl Named for NautilusRandomMutator {
    fn name(&self) -> &Cow<'static, str> {
        static NAME: Cow<'static, str> = Cow::Borrowed("NautilusRandomMutator");
        &NAME
    }
}

impl<S> Mutator<NautilusInput, S> for NautilusRandomMutator
where
    S: HasRand,
{
    fn mutate(
        &mut self,
        state: &mut S,
        input: &mut NautilusInput,
    ) -> Result<MutationResult, libafl::Error> {
        let Some(ctx) = &self.ctx else {
            return Ok(MutationResult::Skipped);
        };
        Self::mutate_with_context(ctx, input, state.rand_mut());
        Ok(MutationResult::Mutated)
    }

    fn post_exec(
        &mut self,
        _state: &mut S,
        _new_corpus_id: Option<CorpusId>,
    ) -> Result<(), libafl::Error> {
        Ok(())
    }
}

fn collect_recursive_sites(
    ctx: &NautilusContext,
    node: &NautilusNode,
    depth: usize,
    cur_idx: &mut usize,
    candidates: &mut Vec<usize>,
) {
    let my_idx = *cur_idx;
    *cur_idx = cur_idx.saturating_add(1);
    if depth < ctx.max_depth()
        && let Some(prods) = ctx.rules.get(&node.non_terminal)
        && prods.iter().any(|rhs| {
            rhs.iter()
                .any(|s| matches!(s, NautilusSymbol::NonTerminal(n) if *n == node.non_terminal))
        })
    {
        candidates.push(my_idx);
    }
    for child in &node.children {
        if let NautilusChild::Subtree(sub) = child {
            collect_recursive_sites(ctx, sub, depth.saturating_add(1), cur_idx, candidates);
        }
    }
}

fn pump_recursive_at_index<R: Rand>(
    ctx: &NautilusContext,
    node: &mut NautilusNode,
    depth: usize,
    cur_idx: &mut usize,
    target_idx: usize,
    rng: &mut R,
) -> bool {
    if *cur_idx == target_idx {
        if let Some(prods) = ctx.rules.get(&node.non_terminal) {
            let rec_rules: Vec<(usize, &Vec<NautilusSymbol>)> = prods
                .iter()
                .enumerate()
                .filter(|(_, rhs)| {
                    rhs.iter().any(
                        |s| matches!(s, NautilusSymbol::NonTerminal(n) if *n == node.non_terminal),
                    )
                })
                .collect();
            if let Some(&(r_idx, rhs)) = rec_rules.get(
                (match usize::try_from(rng.next()).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }) % rec_rules.len().max(1),
            ) {
                let prev_clone = node.clone();
                let mut used_prev = false;
                let mut children = Vec::with_capacity(rhs.len());
                for sym in rhs {
                    match sym {
                        NautilusSymbol::Terminal(t) => {
                            children.push(NautilusChild::Leaf(t.clone()));
                        }
                        NautilusSymbol::NonTerminal(nt)
                            if *nt == node.non_terminal && !used_prev =>
                        {
                            used_prev = true;
                            children.push(NautilusChild::Subtree(prev_clone.clone()));
                        }
                        NautilusSymbol::NonTerminal(nt) => {
                            children.push(NautilusChild::Subtree(ctx.expand_nt(
                                nt,
                                depth.saturating_add(1),
                                rng,
                            )));
                        }
                    }
                }
                node.rule_idx = r_idx;
                node.children = children;
                return true;
            }
        }
        return false;
    }
    *cur_idx = cur_idx.saturating_add(1);
    for child in &mut node.children {
        if let NautilusChild::Subtree(sub) = child
            && pump_recursive_at_index(ctx, sub, depth.saturating_add(1), cur_idx, target_idx, rng)
        {
            return true;
        }
    }
    false
}

/// `LibAFL Nautilus` recursive production mutator implementing `libafl::mutators::Mutator<NautilusInput, S>`.
#[derive(Debug, Clone, Default)]
pub struct NautilusRecursionMutator {
    ctx: Option<Arc<NautilusContext>>,
}

impl NautilusRecursionMutator {
    /// Construct a [`NautilusRecursionMutator`] bound to `ctx` for `LibAFL` mutational stages.
    #[must_use]
    pub const fn new(ctx: Arc<NautilusContext>) -> Self {
        Self { ctx: Some(ctx) }
    }

    /// Standalone helper pumping a recursive `NT -> ... NT ...` rule inside `input`.
    pub fn mutate_with_context<R: Rand>(
        ctx: &NautilusContext,
        input: &mut NautilusInput,
        rng: &mut R,
    ) -> bool {
        if input.node_count() >= MAX_NAUTILUS_TREE_NODES {
            return false;
        }
        let mut cur_idx = 0usize;
        let mut candidates = Vec::new();
        collect_recursive_sites(ctx, &input.root, 0, &mut cur_idx, &mut candidates);
        if candidates.is_empty() {
            return false;
        }
        let pick_pos = (match usize::try_from(rng.next()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        }) % candidates.len();
        let Some(&target_idx) = candidates.get(pick_pos) else {
            return false;
        };
        let mut walk_idx = 0usize;
        pump_recursive_at_index(ctx, &mut input.root, 0, &mut walk_idx, target_idx, rng)
    }
}

impl Named for NautilusRecursionMutator {
    fn name(&self) -> &Cow<'static, str> {
        static NAME: Cow<'static, str> = Cow::Borrowed("NautilusRecursionMutator");
        &NAME
    }
}

impl<S> Mutator<NautilusInput, S> for NautilusRecursionMutator
where
    S: HasRand,
{
    fn mutate(
        &mut self,
        state: &mut S,
        input: &mut NautilusInput,
    ) -> Result<MutationResult, libafl::Error> {
        let Some(ctx) = &self.ctx else {
            return Ok(MutationResult::Skipped);
        };
        if Self::mutate_with_context(ctx, input, state.rand_mut()) {
            Ok(MutationResult::Mutated)
        } else {
            Ok(MutationResult::Skipped)
        }
    }

    fn post_exec(
        &mut self,
        _state: &mut S,
        _new_corpus_id: Option<CorpusId>,
    ) -> Result<(), libafl::Error> {
        Ok(())
    }
}

fn collect_donor_subtrees<'a>(node: &'a NautilusNode, out: &mut Vec<&'a NautilusNode>) {
    out.push(node);
    for child in &node.children {
        if let NautilusChild::Subtree(sub) = child {
            collect_donor_subtrees(sub, out);
        }
    }
}

fn collect_target_nt_sites(
    node: &NautilusNode,
    cur_idx: &mut usize,
    out: &mut Vec<(usize, String)>,
) {
    let my_idx = *cur_idx;
    *cur_idx = cur_idx.saturating_add(1);
    out.push((my_idx, node.non_terminal.clone()));
    for child in &node.children {
        if let NautilusChild::Subtree(sub) = child {
            collect_target_nt_sites(sub, cur_idx, out);
        }
    }
}

fn splice_at_index(
    node: &mut NautilusNode,
    cur_idx: &mut usize,
    target_idx: usize,
    replacement: &NautilusNode,
) -> bool {
    if *cur_idx == target_idx {
        *node = replacement.clone();
        return true;
    }
    *cur_idx = cur_idx.saturating_add(1);
    for child in &mut node.children {
        if let NautilusChild::Subtree(sub) = child
            && splice_at_index(sub, cur_idx, target_idx, replacement)
        {
            return true;
        }
    }
    false
}

/// `LibAFL Nautilus` crossover tree-splicing mutator implementing `libafl::mutators::Mutator<NautilusInput, S>`
/// by sampling real donor trees from `state.corpus()`.
#[derive(Debug, Clone, Copy, Default)]
pub struct NautilusSpliceMutator;

impl NautilusSpliceMutator {
    /// Construct a new [`NautilusSpliceMutator`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Splice a compatible non-terminal subtree from `donor` into `target`, preferring non-root
    /// and distinct subtrees when available.
    pub fn splice_trees<R: Rand>(
        target: &mut NautilusInput,
        donor: &NautilusInput,
        rng: &mut R,
    ) -> bool {
        let mut donor_nodes = Vec::new();
        collect_donor_subtrees(&donor.root, &mut donor_nodes);
        let mut cur_idx = 0usize;
        let mut target_sites = Vec::new();
        collect_target_nt_sites(&target.root, &mut cur_idx, &mut target_sites);

        let mut pairs: Vec<(usize, usize)> = Vec::new();
        let mut fallback_pairs: Vec<(usize, usize)> = Vec::new();
        for &(t_idx, ref t_nt) in &target_sites {
            for (d_idx, d_node) in donor_nodes.iter().enumerate() {
                if d_node.non_terminal == *t_nt && d_node.node_count() <= MAX_NAUTILUS_TREE_NODES {
                    if t_idx > 0 {
                        pairs.push((t_idx, d_idx));
                    } else {
                        fallback_pairs.push((t_idx, d_idx));
                    }
                }
            }
        }
        let active = if pairs.is_empty() {
            &fallback_pairs
        } else {
            &pairs
        };
        if active.is_empty() {
            return false;
        }
        let chosen_idx = (match usize::try_from(rng.next()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        }) % active.len();
        let Some(&(target_site, donor_site)) = active.get(chosen_idx) else {
            return false;
        };
        let Some(&replacement) = donor_nodes.get(donor_site) else {
            return false;
        };
        let mut replace_cursor = 0usize;
        splice_at_index(
            &mut target.root,
            &mut replace_cursor,
            target_site,
            replacement,
        )
    }
}

impl Named for NautilusSpliceMutator {
    fn name(&self) -> &Cow<'static, str> {
        static NAME: Cow<'static, str> = Cow::Borrowed("NautilusSpliceMutator");
        &NAME
    }
}

impl<S> Mutator<NautilusInput, S> for NautilusSpliceMutator
where
    S: HasCorpus<NautilusInput> + HasRand,
{
    fn mutate(
        &mut self,
        state: &mut S,
        input: &mut NautilusInput,
    ) -> Result<MutationResult, libafl::Error> {
        let count = state.corpus().count();
        if count == 0 {
            return Ok(MutationResult::Skipped);
        }
        let donor_pos = (match usize::try_from(state.rand_mut().next()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        }) % count;
        let donor_id = state.corpus().nth_from_all(donor_pos);
        let donor = {
            let mut tc = state.corpus().get_from_all(donor_id)?.borrow_mut();
            tc.load_input(state.corpus())?.clone()
        };
        if Self::splice_trees(input, &donor, state.rand_mut()) {
            Ok(MutationResult::Mutated)
        } else {
            Ok(MutationResult::Skipped)
        }
    }

    fn post_exec(
        &mut self,
        _state: &mut S,
        _new_corpus_id: Option<CorpusId>,
    ) -> Result<(), libafl::Error> {
        Ok(())
    }
}

/// Feedback-driven `LibAFL` [`Mutator`] combining [`NautilusRandomMutator`],
/// [`NautilusRecursionMutator`], and [`NautilusSpliceMutator`] over a donor tree bank (`L182.A`).
///
/// Whenever `MaxMapFeedback` discovers new coverage (`new_corpus_id.is_some()` in `post_exec`),
/// the winning derivation tree is promoted into the splice donor pool.
#[derive(Debug, Clone)]
pub struct NautilusGrammarMutator {
    name: Cow<'static, str>,
    ctx: NautilusContext,
    start_nt: String,
    donor_trees: Vec<NautilusInput>,
    pending_tree: Option<NautilusInput>,
    promoted_trees: usize,
}

impl NautilusGrammarMutator {
    /// Create a feedback-driven [`NautilusGrammarMutator`] seeded with initial derivation trees.
    #[must_use]
    pub fn new(ctx: NautilusContext, start_nt: &str, seed: u64) -> Self {
        let mut rng = StdRand::with_seed(seed.max(1));
        let mut donor_trees = Vec::with_capacity(INITIAL_DONOR_TREES);
        for _ in 0..INITIAL_DONOR_TREES {
            donor_trees.push(ctx.generate(start_nt, &mut rng));
        }
        Self {
            name: Cow::Borrowed("NautilusGrammarMutator"),
            ctx,
            start_nt: start_nt.to_owned(),
            donor_trees,
            pending_tree: None,
            promoted_trees: 0,
        }
    }

    /// Generate initial serialized seed byte buffers from the seeded derivation tree bank.
    #[must_use]
    pub fn initial_seed_bytes(&self) -> Vec<Vec<u8>> {
        self.donor_trees
            .iter()
            .map(|tree| tree.unparse().into_bytes())
            .collect()
    }

    /// Return the number of novel coverage-winning trees promoted into the splice bank.
    #[must_use]
    pub const fn promoted_trees(&self) -> usize {
        self.promoted_trees
    }
}

impl Named for NautilusGrammarMutator {
    fn name(&self) -> &Cow<'static, str> {
        &self.name
    }
}

impl<S> Mutator<BytesInput, S> for NautilusGrammarMutator
where
    S: HasRand,
{
    fn mutate(
        &mut self,
        state: &mut S,
        input: &mut BytesInput,
    ) -> Result<MutationResult, libafl::Error> {
        let selector = state.rand_mut().next();
        let mut local_rng = StdRand::with_seed(selector.max(1));
        let pool_len = self.donor_trees.len().max(1);
        let base_idx = (match usize::try_from(selector & 0xFFFF).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        }) % pool_len;
        let donor_idx = (match usize::try_from((selector >> 16) & 0xFFFF).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        }) % pool_len;

        let mut candidate = match self.donor_trees.get(base_idx) {
            Some(existing) => existing.clone(),
            None => self.ctx.generate(&self.start_nt, &mut local_rng),
        };
        let donor = match self.donor_trees.get(donor_idx) {
            Some(existing) => existing.clone(),
            None => self.ctx.generate(&self.start_nt, &mut local_rng),
        };

        match selector % 4 {
            0 => NautilusRandomMutator::mutate_with_context(
                &self.ctx,
                &mut candidate,
                &mut local_rng,
            ),
            1 => {
                let _pumped = NautilusRecursionMutator::mutate_with_context(
                    &self.ctx,
                    &mut candidate,
                    &mut local_rng,
                );
            }
            2 => {
                let _spliced =
                    NautilusSpliceMutator::splice_trees(&mut candidate, &donor, &mut local_rng);
            }
            _ => {
                NautilusRandomMutator::mutate_with_context(
                    &self.ctx,
                    &mut candidate,
                    &mut local_rng,
                );
                let _spliced =
                    NautilusSpliceMutator::splice_trees(&mut candidate, &donor, &mut local_rng);
            }
        }

        let mut rendered = candidate.unparse().into_bytes();
        // Preserve a trailing 4-byte split-seed suffix from prior havoc bytes for chunk-split harnesses.
        let prev = input.as_ref();
        if let Some(tail) = prev.get(prev.len().saturating_sub(4)..)
            && !tail.is_empty()
            && selector.trailing_zeros() >= 3
        {
            rendered.push(b'\0');
            rendered.extend_from_slice(tail);
        }

        self.pending_tree = Some(candidate);
        *input = BytesInput::new(rendered);
        Ok(MutationResult::Mutated)
    }

    fn post_exec(
        &mut self,
        _state: &mut S,
        new_corpus_id: Option<CorpusId>,
    ) -> Result<(), libafl::Error> {
        if let Some(tree) = self.pending_tree.take()
            && new_corpus_id.is_some()
        {
            if self.donor_trees.len() >= MAX_DONOR_TREE_POOL {
                let evict_idx = self.promoted_trees % MAX_DONOR_TREE_POOL;
                if let Some(slot) = self.donor_trees.get_mut(evict_idx) {
                    *slot = tree;
                }
            } else {
                self.donor_trees.push(tree);
            }
            self.promoted_trees = self.promoted_trees.saturating_add(1);
        }
        Ok(())
    }
}

type NautilusMutatorTuple = (
    NautilusRandomMutator,
    (NautilusRecursionMutator, (NautilusSpliceMutator, ())),
);

/// Execute a coverage-guided `LibAFL Nautilus` grammar campaign (`L182.A`).
///
/// Drives `StdFuzzer`, `InProcessExecutor`, `SyncedHitcountsMapObserver`, `MaxMapFeedback`, and
/// the 3 real `Nautilus*Mutator`s (`Random`, `Recursion`, `Splice`).
///
/// # Errors
/// Returns a [`libafl::Error`] if `LibAFL` state, seed loading, or mutational fuzzing fails.
pub fn run_nautilus_campaign<H>(
    seed: u64,
    ctx: &Arc<NautilusContext>,
    start_nt: &str,
    extra_seed_count: usize,
    target_executions: usize,
    harness_fn: H,
) -> Result<CorpusGrowthReport, libafl::Error>
where
    H: FnMut(&NautilusInput, &CoverageRecorder) -> ExitKind,
{
    let ctx_for_seeds = Arc::clone(ctx);
    let start_owned = start_nt.to_owned();

    let mutator: HavocScheduledMutator<NautilusMutatorTuple> =
        HavocScheduledMutator::with_max_stack_pow(
            tuple_list!(
                NautilusRandomMutator::new(Arc::clone(ctx)),
                NautilusRecursionMutator::new(Arc::clone(ctx)),
                NautilusSpliceMutator::new(),
            ),
            2,
        );

    run_coverage_guided_custom_campaign(
        seed,
        DEFAULT_COVERAGE_MAP_SIZE,
        move |state: &mut NautilusFuzzState| {
            let mut seeds = Vec::with_capacity(1 + extra_seed_count);
            seeds.push(ctx_for_seeds.generate_minimal(&start_owned));
            let mut generator = NautilusGenerator::new(Arc::clone(&ctx_for_seeds), start_owned);
            for _ in 0..extra_seed_count {
                seeds.push(generator.generate(state)?);
            }
            Ok(seeds)
        },
        target_executions,
        mutator,
        harness_fn,
    )
}

/// Type alias for a [`NautilusInput`] `LibAFL` state used in unit and integration tests.
pub type NautilusFuzzState =
    StdState<InMemoryCorpus<NautilusInput>, NautilusInput, StdRand, InMemoryCorpus<NautilusInput>>;

/// Construct a compact arithmetic expression `NautilusContext` grammar (`EXPR`) for smoke testing.
#[must_use]
pub fn build_nautilus_test_probe() -> NautilusContext {
    let mut ctx = NautilusContext::new(4);
    ctx.add_rule(
        "EXPR",
        vec![
            NautilusSymbol::Terminal("(".to_owned()),
            NautilusSymbol::NonTerminal("EXPR".to_owned()),
            NautilusSymbol::Terminal("+".to_owned()),
            NautilusSymbol::NonTerminal("EXPR".to_owned()),
            NautilusSymbol::Terminal(")".to_owned()),
        ],
    );
    ctx.add_rule(
        "EXPR",
        vec![
            NautilusSymbol::NonTerminal("ATOM".to_owned()),
            NautilusSymbol::Terminal("*".to_owned()),
            NautilusSymbol::NonTerminal("EXPR".to_owned()),
        ],
    );
    ctx.add_rule("EXPR", vec![NautilusSymbol::NonTerminal("ATOM".to_owned())]);
    for lit in ["x", "y", "1", "42"] {
        ctx.add_rule("ATOM", vec![NautilusSymbol::Terminal(lit.to_owned())]);
    }
    ctx
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mutually_recursive_grammar_terminates_at_hard_depth_ceiling() {
        let mut ctx = NautilusContext::new(4);
        ctx.add_rule(
            "A",
            vec![
                NautilusSymbol::Terminal("(".to_owned()),
                NautilusSymbol::NonTerminal("B".to_owned()),
                NautilusSymbol::Terminal(")".to_owned()),
            ],
        );
        ctx.add_rule(
            "B",
            vec![
                NautilusSymbol::Terminal("[".to_owned()),
                NautilusSymbol::NonTerminal("A".to_owned()),
                NautilusSymbol::Terminal("]".to_owned()),
            ],
        );
        let mut rng = StdRand::with_seed(42);
        let input = ctx.generate("A", &mut rng);
        let rendered = input.unparse();
        assert_ne!(rendered, "");
        assert!(rendered.starts_with("(["));
        assert!(input.node_count() >= 2);
    }
}
