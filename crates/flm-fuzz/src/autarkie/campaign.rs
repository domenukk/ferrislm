#![forbid(unsafe_code)]
//! `AutarkieInput`, `AutarkieGenerator`, `AutarkieRandomMutator`, `AutarkieSpliceMutator`, and
//! `run_autarkie_campaign` over canonical `Autarkie` decision tapes (`L182.A`).

use std::{borrow::Cow, fmt::Debug, hash::Hash, marker::PhantomData};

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
use serde::{Deserialize, Serialize, de::DeserializeOwned};

use super::{Autarkie, AutarkieCursor, DEFAULT_AUTARKIE_MAX_DEPTH, DEFAULT_TAPE_LEN};
use crate::coverage::{
    CorpusGrowthReport, CoverageRecorder, DEFAULT_COVERAGE_MAP_SIZE,
    run_coverage_guided_custom_campaign,
};

const RANDOM_APPEND_TAIL_BYTES: usize = 8;
const MAX_SPLICED_TAPE_LEN: usize = 256;
const HAVOC_STACK_POW: usize = 2;

/// Structure-aware `LibAFL` [`Input`] pairing a typed `T: Autarkie` instance with its canonical
/// generative decision tape for coherent random mutation and crossover splicing (`L182.A`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(bound = "T: Serialize + DeserializeOwned")]
pub struct AutarkieInput<T> {
    /// Typed structure-aware payload evaluated by the harness.
    pub value: T,
    /// Canonical decision tape synchronized with `value` via [`Autarkie::encode_tape`].
    pub raw_tape: Vec<u8>,
}

impl<T: Autarkie> AutarkieInput<T> {
    /// Decode `value` deterministically from `tape` and synchronize `raw_tape` via [`Autarkie::encode_tape`].
    #[must_use]
    pub fn from_tape(tape: &[u8]) -> Self {
        let mut cursor = AutarkieCursor::new(tape);
        let value = T::generate(&mut cursor, 0);
        let mut raw_tape = Vec::with_capacity(tape.len());
        value.encode_tape(&mut raw_tape);
        Self { value, raw_tape }
    }

    /// Wrap an explicit seed `value` (e.g. from [`Autarkie::exhaustive_variant_seeds`]) with its
    /// exact canonical decision tape produced by [`Autarkie::encode_tape`].
    #[must_use]
    pub fn from_seed_value(value: T) -> Self {
        let mut raw_tape = Vec::new();
        value.encode_tape(&mut raw_tape);
        Self { value, raw_tape }
    }

    /// Borrow the typed `Autarkie` value payload.
    #[must_use]
    pub const fn value(&self) -> &T {
        &self.value
    }
}

impl<T> HasLen for AutarkieInput<T> {
    fn len(&self) -> usize {
        self.raw_tape.len().max(1)
    }
}

impl<T> Input for AutarkieInput<T>
where
    T: Clone + Debug + Hash + Serialize + DeserializeOwned,
{
    fn generate_name(&self, id: Option<CorpusId>) -> String {
        let digest = generic_hash_std(self);
        match id {
            Some(cid) => format!("autarkie_{cid}_{digest:016x}"),
            None => format!("autarkie_{digest:016x}"),
        }
    }
}

/// `LibAFL` [`Generator`] yielding all [`Autarkie::exhaustive_variant_seeds`] first, followed by
/// pseudo-random typed [`AutarkieInput`] instances with coherent canonical tapes.
#[derive(Debug, Clone)]
pub struct AutarkieGenerator<T> {
    pending_exhaustive: Vec<AutarkieInput<T>>,
    max_depth: usize,
}

impl<T: Autarkie> Default for AutarkieGenerator<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Autarkie> AutarkieGenerator<T> {
    /// Create a new [`AutarkieGenerator`] pre-loaded with all [`Autarkie::exhaustive_variant_seeds`].
    #[must_use]
    pub fn new() -> Self {
        let raw_seeds = T::exhaustive_variant_seeds();
        let mut seeds = Vec::with_capacity(raw_seeds.len());
        for seed_val in raw_seeds {
            seeds.push(AutarkieInput::from_seed_value(seed_val));
        }
        seeds.reverse();
        Self {
            pending_exhaustive: seeds,
            max_depth: DEFAULT_AUTARKIE_MAX_DEPTH,
        }
    }

    /// Return the number of unpopped exhaustive variant seeds remaining in this generator.
    #[must_use]
    pub const fn pending_exhaustive_count(&self) -> usize {
        self.pending_exhaustive.len()
    }
}

impl<T, S> Generator<AutarkieInput<T>, S> for AutarkieGenerator<T>
where
    T: Autarkie + Hash + Serialize + DeserializeOwned,
    S: HasRand,
{
    fn generate(&mut self, state: &mut S) -> Result<AutarkieInput<T>, libafl::Error> {
        if let Some(seed_item) = self.pending_exhaustive.pop() {
            return Ok(seed_item);
        }
        let mut probe_tape = Vec::with_capacity(DEFAULT_TAPE_LEN);
        for _ in 0..DEFAULT_TAPE_LEN {
            let [low, ..] = state.rand_mut().next().to_le_bytes();
            probe_tape.push(low);
        }
        let mut cursor = AutarkieCursor::with_max_depth(&probe_tape, self.max_depth);
        let value = T::generate(&mut cursor, 0);
        let mut raw_tape = Vec::with_capacity(probe_tape.len());
        value.encode_tape(&mut raw_tape);
        Ok(AutarkieInput { value, raw_tape })
    }
}

/// Real `LibAFL` [`Mutator`] mutating `AutarkieInput::raw_tape` directly via `state.rand_mut()`,
/// decoding `T::generate`, and re-synchronizing `raw_tape` via `T::encode_tape`.
#[derive(Debug, Clone)]
pub struct AutarkieRandomMutator<T> {
    max_depth: usize,
    phantom: PhantomData<fn() -> T>,
}

impl<T> Default for AutarkieRandomMutator<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> AutarkieRandomMutator<T> {
    /// Construct a new [`AutarkieRandomMutator`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_depth: DEFAULT_AUTARKIE_MAX_DEPTH,
            phantom: PhantomData,
        }
    }
}

impl<T> Named for AutarkieRandomMutator<T> {
    fn name(&self) -> &Cow<'static, str> {
        static NAME: Cow<'static, str> = Cow::Borrowed("AutarkieRandomMutator");
        &NAME
    }
}

impl<T, S> Mutator<AutarkieInput<T>, S> for AutarkieRandomMutator<T>
where
    T: Autarkie,
    S: HasRand,
{
    fn mutate(
        &mut self,
        state: &mut S,
        input: &mut AutarkieInput<T>,
    ) -> Result<MutationResult, libafl::Error> {
        let mut work_tape = input.raw_tape.clone();
        if work_tape.is_empty() {
            for _ in 0..RANDOM_APPEND_TAIL_BYTES {
                let [b0, ..] = state.rand_mut().next().to_le_bytes();
                work_tape.push(b0);
            }
        } else {
            let mode = state.rand_mut().next() % 3;
            match mode {
                0 => {
                    let edits = 1
                        + (match usize::try_from(state.rand_mut().next() & 3).as_ref() {
                            Ok(&val) => val,
                            Err(_overflow) => 0,
                        });
                    for _ in 0..edits {
                        let pos = (match usize::try_from(state.rand_mut().next()).as_ref() {
                            Ok(&val) => val,
                            Err(_overflow) => 0,
                        }) % work_tape.len();
                        let [delta, ..] = state.rand_mut().next().to_le_bytes();
                        if let Some(slot) = work_tape.get_mut(pos) {
                            *slot ^= delta | 1;
                        }
                    }
                }
                1 => {
                    let pos = (match usize::try_from(state.rand_mut().next()).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    }) % (work_tape.len().saturating_add(1));
                    let [b0, b1, b2, b3, ..] = state.rand_mut().next().to_le_bytes();
                    drop(work_tape.splice(pos..pos, [b0, b1, b2, b3]));
                }
                _ => {
                    let pos = (match usize::try_from(state.rand_mut().next()).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    }) % work_tape.len();
                    let [b0, b1, b2, b3, ..] = state.rand_mut().next().to_le_bytes();
                    for (offset, replacement) in [b0, b1, b2, b3].into_iter().enumerate() {
                        if let Some(slot) = work_tape.get_mut(pos.saturating_add(offset)) {
                            *slot = replacement;
                        }
                    }
                }
            }
            for _ in 0..RANDOM_APPEND_TAIL_BYTES {
                let [tail_byte, ..] = state.rand_mut().next().to_le_bytes();
                work_tape.push(tail_byte);
            }
        }

        let mut cursor = AutarkieCursor::with_max_depth(&work_tape, self.max_depth);
        input.value = T::generate(&mut cursor, 0);
        input.raw_tape.clear();
        input.value.encode_tape(&mut input.raw_tape);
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

/// Real `LibAFL` [`Mutator`] splicing canonical decision tapes across `state.corpus()` entries.
///
/// Decodes `T::generate` deterministically without random `seed` scrambling and re-synchronizes
/// `raw_tape` via `T::encode_tape`.
#[derive(Debug, Clone)]
pub struct AutarkieSpliceMutator<T> {
    max_depth: usize,
    phantom: PhantomData<fn() -> T>,
}

impl<T> Default for AutarkieSpliceMutator<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> AutarkieSpliceMutator<T> {
    /// Construct a new [`AutarkieSpliceMutator`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_depth: DEFAULT_AUTARKIE_MAX_DEPTH,
            phantom: PhantomData,
        }
    }
}

impl<T> Named for AutarkieSpliceMutator<T> {
    fn name(&self) -> &Cow<'static, str> {
        static NAME: Cow<'static, str> = Cow::Borrowed("AutarkieSpliceMutator");
        &NAME
    }
}

impl<T, S> Mutator<AutarkieInput<T>, S> for AutarkieSpliceMutator<T>
where
    T: Autarkie + Hash + Serialize + DeserializeOwned,
    S: HasCorpus<AutarkieInput<T>> + HasRand,
{
    fn mutate(
        &mut self,
        state: &mut S,
        input: &mut AutarkieInput<T>,
    ) -> Result<MutationResult, libafl::Error> {
        let count = state.corpus().count();
        if count == 0 {
            return Ok(MutationResult::Skipped);
        }
        let idx = (match usize::try_from(state.rand_mut().next()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        }) % count;
        let donor_id = state.corpus().nth_from_all(idx);
        let donor_tape = {
            let mut tc = state.corpus().get_from_all(donor_id)?.borrow_mut();
            let donor = tc.load_input(state.corpus())?;
            donor.raw_tape.clone()
        };
        if donor_tape.is_empty() {
            return Ok(MutationResult::Skipped);
        }

        let min_len = input.raw_tape.len().min(donor_tape.len());
        let homologous = min_len >= 2 && (state.rand_mut().next() & 1) == 0;
        let (split_self, split_donor) = if homologous {
            let span = min_len.saturating_sub(1).max(1);
            let tail_len = 1
                + ((match usize::try_from(state.rand_mut().next()).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }) % span);
            (
                input.raw_tape.len().saturating_sub(tail_len),
                donor_tape.len().saturating_sub(tail_len),
            )
        } else {
            let s_self = if input.raw_tape.is_empty() {
                0
            } else {
                (match usize::try_from(state.rand_mut().next()).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }) % input.raw_tape.len()
            };
            let s_donor = (match usize::try_from(state.rand_mut().next()).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) % donor_tape.len();
            (s_self, s_donor)
        };

        let mut combined = Vec::with_capacity(
            split_self.saturating_add(donor_tape.len().saturating_sub(split_donor)),
        );
        if let Some(head) = input.raw_tape.get(..split_self) {
            combined.extend_from_slice(head);
        }
        if let Some(tail) = donor_tape.get(split_donor..) {
            combined.extend_from_slice(tail);
        }
        if combined.len() > MAX_SPLICED_TAPE_LEN {
            combined.truncate(MAX_SPLICED_TAPE_LEN);
        }

        let mut cursor = AutarkieCursor::with_max_depth(&combined, self.max_depth);
        input.value = T::generate(&mut cursor, 0);
        input.raw_tape.clear();
        input.value.encode_tape(&mut input.raw_tape);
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

/// Structure-aware `LibAFL` [`Mutator`] operating on [`BytesInput`] decision tapes (`L182.A`).
///
/// Decodes `T: Autarkie`, applies [`Autarkie::autarkie_mutate`], and re-encodes the canonical
/// decision tape.
#[derive(Debug, Clone)]
pub struct AutarkieMutator<T> {
    name: Cow<'static, str>,
    mutations_applied: usize,
    phantom: PhantomData<fn() -> T>,
}

impl<T: Autarkie> Default for AutarkieMutator<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Autarkie> AutarkieMutator<T> {
    /// Construct a new structure-aware `AutarkieMutator` for typed AST `T`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            name: Cow::Borrowed("AutarkieMutator"),
            mutations_applied: 0,
            phantom: PhantomData,
        }
    }

    /// Return total structure-aware mutations applied by this mutator.
    #[must_use]
    pub const fn mutations_applied(&self) -> usize {
        self.mutations_applied
    }
}

impl<T> Named for AutarkieMutator<T> {
    fn name(&self) -> &Cow<'static, str> {
        &self.name
    }
}

impl<T, S> Mutator<BytesInput, S> for AutarkieMutator<T>
where
    T: Autarkie,
    S: HasRand,
{
    fn mutate(
        &mut self,
        state: &mut S,
        input: &mut BytesInput,
    ) -> Result<MutationResult, libafl::Error> {
        let mut work_tape: Vec<u8> = input.as_ref().clone();
        for _ in 0..RANDOM_APPEND_TAIL_BYTES {
            let [b0, ..] = state.rand_mut().next().to_le_bytes();
            work_tape.push(b0);
        }
        let mut cursor = AutarkieCursor::new(&work_tape);
        let mut structured = T::autarkie_generate(&mut cursor);
        structured.autarkie_mutate(&mut cursor);
        let mut encoded = Vec::with_capacity(work_tape.len());
        structured.encode_tape(&mut encoded);
        if encoded.len() > MAX_SPLICED_TAPE_LEN {
            encoded.truncate(MAX_SPLICED_TAPE_LEN);
        }
        *input = BytesInput::new(encoded);
        self.mutations_applied = self.mutations_applied.saturating_add(1);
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

type AutarkieMutatorTuple<T> = (AutarkieRandomMutator<T>, (AutarkieSpliceMutator<T>, ()));

/// Type alias for an [`AutarkieInput`] `LibAFL` state used in campaigns and integration tests.
pub type AutarkieFuzzState<T> = StdState<
    InMemoryCorpus<AutarkieInput<T>>,
    AutarkieInput<T>,
    StdRand,
    InMemoryCorpus<AutarkieInput<T>>,
>;

/// Run a coverage-guided `LibAFL` campaign over typed [`AutarkieInput`] instances.
///
/// Seeds the initial corpus with **all** [`Autarkie::exhaustive_variant_seeds`] and mutates via
/// [`AutarkieRandomMutator`] and [`AutarkieSpliceMutator`].
///
/// # Errors
/// Returns a [`libafl::Error`] if `LibAFL` campaign execution fails.
pub fn run_autarkie_campaign<T, H>(
    seed: u64,
    target_executions: usize,
    mut harness_fn: H,
) -> Result<CorpusGrowthReport, libafl::Error>
where
    T: Autarkie + Hash + Serialize + DeserializeOwned + 'static,
    H: FnMut(&T, &CoverageRecorder) -> ExitKind,
{
    let mutator: HavocScheduledMutator<AutarkieMutatorTuple<T>> =
        HavocScheduledMutator::with_max_stack_pow(
            tuple_list!(AutarkieRandomMutator::new(), AutarkieSpliceMutator::new()),
            HAVOC_STACK_POW,
        );

    run_coverage_guided_custom_campaign::<AutarkieInput<T>, _, _, _>(
        seed,
        DEFAULT_COVERAGE_MAP_SIZE,
        |state: &mut AutarkieFuzzState<T>| {
            let mut generator = AutarkieGenerator::<T>::new();
            let seed_count = generator.pending_exhaustive_count().max(1);
            let mut initial_seeds = Vec::with_capacity(seed_count);
            for _ in 0..seed_count {
                match generator.generate(state) {
                    Ok(item) => initial_seeds.push(item),
                    Err(_empty) => initial_seeds.push(AutarkieInput::from_tape(&[0_u8; 24])),
                }
            }
            Ok(initial_seeds)
        },
        target_executions,
        mutator,
        move |inp: &AutarkieInput<T>, cov: &CoverageRecorder| harness_fn(inp.value(), cov),
    )
}
