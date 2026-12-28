//! BPE encoding core: speculative trie lookup, priority queue merge loop,
//! and zero steady-state allocation streaming into any [`TokenSink`].

use flm_common::Result;

use crate::{
    BpeTokenizer, PopcountTrie, PreTokenizerKind,
    bpe::{ESTIMATED_BYTES_PER_TOKEN, NO_LINK_U16, SPECIAL_TOKEN_HEADROOM},
    byte_table::ByteTokenTable,
    merge_table::MergeTable,
    metaspace::METASPACE_CHAR,
    workspace::{
        ArenaSymbol, DEAD_SYMBOL_GEN, EncodeOptions, EncodeScratch, MAX_ARENA_WORD_BYTES,
        PackedMergeCandidate, SymbolPos, TokenSink, with_thread_local_scratch,
    },
};

const ASCII_SPACE_CHAR: char = ' ';

impl BpeTokenizer {
    /// Zero-allocation encode writing directly into a caller-provided [`EncodeScratch`] and [`TokenSink`].
    ///
    /// Accepts either a boolean (`add_special`) or explicit [`EncodeOptions`] via [`Into<EncodeOptions>`].
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if `sink` overflows its fixed capacity, or
    /// [`flm_common::Error::UnencodableByte`] if an input byte cannot be represented.
    pub fn encode_into_sink<O: Into<EncodeOptions>, S: TokenSink>(
        &self,
        text: &str,
        options: O,
        scratch: &mut EncodeScratch,
        sink: &mut S,
    ) -> Result<()> {
        self.encode_with_scratch_sink(text, options.into(), scratch, sink)
    }

    /// Encode `text` into a newly allocated `Vec<u32>` via reusable thread-local [`EncodeScratch`]
    /// and [`Self::encode_into_sink`] (`0` intermediate `Vec` allocations).
    ///
    /// # Errors
    /// Returns an error if encoding fails.
    pub fn encode_to_vec<O: Into<EncodeOptions>>(
        &self,
        text: &str,
        options: O,
    ) -> Result<Vec<u32>> {
        let resolved = options.into();
        let mut tokens = Vec::with_capacity(
            text.len()
                .saturating_div(ESTIMATED_BYTES_PER_TOKEN)
                .saturating_add(SPECIAL_TOKEN_HEADROOM),
        );
        with_thread_local_scratch(|scratch| {
            self.encode_into_sink(text, resolved, scratch, &mut tokens)
        })?;
        Ok(tokens)
    }

    /// Encode a batch of texts into per-item token vectors reusing one thread-local [`EncodeScratch`]
    /// and streaming directly via [`Self::encode_into_sink`] (`L180.F`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if encoding any item fails.
    pub fn encode_batch<T: AsRef<str>>(
        &self,
        texts: &[T],
        add_special: bool,
    ) -> Result<Vec<Vec<u32>>> {
        let mut batch = Vec::with_capacity(texts.len());
        with_thread_local_scratch(|scratch| -> Result<()> {
            for item in texts {
                let text = item.as_ref();
                let mut tokens = Vec::with_capacity(
                    text.len()
                        .saturating_div(ESTIMATED_BYTES_PER_TOKEN)
                        .saturating_add(SPECIAL_TOKEN_HEADROOM),
                );
                self.encode_into_sink(text, add_special, scratch, &mut tokens)?;
                batch.push(tokens);
            }
            Ok(())
        })?;
        Ok(batch)
    }

    /// Encode a batch of texts contiguously into a single flat `sink` buffer plus CSR-style
    /// `out_offsets` (`len == texts.len() + 1`) via [`Self::encode_into_sink`] with zero
    /// intermediate per-sequence `Vec<u32>` allocations (`L180.F`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if encoding any item fails.
    pub fn encode_batch_flat_into<T: AsRef<str>, S: TokenSink>(
        &self,
        texts: &[T],
        add_special: bool,
        scratch: &mut EncodeScratch,
        sink: &mut S,
        out_offsets: &mut Vec<usize>,
    ) -> Result<()> {
        out_offsets.clear();
        out_offsets.reserve(texts.len().saturating_add(1));
        out_offsets.push(sink.len());
        for item in texts {
            self.encode_into_sink(item.as_ref(), add_special, scratch, sink)?;
            out_offsets.push(sink.len());
        }
        Ok(())
    }

    /// Encode text with options directly writing to `sink`.
    pub(crate) fn encode_with_scratch_sink<S: TokenSink>(
        &self,
        text: &str,
        options: EncodeOptions,
        scratch: &mut EncodeScratch,
        sink: &mut S,
    ) -> Result<()> {
        if !options.parse_special {
            if options.add_special
                && self.add_bos_token
                && let Some(bos) = self.bos_token
            {
                sink.push_token(bos)?;
            }
            self.encode_plain_text(text, true, scratch, sink)?;
            if options.add_special
                && self.add_eos_token
                && let Some(eos) = self.eos_token
            {
                sink.push_token(eos)?;
            }
            return Ok(());
        }

        if options.add_special
            && self.add_bos_token
            && let Some(bos) = self.bos_token
            && self
                .added_tokens
                .find_from(text, 0)
                .is_none_or(|m| m.start != 0 || m.id != bos)
        {
            sink.push_token(bos)?;
        }

        let mut cursor = 0usize;
        let starts_input = !options.continues_text();
        while cursor < text.len() {
            let Some(found) = self.added_tokens.find_from(text, cursor) else {
                if let Some(tail) = text.get(cursor..) {
                    self.encode_plain_text(tail, starts_input && cursor == 0, scratch, sink)?;
                }
                break;
            };
            if let Some(segment) = text.get(cursor..found.start)
                && !segment.is_empty()
            {
                self.encode_plain_text(segment, starts_input && cursor == 0, scratch, sink)?;
            }
            sink.push_token(found.id)?;
            cursor = found.end;
        }

        if options.add_special
            && self.add_eos_token
            && let Some(eos) = self.eos_token
        {
            sink.push_token(eos)?;
        }

        Ok(())
    }

    /// Encode a text segment that contains no added tokens.
    ///
    /// `starts_input` is false for text that follows an added token or continues an earlier call.
    pub(crate) fn encode_plain_text<S: TokenSink>(
        &self,
        text: &str,
        starts_input: bool,
        ws: &mut EncodeScratch,
        sink: &mut S,
    ) -> Result<()> {
        if self.pre_tokenizer_kind == PreTokenizerKind::Metaspace {
            return self.encode_metaspace_text(text, starts_input, ws, sink);
        }
        for pre_token in self.pre_tokenizer_kind.pre_tokens(text) {
            self.encode_word(pre_token, ws, sink)?;
        }
        Ok(())
    }

    /// Encode a segment under the tokenizer's [`crate::MetaspaceRule`].
    ///
    /// Vocabulary pieces are stored with `▁` already turned into a space, so the text is brought
    /// into that form rather than the other way round.
    fn encode_metaspace_text<S: TokenSink>(
        &self,
        text: &str,
        starts_input: bool,
        ws: &mut EncodeScratch,
        sink: &mut S,
    ) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let prepends = self.metaspace.prepend.prepends(starts_input)
            && !text.starts_with([ASCII_SPACE_CHAR, METASPACE_CHAR]);
        if !prepends && !text.contains(METASPACE_CHAR) {
            return self.encode_metaspace_words(text, ws, sink);
        }

        let mut spaced = std::mem::take(&mut ws.norm_text);
        spaced.clear();
        spaced.reserve(ASCII_SPACE_CHAR.len_utf8().saturating_add(text.len()));
        if prepends {
            spaced.push(ASCII_SPACE_CHAR);
        }
        spaced.extend(text.chars().map(|ch| {
            if ch == METASPACE_CHAR {
                ASCII_SPACE_CHAR
            } else {
                ch
            }
        }));
        let encoded = self.encode_metaspace_words(&spaced, ws, sink);
        spaced.clear();
        ws.norm_text = spaced;
        encoded
    }

    /// Encode `spaced` as one word, or as one word per space if the rule splits.
    fn encode_metaspace_words<S: TokenSink>(
        &self,
        spaced: &str,
        ws: &mut EncodeScratch,
        sink: &mut S,
    ) -> Result<()> {
        if !self.metaspace.split {
            return self.encode_word(spaced, ws, sink);
        }
        let mut word_start = 0usize;
        for (index, _) in spaced.match_indices(ASCII_SPACE_CHAR) {
            if let Some(word) = spaced.get(word_start..index)
                && !word.is_empty()
            {
                self.encode_word(word, ws, sink)?;
            }
            word_start = index;
        }
        match spaced.get(word_start..) {
            Some(word) if !word.is_empty() => self.encode_word(word, ws, sink),
            _ => Ok(()),
        }
    }

    /// Encode one pre-token, consulting the 1-byte table and unified trie before
    /// falling back to the BPE priority queue.
    #[inline]
    pub(crate) fn encode_word<S: TokenSink>(
        &self,
        slice: &str,
        ws: &mut EncodeScratch,
        sink: &mut S,
    ) -> Result<()> {
        let bytes = slice.as_bytes();
        if let [single] = *bytes {
            sink.push_token(self.byte_table.resolve(single)?)?;
            return Ok(());
        }
        if let Some((exact_id, verified)) = self.trie.lookup_exact_verified(bytes)
            && verified
            && !self.is_special_token(exact_id)
        {
            sink.push_token(exact_id)?;
            return Ok(());
        }
        if bytes.len() <= MAX_ARENA_WORD_BYTES {
            self.encode_word_bpe(slice, ws, sink)?;
        } else {
            // Safely chunk pathological >32 KB unbroken runs along UTF-8 character boundaries.
            let mut start = 0usize;
            while start < slice.len() {
                let mut end = (start + MAX_ARENA_WORD_BYTES).min(slice.len());
                while end > start && !slice.is_char_boundary(end) {
                    end -= 1;
                }
                if let Some(chunk) = slice.get(start..end) {
                    self.encode_word_bpe(chunk, ws, sink)?;
                }
                start = end;
            }
        }
        Ok(())
    }

    /// Queue the merge of the symbol at `pos` with its successor using a single `u64` heap entry.
    #[inline]
    fn queue_merge(&self, ws: &mut EncodeScratch, pos: u16) {
        if pos == NO_LINK_U16 {
            return;
        }
        let Some(&left) = ws.symbols.get(usize::from(pos)) else {
            tracing::error!(
                pos,
                symbols_len = ws.symbols.len(),
                "BPE queue_merge: left symbol index out of bounds"
            );
            return;
        };
        if left.next == NO_LINK_U16 {
            return;
        }
        let Some(&right) = ws.symbols.get(usize::from(left.next)) else {
            tracing::error!(
                pos,
                right_pos = left.next,
                symbols_len = ws.symbols.len(),
                "BPE queue_merge: right symbol index out of bounds"
            );
            return;
        };
        let Some(entry) = self.merges.get(left.id, right.id) else {
            return;
        };
        if self.is_special_token(entry.merged) {
            return;
        }
        let stamp = ArenaSymbol::pair_gen_stamp(left, right);
        ws.heap
            .push(PackedMergeCandidate::new(entry.rank, pos, stamp));
    }

    /// Encode a single pre-token slice (guaranteed `<= MAX_ARENA_WORD_BYTES`) via the `u64` min-heap.
    pub(crate) fn encode_word_bpe<S: TokenSink>(
        &self,
        slice: &str,
        ws: &mut EncodeScratch,
        sink: &mut S,
    ) -> Result<()> {
        let bytes = slice.as_bytes();
        if bytes.is_empty() {
            return Ok(());
        }
        if let [single] = *bytes {
            sink.push_token(self.byte_table.resolve(single)?)?;
            return Ok(());
        }

        ws.clear_bpe();
        if self.populate_word_symbols(slice, ws, sink)? {
            return Ok(());
        }

        let Ok(num_syms) = u16::try_from(ws.symbols.len()) else {
            tracing::error!(
                symbols_len = ws.symbols.len(),
                "BPE encode_word_bpe: symbol count exceeds u16::MAX"
            );
            return Ok(());
        };
        for pos in 0..num_syms.saturating_sub(1) {
            self.queue_merge(ws, pos);
        }

        self.run_bpe_merge_loop(ws);

        let mut cursor = 0usize;
        while cursor != usize::from(NO_LINK_U16) {
            let Some(symbol) = ws.symbols.get(cursor) else {
                tracing::error!(
                    cursor,
                    symbols_len = ws.symbols.len(),
                    "BPE output walk: symbol cursor out of bounds"
                );
                break;
            };
            sink.push_token(symbol.id)?;
            cursor = usize::from(symbol.next);
        }

        Ok(())
    }

    fn populate_word_symbols<S: TokenSink>(
        &self,
        slice: &str,
        ws: &mut EncodeScratch,
        sink: &mut S,
    ) -> Result<bool> {
        if self.pre_tokenizer_kind == PreTokenizerKind::Metaspace {
            crate::bpe_constants::populate_metaspace_symbols(
                slice,
                &self.trie,
                &self.byte_table,
                |id| self.is_special_token(id),
                &mut ws.symbols,
            )?;
            if let [single_sym] = ws.symbols.as_slice() {
                sink.push_token(single_sym.id)?;
                return Ok(true);
            }
        } else {
            let bytes = slice.as_bytes();
            let len = bytes.len();
            for (index, &byte) in bytes.iter().enumerate() {
                let id = self.byte_table.resolve(byte)?;
                let prev = SymbolPos::prev_sequential(index);
                let next = SymbolPos::next_sequential(index, len);
                ws.symbols.push(ArenaSymbol {
                    id,
                    prev,
                    next,
                    generation: 0,
                });
            }
        }
        Ok(false)
    }

    fn run_bpe_merge_loop(&self, ws: &mut EncodeScratch) {
        while let Some(cand) = ws.heap.pop() {
            let (_rank, left_pos, expected_stamp) = cand.unpack();
            let Some(&left) = ws.symbols.get(left_pos) else {
                tracing::error!(
                    left_pos,
                    symbols_len = ws.symbols.len(),
                    "BPE merge loop: left symbol index out of bounds"
                );
                continue;
            };
            if left.next == NO_LINK_U16 {
                continue;
            }
            let right_pos = usize::from(left.next);
            let Some(&right) = ws.symbols.get(right_pos) else {
                tracing::error!(
                    left_pos,
                    right_pos,
                    symbols_len = ws.symbols.len(),
                    "BPE merge loop: right symbol index out of bounds"
                );
                continue;
            };
            if !ArenaSymbol::matches_stamp(left, right, expected_stamp) {
                continue;
            }
            let Some(entry) = self.merges.get(left.id, right.id) else {
                continue;
            };
            if self.is_special_token(entry.merged) {
                continue;
            }

            if let Some(sym) = ws.symbols.get_mut(left_pos) {
                sym.id = entry.merged;
                sym.next = right.next;
                sym.generation = sym.generation.wrapping_add(1);
                if sym.generation == DEAD_SYMBOL_GEN {
                    sym.generation = 0;
                }
            } else {
                tracing::error!(
                    left_pos,
                    "BPE merge loop: left symbol mut index out of bounds"
                );
                continue;
            }
            if let Some(sym) = ws.symbols.get_mut(right_pos) {
                sym.generation = DEAD_SYMBOL_GEN;
            } else {
                tracing::error!(
                    right_pos,
                    "BPE merge loop: right symbol mut index out of bounds"
                );
                continue;
            }
            let Ok(lp_u16) = u16::try_from(left_pos) else {
                tracing::error!(left_pos, "BPE merge loop: left_pos exceeds u16::MAX");
                continue;
            };
            if right.next != NO_LINK_U16 {
                if let Some(sym) = ws.symbols.get_mut(usize::from(right.next)) {
                    sym.prev = lp_u16;
                } else {
                    tracing::error!(
                        next_pos = right.next,
                        "BPE merge loop: successor symbol mut index out of bounds"
                    );
                }
            }

            self.queue_merge(ws, lp_u16);
            if left.prev != NO_LINK_U16 {
                self.queue_merge(ws, left.prev);
            }
        }
    }
}

/// Helper function used during tokenizer construction to verify speculative pre-tokens.
///
/// # Errors
/// Returns [`flm_common::Error::UnencodableByte`] if `slice` holds a byte without a vocabulary
/// symbol while the vocabulary declares no unknown token.
pub(crate) fn encode_word_bpe_scratch(
    slice: &str,
    byte_table: &ByteTokenTable,
    merges: &MergeTable,
    pre_tokenizer_kind: PreTokenizerKind,
    trie: &PopcountTrie,
    ws: &mut EncodeScratch,
    out: &mut Vec<u32>,
) -> Result<()> {
    let bytes = slice.as_bytes();
    if bytes.is_empty() {
        return Ok(());
    }
    if let [single] = *bytes {
        out.push(byte_table.resolve(single)?);
        return Ok(());
    }

    ws.clear_bpe();
    if pre_tokenizer_kind == PreTokenizerKind::Metaspace {
        crate::bpe_constants::populate_metaspace_symbols(
            slice,
            trie,
            byte_table,
            |_id| false,
            &mut ws.symbols,
        )?;
        if let [single_sym] = ws.symbols.as_slice() {
            out.push(single_sym.id);
            return Ok(());
        }
    } else {
        let len = bytes.len();
        for (index, &byte) in bytes.iter().enumerate() {
            let id = byte_table.resolve(byte)?;
            let prev = SymbolPos::prev_sequential(index);
            let next = SymbolPos::next_sequential(index, len);
            ws.symbols.push(ArenaSymbol {
                id,
                prev,
                next,
                generation: 0,
            });
        }
    }

    let num_syms = u16::try_from(ws.symbols.len()).map_err(|err| {
        flm_common::Error::Config(format!(
            "BPE scratch encode: {} symbols exceed u16: {err}",
            ws.symbols.len()
        ))
    })?;
    for pos in 0..num_syms.saturating_sub(1) {
        queue_merge_scratch(ws, pos, merges);
    }

    run_bpe_merge_loop_scratch(ws, merges);

    let mut cursor = 0usize;
    while cursor != usize::from(NO_LINK_U16) {
        let Some(symbol) = ws.symbols.get(cursor) else {
            break;
        };
        out.push(symbol.id);
        cursor = usize::from(symbol.next);
    }
    Ok(())
}

fn run_bpe_merge_loop_scratch(ws: &mut EncodeScratch, merges: &MergeTable) {
    while let Some(cand) = ws.heap.pop() {
        let (_rank, left_pos, expected_stamp) = cand.unpack();
        let Some(&left) = ws.symbols.get(left_pos) else {
            continue;
        };
        if left.next == NO_LINK_U16 {
            continue;
        }
        let right_pos = usize::from(left.next);
        let Some(&right) = ws.symbols.get(right_pos) else {
            continue;
        };
        if !ArenaSymbol::matches_stamp(left, right, expected_stamp) {
            continue;
        }
        let Some(entry) = merges.get(left.id, right.id) else {
            continue;
        };

        if let Some(sym) = ws.symbols.get_mut(left_pos) {
            sym.id = entry.merged;
            sym.next = right.next;
            sym.generation = sym.generation.wrapping_add(1);
            if sym.generation == DEAD_SYMBOL_GEN {
                sym.generation = 0;
            }
        }
        if let Some(sym) = ws.symbols.get_mut(right_pos) {
            sym.generation = DEAD_SYMBOL_GEN;
        }
        let Ok(lp_u16) = u16::try_from(left_pos) else {
            continue;
        };
        if right.next != NO_LINK_U16
            && let Some(sym) = ws.symbols.get_mut(usize::from(right.next))
        {
            sym.prev = lp_u16;
        }

        queue_merge_scratch(ws, lp_u16, merges);
        if left.prev != NO_LINK_U16 {
            queue_merge_scratch(ws, left.prev, merges);
        }
    }
}

fn queue_merge_scratch(ws: &mut EncodeScratch, pos: u16, merges: &MergeTable) {
    if pos == NO_LINK_U16 {
        return;
    }
    let Some(&left) = ws.symbols.get(usize::from(pos)) else {
        return;
    };
    if left.next == NO_LINK_U16 {
        return;
    }
    let Some(&right) = ws.symbols.get(usize::from(left.next)) else {
        return;
    };
    let Some(entry) = merges.get(left.id, right.id) else {
        return;
    };
    let stamp = ArenaSymbol::pair_gen_stamp(left, right);
    ws.heap
        .push(PackedMergeCandidate::new(entry.rank, pos, stamp));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bpe_constants::Tokenizer;

    #[test]
    fn test_l180_f_encode_batch_and_flat_sink_match_single_encode() {
        let tok = BpeTokenizer::mock();
        let samples = [
            "hello world from flm tokenizer",
            "streaming zero-allocation BPE batch encode!",
            "",
            "12345 symbols & UTF-8: café 🚀",
        ];
        let batch = tok
            .encode_batch(&samples, true)
            .expect("encode_batch succeeds");
        let trait_batch =
            Tokenizer::encode_batch_str(&tok, &samples, true).expect("encode_batch_str succeeds");
        assert_eq!(batch, trait_batch);

        let mut scratch = EncodeScratch::new();
        let mut flat = Vec::new();
        let mut offsets = Vec::new();
        tok.encode_batch_flat_into(&samples, true, &mut scratch, &mut flat, &mut offsets)
            .expect("encode_batch_flat_into succeeds");
        assert_eq!(offsets.len(), samples.len() + 1);

        for (idx, sample) in samples.iter().enumerate() {
            let single = tok.encode(sample, true).expect("single encode succeeds");
            assert_eq!(batch[idx], single);
            let span = &flat[offsets[idx]..offsets[idx + 1]];
            assert_eq!(span, single.as_slice());
        }
    }
}
