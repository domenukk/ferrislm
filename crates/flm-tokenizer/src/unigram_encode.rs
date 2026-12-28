//! Unigram encoding, Viterbi dynamic programming, byte fallback, and `Tokenizer` trait implementation.

use flm_common::{Error, Result};

use crate::{
    bpe_constants::Tokenizer,
    unigram::{
        ADDED_TOKEN_DEFAULT_SCORE, ASCII_SPACE_CHAR, BYTE_HEX_DIGITS, BYTE_TOKEN_PREFIX,
        BYTE_TOKEN_SUFFIX, HEX_RADIX, NO_BACKPTR, SPIECE_UNDERLINE, UTF8_CHAR_MAX_BYTES,
        UnigramTokenizer,
    },
    workspace::{DecodeOptions, EncodeOptions, EncodeScratch},
};

impl UnigramTokenizer {
    /// Encode a normalized `SentencePiece` text chunk using single-pass `PopcountTrie` Viterbi DP
    /// over reusable [`EncodeScratch`] buffers.
    pub(crate) fn encode_chunk(
        &self,
        chunk: &str,
        ws: &mut EncodeScratch,
        out_tokens: &mut Vec<u32>,
    ) -> Result<()> {
        if chunk.is_empty() {
            return Ok(());
        }

        if self.min_score < -100.0 {
            return self.encode_spm_bpe_chunk(chunk, out_tokens);
        }
        let str_len = chunk.len();
        let bytes = chunk.as_bytes();
        if bytes.len() == 1 {
            if let Some(token_id) = self.trie.lookup_exact(bytes)
                && !self.special_tokens.contains(&token_id)
            {
                out_tokens.push(token_id);
                return Ok(());
            }
        } else if self.max_regular_score <= 0.0
            && !bytes.contains(&b'<')
            && let Some((token_id, score)) = self.trie.lookup_exact_with_score(bytes)
            && !self.special_tokens.contains(&token_id)
        {
            let score_f64 = f64::from(score);
            if score_f64 > 2.0 * self.max_regular_score {
                out_tokens.push(token_id);
                return Ok(());
            }
        }
        ws.dp_score.clear();
        ws.dp_score.resize(str_len + 1, -f64::INFINITY);
        ws.dp_prev.clear();
        ws.dp_prev.resize(str_len + 1, (NO_BACKPTR, 0));
        if let Some(first_score) = ws.dp_score.get_mut(0) {
            *first_score = ADDED_TOKEN_DEFAULT_SCORE;
        }

        let dp_scores = ws.dp_score.as_mut_slice();
        let dp_prevs = ws.dp_prev.as_mut_slice();

        for start_byte in 0..str_len {
            let cur_score = match dp_scores.get(start_byte) {
                Some(&score) if !score.is_infinite() => score,
                _ => continue,
            };
            let Some(suffix) = bytes.get(start_byte..) else {
                continue;
            };
            let Ok(start_u32) = u32::try_from(start_byte) else {
                continue;
            };

            self.trie
                .for_each_prefix(suffix, |match_len, token_id, score| {
                    if self.special_tokens.contains(&token_id) {
                        return;
                    }
                    let end_byte = start_byte + match_len;
                    let cand_score = cur_score + score;
                    if let Some(existing) = dp_scores.get_mut(end_byte)
                        && cand_score > *existing
                    {
                        *existing = cand_score;
                        if let Some(prev_slot) = dp_prevs.get_mut(end_byte) {
                            *prev_slot = (start_u32, token_id);
                        }
                    }
                });
        }

        if let Some(&(last_prev, _)) = ws.dp_prev.get(str_len)
            && last_prev != NO_BACKPTR
        {
            ws.dp_path.clear();
            let mut curr = str_len;
            while curr > 0 {
                if let Some(&(prev_byte, token_id)) = ws.dp_prev.get(curr)
                    && prev_byte != NO_BACKPTR
                {
                    ws.dp_path.push(token_id);
                    curr = prev_byte as usize;
                } else {
                    break;
                }
            }
            if curr == 0 {
                ws.dp_path.reverse();
                out_tokens.extend_from_slice(&ws.dp_path);
                return Ok(());
            }
        }

        self.encode_byte_fallback(chunk, out_tokens)
    }

    pub(crate) fn encode_plain_segment(
        &self,
        segment: &str,
        prepend_underline: bool,
        ws: &mut EncodeScratch,
        out_tokens: &mut Vec<u32>,
    ) -> Result<()> {
        if segment.is_empty() {
            return Ok(());
        }
        ws.norm_text.clear();
        if let Some(ref norm) = self.normalizer {
            return self.encode_normalized_segment(
                norm,
                segment,
                prepend_underline,
                ws,
                out_tokens,
            );
        }

        if !self.has_embedded_spiece() {
            return self.encode_word_split_segment(segment, prepend_underline, ws, out_tokens);
        }

        if prepend_underline
            && !segment.starts_with(ASCII_SPACE_CHAR)
            && !segment.starts_with(SPIECE_UNDERLINE)
        {
            ws.norm_text.push(SPIECE_UNDERLINE);
        }
        for ch in segment.chars() {
            if ch == ASCII_SPACE_CHAR {
                ws.norm_text.push(SPIECE_UNDERLINE);
            } else {
                ws.norm_text.push(ch);
            }
        }
        let norm_owned: String = std::mem::take(&mut ws.norm_text);
        let res = self.encode_chunk(&norm_owned, ws, out_tokens);
        ws.norm_text = norm_owned;
        res
    }

    fn encode_normalized_segment(
        &self,
        norm: &crate::normalizer::Normalizer,
        segment: &str,
        prepend_underline: bool,
        ws: &mut EncodeScratch,
        out_tokens: &mut Vec<u32>,
    ) -> Result<()> {
        if prepend_underline
            && !segment.starts_with(ASCII_SPACE_CHAR)
            && !segment.starts_with(SPIECE_UNDERLINE)
        {
            ws.text_buf.clear();
            ws.text_buf.push(ASCII_SPACE_CHAR);
            ws.text_buf.push_str(segment);
            norm.normalize(&ws.text_buf, &mut ws.norm_text);
        } else {
            norm.normalize(segment, &mut ws.norm_text);
        }
        let norm_owned: String = std::mem::take(&mut ws.norm_text);
        let res = if self.has_embedded_spiece() {
            self.encode_chunk(&norm_owned, ws, out_tokens)
        } else {
            self.encode_spiece_split_chunks(&norm_owned, ws, out_tokens)
        };
        ws.norm_text = norm_owned;
        res
    }

    fn encode_spiece_split_chunks(
        &self,
        norm_owned: &str,
        ws: &mut EncodeScratch,
        out_tokens: &mut Vec<u32>,
    ) -> Result<()> {
        let mut start = 0usize;
        let mut char_indices = norm_owned.char_indices();
        char_indices.next();
        for (idx, ch) in char_indices {
            if ch == SPIECE_UNDERLINE {
                if let Some(sub) = norm_owned.get(start..idx) {
                    self.encode_chunk(sub, ws, out_tokens)?;
                }
                start = idx;
            }
        }
        if let Some(sub) = norm_owned.get(start..) {
            self.encode_chunk(sub, ws, out_tokens)?;
        }
        Ok(())
    }

    fn encode_word_split_segment(
        &self,
        segment: &str,
        prepend_underline: bool,
        ws: &mut EncodeScratch,
        out_tokens: &mut Vec<u32>,
    ) -> Result<()> {
        let mut word_start = 0usize;
        let mut need_underline = prepend_underline
            && !segment.starts_with(ASCII_SPACE_CHAR)
            && !segment.starts_with(SPIECE_UNDERLINE);
        for (idx, &byte) in segment.as_bytes().iter().enumerate() {
            if byte == b' ' || byte == b'\n' {
                let word = segment.get(word_start..idx).unwrap_or("");
                if !word.is_empty() || need_underline {
                    ws.norm_text.clear();
                    if need_underline {
                        ws.norm_text.push(SPIECE_UNDERLINE);
                    }
                    ws.norm_text.push_str(word);
                    let chunk_owned: String = std::mem::take(&mut ws.norm_text);
                    self.encode_chunk(&chunk_owned, ws, out_tokens)?;
                    ws.norm_text = chunk_owned;
                }
                if byte == b'\n' {
                    self.encode_chunk("\n", ws, out_tokens)?;
                    need_underline = false;
                } else {
                    need_underline = true;
                }
                word_start = idx + 1;
            }
        }
        if let Some(word) = segment.get(word_start..)
            && (!word.is_empty() || need_underline)
        {
            ws.norm_text.clear();
            if need_underline {
                ws.norm_text.push(SPIECE_UNDERLINE);
            }
            ws.norm_text.push_str(word);
            let chunk_owned: String = std::mem::take(&mut ws.norm_text);
            self.encode_chunk(&chunk_owned, ws, out_tokens)?;
            ws.norm_text = chunk_owned;
        }
        Ok(())
    }

    pub(crate) fn encode_byte_fallback(
        &self,
        chunk: &str,
        out_tokens: &mut Vec<u32>,
    ) -> Result<()> {
        const HEX_DIGITS: &[u8; 16] = b"0123456789ABCDEF";
        for ch in chunk.chars() {
            let mut buf = [0u8; UTF8_CHAR_MAX_BYTES];
            let s = ch.encode_utf8(&mut buf);
            if let Some(token_id) = self.trie.lookup_exact(s.as_bytes())
                && !self.special_tokens.contains(&token_id)
            {
                out_tokens.push(token_id);
            } else if self.byte_fallback {
                for &b in s.as_bytes() {
                    let hi = HEX_DIGITS.get(usize::from(b >> 4)).copied().unwrap_or(b'0');
                    let lo = HEX_DIGITS
                        .get(usize::from(b & 0x0F))
                        .copied()
                        .unwrap_or(b'0');
                    let hex_buf = [b'<', b'0', b'x', hi, lo, b'>'];
                    if let Some(token_id) = self.trie.lookup_exact(&hex_buf)
                        && !self.special_tokens.contains(&token_id)
                    {
                        out_tokens.push(token_id);
                    } else if let Some(unk) = self.unk_token {
                        out_tokens.push(unk);
                    } else {
                        return Err(Error::Config(format!(
                            "Unencodable byte 0x{b:02X} in Unigram tokenizer and no unk_token configured"
                        )));
                    }
                }
            } else if let Some(unk) = self.unk_token {
                out_tokens.push(unk);
            } else {
                return Err(Error::Config(format!(
                    "Unencodable character '{ch}' in Unigram tokenizer and no unk_token configured"
                )));
            }
        }
        Ok(())
    }

    fn encode_spm_bpe_chunk(&self, chunk: &str, out_tokens: &mut Vec<u32>) -> Result<()> {
        let bytes = chunk.as_bytes();
        let mut symbols: Vec<SpmSymbol> = Vec::new();
        for (byte_idx, ch) in chunk.char_indices() {
            let idx = symbols.len();
            let prev = idx.checked_sub(1);
            symbols.push(SpmSymbol {
                prev,
                next: None,
                start: byte_idx,
                len: ch.len_utf8(),
            });
        }
        let n_syms = symbols.len();
        for i in 0..n_syms.saturating_sub(1) {
            if let Some(sym) = symbols.get_mut(i) {
                sym.next = Some(i + 1);
            }
        }

        let mut heap = std::collections::BinaryHeap::new();
        let try_push = |left: usize,
                        right: usize,
                        syms: &[SpmSymbol],
                        heap: &mut std::collections::BinaryHeap<SpmBigram>| {
            if let (Some(l_sym), Some(r_sym)) = (syms.get(left), syms.get(right))
                && l_sym.len > 0
                && r_sym.len > 0
                && let Some(slice) = bytes.get(l_sym.start..l_sym.start + l_sym.len + r_sym.len)
                && let Some((id, score)) = self.trie.lookup_exact_with_score(slice)
                && !self.special_tokens.contains(&id)
            {
                heap.push(SpmBigram {
                    score_bits: score.to_bits(),
                    left,
                    right,
                    size: slice.len(),
                });
            }
        };

        for i in 1..n_syms {
            try_push(i - 1, i, &symbols, &mut heap);
        }

        while let Some(bigram) = heap.pop() {
            let (Some(&l_sym), Some(&r_sym)) =
                (symbols.get(bigram.left), symbols.get(bigram.right))
            else {
                continue;
            };
            if l_sym.len == 0 || r_sym.len == 0 || l_sym.len + r_sym.len != bigram.size {
                continue;
            }
            if let Some(left_mut) = symbols.get_mut(bigram.left) {
                left_mut.len += r_sym.len;
                left_mut.next = r_sym.next;
            }
            if let Some(right_mut) = symbols.get_mut(bigram.right) {
                right_mut.len = 0;
            }
            if let Some(next_idx) = r_sym.next
                && let Some(next_mut) = symbols.get_mut(next_idx)
            {
                next_mut.prev = Some(bigram.left);
            }
            if let Some(prev_idx) = l_sym.prev {
                try_push(prev_idx, bigram.left, &symbols, &mut heap);
            }
            if let Some(next_idx) = r_sym.next {
                try_push(bigram.left, next_idx, &symbols, &mut heap);
            }
        }

        let mut cur = if symbols.is_empty() { None } else { Some(0) };
        while let Some(idx) = cur {
            let Some(&sym) = symbols.get(idx) else {
                break;
            };
            if sym.len > 0
                && let Some(sub) = chunk.get(sym.start..sym.start + sym.len)
            {
                if let Some(id) = self.trie.lookup_exact(sub.as_bytes())
                    && !self.special_tokens.contains(&id)
                {
                    out_tokens.push(id);
                } else {
                    self.encode_byte_fallback(sub, out_tokens)?;
                }
            }
            cur = sym.next;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct SpmSymbol {
    prev: Option<usize>,
    next: Option<usize>,
    start: usize,
    len: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SpmBigram {
    score_bits: u32,
    left: usize,
    right: usize,
    size: usize,
}

impl Ord for SpmBigram {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        f32::from_bits(self.score_bits)
            .total_cmp(&f32::from_bits(other.score_bits))
            .then_with(|| other.left.cmp(&self.left))
            .then_with(|| other.right.cmp(&self.right))
    }
}

impl PartialOrd for SpmBigram {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Tokenizer for UnigramTokenizer {
    fn encode_into(
        &self,
        text: &str,
        options: EncodeOptions,
        scratch: &mut EncodeScratch,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        if options.add_special
            && self.add_bos_token
            && let Some(bos) = self.bos_token
        {
            out.push(bos);
        }

        if text.is_empty() {
            if options.add_special
                && self.add_eos_token
                && let Some(eos) = self.eos_token
            {
                out.push(eos);
            }
            return Ok(());
        }

        if options.parse_special {
            let mut cursor = 0usize;
            let mut starts_input = true;
            while cursor < text.len() {
                let Some(found) = self.added_tokens.find_from(text, cursor) else {
                    if let Some(tail) = text.get(cursor..) {
                        self.encode_plain_segment(
                            tail,
                            self.prepend_scheme.prepends(starts_input),
                            scratch,
                            out,
                        )?;
                    }
                    break;
                };
                if let Some(segment) = text.get(cursor..found.start)
                    && !segment.is_empty()
                {
                    self.encode_plain_segment(
                        segment,
                        self.prepend_scheme.prepends(starts_input),
                        scratch,
                        out,
                    )?;
                }
                out.push(found.id);
                cursor = found.end.max(cursor.saturating_add(1));
                starts_input = false;
            }
        } else {
            self.encode_plain_segment(text, self.prepend_scheme.prepends(true), scratch, out)?;
        }

        if options.add_special
            && self.add_eos_token
            && let Some(eos) = self.eos_token
        {
            out.push(eos);
        }
        Ok(())
    }

    fn decode_into(&self, ids: &[u32], options: DecodeOptions, out: &mut Vec<u8>) -> Result<()> {
        for &id in ids {
            if options.skip_special && self.special_tokens.contains(&id) {
                continue;
            }
            let bytes = self.id_to_bytes.get(id).ok_or_else(|| {
                Error::Config(format!(
                    "Unknown token ID {id} encountered during Unigram decoding"
                ))
            })?;
            let piece = std::str::from_utf8(bytes).map_err(|err| {
                Error::Config(format!("Invalid UTF-8 token piece for id {id}: {err}"))
            })?;

            if let Some(hex_str) = piece
                .strip_prefix(BYTE_TOKEN_PREFIX)
                .and_then(|s| s.strip_suffix(BYTE_TOKEN_SUFFIX))
                && hex_str.len() == BYTE_HEX_DIGITS
            {
                let b = u8::from_str_radix(hex_str, HEX_RADIX).map_err(|err| {
                    Error::Config(format!(
                        "Invalid hex byte token piece '{piece}' (id {id}): {err}"
                    ))
                })?;
                out.push(b);
                continue;
            }

            for ch in piece.chars() {
                if ch == SPIECE_UNDERLINE {
                    out.push(b' ');
                } else {
                    let mut tmp = [0u8; UTF8_CHAR_MAX_BYTES];
                    let s = ch.encode_utf8(&mut tmp);
                    out.extend_from_slice(s.as_bytes());
                }
            }
        }

        Ok(())
    }

    fn decode(&self, tokens: &[u32], skip_special: bool) -> Result<String> {
        let bytes = self.decode_bytes(tokens, skip_special)?;
        String::from_utf8(bytes).map_err(|e| Error::Config(format!("Invalid UTF-8: {e}")))
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn eos_token_id(&self) -> Option<u32> {
        self.eos_token
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.eos_tokens
    }

    fn is_eos(&self, token: u32) -> bool {
        self.eos_token == Some(token) || self.eos_tokens.contains(&token)
    }

    fn bos_token_id(&self) -> Option<u32> {
        self.bos_token
    }
}
