//! Greedy logit argmax helper for speculative and distributed verification (`L152.C.1`).

/// Return the greedy argmax token ID across `logits` (`0` when `logits` is empty).
#[must_use]
pub fn argmax_logits(logits: &[f32]) -> u32 {
    let mut best_val = f32::NEG_INFINITY;
    let mut best_idx = 0usize;
    for (i, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = i;
        }
    }
    match u32::try_from(best_idx).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    }
}
