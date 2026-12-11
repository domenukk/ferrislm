// verification-level: V5
//! [`GqaKvCache::recent_rows_have_nan`] checks exactly the rows of the last appended tokens, for
//! linear and wrapped ring caches, so the per-step decode NaN guard can skip rescanning the whole
//! history. Block-quantized precisions cannot store a NaN (packing absorbs it), so they are only
//! checked for agreement with the full scan. [`GqaKvCache::unpack_kv_f32_parallel`] (the batched
//! prefill's attention read) must equal the serial unpack for every precision and layout.
#![cfg(test)]

use flm_model::modules::gqa::cache::{GqaKvCache, GqaKvPrecision, KvLayout};

const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 8;
const STRIDE: usize = KV_HEADS * HEAD_DIM;
const WINDOW: usize = 4;
/// Enough tokens to wrap a [`WINDOW`]-token ring more than once.
const TOKENS: usize = 11;
/// Precisions whose storage keeps a NaN.
const NAN_PRESERVING: [GqaKvPrecision; 2] = [GqaKvPrecision::F32, GqaKvPrecision::Bf16];
/// Block-quantized precisions (decoded through the unpack path).
const BLOCK_QUANTIZED: [GqaKvPrecision; 2] = [GqaKvPrecision::Q8_0, GqaKvPrecision::Q4_0];
/// Tokens spanning several parallel unpack chunks plus a ragged tail.
const UNPACK_TOKENS: usize = 37;

fn clean_token(t: usize) -> Vec<f32> {
    (0..STRIDE)
        .map(|i| f32::from(u16::try_from(t * STRIDE + i).expect("small index")) * 0.01)
        .collect()
}

fn layouts() -> [KvLayout; 2] {
    [
        KvLayout::Linear { capacity: 0 },
        KvLayout::Ring {
            window: WINDOW,
            ubatch_slack: 0,
        },
    ]
}

#[test]
fn recent_rows_see_only_the_newest_tokens() {
    for prec in NAN_PRESERVING {
        for layout in layouts() {
            let mut cache =
                GqaKvCache::with_precision(KV_HEADS, HEAD_DIM, prec).with_layout(layout);
            for t in 0..TOKENS {
                let tok = clean_token(t);
                cache.append_token_f32(&tok, &tok);
                assert!(
                    !cache.recent_rows_have_nan(1),
                    "{prec:?} {layout:?} clean token {t}"
                );
            }
            let mut poisoned = clean_token(TOKENS);
            if let Some(slot) = poisoned.get_mut(STRIDE - 1) {
                *slot = f32::NAN;
            }
            let clean = clean_token(TOKENS);
            cache.append_token_f32(&clean, &poisoned);
            assert!(
                cache.recent_rows_have_nan(1),
                "{prec:?} {layout:?}: NaN value row"
            );
            assert!(cache.has_nan(), "{prec:?} {layout:?}: full scan agrees");

            let next = clean_token(TOKENS + 1);
            cache.append_token_f32(&next, &next);
            assert!(
                !cache.recent_rows_have_nan(1),
                "{prec:?} {layout:?}: newest row is clean"
            );
            assert!(
                cache.recent_rows_have_nan(2),
                "{prec:?} {layout:?}: span reaches the NaN row"
            );
        }
    }
}

#[test]
fn block_quantized_recent_rows_agree_with_full_scan() {
    for prec in BLOCK_QUANTIZED {
        for layout in layouts() {
            let mut cache =
                GqaKvCache::with_precision(KV_HEADS, HEAD_DIM, prec).with_layout(layout);
            for t in 0..TOKENS {
                let tok = clean_token(t);
                cache.append_token_f32(&tok, &tok);
                assert_eq!(
                    cache.recent_rows_have_nan(1),
                    cache.has_nan(),
                    "{prec:?} {layout:?} token {t}"
                );
            }
        }
    }
}

#[test]
fn recent_rows_on_empty_cache_and_oversized_span() {
    let mut cache = GqaKvCache::with_precision(KV_HEADS, HEAD_DIM, GqaKvPrecision::Bf16);
    assert!(!cache.recent_rows_have_nan(1), "empty cache");
    let tok = clean_token(0);
    cache.append_token_f32(&tok, &tok);
    assert!(
        !cache.recent_rows_have_nan(TOKENS),
        "span clamps to stored tokens"
    );
}

#[test]
fn parallel_unpack_matches_serial_unpack() {
    for prec in NAN_PRESERVING.into_iter().chain(BLOCK_QUANTIZED) {
        for layout in layouts() {
            let mut cache =
                GqaKvCache::with_precision(KV_HEADS, HEAD_DIM, prec).with_layout(layout);
            let (k_empty, v_empty) = cache.unpack_kv_f32_parallel();
            assert!(k_empty.is_empty() && v_empty.is_empty(), "{prec:?} empty");
            for t in 0..UNPACK_TOKENS {
                let key = clean_token(t);
                let value: Vec<f32> = key.iter().map(|k| -k).collect();
                cache.append_token_f32(&key, &value);
            }
            let (k_par, v_par) = cache.unpack_kv_f32_parallel();
            assert_eq!(k_par, cache.unpack_k_f32(), "{prec:?} {layout:?} keys");
            assert_eq!(v_par, cache.unpack_v_f32(), "{prec:?} {layout:?} values");
        }
    }
}
