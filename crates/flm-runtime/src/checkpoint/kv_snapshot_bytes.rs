//! Host byte accounting and KV-free copies for full-attention KV snapshots (`L153.H.3`).

use super::{ContextCheckpoint, FullAttentionKvSnapshot};

impl FullAttentionKvSnapshot {
    /// Host bytes held by this snapshot's cached KV words.
    #[must_use]
    pub fn state_bytes(&self) -> usize {
        match self {
            Self::None => 0,
            Self::Gqa { k, v, .. } => k.len().saturating_add(v.len()) * size_of::<f32>(),
            Self::Mla {
                pages, remainder, ..
            } => {
                let page_words: usize = pages.iter().map(Vec::len).sum();
                page_words.saturating_add(remainder.len()) * size_of::<f32>()
            }
        }
    }
}

impl ContextCheckpoint {
    /// Copy of this checkpoint without its full-attention KV snapshots: the same result as
    /// `clone()` followed by [`Self::clear_attention_kv`], without copying the KV first.
    #[must_use]
    pub fn clone_without_attention_kv(&self) -> Self {
        Self {
            position: self.position,
            prefix_hash: self.prefix_hash,
            token_prefix: self.token_prefix.clone(),
            logits: self.logits.clone(),
            last_hidden: self.last_hidden.clone(),
            h: self.h.clone(),
            prev_topk: self.prev_topk.clone(),
            prev_prev_topk: self.prev_prev_topk.clone(),
            layer_m_in: self.layer_m_in.clone(),
            layers: self.layers.clone(),
            attention_kv: vec![FullAttentionKvSnapshot::None; self.attention_kv.len()],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ContextCheckpoint, FullAttentionKvSnapshot};
    use crate::{checkpoint::LayerCheckpointState, prefix_cache::PrefixHash};

    #[test]
    fn clone_without_attention_kv_matches_clone_then_clear() {
        let checkpoint = ContextCheckpoint {
            position: 3,
            prefix_hash: PrefixHash::from_tokens(&[1, 2, 3]),
            token_prefix: vec![1, 2, 3],
            logits: vec![0.5, -0.25],
            last_hidden: vec![1.0; 4],
            h: vec![2.0; 4],
            prev_topk: vec![Some(vec![1, 2]), None],
            prev_prev_topk: vec![None, Some(vec![3])],
            layer_m_in: vec![vec![0.1; 4], vec![0.2; 4]],
            layers: vec![
                LayerCheckpointState::Kda {
                    conv_q: vec![1.0; 3],
                    conv_k: vec![2.0; 3],
                    conv_v: vec![3.0; 3],
                    ssm: vec![4.0; 8],
                },
                LayerCheckpointState::FullAttention,
            ],
            attention_kv: vec![
                FullAttentionKvSnapshot::None,
                FullAttentionKvSnapshot::Gqa {
                    k: vec![1.0; 16],
                    v: vec![2.0; 16],
                    len: 2,
                    kv_heads: 2,
                    head_dim: 4,
                    max_seq_len: 8,
                    precision: flm_common::KvPrecision::default(),
                },
            ],
        };
        let mut expected = checkpoint.clone();
        expected.clear_attention_kv();

        let lean = checkpoint.clone_without_attention_kv();

        assert_eq!(lean, expected);
        assert_eq!(lean.attention_kv.len(), checkpoint.attention_kv.len());
        assert!(lean.attention_kv.iter().all(|kv| kv.state_bytes() == 0));
        assert!(
            checkpoint
                .attention_kv
                .get(1)
                .is_some_and(|kv| kv.state_bytes() > 0),
            "the source checkpoint keeps its KV"
        );
    }
}
