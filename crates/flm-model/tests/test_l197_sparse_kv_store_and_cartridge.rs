// verification-level: V0
//! Integration tests for `Track L197.B-1`: `SparseKvPageIndex`, 4 KiB-aligned `KvColdPageStore`,
//! `check_cartridge_eligibility`, BOS-sink stripping, `FLMIKV1` persistence, range slicing, and
//! zero-double-quantization mounting (`docs/design/numerics_and_quant.md` §6.12,
//! `docs/design/prefix_cache.md` §17).

#![forbid(unsafe_code)]

use std::{error::Error, fs::OpenOptions, io::Write, sync::Arc};

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, DType, DenseMlpSpec, Dims,
    GqaRopeMode, GqaSpec, HeadCount, KdaSpec, LayerIdx, LayerPlan, Mamba2Spec, MlaSpec, MlpKind,
    MlpSpec, ModelSpec, NormKind, NormSpec, QuantScheme, ResidencyPolicy, RopeScaling, RopeSpec,
    RopeStyle, Rwkv7Spec, SparseCentroidMode, SparseKvMode, SparseKvPolicy, WindowSize,
    policy::wht_kv4_words_for_elements,
};
#[cfg(any(target_os = "linux", target_os = "android"))]
use flm_model::modules::sparse_kv::linux_o_direct_flag;
use flm_model::modules::sparse_kv::{
    BOS_SINK_STRIP_TOKENS, CARTRIDGE_HEADER_BYTES, CARTRIDGE_MAGIC, COLD_PAGE_ALIGNMENT_BYTES,
    COLD_PAGE_HEADER_BYTES, CartridgeEligibilityError, CartridgeGlobalLayer, CartridgeSlicePlan,
    CartridgeSwaLayer, ColdPageBackend, FlmKvCartridge, KvColdPageStore, MemoryColdPageStore,
    PageResidency, SealedWhtKv4Page, SparseGqaDecodeConfig, SparseKvPageIndex,
    SparseMlaDecodeConfig, check_cartridge_eligibility, plan_cartridge_slice, strip_bos_sink_rows,
};
use flm_ops::kernels::wht_kv::MlaKvBWeightsRef;
use flm_quant::{BF16_SIGN_SHIFT, f32_to_bf16_bits, wht_kv::WhtKeyDcMean};
use flm_safetensors::SliceSource;

type TestResult = Result<(), Box<dyn Error>>;

const PAGE_TOKENS: usize = 16;
const ANCHOR_TOKENS: usize = 16;
const RECENT_WINDOW: usize = 16;
const TOP_K_PAGES: usize = 2;
const HEAD_DIM: usize = 64;
const NUM_Q_HEADS: usize = 4;
const NUM_KV_HEADS: usize = 2;
const TOTAL_PAGES: usize = 10;
const TOTAL_TOKENS: usize = PAGE_TOKENS * TOTAL_PAGES;
const NEEDLE_TOKEN_POS: usize = PAGE_TOKENS * 2 + 5;
const NEEDLE_FAR_PAGE: u32 = 1;
const NEEDLE_SCALE: f32 = 8.0;
const NOISE_SCALE: f32 = 0.08;
const INV_U16: f32 = 1.0 / 65_536.0;
const GQA_SCALE: f32 = 0.125;
const SINK_LOGIT: f32 = -1.5;

const MLA_RANK: usize = 64;
const MLA_ROPE_DIM: usize = 16;
const MLA_NOPE_DIM: usize = 16;
const MLA_V_DIM: usize = 16;
const MLA_HEADS: usize = 2;
const MLA_Q4_GROUP: usize = 64;

const MODEL_FP_A: [u8; 32] = [0x11; 32];
const MODEL_FP_B: [u8; 32] = [0x22; 32];
const TOK_FP_A: [u8; 32] = [0x33; 32];
const TOK_FP_B: [u8; 32] = [0x44; 32];
const CONTENT_HASH: [u8; 32] = [0x55; 32];

struct DetRng {
    state: u64,
}

impl DetRng {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_signed(&mut self, scale: f32) -> f32 {
        let [b0, b1, ..] = (self.next_u64() >> 48).to_le_bytes();
        let u = f32::from(u16::from_le_bytes([b0, b1])) * INV_U16;
        (u * 2.0 - 1.0) * scale
    }

    fn fill(&mut self, len: usize, scale: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _idx in 0..len {
            out.push(self.next_signed(scale));
        }
        out
    }
}

const fn sparse_policy(
    centroids: SparseCentroidMode,
    hot_budget_bytes: Option<u64>,
) -> SparseKvPolicy {
    SparseKvPolicy {
        mode: SparseKvMode::WhtSketchTopK,
        page_tokens: Some(PAGE_TOKENS),
        top_k_pages: Some(TOP_K_PAGES),
        recent_window: RECENT_WINDOW,
        anchor_tokens: ANCHOR_TOKENS,
        centroids,
        hot_budget_bytes,
    }
}

fn flip_byte(buf: &mut [u8], idx: usize) -> TestResult {
    let len = buf.len();
    let slot = buf
        .get_mut(idx)
        .ok_or_else(|| format!("flip index {idx} out of bounds (len={len})"))?;
    *slot ^= 0x01;
    Ok(())
}

fn base_spec(attn_cfgs: Vec<AttentionSpec>, layers: Vec<LayerPlan>) -> ModelSpec {
    ModelSpec {
        arch: ArchId::LLAMA4,
        dims: Dims {
            hidden_size: 256,
            vocab_size: 1_024,
            num_hidden_layers: layers.len(),
            max_position_embeddings: 8_192,
            tie_word_embeddings: false,
        },
        layers,
        attn_cfgs,
        mlp_cfgs: vec![MlpSpec::Dense(DenseMlpSpec {
            intermediate: 512,
            act: ActKind::Swiglu,
        })],
        rope: RopeSpec {
            theta: 500_000.0,
            style: RopeStyle::Neox,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
        },
        norm: NormSpec {
            eps: 1.0e-5,
            kind: NormKind::RmsNorm,
        },
        quant: QuantScheme::Plain { dtype: DType::BF16 },
        residency: ResidencyPolicy::Resident,
        quirks: ArchQuirks::default(),
    }
}

fn make_gqa(sliding_window: Option<usize>, rope_mode: GqaRopeMode) -> AttentionSpec {
    AttentionSpec::Gqa(GqaSpec {
        q_heads: HeadCount::new(NUM_Q_HEADS),
        kv_heads: HeadCount::new(NUM_KV_HEADS),
        head_dim: HEAD_DIM,
        qkv_bias: false,
        qk_norm: None,
        sliding_window: sliding_window.map(WindowSize::new),
        logit_softcap: None,
        attn_output_gate: false,
        rope_mode,
    })
}

const fn plan_row(idx: usize, kind: AttentionKind, cfg: u16) -> LayerPlan {
    LayerPlan::new(
        LayerIdx::new(idx),
        kind,
        CfgIdx::new(cfg),
        MlpKind::Dense,
        CfgIdx::new(0),
    )
}

#[cfg(any(target_os = "linux", target_os = "android"))]
#[test]
fn test_linux_o_direct_constant_matches_libc() {
    assert_eq!(linux_o_direct_flag(), libc::O_DIRECT);
}

#[test]
fn test_gqa_cold_spill_needle_retrieval_matches_all_hot_and_centroids() -> TestResult {
    let dir = tempfile::tempdir()?;
    let cold_path = dir.path().join("kv_cold.bin");
    let store = Arc::new(KvColdPageStore::create_file(&cold_path)?);

    let row_dim = NUM_KV_HEADS * HEAD_DIM;
    let words_per_tok = NUM_KV_HEADS * wht_kv4_words_for_elements(HEAD_DIM);
    let single_page_bytes = u64::try_from(PAGE_TOKENS * words_per_tok * 2 * 4)?;
    // Budget allows 1 anchor + 1 recent + 1 hot far page = 3 pages hot; remaining 7 far pages spill.
    let hot_budget = single_page_bytes * 3;

    let mut rng = DetRng::new(0x197B_0001);
    let needle_k = rng.fill(HEAD_DIM, NEEDLE_SCALE);
    let needle_v: Vec<f32> = (0..HEAD_DIM)
        .map(|d| if d % 2 == 0 { 3.5 } else { -2.5 })
        .collect();

    let mut raw_keys = Vec::with_capacity(TOTAL_TOKENS * row_dim);
    let mut raw_vals = Vec::with_capacity(TOTAL_TOKENS * row_dim);
    for t in 0..TOTAL_TOKENS {
        let mut k = rng.fill(row_dim, NOISE_SCALE);
        let mut v = rng.fill(row_dim, NOISE_SCALE);
        if t == NEEDLE_TOKEN_POS {
            for g in 0..NUM_KV_HEADS {
                let r = g * HEAD_DIM..(g + 1) * HEAD_DIM;
                k.get_mut(r.clone())
                    .ok_or("needle k slice OOB")?
                    .copy_from_slice(&needle_k);
                v.get_mut(r)
                    .ok_or("needle v slice OOB")?
                    .copy_from_slice(&needle_v);
            }
        }
        raw_keys.extend_from_slice(&k);
        raw_vals.extend_from_slice(&v);
    }
    let dc_mean = WhtKeyDcMean::from_keys(&raw_keys, row_dim)?;

    for centroid_mode in [SparseCentroidMode::Disabled, SparseCentroidMode::Enabled] {
        let mut cold_idx = SparseKvPageIndex::new_gqa(
            0,
            sparse_policy(centroid_mode, Some(hot_budget)),
            NUM_KV_HEADS,
            HEAD_DIM,
            Some(dc_mean.clone()),
            Some(Arc::clone(&store)),
        )?;
        let mut hot_idx = SparseKvPageIndex::new_gqa(
            0,
            sparse_policy(centroid_mode, None),
            NUM_KV_HEADS,
            HEAD_DIM,
            Some(dc_mean.clone()),
            None,
        )?;

        for t in 0..TOTAL_TOKENS {
            let r = t * row_dim..(t + 1) * row_dim;
            let k_row = raw_keys.get(r.clone()).ok_or("k row OOB")?;
            let v_row = raw_vals.get(r).ok_or("v row OOB")?;
            let sealed_c = cold_idx.append_gqa_token(k_row, v_row)?;
            let sealed_h = hot_idx.append_gqa_token(k_row, v_row)?;
            assert_eq!(sealed_c, sealed_h);
        }

        let before = cold_idx.telemetry();
        assert_eq!(before.total_tokens, TOTAL_TOKENS);
        assert_eq!(before.sealed_pages, TOTAL_PAGES);
        assert!(
            before.evictions >= 7,
            "expected >=7 evictions, got {}",
            before.evictions
        );
        assert_eq!(before.cold_pages, usize::try_from(before.evictions)?);
        assert!(
            before.hot_kv4_bytes <= hot_budget,
            "hot_kv4_bytes {} exceeded budget {hot_budget}",
            before.hot_kv4_bytes
        );
        assert!(before.sketch_bytes > 0);
        assert!(before.cold_spilled_bytes > 0);
        assert_eq!(
            before.cold_spilled_bytes % (COLD_PAGE_ALIGNMENT_BYTES as u64),
            0
        );
        assert_eq!(
            before.centroid_bytes > 0,
            matches!(centroid_mode, SparseCentroidMode::Enabled)
        );
        // Page 0 (anchor) and page 9 (recent) must stay Hot; page 2 (needle) must be Cold.
        assert!(matches!(
            cold_idx
                .sealed_pages()
                .first()
                .ok_or("missing page 0")?
                .residency,
            PageResidency::Hot(_)
        ));
        assert!(matches!(
            cold_idx
                .sealed_pages()
                .get(2)
                .ok_or("missing page 2")?
                .residency,
            PageResidency::Cold(_)
        ));
        assert!(matches!(
            cold_idx
                .sealed_pages()
                .last()
                .ok_or("missing last page")?
                .residency,
            PageResidency::Hot(_)
        ));

        let mut q = Vec::with_capacity(NUM_Q_HEADS * HEAD_DIM);
        for _ in 0..NUM_Q_HEADS {
            q.extend_from_slice(&needle_k);
        }
        let mut q_rot = q.clone();
        for head in q_rot.as_chunks_mut::<HEAD_DIM>().0 {
            flm_quant::wht_kv::wht_rotate_row_inplace(head, HEAD_DIM)?;
        }

        // Dense bypass check when seq_len <= anchor + top_k*page + recent (16 + 32 + 16 = 64).
        let bypass = cold_idx.select_pages_for_query(&q_rot, 64)?;
        assert!(!bypass.is_sparse_active);

        let sel = cold_idx.select_pages_for_query(&q_rot, TOTAL_TOKENS)?;
        assert!(sel.is_sparse_active);
        for g in 0..NUM_KV_HEADS {
            let picked = sel.group_selected_pages(g)?;
            assert!(
                picked.contains(&NEEDLE_FAR_PAGE),
                "group {g} failed to pick needle far page {NEEDLE_FAR_PAGE}: {picked:?}"
            );
        }

        let decode_cfg = SparseGqaDecodeConfig {
            num_heads: NUM_Q_HEADS,
            scale: GQA_SCALE,
            softcap: 0.0,
            sliding_window: 0,
            sink_logit: Some(SINK_LOGIT),
        };
        let fetches_before_decode = cold_idx.telemetry().cold_fetches;
        let out_cold = cold_idx.decode_gqa_cpu(&q, decode_cfg)?;
        let out_hot = hot_idx.decode_gqa_cpu(&q, decode_cfg)?;
        assert_eq!(
            out_cold, out_hot,
            "cold decode must be bit-identical to all-hot decode"
        );

        let after = cold_idx.telemetry();
        let decode_fetches = after.cold_fetches - fetches_before_decode;
        let max_union_fetches = u64::try_from(NUM_KV_HEADS * TOP_K_PAGES)?;
        assert_eq!(decode_fetches, u64::try_from(sel.promoted_pages.len())?);
        assert!(
            decode_fetches > 0
                && decode_fetches <= max_union_fetches
                && decode_fetches < u64::try_from(before.cold_pages)?,
            "expected 0 < decode_fetches ({decode_fetches}) <= {max_union_fetches} and < cold_pages ({})",
            before.cold_pages
        );
        assert!(after.hot_kv4_bytes <= hot_budget);
    }

    let io_stats = store.stats();
    assert!(io_stats.pages_written >= 14);
    assert!(io_stats.pages_read > 0);
    assert_eq!(
        io_stats.bytes_written % (COLD_PAGE_ALIGNMENT_BYTES as u64),
        0
    );
    assert_eq!(io_stats.bytes_read % (COLD_PAGE_ALIGNMENT_BYTES as u64), 0);
    // Record direct_io_active (true on ext4/xfs/btrfs, false with EINVAL warning on tmpfs).
    assert_eq!(io_stats.direct_io_active, store.stats().direct_io_active);

    // Corrupt a payload byte directly on disk and confirm loud checksum failure on read.
    let raw_file = std::fs::read(&cold_path)?;
    let mut corrupted = raw_file;
    flip_byte(&mut corrupted, COLD_PAGE_HEADER_BYTES + 4)?;
    let mut f = OpenOptions::new()
        .write(true)
        .truncate(true)
        .open(&cold_path)?;
    f.write_all(&corrupted)?;
    f.sync_all()?;

    let reopened = KvColdPageStore::open_file(&cold_path)?;
    let page_words = u32::try_from(PAGE_TOKENS * words_per_tok)?;
    let bad_slot = flm_model::modules::sparse_kv::ColdPageSlot {
        byte_offset: 0,
        aligned_byte_len: KvColdPageStore::aligned_slot_bytes(
            usize::try_from(page_words)?,
            usize::try_from(page_words)?,
        )?,
        page_idx: 1,
        layer_idx: 0,
        token_count: u32::try_from(PAGE_TOKENS)?,
        k_words: page_words,
        v_words: page_words,
        checksum_u64: 0,
    };
    assert!(reopened.read_page(bad_slot).is_err());
    Ok(())
}

#[test]
fn test_mla_cold_spill_decode_f32_and_q4_matches_all_hot() -> TestResult {
    let mem_backend = Arc::new(MemoryColdPageStore::new());
    let store = Arc::new(KvColdPageStore::from_backend(mem_backend));
    let tok_words = flm_ops::kernels::wht_kv::mla_wht_kv4_token_words(MLA_RANK, MLA_ROPE_DIM);
    let page_bytes = u64::try_from(PAGE_TOKENS * tok_words * 4)?;
    let hot_budget = page_bytes * 3;

    let mut rng = DetRng::new(0x197B_0002);
    let mut cold_idx = SparseKvPageIndex::new_mla(
        3,
        sparse_policy(SparseCentroidMode::Disabled, Some(hot_budget)),
        MLA_RANK,
        MLA_ROPE_DIM,
        None,
        Some(Arc::clone(&store)),
    )?;
    let mut hot_idx = SparseKvPageIndex::new_mla(
        3,
        sparse_policy(SparseCentroidMode::Disabled, None),
        MLA_RANK,
        MLA_ROPE_DIM,
        None,
        None,
    )?;

    for _ in 0..TOTAL_TOKENS {
        let latent = rng.fill(MLA_RANK, 0.5);
        let k_rope = rng.fill(MLA_ROPE_DIM, 0.25);
        let _c = cold_idx.append_mla_token(&latent, &k_rope)?;
        let _h = hot_idx.append_mla_token(&latent, &k_rope)?;
    }
    assert!(cold_idx.telemetry().cold_pages >= 7);
    assert!(cold_idx.telemetry().hot_kv4_bytes <= hot_budget);

    let rows = MLA_HEADS * (MLA_NOPE_DIM + MLA_V_DIM);
    let kv_b_f32 = rng.fill(rows * MLA_RANK, 0.2);
    let q = rng.fill(MLA_HEADS * (MLA_NOPE_DIM + MLA_ROPE_DIM), 0.5);
    let cfg = SparseMlaDecodeConfig {
        num_heads: MLA_HEADS,
        qk_nope_dim: MLA_NOPE_DIM,
        v_head_dim: MLA_V_DIM,
        scale: GQA_SCALE,
        softcap: 0.0,
        sliding_window: 0,
        sink_logit: None,
    };
    let out_c = cold_idx.decode_mla_cpu(&q, MlaKvBWeightsRef::F32(&kv_b_f32), cfg)?;
    let out_h = hot_idx.decode_mla_cpu(&q, MlaKvBWeightsRef::F32(&kv_b_f32), cfg)?;
    assert_eq!(out_c, out_h);
    assert!(cold_idx.telemetry().cold_fetches > 0);

    // Exercise Q4 kv_b path as well.
    let wq = vec![0x7654_3210u32; rows * (MLA_RANK >> 3)];
    let sb_word =
        u32::from(f32_to_bf16_bits(0.05)) | (u32::from(f32_to_bf16_bits(-0.1)) << BF16_SIGN_SHIFT);
    let packed_sb = vec![sb_word; rows * (MLA_RANK.div_ceil(MLA_Q4_GROUP))];
    let q4_ref = MlaKvBWeightsRef::Q4 {
        wq: &wq,
        packed_sb: &packed_sb,
    };
    assert_eq!(
        cold_idx.decode_mla_cpu(&q, q4_ref, cfg)?,
        hot_idx.decode_mla_cpu(&q, q4_ref, cfg)?
    );
    Ok(())
}

#[test]
fn test_cold_store_byte_source_and_corruption_detection() -> TestResult {
    let mem = Arc::new(MemoryColdPageStore::new());
    let mem_clone = Arc::clone(&mem);
    let backend: Arc<dyn ColdPageBackend> = mem_clone;
    let writer = KvColdPageStore::from_backend(backend);
    let page = SealedWhtKv4Page {
        page_idx: 4,
        layer_idx: 2,
        token_count: 16,
        k_kv4_words: (0..36u32).map(|i| i.wrapping_mul(0x9E37_79B9)).collect(),
        v_kv4_words: (0..36u32).map(|i| i.wrapping_mul(0x85EB_CA6B)).collect(),
    };
    let slot = writer.write_page(&page)?;
    assert_eq!(slot.byte_offset, 0);
    assert_eq!(slot.aligned_byte_len % COLD_PAGE_ALIGNMENT_BYTES, 0);

    let bytes = mem.to_aligned_bytes()?;
    let ro = KvColdPageStore::from_byte_source(Arc::new(SliceSource::new(bytes.clone())));
    assert_eq!(ro.read_page(slot)?, page);
    assert!(
        ro.write_page(&page).is_err(),
        "read-only ByteSource store must reject writes"
    );

    for corrupt_offset in [
        0usize,                      // magic
        8,                           // version
        42,                          // reserved header byte
        COLD_PAGE_HEADER_BYTES + 12, // payload word
        bytes.len() - 1,             // trailing 4 KiB alignment padding
    ] {
        let mut tampered = bytes.clone();
        flip_byte(&mut tampered, corrupt_offset)?;
        let tampered_store =
            KvColdPageStore::from_byte_source(Arc::new(SliceSource::new(tampered)));
        assert!(
            tampered_store.read_page(slot).is_err(),
            "corruption at byte {corrupt_offset} must fail loudly"
        );
    }
    Ok(())
}

#[test]
fn test_cartridge_eligibility_matrix() -> TestResult {
    // 1. Rejects KDA (edge0-8b-like hybrid KDA + MLA).
    let kda_spec = base_spec(
        vec![
            AttentionSpec::Kda(KdaSpec {
                num_heads: HeadCount::new(4),
                head_dim: 64,
                conv_kernel_size: 4,
                conv_dim: 256,
            }),
            make_gqa(None, GqaRopeMode::NoPositionalEncoding),
        ],
        vec![
            plan_row(0, AttentionKind::Kda, 0),
            plan_row(1, AttentionKind::Gqa, 1),
        ],
    );
    assert_eq!(
        check_cartridge_eligibility(&kda_spec),
        Err(CartridgeEligibilityError::RecurrentLayerPresent {
            layer_idx: 0,
            kind: AttentionKind::Kda,
        })
    );

    // 2. Rejects Mamba2.
    let mamba_spec = base_spec(
        vec![AttentionSpec::Mamba2(Mamba2Spec {
            num_heads: HeadCount::new(4),
            head_dim: 64,
            d_state: 16,
            conv_kernel_size: 4,
        })],
        vec![plan_row(0, AttentionKind::Mamba2, 0)],
    );
    assert_eq!(
        check_cartridge_eligibility(&mamba_spec),
        Err(CartridgeEligibilityError::RecurrentLayerPresent {
            layer_idx: 0,
            kind: AttentionKind::Mamba2,
        })
    );

    // 3. Rejects RWKV7.
    let rwkv_spec = base_spec(
        vec![AttentionSpec::Rwkv7(Rwkv7Spec {
            num_heads: HeadCount::new(4),
            head_dim: 64,
        })],
        vec![plan_row(0, AttentionKind::Rwkv7, 0)],
    );
    assert_eq!(
        check_cartridge_eligibility(&rwkv_spec),
        Err(CartridgeEligibilityError::RecurrentLayerPresent {
            layer_idx: 0,
            kind: AttentionKind::Rwkv7,
        })
    );

    // 4. Rejects global-RoPE GQA (Qwen/Gemma-like).
    let global_rope_gqa = base_spec(
        vec![
            make_gqa(Some(1_024), GqaRopeMode::Rotary),
            make_gqa(None, GqaRopeMode::Rotary),
        ],
        vec![
            plan_row(0, AttentionKind::Gqa, 0),
            plan_row(1, AttentionKind::Gqa, 1),
        ],
    );
    assert_eq!(
        check_cartridge_eligibility(&global_rope_gqa),
        Err(CartridgeEligibilityError::GlobalLayerUsesRope { layer_idx: 1 })
    );

    // 5. Rejects global-RoPE MLA (qk_rope_head_dim > 0).
    let rope_mla = base_spec(
        vec![AttentionSpec::Mla(MlaSpec {
            q_lora_rank: 128,
            kv_lora_rank: 512,
            qk_nope_head_dim: 128,
            qk_rope_head_dim: 64,
            v_head_dim: 128,
            num_heads: HeadCount::new(8),
        })],
        vec![plan_row(0, AttentionKind::Mla, 0)],
    );
    assert_eq!(
        check_cartridge_eligibility(&rope_mla),
        Err(CartridgeEligibilityError::GlobalLayerUsesRope { layer_idx: 0 })
    );

    // 6. Rejects all-SWA (0 global layers) and empty layers.
    let swa_only = base_spec(
        vec![make_gqa(Some(512), GqaRopeMode::Rotary)],
        vec![plan_row(0, AttentionKind::Gqa, 0)],
    );
    assert_eq!(
        check_cartridge_eligibility(&swa_only),
        Err(CartridgeEligibilityError::NoGlobalAttentionLayers)
    );
    let empty_spec = base_spec(vec![], vec![]);
    assert_eq!(
        check_cartridge_eligibility(&empty_spec),
        Err(CartridgeEligibilityError::EmptyModelLayers)
    );

    // 7. Accepts SWA (Rotary) + global NoPE (Llama-4 / SmolLM3 / Cohere2-like).
    let nope_hybrid = base_spec(
        vec![
            make_gqa(Some(512), GqaRopeMode::Rotary),
            make_gqa(Some(1_024), GqaRopeMode::Rotary),
            make_gqa(None, GqaRopeMode::NoPositionalEncoding),
        ],
        vec![
            plan_row(0, AttentionKind::Gqa, 0),
            plan_row(1, AttentionKind::Gqa, 1),
            plan_row(2, AttentionKind::Gqa, 2),
            plan_row(3, AttentionKind::Gqa, 2),
        ],
    );
    let layout = check_cartridge_eligibility(&nope_hybrid)?;
    assert_eq!(layout.global_layer_indices, vec![2, 3]);
    assert_eq!(layout.swa_layer_indices, vec![0, 1]);
    assert_eq!(layout.max_swa_window, 1_024);
    Ok(())
}

#[test]
fn test_bos_sink_strip_and_cartridge_slice_plans() -> TestResult {
    let stride = 9usize;
    let total_rows = BOS_SINK_STRIP_TOKENS + 4;
    let rows: Vec<u32> = (0..u32::try_from(total_rows * stride)?).collect();
    let stripped = strip_bos_sink_rows(&rows, stride, BOS_SINK_STRIP_TOKENS)?;
    assert_eq!(stripped.len(), 4 * stride);
    assert_eq!(
        stripped.first().copied(),
        Some(u32::try_from(BOS_SINK_STRIP_TOKENS * stride)?)
    );
    assert!(strip_bos_sink_rows(&rows, 0, BOS_SINK_STRIP_TOKENS).is_err());
    assert!(strip_bos_sink_rows(rows.get(1..).ok_or("slice")?, stride, 1).is_err());
    assert!(strip_bos_sink_rows(&rows, stride, total_rows + 1).is_err());
    assert!(plan_cartridge_slice(160, 32, 16, 40, 40).is_err());
    assert!(plan_cartridge_slice(160, 32, 16, 50, 40).is_err());
    assert!(plan_cartridge_slice(160, 32, 16, 0, 161).is_err());
    Ok(())
}

#[test]
fn test_flmikv1_roundtrip_zero_double_quant_mount_and_slicing() -> TestResult {
    // 1. Build a 2-layer global NoPE index (with cold spill on layer 2 to test cold capture too).
    let cold_store = Arc::new(KvColdPageStore::in_memory());
    let row_dim = NUM_KV_HEADS * HEAD_DIM;
    let words_per_tok = NUM_KV_HEADS * wht_kv4_words_for_elements(HEAD_DIM);
    let budget = u64::try_from(PAGE_TOKENS * words_per_tok * 2 * 4 * 3)?;
    let mut rng = DetRng::new(0x197B_0003);
    let dc_mean = WhtKeyDcMean {
        row_dim,
        mean: rng.fill(row_dim, 0.3),
    };

    let mut src_l2 = SparseKvPageIndex::new_gqa(
        2,
        sparse_policy(SparseCentroidMode::Enabled, Some(budget)),
        NUM_KV_HEADS,
        HEAD_DIM,
        Some(dc_mean),
        Some(cold_store),
    )?;
    let mut src_l3 = SparseKvPageIndex::new_gqa(
        3,
        sparse_policy(SparseCentroidMode::Disabled, None),
        NUM_KV_HEADS,
        HEAD_DIM,
        None,
        None,
    )?;
    for _ in 0..TOTAL_TOKENS {
        let k2 = rng.fill(row_dim, 0.4);
        let v2 = rng.fill(row_dim, 0.4);
        let k3 = rng.fill(row_dim, 0.4);
        let v3 = rng.fill(row_dim, 0.4);
        let _s2 = src_l2.append_gqa_token(&k2, &v2)?;
        let _s3 = src_l3.append_gqa_token(&k3, &v3)?;
    }
    assert!(src_l2.telemetry().cold_pages > 0);

    let swa_tokens = 12u32;
    let swa_words = usize::try_from(swa_tokens)? * words_per_tok;
    let cartridge = FlmKvCartridge {
        model_fingerprint: MODEL_FP_A,
        tokenizer_fingerprint: TOK_FP_A,
        content_hash: CONTENT_HASH,
        total_tokens: u32::try_from(TOTAL_TOKENS)?,
        page_tokens: u32::try_from(PAGE_TOKENS)?,
        swa_window: 32,
        bos_stripped_tokens: u32::try_from(BOS_SINK_STRIP_TOKENS)?,
        global_layers: vec![
            CartridgeGlobalLayer::from_sparse_index(&src_l2)?,
            CartridgeGlobalLayer::from_sparse_index(&src_l3)?,
        ],
        swa_layers: vec![CartridgeSwaLayer {
            layer_idx: 0,
            num_kv_groups: u32::try_from(NUM_KV_HEADS)?,
            head_dim: u32::try_from(HEAD_DIM)?,
            token_count: swa_tokens,
            k_kv4_words: vec![0xCAFE_BABEu32; swa_words],
            v_kv4_words: vec![0xDEAD_BEEFu32; swa_words],
        }],
    };

    let bytes = cartridge.to_aligned_bytes()?;
    assert_eq!(bytes.len() % COLD_PAGE_ALIGNMENT_BYTES, 0);
    assert_eq!(bytes.get(0..8), Some(CARTRIDGE_MAGIC.as_slice()));

    let via_slice = FlmKvCartridge::from_aligned_bytes(&bytes)?;
    let via_source = FlmKvCartridge::from_byte_source(&SliceSource::new(bytes.clone()))?;
    assert_eq!(via_slice, cartridge);
    assert_eq!(via_source, cartridge);

    // 3. Bit-flip detection on header magic, header padding, payload, and section padding.
    for pos in [0usize, 8, 200, CARTRIDGE_HEADER_BYTES + 40, bytes.len() - 1] {
        let mut bad = bytes.clone();
        flip_byte(&mut bad, pos)?;
        assert!(
            FlmKvCartridge::from_aligned_bytes(&bad).is_err(),
            "slice failed to catch flip at {pos}"
        );
        assert!(
            FlmKvCartridge::from_byte_source(&SliceSource::new(bad)).is_err(),
            "ByteSource failed to catch flip at {pos}"
        );
    }

    // 4. Fingerprint & atomic validation checks on mount.
    let mut wrong_targets = vec![
        SparseKvPageIndex::new_gqa(
            2,
            sparse_policy(SparseCentroidMode::Enabled, None),
            NUM_KV_HEADS,
            HEAD_DIM,
            None,
            None,
        )?,
        SparseKvPageIndex::new_gqa(
            3,
            sparse_policy(SparseCentroidMode::Disabled, None),
            NUM_KV_HEADS,
            HEAD_DIM * 2,
            None,
            None,
        )?,
    ];
    assert!(
        via_source
            .mount_into_sparse_indices(&MODEL_FP_B, &TOK_FP_A, &mut wrong_targets)
            .is_err()
    );
    assert!(
        via_source
            .mount_into_sparse_indices(&MODEL_FP_A, &TOK_FP_B, &mut wrong_targets)
            .is_err()
    );
    assert!(
        via_source
            .mount_into_sparse_indices(&MODEL_FP_A, &TOK_FP_A, &mut wrong_targets)
            .is_err()
    );
    assert_eq!(
        wrong_targets
            .first()
            .ok_or("missing target 0")?
            .total_tokens(),
        0,
        "failed mount must not partially mutate earlier target layers"
    );

    // 5. Bit-identical zero-double-quantization mount & decode parity.
    let mut dst_targets = vec![
        SparseKvPageIndex::new_gqa(
            2,
            sparse_policy(SparseCentroidMode::Enabled, None),
            NUM_KV_HEADS,
            HEAD_DIM,
            None,
            None,
        )?,
        SparseKvPageIndex::new_gqa(
            3,
            sparse_policy(SparseCentroidMode::Disabled, None),
            NUM_KV_HEADS,
            HEAD_DIM,
            None,
            None,
        )?,
    ];
    let receipt = via_source.mount_into_sparse_indices(&MODEL_FP_A, &TOK_FP_A, &mut dst_targets)?;
    assert_eq!(receipt.mounted_global_layers, 2);
    assert_eq!(receipt.mounted_pages, TOTAL_PAGES * 2);
    assert_eq!(receipt.mounted_tokens, TOTAL_TOKENS);
    assert_eq!(receipt.swa_layers_available, 1);

    let dst_l2 = dst_targets.first().ok_or("missing dst_l2")?;
    let dst_l3 = dst_targets.get(1).ok_or("missing dst_l3")?;
    assert_eq!(
        CartridgeGlobalLayer::from_sparse_index(dst_l2)?,
        *cartridge.global_layers.first().ok_or("g0")?
    );
    assert_eq!(
        CartridgeGlobalLayer::from_sparse_index(dst_l3)?,
        *cartridge.global_layers.get(1).ok_or("g1")?
    );

    let q = rng.fill(NUM_Q_HEADS * HEAD_DIM, 0.5);
    let dcfg = SparseGqaDecodeConfig {
        num_heads: NUM_Q_HEADS,
        scale: GQA_SCALE,
        softcap: 0.0,
        sliding_window: 0,
        sink_logit: Some(SINK_LOGIT),
    };
    assert_eq!(
        dst_l2.decode_gqa_cpu(&q, dcfg)?,
        src_l2.decode_gqa_cpu(&q, dcfg)?
    );
    assert_eq!(
        dst_l3.decode_gqa_cpu(&q, dcfg)?,
        src_l3.decode_gqa_cpu(&q, dcfg)?
    );

    // 6. All 3 CartridgeSlicePlan regimes + invalid bounds.
    assert_eq!(
        via_source.plan_slice(32, TOTAL_TOKENS)?,
        CartridgeSlicePlan::ZeroPrefillEof {
            global_token_range: 32..TOTAL_TOKENS
        }
    );
    // swa_window (32) + page_tokens (16) = 48 -> exact boundary uses RawPrefillOnly.
    assert_eq!(
        via_source.plan_slice(10, 58)?,
        CartridgeSlicePlan::RawPrefillOnly {
            token_range: 10..58
        }
    );
    // Span 49 (> 48) with end_tok < total_tokens uses HybridStitchAndTailPrefill.
    assert_eq!(
        via_source.plan_slice(10, 59)?,
        CartridgeSlicePlan::HybridStitchAndTailPrefill {
            stitch_global_range: 10..27,
            tail_prefill_range: 27..59,
        }
    );
    assert!(plan_cartridge_slice(160, 32, 16, 40, 40).is_err());
    assert!(plan_cartridge_slice(160, 32, 16, 50, 40).is_err());
    assert!(plan_cartridge_slice(160, 32, 16, 0, 161).is_err());
    Ok(())
}
