//! Deterministic miniature Strata pack fixture generator (`Q3_K` & `NVFP4`, host + `wasm32`, `L189.A`, `L191.C`).
//!
//! Produces a complete 4-layer `qwen4exp` pack (`[GDN, GDN+PLE, GDN, QSA+Indexer]`, 4-stream HC,
//! 3-gram `ple-fp8.gguf`, `latent_dense_q8.bin` & `latent_dense_q4.bin`, `experts.bin`, `labels.bin`,
//! `scales/l*.f32`, `native_experts.txt`, `index.txt`, `dense.bin`, `model.json`, and `tokenizer/`).

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use flm_common::{Error, Result};
use flm_quant::{
    convert::{f32_to_bf16_bits, f32_to_f16_bits},
    iq4_nl::{BlockIQ4_NL, quantize_row_iq4_nl},
    k_quants::{BlockQ3_K, QK_K, quantize_row_q3_k},
    strata::{
        STRATA_TYPE_BF16, STRATA_TYPE_F16, STRATA_TYPE_F32, STRATA_TYPE_I8, STRATA_TYPE_IQ4_NL,
        STRATA_TYPE_NVFP4, STRATA_TYPE_Q3_K, STRATA_TYPE_Q8_0, quantize_nvfp4_row,
        quantize_q4_0_row_raw, quantize_q8_0_row_raw,
    },
};
use flm_safetensors::{ByteSource, SliceSource};
use serde::Serialize;

use super::{
    config::{StrataExpertFormat, StrataModelJson},
    forward::{StrataByteSources, StrataLatentDenseFormat},
    gguf_header::{GGUF_V3_DEFAULT_ALIGNMENT, GGUF_V3_MAGIC, GGUF_V3_VERSION},
    ple::PLE_TENSOR_NAME,
};

// Miniature geometry satisfying every block alignment invariant (`ELL = 256` for `Q3_K` & `NVFP4`,
// `FF = 64` for `NVFP4` & `IQ4_NL`, `H = 64`, `L = 4` covering GDN, GDN+PLE, QSA).
const FIX_LAYERS: usize = 4;
const FIX_H: usize = 64;
const FIX_ELL: usize = 256;
const FIX_FF: usize = 64;
const FIX_VOCAB: usize = 272;
const FIX_EXPERTS: usize = 8;
const FIX_TOP_K: usize = 3;
const FIX_GROUPS: usize = 2;
const FIX_HC: usize = 4;
const FIX_HC_LR: usize = 16;
const FIX_SSM_S: usize = 16;
const FIX_SSM_HK: usize = 2;
const FIX_SSM_HV: usize = 4;
const FIX_SSM_CONV: usize = 4;
const FIX_N_HEAD: usize = 4;
const FIX_N_KV: usize = 2;
const FIX_HEAD_DIM: usize = 32;
const FIX_N_ROT: usize = 12;
const FIX_IDX_QH: usize = 2;
const FIX_IDX_DIM: usize = 16;
const FIX_IDX_BLOCK: usize = 4;
const FIX_IDX_TOPK: usize = 8;
const FIX_PLE_NGRAM: usize = 3;
const FIX_PLE_H_PER_NG: usize = 2;
const FIX_PLE_HEADS: usize = (FIX_PLE_NGRAM - 1) * FIX_PLE_H_PER_NG;
const FIX_PLE_HDIM: usize = FIX_H.div_euclid(FIX_PLE_HEADS);
const FIX_PLE_VOCAB_PER_HEAD: u64 = 17;

/// Options for [`write_synthetic_strata_pack`], [`build_synthetic_strata_pack_files`], and
/// [`build_synthetic_strata_byte_sources`].
#[derive(Debug, Clone, Copy)]
pub struct SyntheticStrataOptions {
    /// Expert format (`Q3kIq4Nl` with `scales/l*.f32`, or `Nvfp4` with 16-byte expert scale tails).
    pub expert_format: StrataExpertFormat,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Use `nvfp4x16` PLE table encoding instead of `f8_e4m3`.
    pub nvfp4_ple: bool,
}

const fn u32_of(val: usize) -> u32 {
    super::num::low_u32(val as u64)
}

struct DetRng(u64);

impl DetRng {
    fn next_f32(&mut self, amp: f32) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let top24 = super::num::low_u32(self.0 >> 40);
        let unit = super::num::u32_to_f32(top24) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
        unit * amp
    }

    fn vec(&mut self, len: usize, amp: f32) -> Vec<f32> {
        (0..len).map(|_idx| self.next_f32(amp)).collect()
    }
}

enum GgufKv {
    Str(String),
    U32(u32),
    F32(f32),
    Bool(bool),
    U32Arr(Vec<u32>),
    U64Arr(Vec<u64>),
    BoolArr(Vec<bool>),
}

struct RawTensor {
    name: String,
    dims: Vec<u64>,
    ggml_type: u32,
    data: Vec<u8>,
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn serialize_gguf_v3(kvs: &[(String, GgufKv)], tensors: &[RawTensor]) -> Vec<u8> {
    let align = super::num::u64_to_usize(GGUF_V3_DEFAULT_ALIGNMENT);
    let mut hdr = Vec::new();
    hdr.extend_from_slice(GGUF_V3_MAGIC);
    hdr.extend_from_slice(&GGUF_V3_VERSION.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

    for (k, v) in kvs {
        push_gguf_str(&mut hdr, k);
        match v {
            GgufKv::Str(s) => {
                hdr.extend_from_slice(&8u32.to_le_bytes());
                push_gguf_str(&mut hdr, s);
            }
            GgufKv::U32(x) => {
                hdr.extend_from_slice(&4u32.to_le_bytes());
                hdr.extend_from_slice(&x.to_le_bytes());
            }
            GgufKv::F32(x) => {
                hdr.extend_from_slice(&6u32.to_le_bytes());
                hdr.extend_from_slice(&x.to_le_bytes());
            }
            GgufKv::Bool(b) => {
                hdr.extend_from_slice(&7u32.to_le_bytes());
                hdr.push(u8::from(*b));
            }
            GgufKv::U32Arr(a) => {
                hdr.extend_from_slice(&9u32.to_le_bytes());
                hdr.extend_from_slice(&4u32.to_le_bytes());
                hdr.extend_from_slice(&(a.len() as u64).to_le_bytes());
                for &x in a {
                    hdr.extend_from_slice(&x.to_le_bytes());
                }
            }
            GgufKv::U64Arr(a) => {
                hdr.extend_from_slice(&9u32.to_le_bytes());
                hdr.extend_from_slice(&10u32.to_le_bytes());
                hdr.extend_from_slice(&(a.len() as u64).to_le_bytes());
                for &x in a {
                    hdr.extend_from_slice(&x.to_le_bytes());
                }
            }
            GgufKv::BoolArr(a) => {
                hdr.extend_from_slice(&9u32.to_le_bytes());
                hdr.extend_from_slice(&7u32.to_le_bytes());
                hdr.extend_from_slice(&(a.len() as u64).to_le_bytes());
                for &b in a {
                    hdr.push(u8::from(b));
                }
            }
        }
    }

    let mut offsets = Vec::with_capacity(tensors.len());
    let mut cur_off = 0usize;
    for t in tensors {
        offsets.push(cur_off);
        push_gguf_str(&mut hdr, &t.name);
        hdr.extend_from_slice(&(u32_of(t.dims.len())).to_le_bytes());
        for &d in &t.dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&t.ggml_type.to_le_bytes());
        hdr.extend_from_slice(&(cur_off as u64).to_le_bytes());
        cur_off += t.data.len();
        if tensors.len() > 1 {
            cur_off = cur_off.next_multiple_of(align);
        }
    }

    let data_start = hdr.len().next_multiple_of(align);
    hdr.resize(data_start + cur_off, 0);
    for (t, &off) in tensors.iter().zip(offsets.iter()) {
        super::num::sub_mut(&mut hdr, data_start + off, t.data.len()).copy_from_slice(&t.data);
    }
    hdr
}

fn enc_f32(vals: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

fn enc_f16(vals: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        b.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    b
}

fn enc_bf16(vals: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        b.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    b
}

fn enc_q8_matrix(rng: &mut DetRng, ne0: usize, ne1: usize, amp: f32) -> Vec<u8> {
    let mut out = Vec::new();
    for _ in 0..ne1 {
        let row = rng.vec(ne0, amp);
        out.extend_from_slice(&quantize_q8_0_row_raw(&row));
    }
    out
}

#[derive(Serialize)]
struct SynthTokManifest {
    model: &'static str,
    pre: &'static str,
    vocab_size: usize,
    n_merges: usize,
    special_ids: HashMap<&'static str, u32>,
    add_bos_token: bool,
}

/// Build a complete, deterministic miniature `strata` pack entirely in memory (`L191.C`).
///
/// Usable on both native hosts and `wasm32-unknown-unknown` (for OPFS/WebGPU tests).
///
/// # Errors
/// Returns [`Error::Config`] only on JSON serialization failure.
pub fn build_synthetic_strata_pack_files(
    opts: SyntheticStrataOptions,
) -> Result<BTreeMap<String, Vec<u8>>> {
    let mut files = BTreeMap::new();
    let mut rng = DetRng(opts.seed);

    let pad_id = u32_of(FIX_VOCAB - 6);
    let im_start_id = u32_of(FIX_VOCAB - 5);
    let eos_id = u32_of(FIX_VOCAB - 4);
    let think_open_id = u32_of(FIX_VOCAB - 3);
    let think_close_id = u32_of(FIX_VOCAB - 2);
    let img_id = u32_of(FIX_VOCAB - 1);

    let mut tensors = Vec::new();
    let kvs = build_synthetic_skeleton_kvs(pad_id, eos_id, img_id);
    append_synthetic_layers(&mut tensors, &mut rng);
    files.insert(
        "model-skeleton.gguf".to_owned(),
        serialize_gguf_v3(&kvs, &tensors),
    );

    populate_synthetic_ple_and_du(&mut files, &opts, &mut rng);
    populate_synthetic_experts_and_meta(&mut files, &opts, &mut rng)?;
    populate_synthetic_tokenizer(
        &mut files,
        [
            pad_id,
            im_start_id,
            eos_id,
            think_open_id,
            think_close_id,
            img_id,
        ],
    )?;
    Ok(files)
}

/// Build an in-memory [`StrataByteSources`] pack usable on both native hosts and `wasm32` (`L191.C`).
///
/// # Errors
/// Propagates any error from [`build_synthetic_strata_pack_files`].
pub fn build_synthetic_strata_byte_sources(
    opts: SyntheticStrataOptions,
) -> Result<StrataByteSources> {
    fn take_req(files: &mut BTreeMap<String, Vec<u8>>, key: &str) -> Result<Vec<u8>> {
        files
            .remove(key)
            .ok_or_else(|| Error::Config(format!("synthetic strata pack missing '{key}'")))
    }
    let mut files = build_synthetic_strata_pack_files(opts)?;
    let skel: Arc<dyn ByteSource> = Arc::new(SliceSource::new(take_req(
        &mut files,
        "model-skeleton.gguf",
    )?));
    let exp: Arc<dyn ByteSource> = Arc::new(SliceSource::new(take_req(&mut files, "experts.bin")?));
    let du_q4: Arc<dyn ByteSource> = Arc::new(SliceSource::new(take_req(
        &mut files,
        "latent_dense_q4.bin",
    )?));
    let du_q8: Arc<dyn ByteSource> = Arc::new(SliceSource::new(take_req(
        &mut files,
        "latent_dense_q8.bin",
    )?));
    let ple: Arc<dyn ByteSource> =
        Arc::new(SliceSource::new(take_req(&mut files, "ple-fp8.gguf")?));
    let model_json = files.remove("model.json");
    let index_txt = files.remove("index.txt");
    let native_experts_txt = take_req(&mut files, "native_experts.txt")?;
    let labels_bin = take_req(&mut files, "labels.bin")?;

    let mut scales_f32 = BTreeMap::new();
    let mut tokenizer_files = BTreeMap::new();
    for (k, v) in files {
        if let Some(rest) = k
            .strip_prefix("scales/l")
            .and_then(|s| s.strip_suffix(".f32"))
        {
            let layer_idx = rest.parse::<usize>().map_err(|err| {
                Error::Config(format!(
                    "invalid synthetic strata scale layer index '{rest}': {err}"
                ))
            })?;
            scales_f32.insert(layer_idx, v);
        } else if k.starts_with("tokenizer/") {
            tokenizer_files.insert(k, v);
        }
    }

    Ok(StrataByteSources {
        pack_name: "synthetic-strata".to_owned(),
        skeleton_gguf: skel,
        experts_bin: exp,
        latent_dense: du_q4,
        latent_dense_format: StrataLatentDenseFormat::Q4_0,
        alt_latent_dense: Some((du_q8, StrataLatentDenseFormat::Q8_0)),
        ple_gguf: Some(ple),
        model_json,
        index_txt,
        native_experts_txt,
        labels_bin,
        scales_f32,
        tokenizer_files,
    })
}

/// Write a complete, self-consistent miniature `strata` pack directory into `dir` (`L189.A`).
///
/// # Errors
/// Returns [`Error::Io`] or [`Error::Config`] on filesystem error.
#[cfg(not(target_arch = "wasm32"))]
pub fn write_synthetic_strata_pack(dir: &Path, opts: SyntheticStrataOptions) -> Result<()> {
    let files = build_synthetic_strata_pack_files(opts)?;
    std::fs::create_dir_all(dir).map_err(Error::Io)?;
    for (rel_path, bytes) in files {
        let full = dir.join(&rel_path);
        if let Some(parent) = full.parent() {
            std::fs::create_dir_all(parent).map_err(Error::Io)?;
        }
        std::fs::write(&full, bytes).map_err(Error::Io)?;
    }
    Ok(())
}

fn populate_synthetic_tokenizer(
    files: &mut BTreeMap<String, Vec<u8>>,
    special: [u32; 6],
) -> Result<()> {
    let [
        pad_id,
        im_start_id,
        eos_id,
        think_open_id,
        think_close_id,
        img_id,
    ] = special;
    let b2u = flm_tokenizer::bpe::bytes_to_unicode();
    let mut vocab: HashMap<String, u32> = HashMap::with_capacity(FIX_VOCAB);
    let mut token_types = vec![1u8; FIX_VOCAB];
    for (byte_val, &ch) in b2u.iter().enumerate() {
        vocab.insert(ch.to_string(), u32_of(byte_val));
    }
    let mut merges = String::new();
    let base_pairs: [(u8, u8); 10] = [
        (b'H', b'i'),
        (b't', b'h'),
        (b'h', b'e'),
        (b'i', b'n'),
        (b'e', b'r'),
        (b'o', b'n'),
        (b'r', b'e'),
        (b'a', b'n'),
        (b'a', b't'),
        (b'e', b'n'),
    ];
    for (i, &(a, b)) in base_pairs.iter().enumerate() {
        let ca = b2u.get(usize::from(a)).copied().unwrap_or('a');
        let cb = b2u.get(usize::from(b)).copied().unwrap_or('a');
        merges.push(ca);
        merges.push(' ');
        merges.push(cb);
        merges.push('\n');
        vocab.insert(format!("{ca}{cb}"), u32_of(256 + i));
    }
    for (id, text, ttype) in [
        (pad_id, "<|endoftext|>", 3u8),
        (im_start_id, "<|im_start|>", 3u8),
        (eos_id, "<|im_end|>", 3u8),
        (think_open_id, "<think>", 4u8),
        (think_close_id, "</think>", 4u8),
        (img_id, "<|image_pad|>", 3u8),
    ] {
        vocab.insert(text.to_owned(), id);
        if let Some(slot) = token_types.get_mut(id as usize) {
            *slot = ttype;
        }
    }

    let mut special_ids = HashMap::new();
    special_ids.insert("tokenizer.ggml.eos_token_id", eos_id);
    special_ids.insert("tokenizer.ggml.padding_token_id", pad_id);
    special_ids.insert("tokenizer.ggml.bos_token_id", pad_id);
    let manifest = SynthTokManifest {
        model: "gpt2",
        pre: "qwen35",
        vocab_size: FIX_VOCAB,
        n_merges: base_pairs.len(),
        special_ids,
        add_bos_token: false,
    };

    files.insert(
        "tokenizer/tokenizer.json".to_owned(),
        serde_json::to_vec(&manifest).map_err(|e| Error::Config(e.to_string()))?,
    );
    files.insert(
        "tokenizer/vocab.json".to_owned(),
        serde_json::to_vec(&vocab).map_err(|e| Error::Config(e.to_string()))?,
    );
    files.insert("tokenizer/merges.txt".to_owned(), merges.into_bytes());
    files.insert(
        "tokenizer/token_type.json".to_owned(),
        serde_json::to_vec(&token_types).map_err(|e| Error::Config(e.to_string()))?,
    );
    Ok(())
}

fn append_synthetic_layers(tensors: &mut Vec<RawTensor>, rng: &mut DetRng) {
    let hcd = FIX_HC * FIX_H;
    let q_dim = FIX_N_HEAD * FIX_HEAD_DIM;
    let kv_dim = FIX_N_KV * FIX_HEAD_DIM;
    let ssm_v = FIX_SSM_S * FIX_SSM_HV;
    let ssm_c = 2 * FIX_SSM_S * FIX_SSM_HK + ssm_v;
    for l in 0..FIX_LAYERS {
        let p = format!("blk.{l}.");
        if l == 1 {
            tensors.push(RawTensor {
                name: format!("{p}ple_key.weight"),
                dims: vec![FIX_H as u64, hcd as u64],
                ggml_type: STRATA_TYPE_BF16,
                data: enc_bf16(&rng.vec(FIX_H * hcd, 0.08)),
            });
            tensors.push(RawTensor {
                name: format!("{p}ple_value.weight"),
                dims: vec![FIX_H as u64, FIX_H as u64],
                ggml_type: STRATA_TYPE_BF16,
                data: enc_bf16(&rng.vec(FIX_H * FIX_H, 0.08)),
            });
            for nk in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                let g: Vec<f32> = (0..hcd).map(|_idx| 0.9 + rng.next_f32(0.05)).collect();
                tensors.push(RawTensor {
                    name: format!("{p}{nk}.weight"),
                    dims: vec![hcd as u64],
                    ggml_type: STRATA_TYPE_F32,
                    data: enc_f32(&g),
                });
            }
            tensors.push(RawTensor {
                name: format!("{p}ple_conv1d.weight"),
                dims: vec![4, hcd as u64],
                ggml_type: STRATA_TYPE_F16,
                data: enc_f16(&rng.vec(4 * hcd, 0.1)),
            });
        }

        push_hc_tensors(tensors, rng, &format!("{p}hc_attn_"), true);
        if l == 3 {
            tensors.push(RawTensor {
                name: format!("{p}attn_q.weight"),
                dims: vec![FIX_H as u64, (2 * q_dim) as u64],
                ggml_type: STRATA_TYPE_Q8_0,
                data: enc_q8_matrix(rng, FIX_H, 2 * q_dim, 0.12),
            });
            tensors.push(RawTensor {
                name: format!("{p}attn_k.weight"),
                dims: vec![FIX_H as u64, kv_dim as u64],
                ggml_type: STRATA_TYPE_Q8_0,
                data: enc_q8_matrix(rng, FIX_H, kv_dim, 0.12),
            });
            tensors.push(RawTensor {
                name: format!("{p}attn_v.weight"),
                dims: vec![FIX_H as u64, kv_dim as u64],
                ggml_type: STRATA_TYPE_Q8_0,
                data: enc_q8_matrix(rng, FIX_H, kv_dim, 0.12),
            });
            tensors.push(RawTensor {
                name: format!("{p}attn_output.weight"),
                dims: vec![q_dim as u64, FIX_H as u64],
                ggml_type: STRATA_TYPE_Q8_0,
                data: enc_q8_matrix(rng, q_dim, FIX_H, 0.12),
            });
            for nk in ["attn_q_norm", "attn_k_norm"] {
                tensors.push(RawTensor {
                    name: format!("{p}{nk}.weight"),
                    dims: vec![FIX_HEAD_DIM as u64],
                    ggml_type: STRATA_TYPE_F32,
                    data: enc_f32(&[1.0; FIX_HEAD_DIM]),
                });
            }
            tensors.push(RawTensor {
                name: format!("{p}indexer.q_proj.weight"),
                dims: vec![FIX_H as u64, (FIX_IDX_QH * FIX_IDX_DIM) as u64],
                ggml_type: STRATA_TYPE_BF16,
                data: enc_bf16(&rng.vec(FIX_H * FIX_IDX_QH * FIX_IDX_DIM, 0.15)),
            });
            tensors.push(RawTensor {
                name: format!("{p}indexer.k_proj.weight"),
                dims: vec![FIX_H as u64, FIX_IDX_DIM as u64],
                ggml_type: STRATA_TYPE_BF16,
                data: enc_bf16(&rng.vec(FIX_H * FIX_IDX_DIM, 0.15)),
            });
            for nk in ["indexer.q_norm", "indexer.k_norm"] {
                tensors.push(RawTensor {
                    name: format!("{p}{nk}.weight"),
                    dims: vec![FIX_IDX_DIM as u64],
                    ggml_type: STRATA_TYPE_F32,
                    data: enc_f32(&[1.0; FIX_IDX_DIM]),
                });
            }
        } else {
            tensors.push(RawTensor {
                name: format!("{p}attn_qkv.weight"),
                dims: vec![FIX_H as u64, ssm_c as u64],
                ggml_type: STRATA_TYPE_Q8_0,
                data: enc_q8_matrix(rng, FIX_H, ssm_c, 0.12),
            });
            tensors.push(RawTensor {
                name: format!("{p}attn_gate.weight"),
                dims: vec![FIX_H as u64, ssm_v as u64],
                ggml_type: STRATA_TYPE_Q8_0,
                data: enc_q8_matrix(rng, FIX_H, ssm_v, 0.12),
            });
            tensors.push(RawTensor {
                name: format!("{p}ssm_out.weight"),
                dims: vec![ssm_v as u64, FIX_H as u64],
                ggml_type: STRATA_TYPE_Q8_0,
                data: enc_q8_matrix(rng, ssm_v, FIX_H, 0.12),
            });
            for ab in ["ssm_alpha", "ssm_beta"] {
                tensors.push(RawTensor {
                    name: format!("{p}{ab}.weight"),
                    dims: vec![FIX_H as u64, FIX_SSM_HV as u64],
                    ggml_type: STRATA_TYPE_BF16,
                    data: enc_bf16(&rng.vec(FIX_H * FIX_SSM_HV, 0.1)),
                });
            }
            tensors.push(RawTensor {
                name: format!("{p}ssm_conv1d.weight"),
                dims: vec![FIX_SSM_CONV as u64, ssm_c as u64],
                ggml_type: STRATA_TYPE_F32,
                data: enc_f32(&rng.vec(FIX_SSM_CONV * ssm_c, 0.1)),
            });
            tensors.push(RawTensor {
                name: format!("{p}ssm_norm.weight"),
                dims: vec![FIX_SSM_S as u64],
                ggml_type: STRATA_TYPE_F32,
                data: enc_f32(&[1.0; FIX_SSM_S]),
            });
            tensors.push(RawTensor {
                name: format!("{p}ssm_dt.bias"),
                dims: vec![FIX_SSM_HV as u64],
                ggml_type: STRATA_TYPE_F32,
                data: enc_f32(&[-1.5; FIX_SSM_HV]),
            });
            tensors.push(RawTensor {
                name: format!("{p}ssm_a"),
                dims: vec![FIX_SSM_HV as u64],
                ggml_type: STRATA_TYPE_F32,
                data: enc_f32(&[-1.2, -3.5, -0.8, -5.0]),
            });
        }

        push_hc_tensors(tensors, rng, &format!("{p}hc_ffn_"), true);
        tensors.push(RawTensor {
            name: format!("{p}ffn_gate_inp.weight"),
            dims: vec![FIX_H as u64, FIX_EXPERTS as u64],
            ggml_type: STRATA_TYPE_BF16,
            data: enc_bf16(&rng.vec(FIX_H * FIX_EXPERTS, 0.2)),
        });
        tensors.push(RawTensor {
            name: format!("{p}ffn_gate_inp_shexp.weight"),
            dims: vec![FIX_H as u64, 1],
            ggml_type: STRATA_TYPE_BF16,
            data: enc_bf16(&rng.vec(FIX_H, 0.1)),
        });
        tensors.push(RawTensor {
            name: format!("{p}ffn_gate_shexp.weight"),
            dims: vec![FIX_H as u64, FIX_FF as u64],
            ggml_type: STRATA_TYPE_Q8_0,
            data: enc_q8_matrix(rng, FIX_H, FIX_FF, 0.12),
        });
        tensors.push(RawTensor {
            name: format!("{p}ffn_up_shexp.weight"),
            dims: vec![FIX_H as u64, FIX_FF as u64],
            ggml_type: STRATA_TYPE_Q8_0,
            data: enc_q8_matrix(rng, FIX_H, FIX_FF, 0.12),
        });
        tensors.push(RawTensor {
            name: format!("{p}ffn_down_shexp.weight"),
            dims: vec![FIX_FF as u64, FIX_H as u64],
            ggml_type: STRATA_TYPE_Q8_0,
            data: enc_q8_matrix(rng, FIX_FF, FIX_H, 0.12),
        });
    }

    tensors.push(RawTensor {
        name: "output.weight".to_owned(),
        dims: vec![FIX_H as u64, FIX_VOCAB as u64],
        ggml_type: STRATA_TYPE_Q8_0,
        data: enc_q8_matrix(rng, FIX_H, FIX_VOCAB, 0.2),
    });
    tensors.push(RawTensor {
        name: "token_embd.weight".to_owned(),
        dims: vec![FIX_H as u64, FIX_VOCAB as u64],
        ggml_type: STRATA_TYPE_Q8_0,
        data: enc_q8_matrix(rng, FIX_H, FIX_VOCAB, 0.35),
    });
    push_hc_tensors(tensors, rng, "output_hc_", false);
}

fn build_synthetic_skeleton_kvs(pad_id: u32, eos_id: u32, img_id: u32) -> Vec<(String, GgufKv)> {
    let ssm_v = FIX_SSM_S * FIX_SSM_HV;
    let head_offsets: Vec<u64> = (0..FIX_PLE_HEADS as u64)
        .map(|i| i * FIX_PLE_VOCAB_PER_HEAD)
        .collect();
    let head_vocabs = vec![FIX_PLE_VOCAB_PER_HEAD; FIX_PLE_HEADS];
    vec![
        (
            "general.architecture".to_owned(),
            GgufKv::Str("qwen4exp".to_owned()),
        ),
        (
            "qwen4exp.block_count".to_owned(),
            GgufKv::U32(u32_of(FIX_LAYERS)),
        ),
        ("qwen4exp.context_length".to_owned(), GgufKv::U32(512)),
        (
            "qwen4exp.embedding_length".to_owned(),
            GgufKv::U32(u32_of(FIX_H)),
        ),
        (
            "qwen4exp.attention.head_count".to_owned(),
            GgufKv::U32(u32_of(FIX_N_HEAD)),
        ),
        (
            "qwen4exp.attention.head_count_kv".to_owned(),
            GgufKv::U32(u32_of(FIX_N_KV)),
        ),
        (
            "qwen4exp.attention.key_length".to_owned(),
            GgufKv::U32(u32_of(FIX_HEAD_DIM)),
        ),
        (
            "qwen4exp.attention.value_length".to_owned(),
            GgufKv::U32(u32_of(FIX_HEAD_DIM)),
        ),
        (
            "qwen4exp.rope.dimension_count".to_owned(),
            GgufKv::U32(u32_of(FIX_N_ROT)),
        ),
        (
            "qwen4exp.rope.dimension_sections".to_owned(),
            GgufKv::U32Arr(vec![2, 2, 2, 0]),
        ),
        (
            "qwen4exp.rope.freq_base".to_owned(),
            GgufKv::F32(10_000_000.0),
        ),
        (
            "qwen4exp.attention.layer_norm_rms_epsilon".to_owned(),
            GgufKv::F32(1.0e-6),
        ),
        (
            "qwen4exp.expert_count".to_owned(),
            GgufKv::U32(u32_of(FIX_EXPERTS)),
        ),
        (
            "qwen4exp.expert_used_count".to_owned(),
            GgufKv::U32(u32_of(FIX_TOP_K)),
        ),
        (
            "qwen4exp.expert_feed_forward_length".to_owned(),
            GgufKv::U32(u32_of(FIX_FF)),
        ),
        (
            "qwen4exp.expert_shared_feed_forward_length".to_owned(),
            GgufKv::U32(u32_of(FIX_FF)),
        ),
        (
            "qwen4exp.ssm.conv_kernel".to_owned(),
            GgufKv::U32(u32_of(FIX_SSM_CONV)),
        ),
        (
            "qwen4exp.ssm.state_size".to_owned(),
            GgufKv::U32(u32_of(FIX_SSM_S)),
        ),
        (
            "qwen4exp.ssm.group_count".to_owned(),
            GgufKv::U32(u32_of(FIX_SSM_HK)),
        ),
        (
            "qwen4exp.ssm.time_step_rank".to_owned(),
            GgufKv::U32(u32_of(FIX_SSM_HV)),
        ),
        (
            "qwen4exp.ssm.inner_size".to_owned(),
            GgufKv::U32(u32_of(ssm_v)),
        ),
        (
            "qwen4exp.attention.recurrent_layers".to_owned(),
            GgufKv::BoolArr(vec![true, true, true, false]),
        ),
        (
            "qwen4exp.full_attention_interval".to_owned(),
            GgufKv::U32(4),
        ),
        (
            "qwen4exp.hyper_connection.count".to_owned(),
            GgufKv::U32(u32_of(FIX_HC)),
        ),
        (
            "qwen4exp.hyper_connection.low_rank".to_owned(),
            GgufKv::U32(u32_of(FIX_HC_LR)),
        ),
        (
            "qwen4exp.attention.indexer.head_count".to_owned(),
            GgufKv::U32(u32_of(FIX_IDX_QH)),
        ),
        (
            "qwen4exp.attention.indexer.key_length".to_owned(),
            GgufKv::U32(u32_of(FIX_IDX_DIM)),
        ),
        (
            "qwen4exp.attention.indexer.top_k".to_owned(),
            GgufKv::U32(u32_of(FIX_IDX_TOPK)),
        ),
        (
            "qwen4exp.attention.compress_ratios".to_owned(),
            GgufKv::U32Arr(vec![0, 0, 0, u32_of(FIX_IDX_BLOCK)]),
        ),
        ("qwen4exp.ple.layers".to_owned(), GgufKv::U32Arr(vec![1])),
        (
            "qwen4exp.ple.ngram_size".to_owned(),
            GgufKv::U32(u32_of(FIX_PLE_NGRAM)),
        ),
        (
            "qwen4exp.ple.heads_per_ngram".to_owned(),
            GgufKv::U32(u32_of(FIX_PLE_H_PER_NG)),
        ),
        ("qwen4exp.ple.conv_kernel".to_owned(), GgufKv::U32(4)),
        ("qwen4exp.ple.eos_token_id".to_owned(), GgufKv::U32(pad_id)),
        (
            "qwen4exp.ple.image_token_id".to_owned(),
            GgufKv::U32(img_id),
        ),
        (
            "qwen4exp.embedding_length_per_layer_input".to_owned(),
            GgufKv::U32(u32_of(FIX_PLE_HDIM)),
        ),
        (
            "qwen4exp.ple.layer_multipliers".to_owned(),
            GgufKv::U64Arr(vec![
                23_703_573_157_769,
                20_109_073_645_365,
                8_052_911_324_071,
            ]),
        ),
        (
            "qwen4exp.ple.head_offsets".to_owned(),
            GgufKv::U64Arr(head_offsets),
        ),
        (
            "qwen4exp.ple.head_vocab_sizes".to_owned(),
            GgufKv::U64Arr(head_vocabs),
        ),
        (
            "tokenizer.ggml.eos_token_id".to_owned(),
            GgufKv::U32(eos_id),
        ),
        (
            "tokenizer.ggml.padding_token_id".to_owned(),
            GgufKv::U32(pad_id),
        ),
        (
            "tokenizer.ggml.add_bos_token".to_owned(),
            GgufKv::Bool(false),
        ),
    ]
}

fn push_hc_tensors(ts: &mut Vec<RawTensor>, rng: &mut DetRng, pre: &str, with_inj: bool) {
    let hcd = FIX_HC * FIX_H;
    let gamma: Vec<f32> = (0..hcd).map(|_idx| 1.0 + rng.next_f32(0.1)).collect();
    ts.push(RawTensor {
        name: format!("{pre}norm.weight"),
        dims: vec![hcd as u64],
        ggml_type: STRATA_TYPE_F32,
        data: enc_f32(&gamma),
    });
    ts.push(RawTensor {
        name: format!("{pre}down.weight"),
        dims: vec![hcd as u64, FIX_HC_LR as u64],
        ggml_type: STRATA_TYPE_BF16,
        data: enc_bf16(&rng.vec(hcd * FIX_HC_LR, 0.08)),
    });
    ts.push(RawTensor {
        name: format!("{pre}up.weight"),
        dims: vec![FIX_HC_LR as u64, hcd as u64],
        ggml_type: STRATA_TYPE_BF16,
        data: enc_bf16(&rng.vec(FIX_HC_LR * hcd, 0.08)),
    });
    if with_inj {
        ts.push(RawTensor {
            name: format!("{pre}inject.weight"),
            dims: vec![hcd as u64, FIX_HC as u64],
            ggml_type: STRATA_TYPE_BF16,
            data: enc_bf16(&rng.vec(hcd * FIX_HC, 0.05)),
        });
    }
}

fn populate_synthetic_ple_and_du(
    files: &mut BTreeMap<String, Vec<u8>>,
    opts: &SyntheticStrataOptions,
    rng: &mut DetRng,
) {
    let ple_rows = (FIX_PLE_HEADS as u64) * FIX_PLE_VOCAB_PER_HEAD;
    let (ple_fmt_str, ple_ne0, ple_data) = if opts.nvfp4_ple {
        let rb = FIX_PLE_HDIM.div_euclid(2) + FIX_PLE_HDIM.div_euclid(16);
        let mut raw = vec![0u8; super::num::u64_to_usize(ple_rows) * rb];
        for (i, b) in raw.iter_mut().enumerate() {
            *b = if i % rb >= FIX_PLE_HDIM.div_euclid(2) {
                0x30
            } else {
                ((i * 19 + 3) & 0xFF).to_le_bytes()[0]
            };
        }
        ("nvfp4x16", rb as u64, raw)
    } else {
        let mut raw = vec![0u8; super::num::u64_to_usize(ple_rows) * FIX_PLE_HDIM];
        for (i, b) in raw.iter_mut().enumerate() {
            let v = ((i * 37 + 11) % 120).to_le_bytes()[0];
            *b = if i % 3 == 0 { v | 0x80 } else { v };
        }
        ("f8_e4m3", FIX_PLE_HDIM as u64, raw)
    };
    let ple_kvs = vec![
        (
            "general.architecture".to_owned(),
            GgufKv::Str("strata-ple".to_owned()),
        ),
        (
            "strata.ple.format".to_owned(),
            GgufKv::Str(ple_fmt_str.to_owned()),
        ),
        ("strata.ple.scale".to_owned(), GgufKv::F32(0.002)),
    ];
    let ple_tensor = [RawTensor {
        name: PLE_TENSOR_NAME.to_owned(),
        dims: vec![ple_ne0, ple_rows],
        ggml_type: STRATA_TYPE_I8,
        data: ple_data,
    }];
    files.insert(
        "ple-fp8.gguf".to_owned(),
        serialize_gguf_v3(&ple_kvs, &ple_tensor),
    );

    let mut du_q8 = Vec::new();
    let mut du_q4 = Vec::new();
    for _l in 0..FIX_LAYERS {
        for _r in 0..(FIX_GROUPS * FIX_ELL) {
            let row = rng.vec(FIX_H, 0.14);
            du_q8.extend_from_slice(&quantize_q8_0_row_raw(&row));
            du_q4.extend_from_slice(&quantize_q4_0_row_raw(&row));
        }
        for _r in 0..(FIX_GROUPS * FIX_H) {
            let row = rng.vec(FIX_ELL, 0.14);
            du_q8.extend_from_slice(&quantize_q8_0_row_raw(&row));
            du_q4.extend_from_slice(&quantize_q4_0_row_raw(&row));
        }
    }
    files.insert("latent_dense_q8.bin".to_owned(), du_q8);
    files.insert("latent_dense_q4.bin".to_owned(), du_q4);
}

fn populate_synthetic_experts_and_meta(
    files: &mut BTreeMap<String, Vec<u8>>,
    opts: &SyntheticStrataOptions,
    rng: &mut DetRng,
) -> Result<()> {
    let mut labels_bytes = Vec::with_capacity(FIX_LAYERS * FIX_EXPERTS * 4);
    for l in 0..FIX_LAYERS {
        for e in 0..FIX_EXPERTS {
            let g = super::num::low_u32(((l + e) % FIX_GROUPS) as u64).cast_signed();
            labels_bytes.extend_from_slice(&g.to_le_bytes());
        }
    }
    files.insert("labels.bin".to_owned(), labels_bytes);

    let (gu_type, d_type, build_tag) = match opts.expert_format {
        StrataExpertFormat::Q3kIq4Nl => (STRATA_TYPE_Q3_K, STRATA_TYPE_IQ4_NL, "Q3_K"),
        StrataExpertFormat::Nvfp4 => (STRATA_TYPE_NVFP4, STRATA_TYPE_NVFP4, "NVFP4"),
    };
    let mut experts_bin = Vec::new();
    let mut manifest = format!(
        "# strata native experts v6: synthetic {build_tag} (expert_embd {FIX_ELL}, expert_ff {FIX_FF})\n"
    );

    for l in 0..FIX_LAYERS {
        let layer_off = experts_bin.len();
        let mut blob_bytes = 0usize;
        if opts.expert_format == StrataExpertFormat::Q3kIq4Nl {
            let scales: Vec<f32> = (0..FIX_ELL)
                .map(|c| 1.0 + super::num::usize_to_f32(c % 7) * 0.1)
                .collect();
            files.insert(format!("scales/l{l}.f32"), enc_f32(&scales));
        }
        for _e in 0..FIX_EXPERTS {
            let start = experts_bin.len();
            match opts.expert_format {
                StrataExpertFormat::Q3kIq4Nl => {
                    for _r in 0..(2 * FIX_FF) {
                        let w = rng.vec(FIX_ELL, 0.15);
                        let mut blks = vec![BlockQ3_K::zeroed(); FIX_ELL.div_euclid(QK_K)];
                        quantize_row_q3_k(&w, &mut blks);
                        for b in &blks {
                            experts_bin.extend_from_slice(&b.hmask);
                            experts_bin.extend_from_slice(&b.qs);
                            experts_bin.extend_from_slice(&b.scales);
                            experts_bin.extend_from_slice(&b.d.to_le_bytes());
                        }
                    }
                    for _r in 0..FIX_ELL {
                        let w = rng.vec(FIX_FF, 0.15);
                        let mut blks = vec![BlockIQ4_NL::zeroed(); FIX_FF.div_euclid(32)];
                        quantize_row_iq4_nl(&w, &mut blks);
                        for b in &blks {
                            experts_bin.extend_from_slice(&b.d.to_le_bytes());
                            experts_bin.extend_from_slice(&b.qs);
                        }
                    }
                }
                StrataExpertFormat::Nvfp4 => {
                    for _r in 0..(2 * FIX_FF) {
                        let w = rng.vec(FIX_ELL, 0.5);
                        let (raw, _) = quantize_nvfp4_row(&w);
                        experts_bin.extend_from_slice(&raw);
                    }
                    for _r in 0..FIX_ELL {
                        let w = rng.vec(FIX_FF, 0.5);
                        let (raw, _) = quantize_nvfp4_row(&w);
                        experts_bin.extend_from_slice(&raw);
                    }
                    let tail = [0.25f32, 0.25f32, 0.25f32, 0.0f32];
                    experts_bin.extend_from_slice(&enc_f32(&tail));
                }
            }
            blob_bytes = experts_bin.len() - start;
        }
        let line_s = [
            l.to_string(),
            gu_type.to_string(),
            d_type.to_string(),
            layer_off.to_string(),
            blob_bytes.to_string(),
        ]
        .join(" ");
        manifest.push_str(&line_s);
        manifest.push('\n');
    }
    files.insert("experts.bin".to_owned(), experts_bin);
    files.insert("native_experts.txt".to_owned(), manifest.into_bytes());

    let index_txt = "# strata pack index v3 -- synthetic\n# align 64 pool 64 tensors 1\noutput_hc_norm.weight 0 2 0 64 0 64 16 0 0 0 1 0 0 0 0 0 0 0\n";
    files.insert("index.txt".to_owned(), index_txt.as_bytes().to_vec());
    files.insert("dense.bin".to_owned(), vec![0u8; 64]);

    let mj = StrataModelJson {
        model_name: format!("synthetic-strata-{}", build_tag.to_ascii_lowercase()),
        display_name: "Synthetic-Strata".to_owned(),
        family: "qwen4exp".to_owned(),
        base_model: "Qwen3.8-Flash-Next".to_owned(),
        build: build_tag.to_owned(),
        latent_dim: Some(FIX_ELL),
        pack_format: "strata pack index v3".to_owned(),
        format_version: None,
    };
    let mj_bytes = serde_json::to_vec_pretty(&mj)
        .map_err(|e| Error::Config(format!("model.json serialize: {e}")))?;
    files.insert("model.json".to_owned(), mj_bytes);

    Ok(())
}
