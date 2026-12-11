//! Verbatim zero-double-quantization `FLMIKV1` cartridge export and mount for
//! [`super::InklingGpuState`] (`Track L200`).

use std::sync::Arc;

use flm_common::{Error, ModelSpec, Result, Shape, policy::wht_sketch_2bit_words_for_elements};
use flm_ops::GpuTensor;
use flm_quant::wht_kv::{pack_wht_2bit_sketch_row, unpack_wht_kv4_row};
use gpu_compute::ComputeDevice;

use super::kv_state::{BYTES_PER_U32, GpuKvBank, InklingGpuState, to_u32, to_u64};
use crate::{
    arch::inkling::InklingLoopConfig,
    modules::{
        looped_core::{
            cartridge_bridge::{
                CartridgeExportMetadata, LoopedCartridgeMountReceipt, LoopedWhtKvBank,
                mount_cartridge_into_looped_kv,
            },
            gguf_runner::InklingConvSnapshot,
            kv_f32::{ONE_USIZE, ZERO_F32, ZERO_USIZE, arg_err, checked_mul, shape_err},
        },
        sparse_kv::{
            CartridgeGlobalLayer, CartridgeGlobalPage, CartridgeSwaLayer, FINGERPRINT_BYTES,
            FlmKvCartridge, check_cartridge_eligibility,
        },
    },
};

const ERR_CARTRIDGE_REQUIRES_WHT: &str =
    "FLMIKV1 cartridge export/mount requires a WHT-KV4 InklingGpuState";
const ERR_MOUNT_NON_EMPTY_STATE: &str =
    "destination InklingGpuState must have position == 0 before mounting cartridge";

pub(super) fn export_gpu_state_cartridge(
    state: &InklingGpuState,
    spec: &ModelSpec,
    meta: CartridgeExportMetadata,
) -> Result<(FlmKvCartridge, InklingConvSnapshot)> {
    let layout = check_cartridge_eligibility(spec).map_err(|err| Error::Config(err.to_string()))?;
    let GpuKvBank::WhtKv4 { policy, slots, .. } = &state.kv else {
        return Err(arg_err(ERR_CARTRIDGE_REQUIRES_WHT.to_owned()));
    };
    let raw_total = state.position;
    if raw_total <= meta.bos_strip_tokens {
        return Err(arg_err(format!(
            "cannot export cartridge: total_tokens ({raw_total}) must exceed bos_strip_tokens ({})",
            meta.bos_strip_tokens
        )));
    }
    let kept_tokens = raw_total - meta.bos_strip_tokens;
    let page_tokens = policy.effective_page_tokens(kept_tokens);
    let mut global_layers = Vec::new();
    let mut swa_layers = Vec::new();

    for slot in slots {
        let layer_u32 = to_u32(slot.logical_layer, "logical_layer")?;
        let groups = slot.kv_heads;
        let dim = slot.head_dim;
        let wpt = slot.words_per_token;
        let wph = slot.words_per_head;
        let k_all = slot.k_words.read_u32()?;
        let v_all = slot.v_words.read_u32()?;
        if slot.is_swa {
            let stored = raw_total.min(slot.capacity);
            let base_pos = raw_total - stored;
            let first_kept = base_pos.max(meta.bos_strip_tokens);
            let out_tokens = raw_total - first_kept;
            let mut k_out = Vec::with_capacity(checked_mul(out_tokens, wpt, "swa k_out")?);
            let mut v_out = Vec::with_capacity(checked_mul(out_tokens, wpt, "swa v_out")?);
            for pos in first_kept..raw_total {
                let ring_idx = pos % slot.capacity;
                let off = checked_mul(ring_idx, wpt, "swa ring off")?;
                k_out.extend_from_slice(
                    k_all
                        .get(off..off + wpt)
                        .ok_or_else(|| shape_err("swa export k OOB".to_owned()))?,
                );
                v_out.extend_from_slice(
                    v_all
                        .get(off..off + wpt)
                        .ok_or_else(|| shape_err("swa export v OOB".to_owned()))?,
                );
            }
            swa_layers.push(CartridgeSwaLayer {
                layer_idx: layer_u32,
                num_kv_groups: to_u32(groups, "groups")?,
                head_dim: to_u32(dim, "head_dim")?,
                token_count: to_u32(out_tokens, "swa token_count")?,
                k_kv4_words: k_out,
                v_kv4_words: v_out,
            });
        } else {
            let sk_w = wht_sketch_2bit_words_for_elements(dim);
            let dc_obj = slot.dc_mean.as_ref().map(|(dc, _)| dc.clone());
            let mut tmp_f32 = vec![ZERO_F32; dim];
            let mut tmp_sk = vec![0u32; sk_w];
            let mut pages = Vec::new();
            let mut cursor = meta.bos_strip_tokens;
            while cursor < raw_total {
                let chunk = (raw_total - cursor).min(page_tokens);
                let start_w = checked_mul(cursor, wpt, "global page start")?;
                let len_w = checked_mul(chunk, wpt, "global page len")?;
                let k_page = k_all
                    .get(start_w..start_w + len_w)
                    .ok_or_else(|| shape_err("global export k OOB".to_owned()))?
                    .to_vec();
                let v_page = v_all
                    .get(start_w..start_w + len_w)
                    .ok_or_else(|| shape_err("global export v OOB".to_owned()))?
                    .to_vec();
                let sk_cap = checked_mul(groups, checked_mul(chunk, sk_w, "sk")?, "skg")?;
                let mut sk_group_major = Vec::with_capacity(sk_cap);
                for g in ZERO_USIZE..groups {
                    let mu = match dc_obj.as_ref() {
                        Some(dc) => Some(
                            dc.head_slice(g, dim)
                                .map_err(|err| Error::Quant(err.to_string()))?,
                        ),
                        None => None,
                    };
                    for t in ZERO_USIZE..chunk {
                        let hoff = t * wpt + g * wph;
                        let hw = k_page
                            .get(hoff..hoff + wph)
                            .ok_or_else(|| shape_err("sketch head slice OOB".to_owned()))?;
                        unpack_wht_kv4_row(hw, mu, dim, dim, &mut tmp_f32)
                            .map_err(|err| Error::Quant(err.to_string()))?;
                        pack_wht_2bit_sketch_row(&tmp_f32, mu, dim, &mut tmp_sk)
                            .map_err(|err| Error::Quant(err.to_string()))?;
                        sk_group_major.extend_from_slice(&tmp_sk);
                    }
                }
                pages.push(CartridgeGlobalPage {
                    page_idx: to_u32(pages.len(), "page_idx")?,
                    token_count: to_u32(chunk, "page token_count")?,
                    k_kv4_words: k_page,
                    v_kv4_words: v_page,
                    sketches_group_major: sk_group_major,
                    centroids: None,
                });
                cursor += chunk;
            }
            global_layers.push(CartridgeGlobalLayer {
                layer_idx: layer_u32,
                num_kv_groups: to_u32(groups, "groups")?,
                head_dim: to_u32(dim, "head_dim")?,
                qk_rope_dim: 0,
                dc_mean: dc_obj,
                pages,
            });
        }
    }
    let conv_snapshot = state.snapshot_conv()?;
    let cartridge = FlmKvCartridge {
        model_fingerprint: meta.model_fingerprint,
        tokenizer_fingerprint: meta.tokenizer_fingerprint,
        content_hash: meta.content_hash,
        total_tokens: to_u32(kept_tokens, "kept_tokens")?,
        page_tokens: to_u32(page_tokens, "page_tokens")?,
        swa_window: to_u32(layout.max_swa_window, "swa_window")?,
        bos_stripped_tokens: to_u32(meta.bos_strip_tokens, "bos_strip_tokens")?,
        global_layers,
        swa_layers,
    };
    Ok((cartridge, conv_snapshot))
}

pub(super) fn mount_gpu_state_cartridge(
    state: &mut InklingGpuState,
    dev: &Arc<dyn ComputeDevice>,
    cfg: &InklingLoopConfig,
    spec: &ModelSpec,
    cartridge: &FlmKvCartridge,
    (expected_model_fp, expected_tok_fp): (&[u8; FINGERPRINT_BYTES], &[u8; FINGERPRINT_BYTES]),
    conv_snapshot: Option<&InklingConvSnapshot>,
) -> Result<LoopedCartridgeMountReceipt> {
    if state.position != ZERO_USIZE {
        return Err(arg_err(ERR_MOUNT_NON_EMPTY_STATE.to_owned()));
    }
    let policy = match &state.kv {
        GpuKvBank::WhtKv4 { policy, .. } => *policy,
        GpuKvBank::F32 { .. } => return Err(arg_err(ERR_CARTRIDGE_REQUIRES_WHT.to_owned())),
    };
    if let Some(snap) = conv_snapshot {
        state.validate_conv_snapshot(snap)?;
    }
    let mut cpu_bank = LoopedWhtKvBank::from_config(cfg, policy)?;
    let receipt = mount_cartridge_into_looped_kv(
        spec,
        cartridge,
        expected_model_fp,
        expected_tok_fp,
        &mut cpu_bank,
    )?;
    let total_tokens = receipt.global_receipt.mounted_tokens;
    state
        .kv
        .ensure_global_capacity(dev, total_tokens.max(ONE_USIZE), ZERO_USIZE)?;

    let GpuKvBank::WhtKv4 { slots, .. } = &mut state.kv else {
        return Err(arg_err(ERR_CARTRIDGE_REQUIRES_WHT.to_owned()));
    };
    for slot in slots {
        if slot.is_swa {
            let swa = cartridge
                .swa_layers
                .iter()
                .find(|l| l.layer_idx as usize == slot.logical_layer)
                .ok_or_else(|| {
                    shape_err(format!(
                        "missing SWA cartridge layer {}",
                        slot.logical_layer
                    ))
                })?;
            let tok_cnt = swa.token_count as usize;
            let base_pos = total_tokens.saturating_sub(tok_cnt);
            let wpt = slot.words_per_token;
            for rel in ZERO_USIZE..tok_cnt {
                let ring_idx = (base_pos + rel) % slot.capacity;
                let dst_off = to_u64(
                    checked_mul(checked_mul(ring_idx, wpt, "swa dst w")?, BYTES_PER_U32, "b")?,
                    "swa dst bytes",
                )?;
                let src_s = checked_mul(rel, wpt, "swa src w")?;
                let ks = swa
                    .k_kv4_words
                    .get(src_s..src_s + wpt)
                    .ok_or_else(|| shape_err("swa mount k OOB".to_owned()))?;
                let vs = swa
                    .v_kv4_words
                    .get(src_s..src_s + wpt)
                    .ok_or_else(|| shape_err("swa mount v OOB".to_owned()))?;
                slot.k_words
                    .device_buffer()
                    .write_bytes(dst_off, bytemuck::cast_slice(ks))
                    .map_err(|e| Error::Compute(format!("mount swa k failed: {e}")))?;
                slot.v_words
                    .device_buffer()
                    .write_bytes(dst_off, bytemuck::cast_slice(vs))
                    .map_err(|e| Error::Compute(format!("mount swa v failed: {e}")))?;
            }
        } else {
            let gl = cartridge
                .global_layers
                .iter()
                .find(|l| l.layer_idx as usize == slot.logical_layer)
                .ok_or_else(|| {
                    shape_err(format!(
                        "missing global cartridge layer {}",
                        slot.logical_layer
                    ))
                })?;
            let mut cursor_words = ZERO_USIZE;
            for page in &gl.pages {
                let off_bytes = to_u64(
                    checked_mul(cursor_words, BYTES_PER_U32, "mount off bytes")?,
                    "mount off",
                )?;
                slot.k_words
                    .device_buffer()
                    .write_bytes(off_bytes, bytemuck::cast_slice(&page.k_kv4_words))
                    .map_err(|e| Error::Compute(format!("mount global k failed: {e}")))?;
                slot.v_words
                    .device_buffer()
                    .write_bytes(off_bytes, bytemuck::cast_slice(&page.v_kv4_words))
                    .map_err(|e| Error::Compute(format!("mount global v failed: {e}")))?;
                cursor_words = cursor_words
                    .checked_add(page.k_kv4_words.len())
                    .ok_or_else(|| shape_err("mount cursor_words overflow".to_owned()))?;
            }
            slot.dc_mean = match &gl.dc_mean {
                Some(dc) => {
                    let vals = dc.as_slice();
                    let t = GpuTensor::from_f32(Arc::clone(dev), Shape::from([vals.len()]), vals)?;
                    Some((dc.clone(), t))
                }
                None => None,
            };
        }
    }
    if let Some(snap) = conv_snapshot {
        state.restore_conv(snap)?;
    }
    state.position = total_tokens;
    Ok(receipt)
}
