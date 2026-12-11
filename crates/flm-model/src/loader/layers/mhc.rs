//! Multi-stream Hyper-Connections (`mHC` / `Qwen4` 4-stream `HC`) checkpoint weight loader (`Track L207.B`).

use flm_common::{Error, ModelSpec, Result, spec::HyperConnectionKind};
use flm_safetensors::SafeTensors;

use super::super::tensors::{load_rmsnorm, load_tensor_as_f32};
use crate::{
    arch::{
        deepseek::{DEFAULT_HC_EPS, DEFAULT_HC_SINKHORN_ITERS, SinkhornMhcSpec},
        qwen::adapter::QWEN4_NAMER,
    },
    loader::ActiveLayerMask,
    model::{MhcLayerSites, MhcModelExt, MhcSite, Qwen4HcMixer, Qwen4HcSite},
    modules::mhc::{DEFAULT_MHC_RMS_EPS, MhcCollapseMode, MhcLayerSiteWeights},
};

const SITE_ATTN_MHC: &str = "attn_mhc";
const SITE_MLP_MHC: &str = "mlp_mhc";
const SITE_QWEN4_ATTN_HC: &str = "attn_hyper_connection";
const SITE_QWEN4_MLP_HC: &str = "mlp_hyper_connection";
const LAYER_PREFIXES: [&str; 3] = [
    "model.layers.",
    "model.language_model.layers.",
    "language_model.model.layers.",
];

fn resolve_mhc_site_prefix(st: &SafeTensors, l: usize, site: &str) -> Option<String> {
    for pfx in LAYER_PREFIXES {
        let cand = format!("{pfx}{l}.{site}");
        if st.desc(&format!("{cand}.b_pre")).is_some()
            || st.desc(&format!("{cand}.b_pre.weight")).is_some()
        {
            return Some(cand);
        }
    }
    None
}

fn load_named_or_weight(st: &SafeTensors, base: &str) -> Result<Vec<f32>> {
    if st.desc(base).is_some() {
        load_tensor_as_f32(st, base)
    } else {
        load_tensor_as_f32(st, &format!("{base}.weight"))
    }
}

fn load_scalar_f32(st: &SafeTensors, base: &str) -> Result<f32> {
    let vals = load_named_or_weight(st, base)?;
    match vals.as_slice() {
        [single] => Ok(*single),
        other => Err(Error::InvalidShape(format!(
            "mHC scalar '{base}' expected 1 element, got {}",
            other.len()
        ))),
    }
}

fn load_sinkhorn_site(
    st: &SafeTensors,
    l: usize,
    site: &str,
    num_streams: usize,
    hidden_size: usize,
    rms_eps: f32,
) -> Result<MhcLayerSiteWeights> {
    let pfx = resolve_mhc_site_prefix(st, l, site)
        .ok_or_else(|| Error::MissingTensor(format!("model.layers.{l}.{site}.b_pre")))?;
    let b_pre = load_named_or_weight(st, &format!("{pfx}.b_pre"))?;
    let b_post = load_named_or_weight(st, &format!("{pfx}.b_post"))?;
    let b_res = load_named_or_weight(st, &format!("{pfx}.b_res"))?;

    let has_dyn = st.desc(&format!("{pfx}.phi_pre")).is_some()
        || st.desc(&format!("{pfx}.phi_pre.weight")).is_some();
    if !has_dyn {
        return MhcLayerSiteWeights::new_static(
            num_streams,
            hidden_size,
            b_pre,
            b_post,
            b_res,
            rms_eps,
        );
    }

    let phi_pre = load_named_or_weight(st, &format!("{pfx}.phi_pre"))?;
    let phi_post = load_named_or_weight(st, &format!("{pfx}.phi_post"))?;
    let phi_res = load_named_or_weight(st, &format!("{pfx}.phi_res"))?;
    let alpha_pre = load_scalar_f32(st, &format!("{pfx}.alpha_pre"))?;
    let alpha_post = load_scalar_f32(st, &format!("{pfx}.alpha_post"))?;
    let alpha_res = load_scalar_f32(st, &format!("{pfx}.alpha_res"))?;

    let weights = MhcLayerSiteWeights {
        num_streams,
        hidden_size,
        phi_pre,
        phi_post,
        phi_res,
        alpha_pre,
        alpha_post,
        alpha_res,
        b_pre,
        b_post,
        b_res,
        rms_eps,
    };
    weights.validate()?;
    Ok(weights)
}

const MODEL_PREFIXES: [&str; 3] = ["model.language_model.", "model.", "language_model.model."];

fn resolve_qwen4_hc_mixer_names(st: &SafeTensors) -> Option<[String; 3]> {
    for pfx in MODEL_PREFIXES {
        let norm = format!("{pfx}hyper_connection_mixer.hc_norm.weight");
        if st.desc(&norm).is_some() {
            return Some([
                norm,
                format!("{pfx}hyper_connection_mixer.input_mix_weight_down.weight"),
                format!("{pfx}hyper_connection_mixer.input_mix_weight_up.weight"),
            ]);
        }
    }
    None
}

fn resolve_qwen4_hc_site_names(st: &SafeTensors, l: usize, site: &str) -> Option<[String; 4]> {
    let namer_names = QWEN4_NAMER.layer_hc_site_names(l, site);
    if st.desc(namer_names[0].as_str()).is_some() {
        return Some(namer_names.map(|n| n.0));
    }
    for pfx in LAYER_PREFIXES {
        let base = format!("{pfx}{l}.{site}");
        let inj = format!("{base}.block_inject_weight.weight");
        if st.desc(&inj).is_some() {
            return Some([
                inj,
                format!("{base}.hc_norm.weight"),
                format!("{base}.input_mix_weight_down.weight"),
                format!("{base}.input_mix_weight_up.weight"),
            ]);
        }
    }
    None
}

fn load_qwen4_hc_mixer(
    st: &SafeTensors,
    num_streams: usize,
    lowrank: usize,
    hidden_size: usize,
    eps: f32,
) -> Result<Qwen4HcMixer> {
    let [norm_n, down_n, up_n] = resolve_qwen4_hc_mixer_names(st).ok_or_else(|| {
        let [default_norm, _, _] = QWEN4_NAMER.hc_mixer_names();
        Error::MissingTensor(default_norm.0)
    })?;
    let hc_norm = load_rmsnorm(st, &norm_n, hidden_size, eps)?;
    let input_mix_weight_down = load_tensor_as_f32(st, &down_n)?;
    let expected_down = lowrank.saturating_mul(hidden_size);
    if input_mix_weight_down.len() != expected_down {
        return Err(Error::InvalidShape(format!(
            "Qwen4 '{down_n}' len {} != expected {expected_down}",
            input_mix_weight_down.len()
        )));
    }
    let input_mix_weight_up = load_tensor_as_f32(st, &up_n)?;
    let expected_up = num_streams.saturating_mul(lowrank);
    if input_mix_weight_up.len() != expected_up {
        return Err(Error::InvalidShape(format!(
            "Qwen4 '{up_n}' len {} != expected {expected_up}",
            input_mix_weight_up.len()
        )));
    }
    Ok(Qwen4HcMixer {
        num_streams,
        lowrank,
        hidden_size,
        hc_norm,
        input_mix_weight_down,
        input_mix_weight_up,
    })
}

fn load_qwen4_hc_site(
    st: &SafeTensors,
    l: usize,
    site: &str,
    num_streams: usize,
    lowrank: usize,
    hidden_size: usize,
    eps: f32,
) -> Result<Qwen4HcSite> {
    let [inj_n, norm_n, down_n, up_n] =
        resolve_qwen4_hc_site_names(st, l, site).ok_or_else(|| {
            let [default_inj, _, _, _] = QWEN4_NAMER.layer_hc_site_names(l, site);
            Error::MissingTensor(default_inj.0)
        })?;
    let block_inject_weight = load_tensor_as_f32(st, &inj_n)?;
    if block_inject_weight.len() != num_streams {
        return Err(Error::InvalidShape(format!(
            "Qwen4 '{inj_n}' len {} != num_streams {num_streams}",
            block_inject_weight.len()
        )));
    }
    let norm_desc = st
        .desc(&norm_n)
        .ok_or_else(|| Error::MissingTensor(norm_n.clone()))?;
    let norm_dim = norm_desc
        .shape
        .numel()
        .map_err(|e| Error::InvalidShape(format!("Qwen4 '{norm_n}': {e}")))?;
    let hc_norm = load_rmsnorm(st, &norm_n, norm_dim, eps)?;
    let input_mix_weight_down = load_tensor_as_f32(st, &down_n)?;
    let expected_down = lowrank.saturating_mul(norm_dim);
    if input_mix_weight_down.len() != expected_down {
        return Err(Error::InvalidShape(format!(
            "Qwen4 '{down_n}' len {} != expected {expected_down}",
            input_mix_weight_down.len()
        )));
    }
    let input_mix_weight_up = load_tensor_as_f32(st, &up_n)?;
    if lowrank == 0
        || input_mix_weight_up.is_empty()
        || !input_mix_weight_up.len().is_multiple_of(lowrank)
    {
        return Err(Error::InvalidShape(format!(
            "Qwen4 '{up_n}' len {} is not a positive multiple of lowrank {lowrank}",
            input_mix_weight_up.len()
        )));
    }
    let up_rows = input_mix_weight_up.len().div_euclid(lowrank);
    let expected_full = num_streams
        .saturating_mul(num_streams)
        .saturating_add(num_streams.saturating_mul(2));
    let expected_compact = num_streams
        .saturating_mul(num_streams)
        .saturating_add(num_streams);
    if up_rows != expected_full && up_rows != expected_compact {
        return Err(Error::InvalidShape(format!(
            "Qwen4 '{up_n}' rows {up_rows} != expected {expected_full} (full) or {expected_compact} (compact) for num_streams={num_streams}"
        )));
    }
    Ok(Qwen4HcSite {
        num_streams,
        lowrank,
        hidden_size,
        block_inject_weight,
        hc_norm,
        input_mix_weight_down,
        input_mix_weight_up,
    })
}

/// Load [`MhcModelExt`] when `spec.quirks.hyper_connection()` is active (`SinkhornMhc` or `LowRankHc`).
///
/// # Errors
/// Returns [`Error`] if Hyper-Connections are active in `spec` and required checkpoint tensors are
/// missing or mis-shaped.
pub(crate) fn load_mhc_model_ext(
    st: &SafeTensors,
    spec: &ModelSpec,
    mask: ActiveLayerMask,
    eps: f32,
) -> Result<Option<MhcModelExt>> {
    let Some(hc) = spec.quirks.hyper_connection() else {
        return Ok(None);
    };
    let hidden = spec.dims.hidden_size;
    let num_layers = spec.dims.num_hidden_layers;
    let rms_eps = if eps.is_finite() && eps > 0.0 {
        eps
    } else {
        DEFAULT_MHC_RMS_EPS
    };

    match hc.kind {
        HyperConnectionKind::SinkhornMhc {
            sinkhorn_iters,
            eps: hc_eps,
        } => {
            let sinkhorn_spec = SinkhornMhcSpec {
                hc_mult: hc.num_streams,
                sinkhorn_iters,
                eps: hc_eps,
            };
            let mut layers = Vec::with_capacity(num_layers);
            for l in 0..num_layers {
                let pair = if mask.is_layer_active(l) {
                    MhcLayerSites {
                        attn: MhcSite::Sinkhorn(load_sinkhorn_site(
                            st,
                            l,
                            SITE_ATTN_MHC,
                            hc.num_streams,
                            hidden,
                            rms_eps,
                        )?),
                        mlp: MhcSite::Sinkhorn(load_sinkhorn_site(
                            st,
                            l,
                            SITE_MLP_MHC,
                            hc.num_streams,
                            hidden,
                            rms_eps,
                        )?),
                    }
                } else {
                    MhcLayerSites {
                        attn: MhcSite::Sinkhorn(MhcLayerSiteWeights::static_identity(
                            hc.num_streams,
                            hidden,
                            rms_eps,
                        )?),
                        mlp: MhcSite::Sinkhorn(MhcLayerSiteWeights::static_identity(
                            hc.num_streams,
                            hidden,
                            rms_eps,
                        )?),
                    }
                };
                layers.push(pair);
            }
            Ok(Some(MhcModelExt {
                spec: sinkhorn_spec,
                collapse: MhcCollapseMode::Mean,
                initial_mixer: None,
                layers,
            }))
        }
        HyperConnectionKind::LowRankHc { lowrank } => {
            let sinkhorn_spec = SinkhornMhcSpec {
                hc_mult: hc.num_streams,
                sinkhorn_iters: DEFAULT_HC_SINKHORN_ITERS,
                eps: DEFAULT_HC_EPS,
            };
            let initial_mixer = Some(load_qwen4_hc_mixer(
                st,
                hc.num_streams,
                lowrank,
                hidden,
                rms_eps,
            )?);
            let mut layers = Vec::with_capacity(num_layers);
            for l in 0..num_layers {
                let pair = if mask.is_layer_active(l) {
                    let attn_site = MhcSite::Qwen4LowRank(load_qwen4_hc_site(
                        st,
                        l,
                        SITE_QWEN4_ATTN_HC,
                        hc.num_streams,
                        lowrank,
                        hidden,
                        rms_eps,
                    )?);
                    let mlp_site = MhcSite::Qwen4LowRank(load_qwen4_hc_site(
                        st,
                        l,
                        SITE_QWEN4_MLP_HC,
                        hc.num_streams,
                        lowrank,
                        hidden,
                        rms_eps,
                    )?);
                    MhcLayerSites {
                        attn: attn_site,
                        mlp: mlp_site,
                    }
                } else {
                    MhcLayerSites {
                        attn: MhcSite::Sinkhorn(MhcLayerSiteWeights::static_identity(
                            hc.num_streams,
                            hidden,
                            rms_eps,
                        )?),
                        mlp: MhcSite::Sinkhorn(MhcLayerSiteWeights::static_identity(
                            hc.num_streams,
                            hidden,
                            rms_eps,
                        )?),
                    }
                };
                layers.push(pair);
            }
            Ok(Some(MhcModelExt {
                spec: sinkhorn_spec,
                collapse: MhcCollapseMode::Mean,
                initial_mixer,
                layers,
            }))
        }
    }
}
