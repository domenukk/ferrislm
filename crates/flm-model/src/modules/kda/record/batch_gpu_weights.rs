//! Per-device cached GPU weight upload for [`KdaAttention::forward_batch_gpu`] (`L172.B.2`).

use std::sync::{Arc, Mutex, Weak};

use flm_common::LayerIdx;
use flm_ops::kernels::qgemm::QUANT_GROUP_SIZE;
use gpu_compute::{ComputeDevice, TypedBuffer};

use super::dim_u32;
use crate::{
    model::graph_weights::{DeviceQuantWeights, TensorRole, WeightRef},
    modules::{
        ComputeResultExt,
        gpu_weight_cache::{
            FNV_OFFSET_BASIS, WeakQuantBacking, dequantize_linear_to_f32, fnv_mix_f32_slice,
            fnv_mix_lora, fnv_mix_u64,
        },
        kda::KdaAttention,
        linear::{QuantLinear, RepackedTiles},
        lora::LoraDelta,
    },
};

const MAX_CACHED_KDA_BATCH_ENTRIES: usize = 32;
const DIM_PROJ_OUT: &str = "out_features";
const DIM_PROJ_IN: &str = "in_features";
const DIM_LORA_RANK: &str = "lora_rank";
const ERR_CACHE_LOCK_POISONED: &str = "KDA batch GPU weight cache lock poisoned";

pub(super) enum UploadedBatchProj {
    Affine4(DeviceQuantWeights),
    DenseF32 {
        weight: TypedBuffer<f32>,
        out_features: usize,
        in_features: usize,
    },
}

pub(super) struct UploadedBatchLora {
    pub(super) lora_a: TypedBuffer<f32>,
    pub(super) lora_b: TypedBuffer<f32>,
    pub(super) in_features: u32,
    pub(super) out_features: u32,
    pub(super) rank: u32,
    pub(super) scale: f32,
}

pub(super) struct UploadedKdaBatchWeights {
    pub(super) q: UploadedBatchProj,
    pub(super) k: UploadedBatchProj,
    pub(super) v: UploadedBatchProj,
    pub(super) f: UploadedBatchProj,
    pub(super) b: UploadedBatchProj,
    pub(super) g: UploadedBatchProj,
    pub(super) o: UploadedBatchProj,
    pub(super) q_conv: TypedBuffer<f32>,
    pub(super) k_conv: TypedBuffer<f32>,
    pub(super) v_conv: TypedBuffer<f32>,
    pub(super) a_log: TypedBuffer<f32>,
    pub(super) dt_bias: TypedBuffer<f32>,
    pub(super) o_norm: TypedBuffer<f32>,
    pub(super) q_lora: Option<UploadedBatchLora>,
    pub(super) k_lora: Option<UploadedBatchLora>,
    pub(super) v_lora: Option<UploadedBatchLora>,
    pub(super) f_lora: Option<UploadedBatchLora>,
    pub(super) b_lora: Option<UploadedBatchLora>,
    pub(super) g_lora: Option<UploadedBatchLora>,
    pub(super) o_lora: Option<UploadedBatchLora>,
    pub(super) max_lora_rank: usize,
}

struct CachedKdaBatchEntry {
    device: Weak<dyn ComputeDevice>,
    projs: [WeakQuantBacking; 7],
    aux_digest: u64,
    weights: Arc<UploadedKdaBatchWeights>,
}

impl CachedKdaBatchEntry {
    fn is_alive(&self) -> bool {
        self.device.strong_count() > 0 && self.projs.iter().all(WeakQuantBacking::is_alive)
    }

    fn matches(
        &self,
        dev_weak: &Weak<dyn ComputeDevice>,
        kda: &KdaAttention,
        aux_digest: u64,
    ) -> bool {
        if !Weak::ptr_eq(&self.device, dev_weak) || self.aux_digest != aux_digest {
            return false;
        }
        let linears = [
            &kda.q_proj,
            &kda.k_proj,
            &kda.v_proj,
            &kda.f_proj,
            &kda.b_proj,
            &kda.g_proj,
            &kda.o_proj,
        ];
        self.projs
            .iter()
            .zip(linears)
            .all(|(backing, lin)| backing.matches_linear(lin))
    }
}

static KDA_BATCH_WEIGHT_CACHE: Mutex<Vec<CachedKdaBatchEntry>> = Mutex::new(Vec::new());

fn kda_aux_digest(kda: &KdaAttention) -> u64 {
    let mut h = FNV_OFFSET_BASIS;
    h = fnv_mix_u64(h, kda.hidden_size as u64);
    h = fnv_mix_u64(h, kda.proj_dim as u64);
    h = fnv_mix_u64(h, kda.num_heads as u64);
    h = fnv_mix_u64(h, kda.head_dim as u64);
    h = fnv_mix_u64(h, u64::from(kda.scale.to_bits()));
    h = fnv_mix_u64(h, u64::from(kda.lower_bound.to_bits()));
    h = fnv_mix_u64(h, u64::from(kda.is_qwen));
    h = fnv_mix_u64(h, u64::from(kda.o_norm.eps.to_bits()));
    for slice in [
        kda.q_conv_weight.as_slice(),
        kda.k_conv_weight.as_slice(),
        kda.v_conv_weight.as_slice(),
        kda.a_log.as_slice(),
        kda.dt_bias.as_slice(),
        kda.o_norm.weight.as_slice(),
    ] {
        h = fnv_mix_f32_slice(h, slice);
    }
    for lora in [
        kda.q_lora.as_ref(),
        kda.k_lora.as_ref(),
        kda.v_lora.as_ref(),
        kda.f_lora.as_ref(),
        kda.b_lora.as_ref(),
        kda.g_lora.as_ref(),
        kda.o_lora.as_ref(),
    ] {
        h = fnv_mix_lora(h, lora);
    }
    h
}

fn upload_batch_proj(
    dev: &dyn ComputeDevice,
    linear: &QuantLinear,
    role: TensorRole,
) -> flm_common::Result<UploadedBatchProj> {
    let has_non_affine4 = linear
        .repacked_tile_4x8()
        .is_some_and(|t| !matches!(t, RepackedTiles::Affine4Bf16(_)));
    if !has_non_affine4
        && linear.group_size == QUANT_GROUP_SIZE
        && linear.in_features.is_multiple_of(QUANT_GROUP_SIZE)
    {
        let quant =
            DeviceQuantWeights::upload(dev, linear, WeightRef::layer(LayerIdx::new(0), role))?;
        return Ok(UploadedBatchProj::Affine4(quant));
    }
    let dense = dequantize_linear_to_f32(linear);
    let weight = TypedBuffer::<f32>::storage_from(dev, &dense).compute()?;
    flm_ops::registry::record_gpu_weight_upload_bytes(weight.size_bytes());
    Ok(UploadedBatchProj::DenseF32 {
        weight,
        out_features: linear.out_features,
        in_features: linear.in_features,
    })
}

fn upload_batch_lora(
    dev: &dyn ComputeDevice,
    lora: Option<&LoraDelta>,
) -> flm_common::Result<Option<UploadedBatchLora>> {
    let Some(delta) = lora else {
        return Ok(None);
    };
    let lora_a = TypedBuffer::<f32>::storage_from(dev, &delta.lora_a).compute()?;
    let lora_b = TypedBuffer::<f32>::storage_from(dev, &delta.lora_b).compute()?;
    Ok(Some(UploadedBatchLora {
        lora_a,
        lora_b,
        in_features: dim_u32(delta.in_features, DIM_PROJ_IN)?,
        out_features: dim_u32(delta.out_features, DIM_PROJ_OUT)?,
        rank: dim_u32(delta.rank, DIM_LORA_RANK)?,
        scale: delta.scale,
    }))
}

pub(super) fn get_or_upload_kda_batch_weights(
    device: &Arc<dyn ComputeDevice>,
    kda: &KdaAttention,
) -> flm_common::Result<Arc<UploadedKdaBatchWeights>> {
    let dev_weak = Arc::downgrade(device);
    let aux_digest = kda_aux_digest(kda);
    {
        let mut cache = KDA_BATCH_WEIGHT_CACHE
            .lock()
            .map_err(|e| flm_common::Error::Compute(format!("{ERR_CACHE_LOCK_POISONED}: {e}")))?;
        cache.retain(CachedKdaBatchEntry::is_alive);
        if let Some(found) = cache
            .iter()
            .find(|entry| entry.matches(&dev_weak, kda, aux_digest))
        {
            return Ok(Arc::clone(&found.weights));
        }
    }

    let dev = device.as_ref();
    let max_lora_rank = [
        kda.q_lora.as_ref(),
        kda.k_lora.as_ref(),
        kda.v_lora.as_ref(),
        kda.f_lora.as_ref(),
        kda.b_lora.as_ref(),
        kda.g_lora.as_ref(),
        kda.o_lora.as_ref(),
    ]
    .into_iter()
    .flatten()
    .map(|d| d.rank)
    .fold(0usize, usize::max);

    let uploaded = Arc::new(UploadedKdaBatchWeights {
        q: upload_batch_proj(dev, &kda.q_proj, TensorRole::KdaQProj)?,
        k: upload_batch_proj(dev, &kda.k_proj, TensorRole::KdaKProj)?,
        v: upload_batch_proj(dev, &kda.v_proj, TensorRole::KdaVProj)?,
        f: upload_batch_proj(dev, &kda.f_proj, TensorRole::KdaFProj)?,
        b: upload_batch_proj(dev, &kda.b_proj, TensorRole::KdaBProj)?,
        g: upload_batch_proj(dev, &kda.g_proj, TensorRole::KdaGProj)?,
        o: upload_batch_proj(dev, &kda.o_proj, TensorRole::KdaOProj)?,
        q_conv: TypedBuffer::<f32>::storage_from(dev, &kda.q_conv_weight).compute()?,
        k_conv: TypedBuffer::<f32>::storage_from(dev, &kda.k_conv_weight).compute()?,
        v_conv: TypedBuffer::<f32>::storage_from(dev, &kda.v_conv_weight).compute()?,
        a_log: TypedBuffer::<f32>::storage_from(dev, &kda.a_log).compute()?,
        dt_bias: TypedBuffer::<f32>::storage_from(dev, &kda.dt_bias).compute()?,
        o_norm: TypedBuffer::<f32>::storage_from(dev, &kda.o_norm.weight).compute()?,
        q_lora: upload_batch_lora(dev, kda.q_lora.as_ref())?,
        k_lora: upload_batch_lora(dev, kda.k_lora.as_ref())?,
        v_lora: upload_batch_lora(dev, kda.v_lora.as_ref())?,
        f_lora: upload_batch_lora(dev, kda.f_lora.as_ref())?,
        b_lora: upload_batch_lora(dev, kda.b_lora.as_ref())?,
        g_lora: upload_batch_lora(dev, kda.g_lora.as_ref())?,
        o_lora: upload_batch_lora(dev, kda.o_lora.as_ref())?,
        max_lora_rank,
    });

    let projs = [
        WeakQuantBacking::from_linear(&kda.q_proj),
        WeakQuantBacking::from_linear(&kda.k_proj),
        WeakQuantBacking::from_linear(&kda.v_proj),
        WeakQuantBacking::from_linear(&kda.f_proj),
        WeakQuantBacking::from_linear(&kda.b_proj),
        WeakQuantBacking::from_linear(&kda.g_proj),
        WeakQuantBacking::from_linear(&kda.o_proj),
    ];

    let mut cache = KDA_BATCH_WEIGHT_CACHE
        .lock()
        .map_err(|e| flm_common::Error::Compute(format!("{ERR_CACHE_LOCK_POISONED}: {e}")))?;
    cache.retain(CachedKdaBatchEntry::is_alive);
    if cache.len() >= MAX_CACHED_KDA_BATCH_ENTRIES {
        cache.remove(0);
    }
    cache.push(CachedKdaBatchEntry {
        device: dev_weak,
        projs,
        aux_digest,
        weights: Arc::clone(&uploaded),
    });
    drop(cache);
    Ok(uploaded)
}
