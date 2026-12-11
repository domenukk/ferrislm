//! Direct and resident-scale vectored readers for MoE expert bundles (`L103.A.1`).

use std::{
    fs::{self, File},
    path::Path,
};

use flm_common::{Error, Result};

use crate::{
    Header,
    repack_in_place::{
        EXPERT_BUNDLE_ALIGNMENT, ExpertBundleRepackPlan, PACKED_EXPERT_TENSOR_SUFFIX,
        VECTORED_WEIGHT_SLICE_COUNT, VectoredReadReport, build_expert_bundle_packed_plan,
        read_at_exact, read_file_header,
    },
};

/// Mode 3 (`ResidentScaleVectoredReader`) fallback reader (`L103.A.1`).
#[derive(Debug)]
pub struct ResidentScaleVectoredReader {
    file: File,
    plan: ExpertBundleRepackPlan,
    resident_scales_and_biases: Vec<[Vec<u8>; 6]>,
}

impl ResidentScaleVectoredReader {
    /// Open a `SEPARATE` `.safetensors` archive and pin all MoE scale and bias tables in RAM.
    ///
    /// # Errors
    /// Returns [`Error`] if the archive header cannot be parsed or read.
    pub fn open(path: &Path) -> Result<Self> {
        let (total_bytes, file) = (fs::metadata(path)?.len(), File::open(path)?);
        let plan = build_expert_bundle_packed_plan(&read_file_header(&file, total_bytes)?)?;
        let mut resident_scales_and_biases = Vec::with_capacity(plan.layers.len());
        for layer in &plan.layers {
            let mut tables: [Vec<u8>; 6] = Default::default();
            for (slot_idx, &comp_idx) in [1usize, 2, 4, 5, 7, 8].iter().enumerate() {
                let comp = layer
                    .components
                    .get(comp_idx)
                    .ok_or_else(|| Error::Header("comp_idx".to_owned()))?;
                let byte_len =
                    usize::try_from(comp.src_data_offsets.1 - comp.src_data_offsets.0)
                        .map_err(|_e| Error::Header("scale/bias table exceeds usize".to_owned()))?;
                let mut buf = vec![0u8; byte_len];
                read_at_exact(
                    &file,
                    plan.separate_payload_base + comp.src_data_offsets.0,
                    &mut buf,
                )?;
                if let Some(slot) = tables.get_mut(slot_idx) {
                    *slot = buf;
                }
            }
            resident_scales_and_biases.push(tables);
        }
        Ok(Self {
            file,
            plan,
            resident_scales_and_biases,
        })
    }

    /// Total bytes of scale and bias tensors currently pinned in RAM across all MoE layers.
    #[must_use]
    pub fn pinned_ram_bytes(&self) -> usize {
        self.resident_scales_and_biases
            .iter()
            .flat_map(|t| t.iter())
            .map(Vec::len)
            .sum()
    }
    /// Alias returning total bytes of scale and bias tensors pinned in RAM across all MoE layers.
    #[must_use]
    pub fn resident_scales_and_biases_bytes(&self) -> usize {
        self.pinned_ram_bytes()
    }

    /// Read and assemble the 16 KiB-aligned `EXPERT_BUNDLE_PACKED` slice for `(layer_idx, expert_idx)`.
    ///
    /// # Errors
    /// Returns [`Error`] if indices are out of bounds or reading fails.
    pub fn read_expert_into(
        &self,
        layer_idx: usize,
        expert_idx: usize,
        dst_bundle: &mut [u8],
    ) -> Result<VectoredReadReport> {
        self.read_expert_bundle(layer_idx, expert_idx, dst_bundle)
    }

    /// Read and assemble the 16 KiB-aligned `EXPERT_BUNDLE_PACKED` slice for `(layer_idx, expert_idx)`.
    ///
    /// # Errors
    /// Returns [`Error`] if indices are out of bounds or reading fails.
    pub fn read_expert_bundle(
        &self,
        layer_idx: usize,
        expert_idx: usize,
        dst_bundle: &mut [u8],
    ) -> Result<VectoredReadReport> {
        let l_pos = self
            .plan
            .layers
            .iter()
            .position(|l| l.layer_idx == layer_idx)
            .ok_or_else(|| Error::Header(format!("unknown MoE layer {layer_idx}")))?;
        let layer = self
            .plan
            .layers
            .get(l_pos)
            .ok_or_else(|| Error::Header("layer index".to_owned()))?;
        if expert_idx >= layer.num_experts {
            return Err(Error::Header(format!(
                "expert_idx {expert_idx} out of range"
            )));
        }
        let aligned_len = usize::try_from(layer.aligned_bundle_bytes)
            .map_err(|_e| Error::Header("bundle size".to_owned()))?;
        dst_bundle
            .get_mut(..aligned_len)
            .ok_or_else(|| Error::Header("dst_bundle buffer too small".to_owned()))?
            .fill(0);

        let (mut total_weight_bytes_read, mut all_16k) = (0usize, true);
        for &comp_idx in &[0usize, 3, 6] {
            let comp = layer
                .components
                .get(comp_idx)
                .ok_or_else(|| Error::Header("weight comp_idx".to_owned()))?;
            let file_off = self.plan.separate_payload_base
                + comp.src_data_offsets.0
                + (expert_idx as u64) * comp.slice_bytes;
            let len = usize::try_from(comp.slice_bytes)
                .map_err(|_e| Error::Header("weight slice".to_owned()))?;
            let dst_off = usize::try_from(comp.bundle_slice_offset)
                .map_err(|_e| Error::Header("offset".to_owned()))?;
            all_16k &= file_off.is_multiple_of(EXPERT_BUNDLE_ALIGNMENT)
                && comp.slice_bytes.is_multiple_of(EXPERT_BUNDLE_ALIGNMENT);
            let dst_slice = dst_bundle
                .get_mut(dst_off..dst_off + len)
                .ok_or_else(|| Error::Header("dst_bundle slice".to_owned()))?;
            read_at_exact(&self.file, file_off, dst_slice)?;
            total_weight_bytes_read += len;
        }

        let mut total_scale_bias_bytes_copied = 0usize;
        let layer_tables = self
            .resident_scales_and_biases
            .get(l_pos)
            .ok_or_else(|| Error::Header("layer_tables".to_owned()))?;
        for (comp_idx, slot_idx) in [(1usize, 0usize), (2, 1), (4, 2), (5, 3), (7, 4), (8, 5)] {
            let comp = layer
                .components
                .get(comp_idx)
                .ok_or_else(|| Error::Header("scale comp_idx".to_owned()))?;
            let len = usize::try_from(comp.slice_bytes)
                .map_err(|_e| Error::Header("scale slice".to_owned()))?;
            let dst_off = usize::try_from(comp.bundle_slice_offset)
                .map_err(|_e| Error::Header("offset".to_owned()))?;
            let src_off = expert_idx * len;
            let src_slice = layer_tables
                .get(slot_idx)
                .and_then(|t| t.get(src_off..src_off + len))
                .ok_or_else(|| Error::Header("src_slice".to_owned()))?;
            dst_bundle
                .get_mut(dst_off..dst_off + len)
                .ok_or_else(|| Error::Header("dst_slice".to_owned()))?
                .copy_from_slice(src_slice);
            total_scale_bias_bytes_copied += len;
        }

        Ok(VectoredReadReport {
            logical_vectored_calls: 1,
            iovec_count: VECTORED_WEIGHT_SLICE_COUNT,
            disk_syscalls_for_scales_and_biases: 0,
            total_weight_bytes_read,
            total_scale_bias_bytes_copied,
            all_weight_slices_16k_aligned: all_16k,
        })
    }
}

/// Direct single-`pread` reader for an `EXPERT_BUNDLE_PACKED` `.safetensors` archive (`L103.A.1`).
#[derive(Debug)]
pub struct PackedBundleDirectReader {
    file: File,
    payload_base: u64,
    header: Header,
}

impl PackedBundleDirectReader {
    /// Open an `EXPERT_BUNDLE_PACKED` `.safetensors` archive.
    ///
    /// # Errors
    /// Returns [`Error`] if the file header cannot be parsed.
    pub fn open(path: &Path) -> Result<Self> {
        let total_bytes = fs::metadata(path)?.len();
        let file = File::open(path)?;
        let header = read_file_header(&file, total_bytes)?;
        Ok(Self {
            file,
            payload_base: header.payload_base_u64,
            header,
        })
    }

    /// Read one expert's packed 16 KiB-aligned bundle in a single contiguous read (`1` iovec).
    ///
    /// # Errors
    /// Returns [`Error`] if the layer or expert index is invalid.
    pub fn read_expert_into(
        &self,
        layer_idx: usize,
        expert_idx: usize,
        dst_bundle: &mut [u8],
    ) -> Result<VectoredReadReport> {
        self.read_expert_bundle(layer_idx, expert_idx, dst_bundle)
    }

    /// Read one expert's packed 16 KiB-aligned bundle in a single contiguous read (`1` iovec).
    ///
    /// # Errors
    /// Returns [`Error`] if the layer or expert index is invalid.
    pub fn read_expert_bundle(
        &self,
        layer_idx: usize,
        expert_idx: usize,
        dst_bundle: &mut [u8],
    ) -> Result<VectoredReadReport> {
        let (needle, suffix) = (
            format!("layers.{layer_idx}."),
            format!(".{PACKED_EXPERT_TENSOR_SUFFIX}"),
        );
        let info = self
            .header
            .tensor_infos
            .iter()
            .find_map(|(name, t)| (name.contains(&needle) && name.ends_with(&suffix)).then_some(t))
            .ok_or_else(|| Error::Header(format!("missing packed tensor for layer {layer_idx}")))?;
        let &[num_experts, stride] = info.shape.as_slice() else {
            return Err(Error::Header(format!(
                "invalid shape for layer {layer_idx}"
            )));
        };
        if expert_idx >= num_experts {
            return Err(Error::Header(format!("invalid expert_idx {expert_idx}")));
        }
        let dst_slice = dst_bundle
            .get_mut(..stride)
            .ok_or_else(|| Error::Header("dst_bundle buffer too small".to_owned()))?;
        let file_off =
            self.payload_base + info.data_offsets.0 + (expert_idx as u64) * (stride as u64);
        read_at_exact(&self.file, file_off, dst_slice)?;
        let aligned = file_off.is_multiple_of(EXPERT_BUNDLE_ALIGNMENT)
            && (stride as u64).is_multiple_of(EXPERT_BUNDLE_ALIGNMENT);
        Ok(VectoredReadReport {
            logical_vectored_calls: 1,
            iovec_count: 1,
            disk_syscalls_for_scales_and_biases: 0,
            total_weight_bytes_read: stride,
            total_scale_bias_bytes_copied: 0,
            all_weight_slices_16k_aligned: aligned,
        })
    }
}
