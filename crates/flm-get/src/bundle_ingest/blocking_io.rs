//! Blocking filesystem I/O, sparse preallocation, scatter writes, durability syncs, and SHA-256
//! verification offloaded onto `tokio::task::spawn_blocking` for [`super::StreamingBundleIngestor`].

use std::{fs::File, io::Read, path::Path};

use flm_safetensors::ExpertBundleRepackPlan;
use sha2::{Digest, Sha256};

use super::{BundleIngestReceipt, StreamingBundleIngestor, io_err};
use crate::{
    error::{HubError, Result},
    verify::ResumableSha256,
};

pub(super) fn scatter_network_payload_slice(
    plan: &ExpertBundleRepackPlan,
    dest_file: &File,
    dest_path: &Path,
    mut network_offset: u64,
    mut data: &[u8],
) -> Result<()> {
    while !data.is_empty() {
        if network_offset < plan.separate_payload_base {
            let skip = usize::try_from(
                (plan.separate_payload_base - network_offset).min(data.len() as u64),
            )
            .unwrap_or(data.len());
            data = data.get(skip..).unwrap_or(&[]);
            network_offset += skip as u64;
            continue;
        }
        let src_rel = network_offset - plan.separate_payload_base;
        let mut matched_step: Option<(u64, usize)> = None;

        for layer in &plan.layers {
            if src_rel < layer.src_layer_span.0 || src_rel >= layer.src_layer_span.1 {
                continue;
            }
            for comp in &layer.components {
                let (c_begin, c_end) = comp.src_data_offsets;
                if src_rel >= c_begin && src_rel < c_end {
                    if comp.slice_bytes == 0 {
                        return Err(HubError::InvalidManifest {
                            reason:
                                "MoE component slice_bytes must be non-zero in ExpertBundleRepackPlan"
                                    .to_owned(),
                        });
                    }
                    let offset_in_comp = src_rel - c_begin;
                    let expert_id =
                        offset_in_comp
                            .checked_div(comp.slice_bytes)
                            .ok_or_else(|| HubError::InvalidManifest {
                                reason: "MoE component slice_bytes division by zero".to_owned(),
                            })?;
                    let offset_in_slice =
                        offset_in_comp
                            .checked_rem(comp.slice_bytes)
                            .ok_or_else(|| HubError::InvalidManifest {
                                reason: "MoE component slice_bytes remainder by zero".to_owned(),
                            })?;
                    let rem_in_slice = comp.slice_bytes - offset_in_slice;
                    let take =
                        usize::try_from(rem_in_slice.min(data.len() as u64)).unwrap_or(data.len());
                    let dst_abs = expert_id
                        .checked_mul(layer.aligned_bundle_bytes)
                        .and_then(|v| v.checked_add(plan.packed_payload_base))
                        .and_then(|v| v.checked_add(layer.dst_data_offsets.0))
                        .and_then(|v| v.checked_add(comp.bundle_slice_offset))
                        .and_then(|v| v.checked_add(offset_in_slice))
                        .ok_or_else(|| HubError::InvalidManifest {
                            reason: "MoE bundle destination byte offset overflowed u64".to_owned(),
                        })?;
                    matched_step = Some((dst_abs, take));
                    break;
                }
            }
            if matched_step.is_some() {
                break;
            }
        }

        if matched_step.is_none() {
            for pt in &plan.passthrough_tensors {
                let (p_begin, p_end) = pt.src_data_offsets;
                if src_rel >= p_begin && src_rel < p_end {
                    let offset_in_pt = src_rel - p_begin;
                    let rem_in_pt = p_end - src_rel;
                    let take =
                        usize::try_from(rem_in_pt.min(data.len() as u64)).unwrap_or(data.len());
                    let dst_abs = plan
                        .packed_payload_base
                        .checked_add(pt.dst_data_offsets.0)
                        .and_then(|v| v.checked_add(offset_in_pt))
                        .ok_or_else(|| HubError::InvalidManifest {
                            reason: "passthrough tensor destination byte offset overflowed u64"
                                .to_owned(),
                        })?;
                    matched_step = Some((dst_abs, take));
                    break;
                }
            }
        }

        if let Some((dst_abs, take)) = matched_step {
            let slice = data.get(..take).unwrap_or(data);
            if dst_abs
                .checked_add(take as u64)
                .is_none_or(|end| end > plan.packed_total_bytes)
                || dst_abs
                    .checked_add(slice.len() as u64)
                    .is_none_or(|end| end > plan.packed_total_bytes)
            {
                return Err(HubError::InvalidManifest {
                    reason: format!(
                        "bundle scatter write at offset {dst_abs} (len {take}) exceeds packed_total_bytes ({})",
                        plan.packed_total_bytes
                    ),
                });
            }
            write_at_all(dest_file, dst_abs, slice, dest_path)?;
            data = data.get(take..).unwrap_or(&[]);
            network_offset += take as u64;
        } else {
            let next_start = plan
                .layers
                .iter()
                .flat_map(|l| l.components.iter().map(|c| c.src_data_offsets.0))
                .chain(
                    plan.passthrough_tensors
                        .iter()
                        .map(|p| p.src_data_offsets.0),
                )
                .filter(|&start| start > src_rel)
                .min()
                .unwrap_or(src_rel + (data.len() as u64));
            let skip = usize::try_from((next_start - src_rel).min(data.len() as u64))
                .unwrap_or(data.len())
                .max(1);
            data = data.get(skip..).unwrap_or(&[]);
            network_offset += skip as u64;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) struct BundleIngestCheckpointState {
    pub(super) current_offset: u64,
    pub(super) start_offset: u64,
    pub(super) checkpoint_offset: u64,
    pub(super) response_etag_hash: u64,
    pub(super) checkpoint_state: [u32; 8],
}

pub(crate) struct BundleIngestStreamState {
    pub(super) dest_file_opt: Option<File>,
    pub(super) header_buf: Vec<u8>,
    pub(super) pending_block_buf: Vec<u8>,
    pub(super) hasher: ResumableSha256,
    pub(super) last_checkpoint_offset: u64,
    pub(super) cp: BundleIngestCheckpointState,
}

pub(super) fn write_at_all(file: &File, offset: u64, buf: &[u8], path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.write_all_at(buf, offset)
            .map_err(|e| io_err(path, e))?;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut written = 0usize;
        while let Some(rem) = buf.get(written..) {
            if rem.is_empty() {
                break;
            }
            let n = file
                .seek_write(rem, offset + written as u64)
                .map_err(|e| io_err(path, e))?;
            if n == 0 {
                return Err(io_err(
                    path,
                    std::io::Error::new(
                        std::io::ErrorKind::WriteZero,
                        "failed to write whole buffer at offset",
                    ),
                ));
            }
            written += n;
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        use std::io::{Seek, SeekFrom, Write};
        let mut f = file;
        f.seek(SeekFrom::Start(offset))
            .map_err(|e| io_err(path, e))?;
        f.write_all(buf).map_err(|e| io_err(path, e))?;
    }
    Ok(())
}

pub(super) fn u64_to_f64(v: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = v.to_le_bytes();
    let lo = u32::from_le_bytes([b0, b1, b2, b3]);
    let hi = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(hi) * 4_294_967_296.0_f64 + f64::from(lo)
}

pub(super) fn compute_file_sha256(path: &Path) -> Result<String> {
    let mut f = File::open(path).map_err(|e| io_err(path, e))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf).map_err(|e| io_err(path, e))?;
        if n == 0 {
            break;
        }
        if let Some(slice) = buf.get(..n) {
            hasher.update(slice);
        }
    }
    Ok(hex::encode(hasher.finalize()))
}

fn blocking_join_io_err(
    dest_path: &Path,
    label: &str,
    join_err: &tokio::task::JoinError,
) -> HubError {
    io_err(
        dest_path,
        std::io::Error::other(format!("{label} blocking task failed: {join_err}")),
    )
}

pub(super) type BlockingIngestErr = Box<(StreamingBundleIngestor, HubError)>;

pub(super) async fn load_initial_cursor_blocking(
    ingestor: StreamingBundleIngestor,
) -> std::result::Result<(StreamingBundleIngestor, Option<super::RepackCursor>), BlockingIngestErr>
{
    let fallback_path = ingestor.dest_path.clone();
    match tokio::task::spawn_blocking(move || {
        let res = ingestor
            .verify_ingest_paths_not_symlinks()
            .and_then(|()| ingestor.load_cursor());
        (ingestor, res)
    })
    .await
    {
        Ok((returned, Ok(cursor))) => Ok((returned, cursor)),
        Ok((returned, Err(err))) => Err(Box::new((returned, err))),
        Err(join_err) => Err(Box::new((
            StreamingBundleIngestor::aborted_stub(fallback_path.clone()),
            blocking_join_io_err(&fallback_path, "bundle cursor load", &join_err),
        ))),
    }
}

pub(super) async fn open_resume_dest_file_blocking(
    ingestor: StreamingBundleIngestor,
    start_offset: u64,
) -> std::result::Result<(StreamingBundleIngestor, Option<File>), BlockingIngestErr> {
    if start_offset == 0 {
        return Ok((ingestor, None));
    }
    let fallback_path = ingestor.dest_path.clone();
    match tokio::task::spawn_blocking(move || {
        let res = ingestor.verify_ingest_paths_not_symlinks().and_then(|()| {
            std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&ingestor.dest_path)
                .map(Some)
                .map_err(|e| io_err(&ingestor.dest_path, e))
        });
        (ingestor, res)
    })
    .await
    {
        Ok((returned, Ok(file_opt))) => Ok((returned, file_opt)),
        Ok((returned, Err(err))) => Err(Box::new((returned, err))),
        Err(join_err) => Err(Box::new((
            StreamingBundleIngestor::aborted_stub(fallback_path.clone()),
            blocking_join_io_err(&fallback_path, "bundle resume file open", &join_err),
        ))),
    }
}

pub(super) async fn ingest_chunk_blocking<B: AsRef<[u8]> + Send + 'static>(
    mut ingestor: StreamingBundleIngestor,
    mut st: BundleIngestStreamState,
    chunk: B,
    url: String,
) -> std::result::Result<(StreamingBundleIngestor, BundleIngestStreamState), BlockingIngestErr> {
    let fallback_path = ingestor.dest_path.clone();
    match tokio::task::spawn_blocking(move || {
        let res = ingestor.ingest_stream_chunk(&mut st, chunk.as_ref(), &url);
        (ingestor, st, res)
    })
    .await
    {
        Ok((returned, next_st, Ok(()))) => Ok((returned, next_st)),
        Ok((returned, _next_st, Err(err))) => Err(Box::new((returned, err))),
        Err(join_err) => Err(Box::new((
            StreamingBundleIngestor::aborted_stub(fallback_path.clone()),
            blocking_join_io_err(&fallback_path, "bundle chunk scatter", &join_err),
        ))),
    }
}

pub(super) async fn persist_partial_progress_blocking(
    mut ingestor: StreamingBundleIngestor,
    st: BundleIngestStreamState,
) -> std::result::Result<StreamingBundleIngestor, BlockingIngestErr> {
    let fallback_path = ingestor.dest_path.clone();
    match tokio::task::spawn_blocking(move || {
        let res = ingestor.persist_partial_progress(&st);
        (ingestor, res)
    })
    .await
    {
        Ok((returned, Ok(()))) => Ok(returned),
        Ok((returned, Err(err))) => Err(Box::new((returned, err))),
        Err(join_err) => Err(Box::new((
            StreamingBundleIngestor::aborted_stub(fallback_path.clone()),
            blocking_join_io_err(&fallback_path, "bundle partial progress sync", &join_err),
        ))),
    }
}

pub(super) async fn finalize_ingest_blocking(
    mut ingestor: StreamingBundleIngestor,
    mut st: BundleIngestStreamState,
) -> std::result::Result<(StreamingBundleIngestor, BundleIngestReceipt), BlockingIngestErr> {
    let fallback_path = ingestor.dest_path.clone();
    match tokio::task::spawn_blocking(move || {
        if !st.pending_block_buf.is_empty() {
            st.hasher.update(&st.pending_block_buf);
            st.pending_block_buf.clear();
        }
        let res = ingestor.finalize_bundle_ingest(st.dest_file_opt.as_ref(), st.hasher, st.cp);
        (ingestor, res)
    })
    .await
    {
        Ok((returned, Ok(receipt))) => Ok((returned, receipt)),
        Ok((returned, Err(err))) => Err(Box::new((returned, err))),
        Err(join_err) => Err(Box::new((
            StreamingBundleIngestor::aborted_stub(fallback_path.clone()),
            blocking_join_io_err(&fallback_path, "bundle finalize & sha256", &join_err),
        ))),
    }
}
