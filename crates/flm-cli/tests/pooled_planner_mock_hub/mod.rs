//! Mock Hugging Face Hub tree / `Range` and LAN peer `/v1/flm/shards/range` response helpers shared
//! by the pooled-planner, PLE shard pull, and peer-cache end-to-end tests.
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use axum::{
    body::Body,
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::IntoResponse,
};
use flm_get::compute_sha256_hex;
use flm_runtime::p2p_shard::{HEADER_RANGE_SHA256, HEADER_SHARD_TOTAL_SIZE};
use serde::{Deserialize, Serialize};

#[derive(Serialize)]
pub(super) struct MockLfsInfo {
    pub(super) oid: String,
    pub(super) size: u64,
}

#[derive(Serialize)]
pub(super) struct MockTreeItem {
    #[serde(rename = "type")]
    pub(super) entry_type: &'static str,
    pub(super) path: String,
    pub(super) size: u64,
    pub(super) oid: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) lfs: Option<MockLfsInfo>,
}

#[derive(Serialize)]
pub(super) struct SafetensorsIndexJson {
    pub(super) weight_map: BTreeMap<String, String>,
}

#[derive(Clone)]
pub(super) struct MockRepoState {
    pub(super) files: Arc<BTreeMap<String, Vec<u8>>>,
    pub(super) peer_served_files: Arc<BTreeMap<String, Vec<u8>>>,
    pub(super) peer_range_hits: Arc<AtomicUsize>,
    pub(super) hub_range_hits: Arc<AtomicUsize>,
}

#[derive(Deserialize)]
pub(super) struct RangeQuery {
    pub(super) model: String,
    pub(super) file: String,
    pub(super) start: u64,
    pub(super) end: u64,
}

fn parse_http_range_header(headers: &HeaderMap, total_len: usize) -> Option<(usize, usize)> {
    let hdr = headers.get(header::RANGE)?;
    let raw = match hdr.to_str() {
        Ok(s) => s,
        Err(_non_ascii) => return None,
    };
    let spec = raw.strip_prefix("bytes=")?;
    let (s_str, e_str) = spec.split_once('-')?;
    let start = match s_str.parse::<usize>() {
        Ok(v) => v,
        Err(_bad_start) => return None,
    };
    let end_raw = match e_str.parse::<usize>() {
        Ok(v) => v,
        Err(_bad_end) => return None,
    };
    let end_incl = end_raw.min(total_len.saturating_sub(1));
    (start <= end_incl && start < total_len).then_some((start, end_incl + 1))
}

pub(super) fn build_mock_tree(files: &BTreeMap<String, Vec<u8>>) -> Vec<MockTreeItem> {
    files
        .iter()
        .map(|(path, data)| {
            let sha = compute_sha256_hex(data);
            let size = data.len() as u64;
            MockTreeItem {
                entry_type: "file",
                path: path.clone(),
                size,
                oid: sha.clone(),
                lfs: Some(MockLfsInfo { oid: sha, size }),
            }
        })
        .collect()
}

pub(super) fn serve_mock_range_or_full(
    files: &BTreeMap<String, Vec<u8>>,
    file: &str,
    headers: &HeaderMap,
    hits: Option<&AtomicUsize>,
) -> axum::response::Response {
    let Some(data) = files.get(file) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    if let Some((start, end)) = parse_http_range_header(headers, data.len()) {
        if let Some(counter) = hits {
            counter.fetch_add(1, Ordering::Relaxed);
        }
        let mut resp = (
            StatusCode::PARTIAL_CONTENT,
            Body::from(data[start..end].to_vec()),
        )
            .into_response();
        let cr = format!("bytes {start}-{}/{}", end - 1, data.len());
        resp.headers_mut().insert(
            header::CONTENT_RANGE,
            HeaderValue::from_str(&cr).expect("valid content-range"),
        );
        return resp;
    }
    (StatusCode::OK, Body::from(data.clone())).into_response()
}

pub(super) fn serve_mock_peer_range(
    files: &BTreeMap<String, Vec<u8>>,
    q: &RangeQuery,
    hits: Option<&AtomicUsize>,
) -> axum::response::Response {
    if q.model.is_empty() {
        return StatusCode::BAD_REQUEST.into_response();
    }
    let Some(data) = files.get(&q.file) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let start = usize::try_from(q.start).expect("usize start");
    let end = usize::try_from(q.end).expect("usize end");
    if end > data.len() {
        return StatusCode::RANGE_NOT_SATISFIABLE.into_response();
    }
    if let Some(counter) = hits {
        counter.fetch_add(1, Ordering::Relaxed);
    }
    let slice = data[start..end].to_vec();
    let sha = compute_sha256_hex(&slice);
    let mut resp = (StatusCode::OK, Body::from(slice)).into_response();
    resp.headers_mut().insert(
        HEADER_RANGE_SHA256,
        HeaderValue::from_str(&sha).expect("sha header"),
    );
    resp.headers_mut().insert(
        HEADER_SHARD_TOTAL_SIZE,
        HeaderValue::from_str(&data.len().to_string()).expect("size header"),
    );
    resp
}
