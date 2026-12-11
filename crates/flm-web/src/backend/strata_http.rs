//! Zero-OPFS in-browser HTTP `Range` (`206 Partial Content`) Strata pack loader (`flm-web`).
//!
//! Uses Dedicated-Worker synchronous `XMLHttpRequest` (`Range: bytes=start-end` + `arraybuffer`)
//! on `wasm32` (and `RemoteHttpPackClient` on native `wgpu` tests) so a browser tab — even in
//! Incognito or on a mobile browser with strict OPFS quotas — can mount a remote `StrataPack` and
//! stream only the active routed MoE experts + 3-gram PLE rows per token over HTTP.

use std::{collections::BTreeMap, sync::Arc};

use flm_common::memory_budget::StrataResidencyMode;
use flm_engine::strata_exec::{
    StrataByteSources, StrataEngine, StrataLatentDenseFormat, StrataLoadOptions,
};
use flm_get::http_range_source::HttpRangeByteSource;
use flm_model::strata::StrataModelJson;
use flm_safetensors::ByteSource;
use flm_tokenizer::Tokenizer;
use gpu_compute::{device::ComputeDevice, wgpu::WgpuDevice};

use super::strata_web::StrataWebRuntime;
use crate::error::{Result, WebError};

const REL_MODEL_JSON: &str = "model.json";
const REL_INDEX_TXT: &str = "index.txt";
const REL_NATIVE_EXPERTS: &str = "native_experts.txt";
const REL_LABELS_BIN: &str = "labels.bin";
const REL_SKELETON_GGUF: &str = "model-skeleton.gguf";
const REL_EXPERTS_BIN: &str = "experts.bin";
const REL_DU_Q4: &str = "latent_dense_q4.bin";
const REL_DU_Q8: &str = "latent_dense_q8.bin";
const REL_PLE_GGUF: &str = "ple-fp8.gguf";

const REL_SUBDIR_TOKENIZER_JSON: &str = "tokenizer/tokenizer.json";
const REL_ROOT_TOKENIZER_JSON: &str = "tokenizer.json";

const TOKENIZER_CANDIDATES: &[&str] = &[
    REL_SUBDIR_TOKENIZER_JSON,
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
    "tokenizer/token_type.json",
    "tokenizer/chat_template.jinja",
    "tokenizer/tokenizer_config.json",
    REL_ROOT_TOKENIZER_JSON,
];

fn join_url(base: &str, rel: &str) -> String {
    format!("{}/{rel}", base.trim_end_matches('/'))
}

fn count_expert_layers(native_experts_bytes: &[u8]) -> usize {
    let Ok(text) = std::str::from_utf8(native_experts_bytes) else {
        return 0;
    };
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .count()
}

#[cfg(target_arch = "wasm32")]
mod wasm_xhr {
    use std::sync::Arc;

    use flm_common::{Error, Result};
    use flm_get::http_range_source::{
        HttpRangeByteSource, MAX_REMOTE_METADATA_FILE_BYTES, RangeFetcher,
        parse_content_range_total_bytes,
    };
    use js_sys::{ArrayBuffer, Uint8Array};
    use wasm_bindgen::JsCast;
    use web_sys::{XmlHttpRequest, XmlHttpRequestResponseType};

    const HTTP_OK: u16 = 200;
    const HTTP_PARTIAL: u16 = 206;
    const HTTP_NOT_FOUND: u16 = 404;

    #[derive(Debug)]
    pub(super) struct WorkerSyncXhrRangeFetcher {
        url: String,
    }

    impl WorkerSyncXhrRangeFetcher {
        pub(super) const fn new(url: String) -> Self {
            Self { url }
        }
    }

    // Dedicated Web Workers in wasm32 are single-threaded; `XmlHttpRequest` is created fresh per
    // synchronous range call inside `fetch_range` and never stored across threads.
    impl RangeFetcher for WorkerSyncXhrRangeFetcher {
        fn fetch_range(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
            if dst.is_empty() {
                return Ok(());
            }
            let end_inc = offset + (dst.len() as u64) - 1;
            let range_hdr = format!("bytes={offset}-{end_inc}");
            let xhr = XmlHttpRequest::new().map_err(|e| {
                Error::Io(std::io::Error::other(format!(
                    "XmlHttpRequest::new failed: {e:?}"
                )))
            })?;
            xhr.open_with_async("GET", &self.url, false).map_err(|e| {
                Error::Io(std::io::Error::other(format!(
                    "XHR open {} failed: {e:?}",
                    self.url
                )))
            })?;
            xhr.set_response_type(XmlHttpRequestResponseType::Arraybuffer);
            xhr.set_request_header("Range", &range_hdr).map_err(|e| {
                Error::Io(std::io::Error::other(format!(
                    "XHR set Range failed: {e:?}"
                )))
            })?;
            xhr.send().map_err(|e| {
                Error::Io(std::io::Error::other(format!(
                    "XHR Range {range_hdr} on {} failed: {e:?}",
                    self.url
                )))
            })?;
            let status = xhr.status().map_err(|e| {
                Error::Io(std::io::Error::other(format!("XHR status failed: {e:?}")))
            })?;
            let resp_val = xhr.response().map_err(|e| {
                Error::Io(std::io::Error::other(format!("XHR response failed: {e:?}")))
            })?;
            let ab: ArrayBuffer = resp_val.dyn_into().map_err(|_e| {
                Error::Io(std::io::Error::other("XHR response was not an ArrayBuffer"))
            })?;
            let u8_arr = Uint8Array::new(&ab);
            if status == HTTP_PARTIAL {
                let got = u8_arr.byte_length() as usize;
                if got != dst.len() {
                    return Err(Error::Io(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        format!(
                            "XHR 206 length mismatch on {}: expected {} B, got {got} B",
                            self.url,
                            dst.len()
                        ),
                    )));
                }
                u8_arr.copy_to(dst);
                return Ok(());
            }
            if status == HTTP_OK {
                let start_u32 = u32::try_from(offset).map_err(|_e| {
                    Error::InvalidShape("XHR HTTP 200 fallback offset exceeds 4 GiB".to_owned())
                })?;
                let len_u32 = u32::try_from(dst.len()).map_err(|_e| {
                    Error::InvalidShape("XHR HTTP 200 fallback length exceeds 4 GiB".to_owned())
                })?;
                let end_u32 = start_u32.checked_add(len_u32).ok_or_else(|| {
                    Error::InvalidShape("XHR HTTP 200 fallback end exceeds 4 GiB".to_owned())
                })?;
                if end_u32 > u8_arr.byte_length() {
                    return Err(Error::Io(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "XHR HTTP 200 fallback slice out of bounds",
                    )));
                }
                u8_arr.subarray(start_u32, end_u32).copy_to(dst);
                return Ok(());
            }
            Err(Error::Io(std::io::Error::other(format!(
                "XHR Range {range_hdr} on {} failed with HTTP {status}",
                self.url
            ))))
        }
    }

    pub(super) fn xhr_fetch_optional_bytes(url: &str) -> Result<Option<Vec<u8>>> {
        let xhr = XmlHttpRequest::new().map_err(|e| {
            Error::Io(std::io::Error::other(format!(
                "XmlHttpRequest::new failed: {e:?}"
            )))
        })?;
        xhr.open_with_async("GET", url, false).map_err(|e| {
            Error::Io(std::io::Error::other(format!(
                "XHR open {url} failed: {e:?}"
            )))
        })?;
        xhr.set_response_type(XmlHttpRequestResponseType::Arraybuffer);
        xhr.send().map_err(|e| {
            Error::Io(std::io::Error::other(format!(
                "XHR GET {url} failed: {e:?}"
            )))
        })?;
        let status = xhr
            .status()
            .map_err(|e| Error::Io(std::io::Error::other(format!("XHR status failed: {e:?}"))))?;
        if status == HTTP_NOT_FOUND {
            return Ok(None);
        }
        if status != HTTP_OK {
            return Err(Error::Io(std::io::Error::other(format!(
                "XHR GET {url} returned HTTP {status}"
            ))));
        }
        let ab: ArrayBuffer = xhr
            .response()
            .map_err(|e| Error::Io(std::io::Error::other(format!("XHR response: {e:?}"))))?
            .dyn_into()
            .map_err(|_e| Error::Io(std::io::Error::other("XHR response not ArrayBuffer")))?;
        let len = ab.byte_length() as usize;
        if len > MAX_REMOTE_METADATA_FILE_BYTES {
            return Err(Error::Config(format!(
                "remote metadata {url} ({len} B) exceeds {MAX_REMOTE_METADATA_FILE_BYTES} B"
            )));
        }
        let mut out = vec![0u8; len];
        Uint8Array::new(&ab).copy_to(&mut out);
        Ok(Some(out))
    }

    pub(super) fn xhr_open_range_source(url: &str) -> Result<Option<Arc<HttpRangeByteSource>>> {
        let xhr = XmlHttpRequest::new().map_err(|e| {
            Error::Io(std::io::Error::other(format!(
                "XmlHttpRequest::new failed: {e:?}"
            )))
        })?;
        xhr.open_with_async("GET", url, false).map_err(|e| {
            Error::Io(std::io::Error::other(format!(
                "XHR open {url} failed: {e:?}"
            )))
        })?;
        xhr.set_response_type(XmlHttpRequestResponseType::Arraybuffer);
        xhr.set_request_header("Range", "bytes=0-0").map_err(|e| {
            Error::Io(std::io::Error::other(format!(
                "XHR set Range failed: {e:?}"
            )))
        })?;
        xhr.send().map_err(|e| {
            Error::Io(std::io::Error::other(format!(
                "XHR probe {url} failed: {e:?}"
            )))
        })?;
        let status = xhr
            .status()
            .map_err(|e| Error::Io(std::io::Error::other(format!("XHR status failed: {e:?}"))))?;
        if status == HTTP_NOT_FOUND {
            return Ok(None);
        }
        let total_len = if status == HTTP_PARTIAL {
            let cr = xhr
                .get_response_header("Content-Range")
                .map_err(|e| Error::Io(std::io::Error::other(format!("Content-Range: {e:?}"))))?
                .ok_or_else(|| {
                    Error::Config(format!(
                        "Remote server for {url} returned 206 without Content-Range (expose Content-Range in CORS)"
                    ))
                })?;
            parse_content_range_total_bytes(&cr).ok_or_else(|| {
                Error::Config(format!("Invalid Content-Range header '{cr}' on {url}"))
            })?
        } else if status == HTTP_OK {
            let content_len = match xhr.get_response_header("Content-Length") {
                Ok(Some(cl)) => match cl.trim().parse::<u64>() {
                    Ok(parsed) => Some(parsed),
                    Err(err) => {
                        tracing::trace!(?err, "invalid Content-Length header on XHR 200");
                        None
                    }
                },
                Ok(None) => None,
                Err(err) => {
                    tracing::trace!(?err, "no Content-Length header on XHR 200");
                    None
                }
            };
            if let Some(parsed) = content_len {
                parsed
            } else {
                let ab: ArrayBuffer = xhr
                    .response()
                    .map_err(|e| Error::Io(std::io::Error::other(format!("XHR body: {e:?}"))))?
                    .dyn_into()
                    .map_err(|_e| Error::Io(std::io::Error::other("not ArrayBuffer")))?;
                u64::from(ab.byte_length())
            }
        } else {
            return Err(Error::Io(std::io::Error::other(format!(
                "XHR Range probe on {url} failed with HTTP {status}"
            ))));
        };
        let fetcher: Arc<dyn RangeFetcher> =
            Arc::new(WorkerSyncXhrRangeFetcher::new(url.to_owned()));
        Ok(Some(Arc::new(HttpRangeByteSource::new(
            url.to_owned(),
            total_len,
            fetcher,
        ))))
    }
}

struct HttpPackIo {
    #[cfg(not(target_arch = "wasm32"))]
    native: flm_get::http_range_source::RemoteHttpPackClient,
}

impl HttpPackIo {
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::missing_const_for_fn,
            clippy::unnecessary_wraps,
            reason = "native HttpPackIo construction allocates a fallible RemoteHttpPackClient"
        )
    )]
    fn new() -> Result<Self> {
        Ok(Self {
            #[cfg(not(target_arch = "wasm32"))]
            native: flm_get::http_range_source::RemoteHttpPackClient::new()
                .map_err(|e| WebError::Download(e.to_string()))?,
        })
    }

    fn fetch_optional(&self, url: &str) -> Result<Option<Vec<u8>>> {
        #[cfg(target_arch = "wasm32")]
        {
            tracing::trace!(?url, _io = ?core::ptr::from_ref(self), "wasm32 XHR fetch_optional");
            wasm_xhr::xhr_fetch_optional_bytes(url).map_err(|e| WebError::Download(e.to_string()))
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.native
                .fetch_optional_bytes(url)
                .map_err(|e| WebError::Download(e.to_string()))
        }
    }

    fn open_range(&self, url: &str) -> Result<Option<Arc<HttpRangeByteSource>>> {
        #[cfg(target_arch = "wasm32")]
        {
            tracing::trace!(?url, _io = ?core::ptr::from_ref(self), "wasm32 XHR open_range");
            wasm_xhr::xhr_open_range_source(url).map_err(|e| WebError::Download(e.to_string()))
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.native
                .open_range_source(url)
                .map_err(|e| WebError::Download(e.to_string()))
        }
    }
}

/// Mount a remote HTTP/HTTPS Strata pack directly inside `flm-web` with zero OPFS usage.
///
/// # Errors
/// Returns [`WebError`] if metadata or HTTP `Range` endpoints are missing or WebGPU init fails.
pub(super) fn load_strata_web_runtime_from_http_url(
    base_url: &str,
    device: Arc<WgpuDevice>,
) -> Result<(Arc<StrataWebRuntime>, Arc<dyn Tokenizer>, usize)> {
    let io = HttpPackIo::new()?;
    let trimmed = base_url.trim_end_matches('/');
    let pack_name = trimmed
        .rsplit('/')
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or("remote-http-strata")
        .to_owned();

    let native_experts_txt = io
        .fetch_optional(&join_url(trimmed, REL_NATIVE_EXPERTS))?
        .ok_or_else(|| {
            WebError::Manifest(format!(
                "Remote StrataPack '{trimmed}' missing {REL_NATIVE_EXPERTS}"
            ))
        })?;
    let labels_bin = io
        .fetch_optional(&join_url(trimmed, REL_LABELS_BIN))?
        .ok_or_else(|| {
            WebError::Manifest(format!(
                "Remote StrataPack '{trimmed}' missing {REL_LABELS_BIN}"
            ))
        })?;
    let model_json_bytes = io.fetch_optional(&join_url(trimmed, REL_MODEL_JSON))?;
    if let Some(ref mj) = model_json_bytes {
        let _parsed: StrataModelJson = serde_json::from_slice(mj)
            .map_err(|e| WebError::Manifest(format!("Invalid remote {REL_MODEL_JSON}: {e}")))?;
    }
    let index_txt = io.fetch_optional(&join_url(trimmed, REL_INDEX_TXT))?;

    let n_layers = count_expert_layers(&native_experts_txt);
    let mut scales_f32 = BTreeMap::new();
    if n_layers > 0
        && let Some(s0) = io.fetch_optional(&join_url(trimmed, "scales/l0.f32"))?
    {
        scales_f32.insert(0, s0);
        for layer_idx in 1..n_layers {
            let rel = format!("scales/l{layer_idx}.f32");
            let sb = io
                .fetch_optional(&join_url(trimmed, &rel))?
                .ok_or_else(|| WebError::Manifest(format!("Remote StrataPack missing {rel}")))?;
            scales_f32.insert(layer_idx, sb);
        }
    }

    let mut tokenizer_files = BTreeMap::new();
    for &rel in TOKENIZER_CANDIDATES {
        if rel == REL_ROOT_TOKENIZER_JSON && tokenizer_files.contains_key(REL_SUBDIR_TOKENIZER_JSON)
        {
            continue;
        }
        if let Some(tb) = io.fetch_optional(&join_url(trimmed, rel))? {
            tokenizer_files.insert(rel.to_owned(), tb);
        }
    }

    let skeleton = io
        .open_range(&join_url(trimmed, REL_SKELETON_GGUF))?
        .ok_or_else(|| WebError::Manifest(format!("Missing remote {REL_SKELETON_GGUF}")))?;
    let experts = io
        .open_range(&join_url(trimmed, REL_EXPERTS_BIN))?
        .ok_or_else(|| WebError::Manifest(format!("Missing remote {REL_EXPERTS_BIN}")))?;
    let (latent_dense, latent_dense_format) =
        if let Some(q4) = io.open_range(&join_url(trimmed, REL_DU_Q4))? {
            (q4, StrataLatentDenseFormat::Q4_0)
        } else if let Some(q8) = io.open_range(&join_url(trimmed, REL_DU_Q8))? {
            (q8, StrataLatentDenseFormat::Q8_0)
        } else {
            return Err(WebError::Manifest(format!(
                "Missing remote {REL_DU_Q4} / {REL_DU_Q8}"
            )));
        };
    let ple = io.open_range(&join_url(trimmed, REL_PLE_GGUF))?;

    let skeleton_dyn: Arc<dyn ByteSource> = skeleton;
    let experts_dyn: Arc<dyn ByteSource> = experts;
    let latent_dyn: Arc<dyn ByteSource> = latent_dense;
    let ple_dyn: Option<Arc<dyn ByteSource>> = match ple {
        Some(p) => {
            let d: Arc<dyn ByteSource> = p;
            Some(d)
        }
        None => None,
    };

    let sources = StrataByteSources {
        pack_name,
        skeleton_gguf: skeleton_dyn,
        experts_bin: experts_dyn,
        latent_dense: latent_dyn,
        latent_dense_format,
        alt_latent_dense: None,
        ple_gguf: ple_dyn,
        model_json: model_json_bytes,
        index_txt,
        native_experts_txt,
        labels_bin,
        scales_f32,
        tokenizer_files,
    };

    let gpu_dev: Arc<dyn ComputeDevice> = device;
    let engine = StrataEngine::from_byte_sources(
        sources,
        StrataLoadOptions {
            residency_mode: StrataResidencyMode::LowRamStream,
            gpu_device: Some(gpu_dev),
            ..StrataLoadOptions::default()
        },
    )
    .map_err(|err| WebError::Engine(format!("Remote StrataEngine::from_byte_sources: {err}")))?;

    let warm_session = engine
        .new_session()
        .map_err(|err| WebError::Engine(format!("Remote StrataEngine::new_session: {err}")))?;
    let tokenizer = Arc::clone(engine.tokenizer().inner());
    let ctx_len = engine.fit_plan().context_len;
    let runtime = Arc::new(StrataWebRuntime::new(
        engine,
        warm_session,
        flm_common::GenerationConfig::default(),
    ));
    Ok((runtime, tokenizer, ctx_len))
}
