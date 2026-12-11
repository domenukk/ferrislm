// verification-level: V5
//! Opt-in live browser test against the real `huggingface.co` Hub (CORS, `302` redirects to the
//! LFS/Xet CDN, ranged streaming into OPFS, digest verification, and a zero-transfer cached re-run).
//!
//! Network is never touched by default: the test body only runs when the crate is compiled with
//! `FLM_TEST_LIVE_HF=1` (e.g. `FLM_TEST_LIVE_HF=1 just test-web test_wasm_live_hf_download`).
//! The fixture repository `hf-internal-testing/tiny-random-gpt2` transfers about 472 KB in total.
#![cfg(test)]
#![cfg(target_arch = "wasm32")]

use flm_web::{
    DownloadProgress, HfHubBrowserClient, HfRepoSpec, VerifiedOpfsModelDir, query_opfs_file_size,
};
use wasm_bindgen_test::*;

wasm_bindgen_test_configure!(run_in_dedicated_worker);

/// Compile-time opt-in switch for network access.
const LIVE_HF_OPT_IN: Option<&str> = option_env!("FLM_TEST_LIVE_HF");
/// Tiny public repository: `config.json`, `tokenizer.json`, `tokenizer_config.json`, LFS weights.
const LIVE_REPO_ID: &str = "hf-internal-testing/tiny-random-gpt2";
/// Files the browser client must select from the repository listing.
const REQUIRED_FILES: [&str; 3] = ["config.json", "tokenizer.json", "model.safetensors"];
/// Upper bound on the total transfer so a changed upstream repo can never pull a large file.
const MAX_TOTAL_BYTES: u64 = 1024 * 1024;

#[wasm_bindgen_test(async)]
fn wasm_test_live_huggingface_download_to_opfs() -> futures::future::LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        if LIVE_HF_OPT_IN != Some("1") {
            web_sys::console::log_1(
            &"wasm_test_live_huggingface_download_to_opfs: skipped (build with FLM_TEST_LIVE_HF=1)"
                .into(),
        );
            return;
        }

        let spec = HfRepoSpec::new(LIVE_REPO_ID);
        let client = HfHubBrowserClient::new();

        // 1. Cold download from huggingface.co straight into OPFS.
        let mut cold_progress = Vec::new();
        let manifest = client
            .download_repo_to_opfs(&spec, |p| cold_progress.push(p))
            .await
            .unwrap_or_else(|err| panic!("live download of {LIVE_REPO_ID} must succeed: {err:?}"));
        if let Some(DownloadProgress::Failed { error }) = cold_progress
            .iter()
            .find(|p| matches!(p, DownloadProgress::Failed { .. }))
        {
            panic!("live download emitted a failure event: {error}");
        }

        let mut total_bytes = 0_u64;
        for name in REQUIRED_FILES {
            let key = spec.opfs_file_key(name);
            let record = manifest.files.get(&key).unwrap_or_else(|| {
                panic!(
                    "verified manifest must contain {key}: {:?}",
                    manifest.files.keys()
                )
            });
            assert!(record.size > 0, "{name} must be non-empty");
            assert!(
                record.digest.is_some() || record.sha256.is_some(),
                "{name} must carry a verified digest"
            );
            let on_disk = query_opfs_file_size(&key)
                .await
                .unwrap_or_else(|err| panic!("OPFS size query for {name} must succeed: {err:?}"))
                .unwrap_or_else(|| panic!("{name} must exist in OPFS after download"));
            assert_eq!(
                on_disk, record.size,
                "{name}: OPFS size must equal the verified size"
            );
            total_bytes += record.size;
        }
        assert!(
            total_bytes <= MAX_TOTAL_BYTES,
            "live fixture grew to {total_bytes} bytes; refusing to treat it as a tiny repo"
        );
        let weights_key = spec.opfs_file_key("model.safetensors");
        let weights = manifest
            .files
            .get(&weights_key)
            .unwrap_or_else(|| panic!("{weights_key} missing from manifest"));
        assert!(
            weights.sha256.is_some(),
            "LFS weights must be verified by their SHA-256 (served via the CDN redirect)"
        );

        // 2. Proof-carrying directory verification over the downloaded files.
        let verified_dir = VerifiedOpfsModelDir::verify_in_opfs(LIVE_REPO_ID)
            .await
            .unwrap_or_else(|err| panic!("verify_in_opfs({LIVE_REPO_ID}) must succeed: {err:?}"));
        assert_eq!(verified_dir.directory_name(), LIVE_REPO_ID);

        // 3. A second run must be served entirely from verified OPFS files (no file re-transfer).
        let mut warm_progress = Vec::new();
        client
            .download_repo_to_opfs(&spec, |p| warm_progress.push(p))
            .await
            .unwrap_or_else(|err| panic!("cached re-run for {LIVE_REPO_ID} must succeed: {err:?}"));
        assert!(
            !warm_progress
                .iter()
                .any(|p| matches!(p, DownloadProgress::Downloading { .. })),
            "cached re-run must not transfer any file bytes: {warm_progress:?}"
        );
        let ready = warm_progress
            .iter()
            .filter(|p| matches!(p, DownloadProgress::Ready { .. }))
            .count();
        assert!(
            ready >= REQUIRED_FILES.len(),
            "cached re-run must report every required file Ready, got {ready}"
        );
    })
}
