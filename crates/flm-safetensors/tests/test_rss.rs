// verification-level: V5
//! Cross-platform peak RSS telemetry tests.
#![cfg(test)]

use flm_safetensors::rss::current_peak_rss_bytes;

#[test]
fn test_cross_platform_peak_rss_probe() {
    let rss = current_peak_rss_bytes();
    assert!(
        rss > 0,
        "current_peak_rss_bytes must return a positive byte count on supported host OS"
    );
}
