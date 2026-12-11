// verification-level: V5
//! Android live memory headroom: the safety watermark that every committed allocation leaves
//! free (`docs/android.md` §1.3.3), measured against the Pixel 9 Pro's idle `/proc/meminfo`.
#![cfg(test)]

use flm_common::memory_budget::{
    LIVE_UMA_HEADROOM_BYTES, OS_MEMORY_KILLER_PLATFORM, android_live_headroom_bytes,
    default_host_reserve_bytes, live_headroom_bytes, plannable_live_memory_bytes,
    plannable_memory_bytes,
};

const KIB: u64 = 1024;
const MIB: u64 = 1024 * KIB;
const GIB: u64 = 1024 * MIB;

/// Pixel 9 Pro (16 GB, Android 17) at idle: `AICore` mlocks 3.5 GiB, cached apps hold the rest.
const PIXEL_9_PRO_TOTAL_BYTES: u64 = 15_456_700 * KIB;
const PIXEL_9_PRO_IDLE_AVAILABLE_BYTES: u64 = 2_517_792 * KIB;

#[test]
fn an_idle_pixel_keeps_a_quarter_of_available_memory_not_the_full_watermark() {
    let watermark = default_host_reserve_bytes(PIXEL_9_PRO_TOTAL_BYTES);
    assert!(
        watermark > PIXEL_9_PRO_IDLE_AVAILABLE_BYTES,
        "3/16 of the RAM exceeds what an idle Pixel reports available"
    );
    let headroom =
        android_live_headroom_bytes(PIXEL_9_PRO_IDLE_AVAILABLE_BYTES, PIXEL_9_PRO_TOTAL_BYTES);
    assert_eq!(headroom, PIXEL_9_PRO_IDLE_AVAILABLE_BYTES >> 2);
    let plannable = PIXEL_9_PRO_IDLE_AVAILABLE_BYTES - headroom;
    assert!(
        plannable > GIB + (GIB >> 1),
        "edge0-8b still gets a pool: {plannable} B plannable"
    );
}

#[test]
fn a_roomy_phone_keeps_the_full_watermark() {
    let total = 16 * GIB;
    let available = 12 * GIB;
    assert_eq!(
        android_live_headroom_bytes(available, total),
        default_host_reserve_bytes(total),
        "3/16 of 16 GiB (3 GiB) is below a quarter of 12 GiB"
    );
}

#[test]
fn the_headroom_never_drops_below_the_live_uma_floor() {
    assert_eq!(
        android_live_headroom_bytes(GIB, 8 * GIB),
        LIVE_UMA_HEADROOM_BYTES,
        "a quarter of 1 GiB is below the 512 MiB floor"
    );
}

#[test]
fn other_platforms_keep_their_live_headroom() {
    if cfg!(target_os = "android") {
        return;
    }
    let available = 3 * GIB;
    assert_eq!(
        live_headroom_bytes(available, 8 * GIB),
        LIVE_UMA_HEADROOM_BYTES
    );
    assert_eq!(
        plannable_live_memory_bytes(available, 8 * GIB),
        plannable_memory_bytes(available, OS_MEMORY_KILLER_PLATFORM)
    );
}
