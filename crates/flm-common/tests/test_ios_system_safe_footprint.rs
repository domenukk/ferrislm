// verification-level: V5
//! iOS system-safe live memory: the app's `phys_footprint` stays under 9/16 of physical RAM even
//! when the `increased-memory-limit` Jetsam headroom would allow more.

use flm_common::memory_budget::ios_system_safe_available_bytes;

const GIB: u64 = 1 << 30;
/// `hw.memsize` of an iPhone 16 Pro.
const IPHONE_16_PRO_RAM: u64 = 8 * GIB;
/// 9/16 of [`IPHONE_16_PRO_RAM`].
const IPHONE_16_PRO_CEILING: u64 = 4_831_838_208;

#[test]
fn a_fresh_app_is_bounded_by_the_system_not_by_jetsam() {
    // Post-trunk reading on device: 4.45 GB of Jetsam headroom with about 1 GB already in use.
    let avail = ios_system_safe_available_bytes(4_454_623_740, IPHONE_16_PRO_RAM, GIB);
    assert_eq!(avail, IPHONE_16_PRO_CEILING - GIB);
    assert!(avail < 4_454_623_740);
}

#[test]
fn the_footprint_that_was_killed_leaves_nothing_to_commit() {
    // Jetsam `vm-pageshortage` kill: 324,462 pages of 16 KiB.
    let killed_footprint = 324_462 * 16_384;
    assert_eq!(
        ios_system_safe_available_bytes(GIB, IPHONE_16_PRO_RAM, killed_footprint),
        0
    );
    // Compressor-thrashing event (system daemons killed): 316,364 pages.
    let thrashing_footprint = 316_364 * 16_384;
    assert_eq!(
        ios_system_safe_available_bytes(GIB, IPHONE_16_PRO_RAM, thrashing_footprint),
        0
    );
}

#[test]
fn a_tight_jetsam_limit_still_wins() {
    // Without the entitlement the per-process limit is lower than the system ceiling.
    assert_eq!(
        ios_system_safe_available_bytes(1_500_000_000, IPHONE_16_PRO_RAM, GIB),
        1_500_000_000
    );
}
