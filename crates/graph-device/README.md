# graph-device

GPU-free traits and types for non-blocking speculative coprocessor execution.

## Overview

`graph-device` defines the execution seam for auxiliary workloads (such as speculative expert prerouting) that run ahead of the main inference pass without blocking the caller:

- `GraphDevice` and `PreparedGraph`: Submit work (`submit`) for an immediate monotonic `Ticket` and poll completion (`try_take`) without blocking (`Ok(None)` while in flight).
- `Deadline`: Optional wall-clock deadline attached to each submission for bounded timeout and fallback handling.
- `OracleTier` and `BackendId`: Four-tier backend classification (`Tier1VendorNpu`, `Tier2AsyncVulkanQueue`, `Tier3InlineVulkan`, `Tier4CpuScalarReference`).
- `run_oracle_conformance` (`feature = "conformance"`): Validates poll latency bounds, ticket lifecycle transitions, and deadline enforcement against any `PreparedGraph` implementation.

This crate has no dependency on `gpu-compute` or GPU driver libraries.

## Example

```rust
use graph_device::{OracleTier, TicketAllocator};

let alloc = TicketAllocator::new();
let t0 = alloc.next_ticket();
let t1 = alloc.next_ticket();
assert!(t0 < t1);
assert!(OracleTier::Tier2AsyncVulkanQueue.is_off_timeline());
```

## License

Licensed under either of [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0) or [MIT license](https://opensource.org/licenses/MIT) at your option.
