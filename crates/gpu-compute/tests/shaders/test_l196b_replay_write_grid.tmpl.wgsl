/*! ---
name: test_l196b_replay_write_grid
description: "Replay kernel B: writes the indirect dispatch grid [step_cfg[2], 1, 1] on device to test pass splitting."
--- */

@group(0) @binding(0) var<storage, read> step_cfg: array<u32>;
@group(0) @binding(1) var<storage, read_write> indirect_grid: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn main() {
    indirect_grid[0] = step_cfg[2];
    indirect_grid[1] = 1u;
    indirect_grid[2] = 1u;
}
