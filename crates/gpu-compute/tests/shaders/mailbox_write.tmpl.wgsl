/*! ---
name: mailbox_write
description: "Single invocation writes the 0xCAFEBABE sentinel into mailbox[0] for the readback-heap mailbox test."
--- */

@group(0) @binding(0) var<storage, read_write> mailbox: array<u32>;

@compute @workgroup_size(1)
fn main() {
    mailbox[0] = 0xCAFEBABEu;
}
