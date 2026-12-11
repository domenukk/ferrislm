# gpu-compute-derive

Procedural macro crate providing `#[derive(ShaderType)]` for `gpu-compute`.

## Overview

`#[derive(ShaderType)]` generates a `gpu_compute::layout::ShaderType` implementation for `#[repr(C)]` structs bound to compute shaders as storage buffers, uniform buffers, or push constants.

Field offsets are queried via `core::mem::offset_of!`, and struct size and alignment come from `core::mem::size_of` and `core::mem::align_of`, matching the exact layout chosen by `rustc`. At pipeline creation or dispatch time, `gpu-compute` checks each non-`_`-prefixed host field against the reflected WGSL struct layout.

Fields whose names start with `_` (such as `_pad`) are treated as explicit host padding and do not require a corresponding WGSL struct member.

## Compile-time requirements

- The target type must be a `struct` with at least one named field (tuple structs, unit structs, empty structs, enums, and unions are rejected).
- The struct must have a non-zero size (the emitted compile-time `assert!(core::mem::size_of::<Self>() > 0)` rejects zero-sized structs such as ones containing only `[T; 0]` fields).
- The struct must carry `#[repr(C)]` (optionally combined with modifiers such as `#[repr(C, align(16))]`).
- Generic type and lifetime parameters are rejected because shader bindings require a fixed concrete layout.

## Custom crate path

If `gpu-compute` is re-exported under another path, override the emitted trait path with `#[shader_type(crate = path::to::gpu_compute)]`.

## Example

The snippet below is marked `ignore` so standalone crate verification (`cargo test --doc` inside an unpacked `.crate` archive) avoids a cyclic dev-dependency on `gpu-compute`.

```rust,ignore
use gpu_compute::layout::{ShaderType, TypeLayout};

#[repr(C, align(16))]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, ShaderType)]
pub struct PushConstants {
    pub num_elements: u32,
    pub scale: f32,
    pub bias: f32,
    pub _pad: u32,
}

match PushConstants::LAYOUT {
    TypeLayout::Struct { members, size, .. } => {
        assert_eq!(members.len(), 4);
        assert_eq!(size, 16);
    }
    _ => panic!("expected struct layout"),
}
```

## License

Licensed under either of [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0) or [MIT license](https://opensource.org/licenses/MIT) at your option.
