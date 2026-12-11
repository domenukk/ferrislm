# wgsl-tmpl

Build-time and runtime preprocessing for `.tmpl.wgsl`, `.tmpl.wesl`, `.tmpl.metal`, and `.tmpl.glsl` shaders.

WGSL has no native preprocessor or module system, and WESL (WebGPU Extended Shading Language) provides link-time package `import` trees and boolean `@if` feature flags without static type specialization, numeric template expressions, or Rust layout reflection. `wgsl-tmpl` parses an `md-tmpl`-compatible frontmatter header declaring GPU type domains (`enum(f32, f16, struct Tile)`), symbolic unit enums (`enum(Fast, Quality)`), fixed `consts:`, typed `params:` (`u32`, `i32`, `f32`, `f16`, `bool`, enums, ranges), pipeline `overrides:`, and cross-template `<stem>.<Name>` references, validates every branch, `//!include` fragment, WESL `import` tree, and WESL `@if`/`@elif`/`@else` attribute, and lowers declarations to native `alias`, `const`, and `override` items.

See `SPEC.md` in this crate for the full grammar, type rules, WESL composition rules, and dialect lowering semantics.

## Build-script code generation

Call `wgsl_tmpl::build_support::embed_shader_dir("shaders", "shader")` (or `embed_shader_file("src/blit.tmpl.wesl", "blit")` for a single shader) from `build.rs` to validate templates at compile time and emit typed Rust modules into `OUT_DIR`:

```rust
# use std::path::PathBuf;
# struct Cleanup(PathBuf);
# impl Drop for Cleanup {
#     fn drop(&mut self) {
#         if self.0.exists()
#             && let Err(err) = std::fs::remove_dir_all(&self.0)
#         {
#             std::eprintln!("cleanup failed for {}: {err}", self.0.display());
#         }
#     }
# }
# let root = std::env::temp_dir().join(format!(
#     "wgsl_tmpl_readme_doctest_{}",
#     std::process::id()
# ));
# let _cleanup = Cleanup(root.clone());
# let shader_dir = root.join("shaders");
# let out_dir = root.join("out");
# std::fs::create_dir_all(&shader_dir)?;
# std::fs::create_dir_all(&out_dir)?;
let src = concat!(
    "/*! ---\n",
    "name: scale\n",
    "description: Scale elements in place\n",
    "types:\n",
    "  - Scalar = enum(f32, f16)\n",
    "params:\n",
    "  - WORKGROUP_SIZE = u32\n",
    "  - FAST = bool := true\n",
    "test-matrix:\n",
    "  - { Scalar: f32, WORKGROUP_SIZE: 64 }\n",
    "--- */\n",
    "alias Elem = Scalar;\n",
    "//!if FAST\n",
    "@compute @workgroup_size(WORKGROUP_SIZE) fn main() { var x: Elem; }\n",
    "//!else\n",
    "@compute @workgroup_size(WORKGROUP_SIZE) fn main() { var y: Elem; }\n",
    "//!endif\n",
);
std::fs::write(shader_dir.join("scale.tmpl.wgsl"), src)?;
let generated = wgsl_tmpl::build_support::embed_shader_dir_to(&shader_dir, "shader", &out_dir)?;
# assert!(generated.exists());
# Ok::<(), Box<dyn std::error::Error>>(())
```

Each generated `shader::<stem>` module contains:

- `Params`, a typestate `ParamsBuilder` (`Params::builder()...build()`), `Params::{is_valid, validate}`, optional `EmbedConfig::with_param_derives` (e.g. `serde::Serialize`/`Deserialize` across `Params`, `Overrides`, and generated enums), `pub const <CONST>` exports for frontmatter `consts:` (supporting checked arithmetic/boolean constant expressions), `pub mod bounds` (`<NAME>_MIN`/`_MAX` for ranged `params:` and `overrides:`), live hot-reload (`Template::from_file`, `ReloadCache`, `Params::{validate_template, expand_reloaded, expand_file, expand_into, expand_for_into}`), and strongly-typed `Overrides` + `pub mod override_ids` (supporting symbolic/integer `enum(...)` domains and numeric ranges, with `is_valid()`, `validate()`, `try_to_wgpu_constants()`, and `try_to_id_values()`).
- Shared complex types and `md-tmpl`-compatible enums across templates and Rust: reusable `types: - Mode = enum(Normal, Multiply)` and inline `params: - MODE = enum(A, B)` symbolic unit enums (`#[repr(u32)]`, `ALL`, `VARIANT_NAMES`, `as_str()`, `get()`, `Display`, `FromStr`, `TryFrom<u32>`), `#[repr(C)]` struct mirrors (including `PaddedVec3<T>` / `PaddedVec3F16` for `array<vec3<T>, N>`, `WGSL_SIZE`/`WGSL_ALIGN`/`assert_host_layout::<T>()`, optional `EmbedConfig::with_struct_derives`, and outer-module hoisting of shared/fragment structs and enums), user-defined `struct` type parameters (`types: - Payload = enum(vec4<f32>, struct Item)`), and cross-template `<stem>.<Name>` domain and constant inheritance.
- Hardware capability inspection and explicit fallbacks: `POINT_REQUIRED_FEATURES`, `HAS_PORTABLE_FALLBACK`, frontmatter `fallback: required`, `select_best_supported(available, dialect)`, `Params::select_from`, `verify_fallback_tiers(DeviceFeatures::STANDARD_WGSL_TIERS)`, and `WESL_FEATURES` + `pub enum WeslFeature` (`WeslFeature::matrix()`).
- Cross-directory and cross-crate reuse (`EmbedConfig::with_include_dir`, `with_library` / `FragmentLibrary`, `with_wesl_out_dir`, `export_wesl_package_dir`), `BINDINGS`, `pub mod bindings`, `pub mod binding_slots`, `WESL_IMPORTS`, `PUSH_CONSTANT_BYTES`, `ENTRY_POINTS`, and `pub enum EntryPoint` (`ALL`, `as_str()`, `stage()`).
- Pre-compiled IR and multi-tier caching: `CompiledTemplate` / `BoundTemplate` (zero-copy coalesced static spans, pre-typed constant-folded conditions, automatic `'static` source memoization, single-buffer `expand_into` with error rollback, and `Template::source_hash()`), mtime + content-hash LRU `ReloadCache`, parallel build-time `.wgsl_tmpl_cache`, incremental multi-stage `prebake_spirv_module`, bounded `Arc<str>` `ExpansionCache` (`Params::expand_cached`), and two-tier memory + atomic checksummed disk `CompiledShaderCache` (`CompiledShaderKey`, `source_fingerprint_128`).

Shared fragments under `shaders/include/` are collected into `shader::FRAGMENTS` and registered automatically by `Params::template()`. Required `enable f16;`, `enable subgroups;`, and `requires ...;` directives are emitted only when the expanded shader uses those extensions. Optional `test-defaults:` frontmatter entries supply fallback values used solely when expanding `test-matrix:` rows.

## Runtime `Template` API and dialects

`Template::expand_for(dialect)` supports five lowering dialects:

- `TargetDialect::Vulkan`: rewrites `var<push_constant>` to `var<immediate>`.
- `TargetDialect::WebGpu`: rewrites `var<push_constant>` / `var<immediate>` to `@group(G) @binding(B) var<uniform>` (default `@group(1) @binding(0)`).
- `TargetDialect::Wesl`: lowers `var<push_constant>` / `var<immediate>` to `@group(G) @binding(B) var<uniform>` and hoists all module-scope WESL `import` statements and global directives (`enable`, `requires`, `diagnostic`) from root and `//!include` fragments into canonical WESL `TranslationUnit` order (`ImportStatement* GlobalDirective* GlobalDeclaration*`).
- `TargetDialect::Msl`: lowers `types:` to `using Name = <msl_type>;` and `params:` to `constant <msl_type> NAME = <literal>;`.
- `TargetDialect::Glsl`: lowers `types:` to `#define Name <glsl_type>` and `params:` to `const <glsl_type> NAME = <literal>;`.

Use `Template::key()` (`TemplateKey`) to key in-process shader compilation caches without expanding the template.

```rust
use wgsl_tmpl::{Template, WgslType};

let shader_src = r#"/*! ---
name: example
description: test
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - FAST = bool := true
--- */
alias T = Scalar;
//!if FAST
const N: u32 = WORKGROUP_SIZE;
//!endif
"#;

let expanded = Template::new(shader_src)
    .define_type("Scalar", WgslType::F32)
    .define_u32("WORKGROUP_SIZE", 64)
    .expand()?;

assert!(expanded.contains("alias Scalar = f32;"));
assert!(expanded.contains("const WORKGROUP_SIZE: u32 = 64u;"));
# Ok::<(), wgsl_tmpl::Error>(())
```

## Directives

| Directive                                                              | Purpose                                                                                                                                                                                                          |
| :--------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `//!if COND`, `//!elif COND`, `//!else`, `//!endif`                    | Conditional inclusion over boolean, arithmetic, and inline `match PARAM case A \| B` expressions (`!`, `+`, `-`, `*`, `/`, `%`, `==`, `!=`, `<`, `>`, `<=`, `>=`, `&&`, `\|\|`, `()`).                           |
| `//!match Param`, `//!case a \| b [&& COND]`, `//!else`, `//!endmatch` | Exhaustive dispatch (plus single-arm `//!match Param case a [\| b] [&& COND]`) over a `types:` domain, symbolic `enum(A, B)`, or `u32`/`i32 enum(...)`; guarded arms require an unguarded fallback or `//!else`. |
| `//!include "fragment" [with K = V, ...]`                              | Splice a registered fragment at module scope with explicit parameter bindings.                                                                                                                                   |
| `//!assert COND : "message {{PARAM}}"`                                 | Fail specialization if `COND` evaluates to `false` on an active specialization point.                                                                                                                            |
| `//!panic "message {{PARAM}}"`                                         | Fail expansion on an unsupported parameter combination.                                                                                                                                                          |

## Coming from `md-tmpl`

Both `wgsl-tmpl` and `md-tmpl` build on the shared zero-dependency `#![no_std]` crate `tmpl-core` (FNV-1a hashing, Damerau-Levenshtein suggestions, identifier/keyword hygiene, YAML comment stripping, range/enum domain constraints, and bounded finite-domain reachability).

| Concept                  | `md-tmpl`                                                                                                                                           | `wgsl-tmpl`                                                                                                                                       |
| :----------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------ |
| Frontmatter & comments   | `--- ... ---`, `# comment`                                                                                                                          | `/*! --- ... --- */`, `# comment` (valid shader comment)                                                                                          |
| Declarations & constants | `types:`, `consts:`, `params:`, `- name = T := default`                                                                                             | Same sections & `- NAME = T := DEFAULT` (`PascalCase` types, `SCREAMING_SNAKE_CASE` consts/params)                                                |
| Symbolic & GPU enums     | `- Mode = enum(Fast, Quality)`                                                                                                                      | Same (`Mode = enum(Fast, Quality)`), plus GPU type aliases (`Scalar = enum(f32, f16, struct Tile)`) and `u32 enum(16, 32)`                        |
| Cross-file reuse         | `imports:` + `stem.Name`, `{% include "f" with k = v %}`                                                                                            | Auto-discovered `stem.Name` (no `imports:` list needed) + `//!include "f" with K = V`                                                             |
| Control flow             | `{% if match m case Fast && !flag %}`, `{% case A && g %}`, `{% match m case A %}`                                                                  | `//!if match M case Fast && !FLAG`, `//!case A && G`, `//!match M case A ... //!endmatch`                                                         |
| Parameter reference      | `{{ param }}` text interpolation                                                                                                                    | Direct shader identifier `PARAM` (lowered to typed `const` / `alias` / `override`; `{{PARAM}}` in `//!panic`/`//!assert`)                         |
| Rust API, perf & reload  | `CompiledTemplate`, `TemplateCache`, `source_hash`, `Params::builder()`, `ALL`/`VARIANT_NAMES`/`as_str`/`FromStr`, `render_reloaded`, `render_into` | `CompiledTemplate`, `ReloadCache`, `source_hash`, `Params::builder()`, same enum traits + `get()`, `expand_reloaded`/`expand_file`, `expand_into` |

## License

Licensed under either of [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0) or [MIT license](https://opensource.org/licenses/MIT) at your option.
