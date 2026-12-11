# Shader Template Safety: What Fails at Compile Time, and Where

> **Scope:** the guarantees `wgsl-tmpl` gives a kernel author, stated as _which build step rejects which
> mistake_, and the two gaps that still let a wrong shader reach a device: `//!include … with` bindings checked
> only at runtime, and a per-crate shader test that validates zero kernels. Consumers: `flm-ops` (46 templates)
> and `gpu-compute` (31 templates).
>
> **Companion documents:** [`crates/wgsl-tmpl/SPEC.md`](../../crates/wgsl-tmpl/SPEC.md) is the language
> reference; [`gpu_and_streaming.md`](./gpu_and_streaming.md) §4.5 owns the `gpu-compute` test strategy.
>
> **Work queue:** Track **L75.A** in [`TODO.md`](../../TODO.md).

---

## 0. Where each mistake is caught (verified 2026-09-20)

| Mistake in a `.tmpl.wgsl` or its caller                                                          | Caught by                                                                                       | Stage                                                               |
| ------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| Missing required param                                                                           | `#[derive(TypedBuilder)] Params` — no `build()` until every field is set                        | **rustc** of the consumer                                           |
| Unknown param                                                                                    | no such builder method                                                                          | **rustc**                                                           |
| Wrong param type (`u32` vs `bool`)                                                               | builder field type                                                                              | **rustc**                                                           |
| Enum value outside `types:`                                                                      | generated Rust `enum` per `types:` entry                                                        | **rustc** (`ui/fail_enum_out_of_range.rs`)                          |
| Declared-but-unused param                                                                        | `validate_source` → `UnusedParam` (comment mentions no longer count)                            | **build.rs** of the consumer                                        |
| `//!unused:` naming an undeclared param                                                          | `UnusedOfUndeclared`                                                                            | **build.rs**                                                        |
| Two templates with the same stem                                                                 | typed `DuplicateStem { stem, first, second }`                                                   | **build.rs**                                                        |
| Include cycle                                                                                    | `IncludeCycle { chain }` (in-progress stack)                                                    | **build.rs**                                                        |
| `//!include … with` binding to an undeclared name, or of the wrong type / domain                 | `IncludeBindingMismatch` via `validate::KnownFragments` (landed 2026-09-20, L75.A.1)            | **build.rs**                                                        |
| Template renders to WGSL that `naga` rejects or mismatches `BindingSlot` / `PUSH_CONSTANT_BYTES` | `test_shader_matrix` (`PRODUCTION_CAPABILITIES` + `HostShaderReflection` layout check, L80.G.2) | **cargo test** (`30 × 35` in `gpu-compute`, `46 × 92` in `flm-ops`) |

All nine rows are exercised at compile/build time (`crates/wgsl-tmpl/tests/ui_tests.rs` and `crates/wgsl-tmpl/tests/template_tests/` with 6 trybuild `fail_*.rs` + pinned `.stderr`) and across every Cartesian specialization point in `test_shader_matrix.rs`.

### 0.1 Why `test_shader_matrix` replaced `test_shaders.rs`

The legacy `test_shaders.rs` skipped top-level kernels on `UnknownBinding` and validated with permissive `Capabilities::all()`. It has been deleted and replaced by `test_shader_matrix` (`L75.A.2` / `L80.G.2`) over `PRODUCTION_CAPABILITIES` (`IMMEDIATES | SUBGROUP | SUBGROUP_BARRIER | SHADER_FLOAT16`).

### 0.2 Track L80.G verification summary

`MissingTestMatrix`, `BindingSlot` + `PUSH_CONSTANT_BYTES` reflection constants, `CommentState::for_each_code_segment`, `ErrorKind::UnusedMarkerContradicted`, and `lint_shader_dir` (`VALIDATION_REACHABLE_COUNT = 52`) are all wired and verified (`docs/roadmap/TODO_archive_l78_l81.md` `L80.G.1`–`L80.G.4`).

## 1. F1 — include bindings at build time (landed 2026-09-20)

> Implemented as `crates/wgsl-tmpl/src/include_binding.rs` + `validate::KnownFragments`; the design below is
> retained as the specification the implementation is checked against.

`//!include "qgemv_core" with QUANT_GROUP_SIZE = GROUP, IS_MOE = true` currently type-checks only when the
template is rendered. Design:

- The build-time include resolver (`template.rs`) loads the fragment's frontmatter and checks every binding
  against the fragment's `params:` — name exists, literal type matches the declared type, enum literal is a
  member. Errors are the existing typed `UnknownBinding` / `BindingTypeMismatch` (no new variants; the check
  moves earlier).
- A binding to a _parent_ param (`= GROUP`) is checked against the parent's declared type; a parent param used
  only inside a binding counts as used (it already does at runtime).
- SPEC.md §"Includes" already claims this behaviour; the spec text stays, the implementation catches up.
- Acceptance: build-time include binding validation in `crates/wgsl-tmpl/tests/template_tests/errors.rs` and `crates/wgsl-tmpl/tests/ui/` (a consumer crate with a fragment + a template
  binding a misspelled param) fails at **build time** with the pinned `.stderr`; `cargo test -p wgsl-tmpl`
  green; `cargo check -p flm-ops` and `-p gpu-compute` still exit 0 with unchanged templates.

---

## 2. F2 — a shader test matrix that validates every kernel with production capabilities

### 2.1 Frontmatter

```yaml
# in every top-level kernel's frontmatter (fragments have none)
test-matrix:
  - { QUANT: Q4, GROUP: 32, HEAD_DIM: 128 }
  - { QUANT: Q8, GROUP: 64, HEAD_DIM: 256 }
```

`codegen` emits `pub const TEST_MATRIX: &[Params]` next to `Params` for each kernel. A kernel **without**
`test-matrix` is a build error (`MissingTestMatrix { stem }`) unless it declares zero params, in which case
the matrix is the single empty point. The matrix is typed: a row naming an unknown param or wrong type is a
rustc error, because it renders through the same `TypedBuilder`.

### 2.2 Host validation with the production capability set

```rust
// gpu-compute (no Vulkan feature needed)
pub const PRODUCTION_CAPABILITIES: naga::valid::Capabilities =
    Capabilities::IMMEDIATES | Capabilities::SUBGROUP | Capabilities::SUBGROUP_BARRIER | Capabilities::SHADER_FLOAT16;

pub fn validate_wgsl_host(source: &str) -> Result<naga::valid::ModuleInfo, ShaderValidationError>;
```

`reflect.rs` uses the same constant, so the test and the device cannot disagree. No `format!("enable f16")`
prefix: the template must emit its own `enable` directives (a kernel that needs f16 says so).

### 2.3 One loop test per consumer crate

```rust
// crates/flm-ops/tests/test_shader_matrix.rs  (same file, generated table, in gpu-compute)
for kernel in flm_ops::shaders::ALL_KERNELS {          // emitted by codegen
    for params in kernel.test_matrix {
        let wgsl = kernel.render(params)?;             // typed
        validate_wgsl_host(&wgsl)?;                    // production capabilities
        assert_bindings_match_reflection(kernel, &wgsl)?; // push-constant size, bind-group layout
    }
}
```

No `continue`, no skipped kernels: the test fails if `ALL_KERNELS.len()` differs from the number of
`.tmpl.wgsl` top-level files on disk (a kernel cannot be silently unregistered). Push-constant size mismatch —
the class of error seen in production (`the kernel declares 20 byte(s) but 16 byte(s) were provided`) — is
asserted against the Rust `#[repr(C)]` params struct here, on the host, before any device exists.

### 2.4 Acceptance

- `cargo test -p flm-ops --test test_shader_matrix` and `cargo test -p gpu-compute --test test_shader_matrix`
  each report `validated N kernels x M points`, with N equal to the on-disk count (46 / 31 today).
- Mutation check: introducing `let x: f16 = 1.0;` into a kernel without `enable f16;` makes the test red.
- The superseded `test_shaders.rs` in `crates/flm-ops/tests/` is deleted (AGENTS.md rule 23) — done, last present at `182454f4`.

---

## 3. Deliberately not done

- **Fragments-only include namespace at build time.** `gpu-compute/shaders/mandelbrot.tmpl.wgsl` includes the
  top-level `complex.tmpl.wgsl` through the documented runtime `Params::template().include()` escape hatch.
  Restricting build-time includes to `include/` would break a documented feature for no safety gain; the
  cycle detector and binding check cover the actual risks.
