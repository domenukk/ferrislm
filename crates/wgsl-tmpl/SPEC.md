# `wgsl-tmpl` Language Specification

Version 2. This document describes the language as implemented; every rule here is
traceable to a module under [`src/`](src/). There is no backwards compatibility with v1 —
[§11](#11-removed-in-v2) lists what was removed and why.

## Table of Contents

1. [Design goals](#1-design-goals)
2. [Frontmatter grammar](#2-frontmatter-grammar)
3. [Declarations and the casing contract](#3-declarations-and-the-casing-contract)
4. [Directive reference](#4-directive-reference)
5. [Lowering](#5-lowering)
6. [Includes](#6-includes)
7. [Unused declarations](#7-unused-declarations)
8. [Error catalogue](#8-error-catalogue)
9. [Build-time validation, typed codegen, and runtime expansion](#9-build-time-validation-typed-codegen-and-runtime-expansion)
10. [Divergences from `md-tmpl`](#10-divergences-from-md-tmpl)
11. [Removed in v2](#11-removed-in-v2)

---

## 1. Design goals

WGSL has no preprocessor and no module system. A pipeline that must exist in several
shapes — `f16` and `f32`, subgroup and portable, with and without a mask buffer — is
therefore usually built by pasting strings together, and every mistake in that pasting
surfaces as a parse error in generated source that nobody wrote.

`wgsl-tmpl` replaces the pasting with a declaration. A template states, up front, exactly
which knobs it has and what each one's type is. From that declaration the build-script
generator emits a typed `Params` struct per template (mirroring `md-tmpl`), so all four
ways a caller or template author can get a parameter wrong are caught at **compile time**
(`cargo build`) — and the untyped [`Template`] escape hatch catches the same four mistakes
at [`expand()`](src/template.rs):

| Mistake                                                                                | Caught at compile time (`Params`)                                                                  | Untyped `Template::expand()` fallback                                                                                                                                                                              |
| :------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Unpassed** — a required parameter was never bound                                    | `rustc` (`ParamsBuilder` typestate: `.build()` is absent until every required field is set)        | [`MissingBinding`](#8-error-catalogue)                                                                                                                                                                             |
| **Unknown** — a bound name is not declared                                             | `rustc` (no such builder method or field on `Params`)                                              | [`UnknownBinding`](#8-error-catalogue)                                                                                                                                                                             |
| **Wrong type** — the bound value is of the wrong kind/type, or outside a closed domain | `rustc` (`u32`/`i32`/`f32`/`f16`/`bool` fields and a generated `enum` per `types:` / `enum` param) | [`BindingKindMismatch`](#8-error-catalogue), [`ValueTypeMismatch`](#8-error-catalogue), [`TypeNotInDomain`](#8-error-catalogue), [`ValueNotInDomain`](#8-error-catalogue), [`ValueOutOfRange`](#8-error-catalogue) |
| **Unused** — a declared parameter the body never mentions                              | `build.rs` (`validate_source` during `embed_shader_dir`)                                           | [`UnusedParam`](#8-error-catalogue)                                                                                                                                                                                |

Two of these — unknown and unused — are what a string-substitution engine structurally
cannot catch. A misspelled key simply substitutes nothing; a dead parameter simply never
appears. Declaring the parameter set makes both a hard error, and generating `Params` from
those declarations moves every binding check into `rustc`.

### Why declarations lower to `const`, not `override`

A `params:` entry becomes a module-scope `const`:

```wgsl
const WORKGROUP_SIZE: u32 = 256u;
```

WGSL also has `override` — a pipeline-overridable constant — and at first glance that
looks like the natural home for a tunable. It is not, for two reasons.

**Constant folding.** An `override` has no value until pipeline creation, which is after
the point where the shader compiler expands the module. In W3C WGSL, `@workgroup_size(WORKGROUP_SIZE)`
and `var<workgroup> scratch: array<f32, WORKGROUP_SIZE>;` are permitted with `override`
expressions, **but** fixed-size arrays in `private` / `function` / `struct` / `uniform` /
`storage` address spaces require `const`-expressions, and `for (var s = WORKGROUP_SIZE / 2u; ...)`
cannot be folded or statically unrolled against an `override`. Likewise, `override` values
cannot participate in conditional dead-code pruning (`//!if` / `//!match`). A `const` is folded,
propagated, and unrolled across every address space, which is the point of specialising a kernel.

**Reach.** `override` only holds scalars and booleans. There is no `override` for a type,
so a shader generic over its element scalar has nowhere to put that genericity. A
`types:` entry lowers to an `alias`, which is a real WGSL item, so the body writes
`array<Scalar>` and `naga` type-checks it.

Because both declaration kinds become genuine WGSL items, the body refers to them as
ordinary identifiers. There is no textual substitution anywhere in this language —
see [§4.4](#44-panic-and-assert) for the diagnostic-only exception, which never reaches WGSL.

---

## 2. Frontmatter grammar

Every template opens with a frontmatter block. It is written as a WGSL block comment, so
an unexpanded template is still a syntactically valid WGSL file.

```text
template      = frontmatter body ;
frontmatter   = "/*! ---" NEWLINE { entry } "--- */" NEWLINE ;

entry         = comment | metadata | section | test_defaults | test_matrix ;
comment       = WS "#" TEXT_WITHOUT_BLOCK_CLOSE NEWLINE ;
metadata      = ( "name" | "description" | "webgpu-push-slot" | "fallback" ) ":" WS value NEWLINE ;
section       = "types:" NEWLINE { type_item }
              | "consts:" NEWLINE { const_item }
              | ( "params" | "overrides" ) ":" NEWLINE { item }
              | "requires:" NEWLINE { require_item } ;
test_defaults = "test-defaults:" NEWLINE { test_default } ;
test_matrix   = "test-matrix:" NEWLINE { matrix_row } ;

type_item     = WS "-" WS PASCAL_NAME WS "=" WS domain [ WS ":=" WS default ] NEWLINE
              | WS "-" WS PASCAL_NAME WS "=" WS sym_enum_def NEWLINE ;
const_item    = WS "-" WS NAME WS "=" WS ( symbolic_enum | constrained_scalar ) WS ":=" WS default NEWLINE ;
item          = WS "-" WS [ "@id(" UINT ")" WS ] NAME WS "=" WS ( symbolic_enum | constrained_scalar ) [ WS ":=" WS default ] NEWLINE ;
require_item  = WS "-" WS ( "fn" | "struct" | "alias" | "const" | "var" ) WS NAME [ ":" WS var_kind ] NEWLINE ;
test_default  = WS "-" WS NAME WS ( ":=" | "=" | ":" ) WS binding_val NEWLINE ;
matrix_row    = WS "-" WS "{" [ binding { "," WS binding } ] "}" NEWLINE ;
binding       = NAME ":" WS binding_val ;
binding_val   = LITERAL | builtin_type | [ "struct" WS ] NAME | PASCAL_NAME | DOTTED_NAME | const_expr ;
const_expr    = /* checked +, -, *, /, %, unary -, (), ||, &&, !, ==, !=, <, <=, >, >= over LITERAL, consts:, DOTTED_NAME */ ;
domain        = "enum(" variant { "," WS variant } ")" | DOTTED_NAME ;
sym_enum_def  = "enum(" PASCAL_NAME { "," WS PASCAL_NAME } ")" | DOTTED_NAME ;
symbolic_enum = sym_enum_def | PASCAL_NAME ;
DOTTED_NAME   = [ PATH "/" ] NAME "." NAME ;
variant       = builtin_type | "struct" WS NAME ;
builtin_type  = "f32" | "f16" | "bf16" | "bfloat" | "i32" | "u32" | "bool"
              | "vec2<f32>" .. "vec4<f32>" | "vec2<f16>" .. "vec4<f16>"
              | "vec2<bf16>" .. "vec4<bf16>" | "vec2<bfloat>" .. "vec4<bfloat>"
              | "vec2<i32>" .. "vec4<i32>" | "vec2<u32>" .. "vec4<u32>"
              | "mat2x2<f32>" .. "mat4x4<f32>" | "mat2x2<f16>" .. "mat4x4<f16>" ;
constrained_scalar = scalar | DOTTED_NAME
              | ( "u32" | "i32" ) WS "enum(" LITERAL { "," WS LITERAL } ")"
              | ( "u32" | "i32" | "f32" | "f16" ) "(" LITERAL ( "..=" | ".." ) LITERAL ")" ;
scalar        = "u32" | "i32" | "f32" | "f16" | "bool" ;

value         = TEXT | '"' TEXT '"' | "'" TEXT "'" ;
default       = binding_val ;
```

Full-line `# ...` and whitespace-preceded trailing ` # ...` YAML comments are ignored anywhere inside
the frontmatter (preserving `#` inside `'...'` and `"..."`; `*/` inside a `#` comment is rejected so
raw shader parsers never close `/*! ... */` early). The opening line must be exactly `/*! ---` and
the closing line `--- */` ([`MissingHeader`](#8-error-catalogue) /
[`UnterminatedHeader`](#8-error-catalogue)). Any key other than the eleven above (`name`,
`description`, `webgpu-push-slot`, `fallback`, `types`, `consts`, `params`, `overrides`, `requires`,
`test-defaults`, `test-matrix`) is [`UnknownSection`](#8-error-catalogue). Every top-level kernel
declaring caller-bound `types:` or `params:` must include at least one `test-matrix:` row
([`MissingTestMatrix`](#8-error-catalogue)); kernels declaring only `consts:` or `overrides:` need no
`test-matrix:`. `test-defaults:` supplies defaults used solely when expanding `test-matrix:` rows.
`webgpu-push-slot: @group(G) @binding(B)` overrides the default `@group(1) @binding(0)` uniform
slot for WebGPU/WESL push-constant lowering. `fallback: required` (or `optional`) requires at
least one `test-matrix:` point to run on `DeviceFeatures::WEBGPU_BASELINE` without optional GPU
extensions (exempting `PushConstants` on `.tmpl.metal` / `.tmpl.glsl`;
[`MissingPortableFallback`](#8-error-catalogue)). `overrides:` declares pipeline
specialization constants (`@id(N) override` / `[[function_constant(N)]]` / `layout(constant_id = N)`)
accepting scalars, symbolic/integer `enum(...)` domains, and numeric ranges; `const_expr` initializers in
`consts:`, `params:`, `overrides:`, `test-defaults:`, and `test-matrix:` use checked integer math
(overflow, unsigned negation, and division/modulo by zero are `InvalidHeaderSyntax`) and finite/`±65504.0`
float bounds; `requires:` declares typed `fn`/`struct`/`alias`/`const`/`var[: <kind>]` contracts.

`name:` and `description:` are mandatory and non-empty ([`MissingMetadata`](#8-error-catalogue)); for a file
validated through [§9](#9-build-time-validation-typed-codegen-and-runtime-expansion), `name:` must equal the
file stem ([`NameMismatch`](#8-error-catalogue)).

### File naming

A shader template is named `<stem>.tmpl.wgsl` (portable WGSL lowered for `Vulkan`, `WebGpu`,
or `Wesl`), `<stem>.tmpl.wesl` (WebGPU Extended Shading Language lowered for `Wesl` by
default), `<stem>.tmpl.metal` (Metal Shading Language lowered for `Msl`), or
`<stem>.tmpl.glsl` (GLSL 460 lowered for `Glsl`). Bare `<stem>.wgsl`, `<stem>.wesl`,
`<stem>.metal`, and `<stem>.glsl` files are rejected with [`NotATemplate`](#8-error-catalogue),
and so is an `//!include` target that names one.

This rule exists because shader trees are swept by extension. Every other rule in this
document is enforced by `validate_source`, and `validate_source` only ever sees the files
a sweep decided were shaders. If a second extension were tolerated, the choice of
filename would decide whether the rest of the specification applied — and the failure
mode is silence, since a skipped file produces no diagnostic at all. Requiring `.tmpl.<ext>`
means one answer to "is this a shader?", so the question cannot be answered wrongly.

Non-shader files in a shader tree are ignored, as they must be; `README.md` next to a
kernel is not a shader by any reading. It is specifically `.wgsl`, `.wesl`, `.metal`, and
`.glsl` — shaders by extension, but not templates — that are mistakes rather than unrelated
files.

### Worked example

```wgsl
/*! ---
name: argmax
description: "Greedy token selection, with an optional mask buffer"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - WITH_MASK = bool := false
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 256, WITH_MASK: false }
  - { Scalar: f16, WORKGROUP_SIZE: 128, WITH_MASK: true }
--- */

@group(0) @binding(0) var<storage, read> logits: array<Scalar>;
//!if WITH_MASK
@group(0) @binding(1) var<storage, read> mask: array<u32>;
//!endif

var<workgroup> scratch: array<Scalar, WORKGROUP_SIZE>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn argmax_kernel(@builtin(local_invocation_id) lid: vec3<u32>) {
    // ...
}
```

Bound from Rust through the generated `shader::argmax::Params` type:

```rust,ignore
let wgsl = shader::argmax::Params::builder()
    .scalar(shader::argmax::Scalar::F16)
    .workgroup_size(256)
    .with_mask(true)
    .build()
    .expand()?;
```

`Scalar` and `WORKGROUP_SIZE` have no `:=`, so their builder setters are required before
`.build()` is callable. `WITH_MASK` has `:= false`, so `.with_mask(...)` is optional and
defaults to `false`. Because `Params` is `Copy` with `pub` fields, callers that compile
several pipeline variants from a shared base can also use Rust struct update syntax
(`shader::argmax::Params { with_mask: true, ..base }.expand()?`).

---

## 3. Declarations and the casing contract

There are four frontmatter declaration sections (`types:`, `consts:`, `params:`, and pipeline
`overrides:`). In the template, each uses the casing of the shader item it lowers to; caller-bound
`types:` and `params:` lower to `snake_case` fields on `Params`, `consts:` emits module-level
`pub const` items, and `overrides:` emits typed `Overrides` + `OVERRIDES: &[OverrideSpec]`.

| Section      | Declares                                                     | Lowers to (WGSL/WESL)          | Lowers to (Rust)                      | Casing                 | Example                                                      |
| :----------- | :----------------------------------------------------------- | :----------------------------- | :------------------------------------ | :--------------------- | :----------------------------------------------------------- |
| `types:`     | a GPU type parameter or reusable symbolic unit `enum(...)`   | `alias` / `const <E>_<V>: u32` | `pub enum` (+ `Params` field)         | `PascalCase`           | `alias Scalar = f16;` / `BlendMode = enum(Normal, Multiply)` |
| `consts:`    | an immutable author-fixed constant (`:=` required)           | `const`                        | `pub const NAME: T` (not on `Params`) | `SCREAMING_SNAKE_CASE` | `const MAX_TAPS: u32 = 4u;` / `pub const MAX_TAPS: u32 = 4;` |
| `params:`    | a caller-bound scalar, range, integer-enum, or symbolic-enum | `const`                        | `Params` field (+ `pub enum`)         | `SCREAMING_SNAKE_CASE` | `const BLEND: u32 = 1u;` / `params.blend: BlendMode`         |
| `overrides:` | a pipeline-overridable specialization constant               | `@id(N) override`              | `Overrides` + `OVERRIDES`             | `SCREAMING_SNAKE_CASE` | `@id(0) override FAST_PATH: bool = true;`                    |

Explicit `@id(N)` attributes are constrained to W3C WGSL §11.2's `0..=65535` (`u16::MAX`) range
and claimed in a first pass; entries omitting `@id(N)` then receive the lowest unused ID starting
at `0` (rejecting duplicates or out-of-range IDs with [`InvalidHeaderSyntax`](#8-error-catalogue),
and rejecting cross-include `@id(N)` collisions with [`ConflictingDeclaration`](#8-error-catalogue)),
so every lowered `override` carries a unique explicit `@id(N)` matching its `OverrideSpec::id`.

The casing is not decoration; it is checked. A `params:` entry named `WorkgroupSize` is
[`InvalidCasing`](#8-error-catalogue), and so is a `types:` entry named `SCALAR`. The rule
is inherited from `md-tmpl`, which requires `snake_case` params because they become Rust
struct fields — here the shader-side name matches WGSL's own `PascalCase` type / `SCREAMING_SNAKE_CASE`
constant conventions, and `Case::to_snake_case` lowers both to the Rust struct field name.

Casing is also what makes `with K = V` unambiguous ([§6](#6-includes)): a `PascalCase`
name can never be mistaken for a numeric literal, and a `SCREAMING_SNAKE` name can never
be mistaken for a WGSL type.

### Type parameters

```text
- Scalar = enum(f32, f16)
- Accumulator = enum(f32)
- InputPixel = enum(vec4<f32>, vec4<f16>) := vec4<f32>
- OutputPixel = enum(vec4<f32>, vec4<f16>) := InputPixel
- SharedScalar = common.Scalar
```

The domain is spelled `enum(...)` or a dotted cross-template/fragment reference `<stem>.<TypeParam>`
(such as `common.Scalar`), importing the declared variant list from a known template or
fragment (any `:= default` is still specified locally on the importing declaration). When
spelled `enum(...)`, it must be non-empty ([`EmptyTypeDomain`](#8-error-catalogue)) and every
variant must be a supported scalar, vector, or matrix type (`f32`, `f16`, `bf16`, `i32`, `u32`,
`bool`, `vec2<T>`..`vec4<T>` over `f32`/`f16`/`bf16`/`i32`/`u32`, or `mat2x2<T>`..`mat4x4<T>`
over `f32`/`f16`; `bf16`/`vecN<bf16>` target `Msl` `bfloat` and `Glsl` `bfloat16_t`), **or** a
user-defined `struct <Ident>` declared or imported in the module (`TypeBinding::Struct`, lowered
to `alias Name = <Ident>;` and exhaustively matched via `//!case <Ident>` or
`//!case struct <Ident>`; self-aliases and colliding PascalCase Rust enum variants fail with
[`InvalidHeaderSyntax`](#8-error-catalogue); undeclared/reserved types fail with
[`UnknownDomainType`](#8-error-catalogue)). `params:` also supports `<stem>.<PARAM>` domain/range
inheritance (e.g. `- MODE = common.MODE := 0`).
Binding `f16` or any `vecN<f16>` / `matCxR<f16>` variant automatically synthesizes `enable f16;`
at the top of an expanded WGSL/WESL module. A default, if present, must either be one of the
variants or the name of an earlier declared type parameter whose default is in the domain.

Binding a type outside the domain is [`TypeNotInDomain`](#8-error-catalogue). The domain
is also what makes `//!match` exhaustiveness meaningful — see [§4.2](#42-match-case-else-endmatch).

### Value parameters, symbolic enums, and `consts:`

```text
types:
  - BlendMode = enum(Normal, Multiply, Screen)
consts:
  - MAX_TAPS = u32 := 4
  - LUMA_R = f32 := common.LUMA_R
params:
  - BLEND = BlendMode := Normal
  - FILTER = enum(Nearest, Linear) := Linear
  - WORKGROUP_SIZE = u32 := MAX_TAPS
  - HALF_EPS = f16 := 0.5
  - TILE = u32 enum(16, 32, 64) := 32
  - THREADS = u32(1..=256) := 64
  - WITH_MASK = bool := false
```

`params:` and `consts:` accept `u32`, `i32`, `f32`, `f16`, `bool`, numeric `u32`/`i32 enum(...)`,
numeric `(min..max)` / `(min..=max)` ranges, named or inline `md-tmpl`-style symbolic unit enums
(`enum(VariantA, VariantB)`, a local `types:` `SymbolicEnum`, or `<stem>.<Enum>`), and
`<stem>.<PARAM|CONST>` type/domain inheritance (otherwise [`UnknownParamType`](#8-error-catalogue)).
Symbolic enums require unique non-reserved `PascalCase` variants, emit sequential `0u..N`
`const <ENUM_OR_PARAM>_<VARIANT>: u32` constants plus `const <NAME>: u32 = <idx>u;` (rejecting name
collisions at parse time), bind via `Template::define_enum` or typed `#[repr(u32)]` Rust enums,
interpolate variant names in `//!panic`, and forward across `//!include ... with K = V` by variant
name rather than raw index. `consts:` requires `:= VALUE`, cannot be overridden by callers or
`test-matrix:`, emits `pub const NAME: T` in Rust, and may be referenced locally (`:= MAX_TAPS`) or
across templates (`:= stem.CONST`) in both `consts:` and `params:` defaults.

### Reserved names and duplicates

A declaration may not use a WGSL or WESL reserved word (`alias`, `as`, `import`, `meta`,
`package`, `private`, `public`, `self`, `super`, etc.), checked case-insensitively, so
neither `Array` nor `ARRAY` nor `array` nor `Package` gets through
([`ReservedName`](#8-error-catalogue)). Names are unique across _all_ declaration sections
(`types:`, `consts:`, `params:`, and `overrides:`), not per-section
([`DuplicateDeclaration`](#8-error-catalogue)), because they lower into the same flat
WGSL/WESL module scope.

For the same reason the body may not redeclare a name the frontmatter owns: a
`const WORKGROUP_SIZE: u32 = 64u;` (including attributed or WESL `public`/`private`
declarations) in the body of a template that declares `WORKGROUP_SIZE` is
[`RedeclaredParam`](#8-error-catalogue), not a silent shadow.

---

## 4. Directive reference

A directive is a WGSL line comment beginning `//!`. Directives inside an open multiline
`/* ... */` block comment are treated as prose and skipped. The comment form is deliberate: an
unexpanded template still parses as WGSL or WESL, so an editor highlights it and a stray copy
of one does not produce a syntax error. Each of the ten directives (`if`, `elif`, `else`,
`endif`, `match`, `case`, `endmatch`, `include`, `panic`, `assert`) has exactly one
spelling; a near-miss is [`UnknownDirective`](#8-error-catalogue) rather than a silently
ignored line.

### 4.1 `//!if`, `//!elif`, `//!else`, `//!endif`

```wgsl
//!if SUBGROUP
fn lane_reduce_sum(value: Scalar, lane_id: u32) -> Scalar {
    return subgroupAdd(value);
}
//!else
var<workgroup> scratch: array<Scalar, WORKGROUP_SIZE>;
fn lane_reduce_sum(value: Scalar, tid: u32) -> Scalar {
    // ... portable fallback
}
//!endif
```

The condition is `md-tmpl`'s boolean expression grammar over the unit's `params:`, `consts:`,
and (via inline `match X case A | B`) `types:` and `enum(...)` declarations:

```text
or             := and ( "||" and )*
and            := comparison ( "&&" comparison )*
comparison     := additive [ ( "==" | "!=" | "<" | ">" | "<=" | ">=" ) additive ]
additive       := multiplicative ( ( "+" | "-" ) multiplicative )*
multiplicative := unary ( ( "*" | "/" | "%" ) unary )*
unary          := "!" unary | primary
primary        := "(" or ")" | "match" NAME "case" VARIANT ( "|" VARIANT )* | NAME | LITERAL
LITERAL        := "true" | "false"
                | -?0[xX][0-9a-fA-F]+
                | -?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?
```

```wgsl
//!if !WITH_MASK
//!elif SUBGROUP && WORKGROUP_SIZE >= 64
//!elif (WORKGROUP_SIZE == 32 || WORKGROUP_SIZE == 128) && ROPE_THETA != 10000.0
//!assert TILE_K % SUBGROUP_SIZE == 0 && EPS <= 1e-6 && MASK == 0x10 : "TILE_K ({{TILE_K}}) must divide SUBGROUP_SIZE ({{SUBGROUP_SIZE}})"
```

#### Operator precedence

From highest to lowest:

| Precedence  | Operator(s)                      | Description    |
| :---------- | :------------------------------- | :------------- |
| 1 (highest) | `!`                              | Unary negation |
| 2           | `*`, `/`, `%`                    | Multiplicative |
| 3           | `+`, `-`                         | Additive       |
| 4           | `==`, `!=`, `<`, `>`, `<=`, `>=` | Comparisons    |
| 5           | `&&`                             | Logical AND    |
| 6 (lowest)  | `\|\|`                           | Logical OR     |

Comparisons do not chain: `A < B < C` is [`ConditionSyntax`](#8-error-catalogue)
(`ChainedComparison`), not a `bool` compared with `C`; write `(A < B) == C` if that is meant.
Integer arithmetic (`+`, `-`, `*`) uses 32-bit wrapping semantics matching WGSL concrete `u32`/`i32`
arithmetic; division or modulo by zero is [`DivisionByZero`](#8-error-catalogue). Conditional branches
(`//!if`, `//!elif`, `//!else`) that are statically unsatisfiable over the finite closed domains
of their referenced parameters (`bool`, `enum(...)`, integer ranges of cardinality `<= 256`, up to
a total Cartesian product of `4,096` states) are rejected at validation time with
[`UnreachableBranch`](#8-error-catalogue). Pipeline `overrides:` declarations cannot appear in
conditions or `//!assert` ([`OverrideInCondition`](#8-error-catalogue)).

#### Truthiness

A bare operand is evaluated for truthiness by `md-tmpl`'s rule:

| Type in `//!if X`             | Allowed? | Truthiness                                                                                              |
| :---------------------------- | :------- | :------------------------------------------------------------------------------------------------------ |
| `bool`                        | ✅       | The value itself.                                                                                       |
| `u32` / `i32` / `f32` / `f16` | ✅       | Non-zero is `true`; `0` / `0.0` is `false`.                                                             |
| `types:` or symbolic `enum`   | ❌       | [`TypeParamInCondition`](#8-error-catalogue) — match with `//!if match X case Variant` or `//!match X`. |
| a literal on its own          | ❌       | [`ConstantCondition`](#8-error-catalogue) — `//!if 1`, `!0`, `1 == 1` test nothing; see below.          |

Every value operand must be declared under `params:` or `consts:`
([`UndeclaredConditionParam`](#8-error-catalogue)); inline `match X case A | B` tests any `types:`,
symbolic `enum(...)`, or integer `enum(...)` declaration as a `bool`. Prefer an explicit comparison
(`WORKGROUP_SIZE > 0`) over bare numeric truthiness where intent is not obvious.

#### Comparison typing

Operands of one comparison must have one type. Two parameters compare only if they are
declared with the same type ([`ConditionTypeMismatch`](#8-error-catalogue)). A **literal
has no type of its own**: it takes the type of the operand it is compared against, and
must be readable as that type, so `WORKGROUP_SIZE == -1`, `WORKGROUP_SIZE == 1.5`, and
`WITH_MASK == 1` are each [`ConditionLiteralMismatch`](#8-error-catalogue) rather than a
comparison that is silently always false. `<`, `>`, `<=`, `>=` need numeric operands
([`BoolOrdering`](#8-error-catalogue)); `==` and `!=` accept `bool` as well. `!x`,
`a && b`, `a || b`, and a parenthesized comparison are `bool` operands.

The whole condition is type-checked at build time, before any argument exists: validation
evaluates it with every parameter bound to its type's zero, which is exact because no
condition error depends on a value ([§9.1](#91-static-template-validation-validate_source)).
Both operands of `&&` and `||` are always statically type-checked (so a value can never hide a
typo on the other side), while runtime evaluation short-circuits `&&` and `||` so guarded divisors
such as `DENOM != 0 && TOTAL / DENOM >= 4` succeed cleanly when `DENOM == 0`.

Structural mistakes each have their own error: [`DanglingElse`](#8-error-catalogue),
[`DanglingElif`](#8-error-catalogue), [`DanglingEndif`](#8-error-catalogue),
[`RepeatedElse`](#8-error-catalogue), [`ElifAfterElse`](#8-error-catalogue), and
[`UnterminatedConditional`](#8-error-catalogue) at end of file.

At most one arm of a chain is emitted: the first whose condition holds, or the `//!else`
if none did.

### 4.2 `//!match`, `//!case`, `//!else`, `//!endmatch`

```wgsl
//!match Scalar
//!case f16
const EPSILON: Scalar = 1.0h;
//!case f32
const EPSILON: Scalar = 1e-6;
//!endmatch
```

The subject must be a `types:` parameter, a symbolic unit `enum(...)`, or a closed-domain
`u32`/`i32 enum(...)` declaration in `params:` or `consts:` ([`UndeclaredTypeParam`](#8-error-catalogue)).
A `//!case` arm lists one or more `|`-separated variants with an optional `&& <cond>` guard
(`//!case f16 | vec4<f16> && SUBGROUP`), and `md-tmpl`'s single-arm shorthand
`//!match Param case a [| b] [&& <cond>] ... [//!else ...] //!endmatch` is also accepted.

Every listed variant must be in the subject's declared domain ([`UnknownMatchVariant`](#8-error-catalogue)),
empty `|` items and `_` wildcards are rejected ([`UnknownDirective`](#8-error-catalogue); write `//!else`),
no unguarded variant may repeat ([`DuplicateMatchVariant`](#8-error-catalogue)), guarded arms do **not**
satisfy exhaustiveness on their own (requiring a later unguarded `//!case` or `//!else`, and checked for
[`UnreachableBranch`](#8-error-catalogue)), and unguarded arms must cover the domain
([`NonExhaustiveMatch`](#8-error-catalogue)) unless `//!else` is present (an unguarded inline `//!match`
already covering every variant rejects a trailing `//!else` as [`UnreachableBranch`](#8-error-catalogue)).

`//!case` outside a match is [`DanglingCase`](#8-error-catalogue), after the `//!else` arm
is [`CaseAfterElse`](#8-error-catalogue), an unmatched terminator is
[`DanglingEndMatch`](#8-error-catalogue), and an unclosed block is
[`UnterminatedMatch`](#8-error-catalogue).

### 4.3 `//!include`

```wgsl
//!include "lane_reduce" with Scalar = Scalar, WORKGROUP_SIZE = 64
```

Quotes around the target are mandatory, and `//!include` is permitted **only at module
scope** (brace depth `0`, outside any `fn` or `struct` block; an include inside `{ ... }`
is [`IncludeInsideBlock`](#8-error-catalogue)). The target must name a fragment registered with
the template ([`UnknownInclude`](#8-error-catalogue)). Fragments are named by **stem**:
`"./include/lane_reduce.tmpl.wgsl"`, `"include/lane_reduce"`, and `"lane_reduce"` all
resolve to the fragment registered as `lane_reduce`, which is why
[§9.1](#91-static-template-validation-validate_source) requires stems to be
unique across a shader directory. The `with` clause is optional and its semantics are the
subject of [§6](#6-includes). An include chain that returns to a fragment still being
expanded is [`IncludeCycle`](#8-error-catalogue), reported at the `//!include` that closes
the loop with the chain of stems.

### 4.4 `//!panic` and `//!assert`

```wgsl
//!if !SUBGROUP
//!panic "this kernel has no portable path; WORKGROUP_SIZE={{WORKGROUP_SIZE}}"
//!endif
//!assert WORKGROUP_SIZE % 32 == 0 : "WORKGROUP_SIZE ({{WORKGROUP_SIZE}}) must be a multiple of 32"
```

Reaching a `//!panic` on an active branch fails expansion with
[`ExplicitPanic`](#8-error-catalogue), carrying the message; reaching a `//!assert <cond> : "msg"`
whose `<cond>` evaluates to `false` fails expansion with [`AssertionFailed`](#8-error-catalogue).

**`//!panic` and `//!assert` diagnostic messages are the only places `{{NAME}}` is legal.**
The placeholder is interpolated into the diagnostic message, which never reaches WGSL. Anywhere
else, `{{NAME}}` is [`PlaceholderOutsidePanic`](#8-error-catalogue) — declared parameters are native
identifiers, so writing `@workgroup_size({{WORKGROUP_SIZE}})` is a leftover habit from a
substitution engine, not a shorthand. A placeholder inside a diagnostic message must name a
declaration of that unit ([`UnboundPanicPlaceholder`](#8-error-catalogue)); malformed
placeholders are [`UnterminatedPlaceholder`](#8-error-catalogue),
[`EmptyPlaceholder`](#8-error-catalogue) and [`InvalidPlaceholder`](#8-error-catalogue).

#### Brace balance

Inside a panic message the braces must balance in both directions: a `{{` with no `}}` is
[`UnterminatedPlaceholder`](#8-error-catalogue), and a `}}` with no `{{` is
[`StrayPlaceholderClose`](#8-error-catalogue).

In the body only the opener is checked, and that asymmetry is deliberate. A panic message
is this language's own text, so every brace in it is ours to interpret. A body is WGSL,
where `}}` is ordinary punctuation:

```wgsl
fn main() { if (done) { return; }}
```

Banning that would reject valid WGSL to catch a typo that cannot occur — the opener it
would have to be closing is already [`PlaceholderOutsidePanic`](#8-error-catalogue). The
body therefore needs no closing-brace rule, and WGSL's own brace balance remains `naga`'s
to enforce, at compile time, on the expanded module.

### 4.5 WESL `import` statements and `@if` / `@elif` / `@else` attributes

WESL (WebGPU Extended Shading Language) is a strict superset of WGSL adding package/module
`import` trees, `public`/`private` item visibility, and link-time `@if(...)` / `@elif(...)` /
`@else` conditional translation attributes. `wgsl-tmpl` treats WESL as a first-class dialect
(`SourceLanguage::Wesl` / `.tmpl.wesl` and `TargetDialect::Wesl`) alongside its own static
specialization directives because the two mechanisms operate at complementary compilation stages:

| Stage                             | Mechanism                                                              | Evaluated when                                                                    | Capabilities                                                                                                                                                                              |
| :-------------------------------- | :--------------------------------------------------------------------- | :-------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **1. Template specialization**    | `types:`, `params:`, `//!if`, `//!match`, `//!include ... with`        | `build.rs` (`TEST_MATRIX`) or host pipeline specialization (`Params::expand_for`) | Generic type aliases (`Scalar`), exhaustive `//!match`, integer/float arithmetic & ordering (`WORKGROUP_SIZE >= 64`), parameterized local fragments, `#[repr(C)]` Rust layout reflection. |
| **2. WESL link-time composition** | `import pkg::path::{a, b as c};`, `@if(FLAG)`, `@elif(!FLAG)`, `@else` | Downstream WESL linker (`wesl-rs`, `bevy_shader` `Source::Wesl`)                  | External shader packages (`bevy_pbr::*`, `bevy_ui::*`), per-material / per-pipeline boolean feature flags (`shader_defs` / `wesl::Features`), conditional struct fields and statements.   |

```text
wesl_import    = { attr } [ "public" | "private" ] "import" import_tree ";" ;
import_tree    = [ origin ] { path_ident "::" } ( import_item | import_group ) ;
origin         = "package::" | "self::" | "super::" { "super::" } | pkg_ident "::" ;
import_group   = "{" import_subtree { "," import_subtree } [ "," ] "}" ;
import_subtree = { path_ident "::" } ( import_item | import_group ) ;
import_item    = path_ident [ "as" path_ident ] ;

wesl_cond_attr = "@if(" cond_or ")" | "@elif(" cond_or ")" | "@else" ;
cond_or        = cond_unary { "||" cond_unary } ;
cond_and       = cond_unary { "&&" cond_unary } ;
cond_expr      = cond_or | cond_and ;   /* mixing && and || requires explicit "(" ... ")" */
cond_unary     = "!" cond_unary | "(" cond_expr ")" | "true" | "false" | feature_ident ;
```

To prevent subtle silent bugs across the boundary between Stage 1 and Stage 2, `validate_source`
and `Template::expand_for` enforce four static WESL rules on `.tmpl.wesl` and `.tmpl.wgsl` units:

1. **Module-scope `import` and global-directive placement ([`ImportInsideBlock`](#8-error-catalogue), [`InvalidWeslCondAttr`](#8-error-catalogue))**:
   WESL `import` statements and global directives (`enable`, `requires`, `diagnostic`) may
   appear only at module scope (brace depth `0`, outside `fn`, `struct`, or `@if(...) { ... }`
   compound global blocks). Writing `import ...;` inside `{ ... }` is rejected with
   `ImportInsideBlock` (while `{ ... }` collection braces _inside_ a module-scope
   `import pkg::{a, b};` are parsed as part of the import tree).
2. **WESL `import` grammar ([`InvalidWeslImport`](#8-error-catalogue))**:
   Every module-scope `[ @attr ]* [ public | private ]? import <tree> ;` statement must conform
   to the WESL import grammar: a module or package origin (`package::`, repeatable `super::`,
   `self::`, or `<pkg>::` — bare single-segment `import foo;` / `import { foo };` without `::`
   origin is rejected), `::`-separated valid path identifiers (excluding `import`, `as`, `package`,
   `private`, `public`, `self`, `super`, `else`), an imported item (`ident` or `ident as alias`)
   or non-empty `{ ... }` collection (with optional trailing comma and nested `sub::{ ... }`
   subtrees), and a terminating `;`. Leading `::` (`import ::a;`), trailing `::` (`import a::;`),
   empty `import;`, empty `{}` collections, misplaced/duplicate `public`/`private` modifiers, or
   WESL `import` statements inside `.tmpl.metal`, `.tmpl.glsl`, or `Vulkan`/`WebGpu` lowering are
   rejected with `InvalidWeslImport`.
3. **WESL conditional attribute grammar ([`InvalidWeslCondAttr`](#8-error-catalogue))**:
   In WESL, `@if(<expr>)` and `@elif(<expr>)` require a parenthesized boolean feature-flag
   expression built solely from `true`, `false`, bare feature-flag identifiers (excluding WGSL
   keywords and reserved words), `!`, `&&`, `||`, and `( ... )`, with explicit parentheses required
   when mixing `&&` and `||` (per W3C WGSL §8.16); `@else` takes **no** parenthesized arguments.
   Conditional attributes may decorate module `import` statements, global directives, global
   declarations (including `@if(...) { ... }` compound global declaration blocks), `struct`
   members, `fn` parameters, and block statements (not expressions or `for (...)` header clauses).
   Missing parentheses, `@else(...)`, duplicate `@if`/`@elif`/`@else` attributes on one item,
   dangling `@if`/`@elif`/`@else`, orphan `@elif`/`@else` or chains crossing between `import`,
   directive, and declaration sections, or numeric/comparison expressions (`@if(QUALITY >= 2)`)
   fail immediately with `InvalidWeslCondAttr`.
4. **No frontmatter declarations inside WESL `@if` / `@elif` ([`DeclarationInWeslCondAttr`](#8-error-catalogue))**:
   A WESL linker evaluates `@if(IDENT)` against its external `Features` map — it **never** reads
   WGSL `const`, `alias`, or `override` items in the shader module. Referencing a frontmatter
   `types:`, `consts:`, `params:`, or `overrides:` name (or any generated symbolic-enum
   `<PREFIX>_<VARIANT>` constant) inside `@if(...)` or `@elif(...)` would treat it as an unset
   feature flag (`false`). `wgsl-tmpl` rejects all such names with `DeclarationInWeslCondAttr`;
   use `//!if` or `//!match` for template declarations and reserve `@if(...)` for WESL flags.

---

## 5. Lowering

### The module prologue and `TargetDialect`

Every declaration that survives binding is lowered into a single module prologue in
lexicographic identifier order (`BTreeMap`) according to the target dialect ([`TargetDialect`]):

- **`TargetDialect::Vulkan` / `TargetDialect::WebGpu` (WGSL)** and **`TargetDialect::Wesl` (WESL)**:
  ```wgsl
  @id(0) override FAST_PATH: bool = true;
  const HALF_EPS: f16 = 0.5h;
  const MIN_I32: i32 = (-2147483647i - 1i);
  const ROPE_THETA: f32 = 10000.0f;
  alias Scalar = f16;
  const WORKGROUP_SIZE: u32 = 256u;
  ```
  Value literals are rendered in concrete W3C WGSL §6.1.3 spelling: `256u` for `u32`,
  `-1i` for `i32`, `(-2147483647i - 1i)` for `i32::MIN` (never `-2147483648i`, which
  overflows `i32::MAX`), explicit `f` suffix for `f32` (`10000.0f`, `-0.0f`, `3.4028235e38f`,
  `1e-45f`), `h` suffix for `f16` (`0.5h`, auto-synthesizing `enable f16;`), and `true`/`false`
  for `bool`.
  - `TargetDialect::Vulkan` rewrites `var<push_constant>` to Naga's non-standard `var<immediate>`
    extension, hoists any mid-module `enable`/`requires`/`diagnostic` directives spliced from
    `//!include` fragments above declarations, and rejects WESL `import` statements with
    [`InvalidWeslImport`](#8-error-catalogue).
  - `TargetDialect::WebGpu` rewrites `var<push_constant>` / `var<immediate>` to standard W3C WGSL
    `@group(G) @binding(B) var<uniform>` (default `@group(1) @binding(0)`, customizable via
    `webgpu-push-slot: @group(G) @binding(B)` in frontmatter, stripping any leading WESL
    `public`/`private` modifier), hoists mid-module directives, and rejects WESL `import`
    statements. If the shader or an included fragment already declares `@group(G) @binding(B)`,
    validation and lowering fail loudly with [`PushConstantSlotCollision`](#8-error-catalogue).
  - `TargetDialect::Wesl` (the default dialect for `.tmpl.wesl` templates, and available on
    `.tmpl.wgsl` templates via `expand_for(TargetDialect::Wesl)`) performs the same checked
    `@group(G) @binding(B) var<uniform>` push-constant lowering while **preserving** any leading
    WESL `public`/`private` visibility modifier, and canonicalizes the expanded module into strict
    WESL `TranslationUnit` order:
    1. Leading file comments,
    2. All module-scope `import ...;` statements hoisted from the root unit and every spliced
       `//!include` fragment (deduplicating identical unattributed imports in first-seen order
       while preserving `@if`/`@elif`/`@else` conditional import chains),
    3. All module-scope global directives (`enable`, `requires`, `diagnostic(...)`, including
       auto-synthesized `enable`/`requires` directives, deduplicated when unattributed),
    4. All lowered frontmatter declarations (`alias`, `override`, `const`) and remaining
       module-scope declarations (`struct`, `var`, `fn`, `const_assert`, `@if(...) { ... }`).
       Because `wgsl-parse` / `wesl` strictly parses `TranslationUnit = ImportStatement* GlobalDirective* GlobalDeclaration*`,
       hoisting ensures that `//!include` fragments may freely declare their own `import` and
       `enable` statements without ever violating WESL's top-of-file ordering rules.
- **`TargetDialect::Msl` (Metal Shading Language)**:
  ```metal
  using Scalar = half;
  constant uint WORKGROUP_SIZE = 256u;
  constant int MIN_I32 = (-2147483647 - 1);
  constant float ROPE_THETA = 10000.0f;
  constant half HALF_EPS = 0.5h;
  constant bool FAST_PATH [[function_constant(0)]];
  ```
  Type aliases lower to `using Name = <msl_type>;` (including `bfloat`/`bfloat2..4` and
  `float2x2..4x4`/`half2x2..4x4`), spliced after `#include <metal_stdlib>`, `#pragma`, and
  `using namespace metal;`. `embed_shader_dir` discovers `.tmpl.metal` (capturing
  `PRECOMPILED_POINTS` when configured with `PrecompiledPointsMode::TestOnly` or `Always`) and
  reflects `[[buffer(N)]]` bindings and `constant <Struct>&` push-constant byte sizes.
- **`TargetDialect::Glsl` (GLSL 460 / `GL_KHR_cooperative_matrix`)**:
  ```glsl
  #define Scalar float16_t
  const uint WORKGROUP_SIZE = 256u;
  const int MIN_I32 = (-2147483647 - 1);
  layout(constant_id = 0) const bool FAST_PATH = true;
  ```
  Spliced after `#version`, `#extension`, and `#pragma` directives; `.tmpl.glsl` files are
  discovered by `embed_shader_dir` and reflected across `layout(set = G, binding = B)` and
  `layout(push_constant)` blocks.

### Automatic `enable` and `requires` directives

Whether an expanded WGSL module needs an `enable` or `requires` directive is a property of
the **expanded module as a whole**. [`Prologue`](src/synth/mod.rs) scans the expanded module
(across multi-line semicolon-terminated statements, outside `//` and nested `/* ... */`
comments) and synthesizes any missing directives ahead of `alias`, `const`, and `override`
declarations (omitted in `Msl` and `Glsl`):

| Directive                                       | Synthesized when the expanded WGSL module                                                                                                                                                                                                                          |
| :---------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `enable f16;`                                   | Any lowered `types:`/`consts:`/`params:`/`overrides:` uses `f16` (or `vecN<f16>` / `matCxR<f16>`), **or** body mentions `f16`/`vecNh`/`matCxRh`, **or** body contains an `h`-suffixed half-float literal (`1.0h`, `0h`, `.5h`, `1.0e-3h`, `1.0E+3h`, `0x1.0p-1h`). |
| `enable subgroups;`                             | Unconditional body calls core W3C WGSL subgroup built-ins (`subgroupAdd`, `subgroupShuffle`, `quadBroadcast`, etc. — **never** `subgroupMatrix*`) or declares `@builtin(subgroup_invocation_id)` / `@builtin(subgroup_size)`.                                      |
| `enable chromium_experimental_subgroup_matrix;` | Unconditional body calls `subgroupMatrix{Load,Multiply,MultiplyAccumulate,Store}` or mentions `subgroup_matrix_{left,right,result}`.                                                                                                                               |
| `requires packed_4x8_integer_dot_product;`      | Unconditional body calls `dot4I8Packed`, `dot4U8Packed`, `pack4xI8`, `pack4xI8Clamp`, `pack4xU8`, `pack4xU8Clamp`, `unpack4xI8`, or `unpack4xU8`.                                                                                                                  |
| `requires unrestricted_pointer_parameters;`     | An unconditional function parameter declares `ptr<storage, ...>`, `ptr<uniform, ...>`, or `ptr<workgroup, ...>`.                                                                                                                                                   |
| `requires pointer_composite_access;`            | An unconditional function body accesses a `ptr<...>` parameter or local `&` binding via `p[...]` or `p.<field>` without explicit `(*p)`.                                                                                                                           |

Multi-line preamble directives (such as `enable f16,\n  subgroups;`) are parsed through
their terminating `;` so the prologue never splices before `;` and never emits duplicate
`enable` or `requires` directives. `source_fingerprint` hashes the comment-stripped,
blank-line-collapsed, horizontal-whitespace-trimmed, LF-normalized shader so comment edits,
indentation tweaks, and Windows/Unix line-ending differences never invalidate pre-baked
SPIR-V or `.metallib` artifacts.

### Splice point

WGSL requires `enable`, `requires` and `diagnostic` directives to precede every
declaration, WESL requires `import` statements to precede global directives and declarations,
and MSL/GLSL require `#include` / `#version` / `#extension` / `using namespace` directives first.
The prologue is therefore inserted after any leading comment block and after any run of leading
`import` statements and preamble directives, and before the first real declaration (with
`TargetDialect::Wesl` additionally hoisting any mid-module fragment `import` and directive
statements into canonical `ImportStatement* GlobalDirective* GlobalDeclaration*` order):

```wgsl
// Copyright header.
import package::common::ToneMap;
enable f16;
diagnostic(off, derivative_uniformity);
                              <-- prologue goes here
@group(0) @binding(0) var<storage, read> logits: array<Scalar>;
```

### One module, one namespace

A WGSL module has a single flat scope. Every unit spliced into it — the root template and
every included fragment — contributes to the same namespace, so the prologue is shared.
If two units would lower the same name to different items, that is
[`ConflictingDeclaration`](#8-error-catalogue). The engine refuses rather than letting the
last writer win, because the alternative is a module that either fails to compile with a
confusing duplicate-symbol error or, worse, silently compiles against the wrong value.

The practical consequence is in [§6](#6-includes): a fragment cannot be instantiated twice
with different arguments in the same module.

---

## 6. Includes

An include splices a registered fragment's body into the including unit and merges the
fragment's own declarations into the shared prologue. The fragment is a full template: it
has its own frontmatter, its own declarations, and its own defaults.

### Explicit passing and lexical isolation

A fragment does **not** see the includer's scope. Its scope is exactly:

1. the arguments named in its `with` clause, plus
2. its own defaults, for anything not passed.

Nothing else. This is `md-tmpl`'s rule, and the reason for it is the same: a fragment that
reads whatever the caller happened to have in scope is a fragment whose behaviour cannot
be determined by reading it. Forwarding the caller's `Scalar` is therefore written out:

```wgsl
//!include "lane_reduce" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE
```

The left-hand `Scalar` is the fragment's parameter; the right-hand `Scalar` is the
includer's. A fragment parameter that is neither passed nor defaulted is
[`MissingBinding`](#8-error-catalogue).

### Resolving `with K = V`

`K` must be declared by the fragment ([`UndeclaredIncludeBinding`](#8-error-catalogue))
and may appear at most once in the `with` clause ([`DuplicateIncludeBinding`](#8-error-catalogue)).
`V` is resolved in two steps:

1. parse `V` as a literal of `K`'s declared type;
2. failing that, look `V` up by name in the **calling** unit's scope.

If neither succeeds, that is [`UnresolvableIncludeBinding`](#8-error-catalogue). The two
steps cannot collide, because of the casing contract ([§3](#3-declarations-and-the-casing-contract)):
a `PascalCase` name never parses as a number, and a `SCREAMING_SNAKE` name never parses as
a WGSL type.

Build-time validation ([§9.1](#91-static-template-validation-validate_source)) runs the
same resolution against the two _headers_ instead of a bound scope. Kinds and types are
known without values, so it rejects, at the `//!include` line: a `K` the fragment does not
declare, a `V` that is neither a literal nor a declaration of the caller, a required
fragment declaration the clause omits ([`MissingBinding`](#8-error-catalogue)), a type name
outside `K`'s domain ([`TypeNotInDomain`](#8-error-catalogue)), and a `V` that is a literal
of the wrong type or a caller declaration of the wrong kind, type, or domain
([`IncludeBindingMismatch`](#8-error-catalogue)). A type parameter may be forwarded only
into a domain that contains its whole own domain, so the run-time check can never fail on
a value the build accepted.

### Deduplication

Including one fragment twice emits its body once. The key is the fragment stem plus a
signature of its resolved arguments, so:

- same fragment, **identical** arguments → body emitted once, second include is a no-op;
- same fragment, **different** arguments → [`ConflictingDeclaration`](#8-error-catalogue),
  because one flat module scope cannot hold two `alias Scalar` with different targets.

A fragment needed at two different instantiations must be two fragments, or the caller
must build two modules.

---

## 7. Unused declarations

Every caller parameter (`params:`, GPU `types:`, `overrides:`) and every `consts:` declaration
that the unit never references is [`UnusedParam`](#8-error-catalogue) — an unconditional error,
not a warning. There is deliberately no file-wide `allow_unused:` and no per-declaration waiver
directive: an unused parameter means either the declaration outlived its purpose (and callers are
passing values into a void) or the body lost the code that was supposed to use it. Remove dead
declarations from the frontmatter instead of suppressing them.

A declaration counts as used if it is referenced in any of:

- shader code in the body (outside `//` line comments and nested `/* ... */` block comments);
- any directive (`//!if WITH_MASK`, `//!match Scalar`, `//!assert`, `//!panic`, or `//!include ... with K = NAME`);
- frontmatter constant expressions (`consts:`, `params:` defaults, `overrides:`, `test-defaults:`, `test-matrix:`);
- a `requires:` contract of an included fragment (`requires: - const MAX_TAPS`).

Symbolic unit enum definitions (`types: - Mode = enum(Fast, Slow)`) are exported nominal type
definitions rather than caller-supplied parameters (matching `md-tmpl`), so shared type-library
fragments may export them without referencing them in their own body.

> Ordering note: errors are reported in line order, and `UnusedParam` — which only the
> whole body can establish — last. A template whose `//!if` names a parameter that does
> not exist reports `UndeclaredConditionParam` at that line, not the declared parameter
> as unused.

---

## 8. Error catalogue

Every error carries the unit it came from and a one-based line within that unit. The unit
is `<root>` for the entry point source or the include name for a fragment, so a diagnostic
points at a file someone can open rather than at an offset into the spliced output.

### Frontmatter

| `ErrorKind`            | Fires when                                                                                                                                         | Message                                                                                                           |
| :--------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------- |
| `UnterminatedHeader`   | `/*! ---` opened, `--- */` never reached                                                                                                           | ``unterminated `/*! --- ... --- */` frontmatter block``                                                           |
| `MissingHeader`        | a template source has no frontmatter at all                                                                                                        | ``missing `/*! --- ... --- */` frontmatter block; every template must declare `name:` and `description:` ``       |
| `NotATemplate`         | a source, or an `//!include` target, uses a bare shader extension instead of `.tmpl.*`                                                             | ``shader sources must use a template extension (`*.tmpl.wgsl`, `*.tmpl.wesl`, `*.tmpl.metal`, or `*.tmpl.glsl`)`` |
| `InvalidHeaderSyntax`  | a frontmatter line, duplicate `@id`, domain ref, `test-matrix:`, or `render_test_point` index is invalid                                           | `invalid frontmatter syntax: {message}`                                                                           |
| `UnknownSection`       | a key other than `name`/`description`/`webgpu-push-slot`/`fallback`/`types`/`consts`/`params`/`overrides`/`requires`/`test-defaults`/`test-matrix` | ``unknown frontmatter section `{section}:` (expected one of: {expected})`` (plus migration hint)                  |
| `MissingMetadata`      | `name:` or `description:` absent or empty                                                                                                          | ``frontmatter is missing a non-empty `{key}:` ``                                                                  |
| `NameMismatch`         | `name:` disagrees with the file stem                                                                                                               | ``frontmatter declares `name: {declared}` but the file stem is `{expected}` ``                                    |
| `DuplicateDeclaration` | a name is declared twice across `types:`, `consts:`, `params:`, or `overrides:`                                                                    | ``duplicate declaration `{name}`; already declared on line {first_line}``                                         |
| `InvalidCasing`        | a declaration is not in the casing its construct requires                                                                                          | `` `{name}` must be {expected} because it lowers to a WGSL `{lowers_to}` declaration ``                           |
| `ReservedName`         | a declaration uses a WGSL or WESL reserved word                                                                                                    | `` `{name}` is a reserved WGSL name and cannot be used for a declaration ``                                       |
| `UnknownParamType`     | a `params:` or `overrides:` type is not `u32`/`i32`/`f32`/`f16`/`bool`                                                                             | `` `{name}` is annotated `{token}`, which is not a value-parameter type (expected one of: {expected}) ``          |
| `UnknownDomainType`    | an `enum(...)` variant is not a WGSL type                                                                                                          | `` `{name}` lists `{token}` in its domain, which is not a WGSL type ``                                            |
| `EmptyTypeDomain`      | `enum()` with no variants                                                                                                                          | `` `{name}` declares an empty domain; a type parameter needs at least one variant ``                              |
| `InvalidDefault`       | a `:=` default (or `test-matrix:` value) does not parse or is out of range                                                                         | ``default for `{name}` is {actual:?}, which is not a valid {expected} value``                                     |
| `MissingTestMatrix`    | a parameterized top-level kernel omits `test-matrix:` entries                                                                                      | ``kernel `{stem}` declares parameters but has no `test-matrix:` entries``                                         |

### Binding

| `ErrorKind`                  | Fires when                                                                                                    | Message                                                                                                                        |
| :--------------------------- | :------------------------------------------------------------------------------------------------------------ | :----------------------------------------------------------------------------------------------------------------------------- |
| `MissingBinding`             | a required parameter was never bound                                                                          | ``missing binding for `{name}` (expected {expected}); it has no `:= default` ``                                                |
| `UnknownBinding`             | a bound name is not declared by the template                                                                  | `` `{name}` is not declared by this template (declared: {declared}) ``                                                         |
| `TypeNotInDomain`            | a bound type is outside the declared `enum(...)`                                                              | `` `{name}` cannot be bound to `{actual}`; its domain is enum({domain}) ``                                                     |
| `ValueNotInDomain`           | a symbolic `enum(...)` or `u32`/`i32 enum(...)` parameter is bound outside its domain                         | `` `{name}` cannot be bound to `{actual}`; its domain is enum({domain}) ``                                                     |
| `ValueOutOfRange`            | a range-bounded value param (`u32(1..=256)`) is bound outside its range                                       | `` `{name}` cannot be bound to `{actual}`; its valid range is {range} ``                                                       |
| `ValueTypeMismatch`          | a bound value is of the wrong scalar type                                                                     | `` `{name}` is declared {expected} but was bound to a {actual} value ``                                                        |
| `BindingKindMismatch`        | a runtime binding crossed parameter namespaces (`types:` vs `params:`)                                        | `` `{name}` is declared as {expected}, but was bound to {actual} ``                                                            |
| `NonFiniteValue`             | a runtime `f32`/`f16` binding is non-finite or out of IEEE-754 range                                          | `` `{name}` was bound to non-finite or out-of-range float value `{actual}`; WGSL float literals must be finite and in range `` |
| `UndeclaredIncludeBinding`   | `with K = V` names a `K` the fragment does not declare                                                        | `` `{param}` is not declared by include {include:?} (declared: {declared}) ``                                                  |
| `DuplicateIncludeBinding`    | `with K = V1, K = V2` binds `K` more than once                                                                | ``duplicate binding `{param}` in `//!include {include:?}` ``                                                                   |
| `UnresolvableIncludeBinding` | `V` is neither a literal of `K`'s type nor a name in the caller's scope                                       | ``cannot resolve `{param} = {value}` for include {include:?}: not a {expected} literal, and no such binding is in scope``      |
| `IncludeBindingMismatch`     | at build time, `V` is a literal of the wrong type, or a caller declaration of the wrong kind, type, or domain | ``include {include:?} declares `{param}` as {expected}, but `with` binds it to {found}``                                       |

### Body

| `ErrorKind`                  | Fires when                                                                           | Message                                                                                                                                                                                                         |
| :--------------------------- | :----------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `UnusedParam`                | a declaration the body never mentions                                                | ``unused declaration `{name}`; reference it in the body or remove it from the frontmatter``                                                                                                                     |
| `RedeclaredParam`            | a body item shadows a frontmatter declaration                                        | `` `{name}` is declared in frontmatter and lowered to a WGSL `{lowers_to}`; the body must not redeclare it ``                                                                                                   |
| `ConflictingDeclaration`     | two units lower the same name to different items                                     | ``conflicting declarations for `{name}`: `{first}` and `{second}` ``                                                                                                                                            |
| `PlaceholderOutsidePanic`    | `{{NAME}}` anywhere outside a `//!panic` or `//!assert` message                      | `` `{{name}}` is only valid inside a `//!panic` or `//!assert` message; declared parameters are native WGSL identifiers ``                                                                                      |
| `ConditionSyntax`            | an `//!if`, `//!elif`, or `//!assert` condition is outside the grammar               | ``malformed condition `{condition}`: {reason}``                                                                                                                                                                 |
| `UndeclaredConditionParam`   | a condition names an undeclared parameter                                            | `` `//!if` references undeclared parameter `{name}` (declared value parameters: {declared}) ``                                                                                                                  |
| `TypeParamInCondition`       | a condition uses a `types:` or symbolic `enum` as a truth value or `==` operand      | ``type or symbolic enum `{name}` cannot be evaluated as a truth value or compared with `==`; match it with `//!if match {name} case <variant>` or `//!match {name}` ``                                          |
| `OverrideInCondition`        | a condition or `//!assert` names an `overrides:` declaration                         | ``pipeline override `{name}` cannot appear in a template condition or `//!assert`: overrides are resolved at pipeline creation time, not template expansion time``                                              |
| `DivisionByZero`             | a condition or `//!assert` divides or takes modulo by zero                           | ``division or modulo by zero in condition `{condition}` ``                                                                                                                                                      |
| `ConstantCondition`          | a literal is tested or compared against another literal                              | ``literal `{literal}` has no type of its own; a condition operand must be, or be compared against, a declared parameter``                                                                                       |
| `ConditionTypeMismatch`      | the two sides of a comparison have different types                                   | ``cannot compare `{left}` ({left_ty}) with `{right}` ({right_ty})``                                                                                                                                             |
| `ConditionLiteralMismatch`   | a literal is not readable as the other operand's type                                | ``literal `{literal}` is not a valid {expected}, the type of `{other}` ``                                                                                                                                       |
| `BoolOrdering`               | `<`, `>`, `<=`, `>=`, `+`, `-`, `*`, `/`, `%` on `bool` operands                     | `` `{condition}` applies a numeric operator to `bool` values; ordering and arithmetic operators need numeric operands ``                                                                                        |
| `UndeclaredTypeParam`        | `//!match` or `match ... case` names a non-`types:` / non-`enum(...)` identifier     | `` `//!match {name}` requires a `types:` parameter or `enum(...)` declaration (declared: {declared}) ``                                                                                                         |
| `UnknownMatchVariant`        | a `//!case` variant is outside the domain                                            | `` `//!case {variant}` is outside the domain of `{param}` (enum({expected})) ``                                                                                                                                 |
| `DuplicateMatchVariant`      | a `//!case` repeats a variant already matched in the same `//!match`                 | ``duplicate `//!case {variant}` in `//!match {param}`; each variant may appear at most once``                                                                                                                   |
| `NonExhaustiveMatch`         | the arms do not cover the domain and there is no `//!else`                           | ``non-exhaustive `//!match {param}`: missing {missing}; add the arms or an `//!else` ``                                                                                                                         |
| `ExplicitPanic`              | an active `//!panic` was reached                                                     | `explicit template panic: {message}`                                                                                                                                                                            |
| `AssertionFailed`            | an active `//!assert <cond> : "msg"` evaluated to `false`                            | ``template assertion `{condition}` failed: {message}``                                                                                                                                                          |
| `UnreachableBranch`          | a conditional or guarded-match branch is unsatisfiable over finite declared domains  | ``unreachable conditional branch `{branch}`; no combination of declared parameter values can take this branch``                                                                                                 |
| `UnsatisfiedIncludeContract` | an included fragment's `requires:` contract item is missing from the module          | ``include {include:?} requires `{requirement}`, which is not declared by the including module``                                                                                                                 |
| `PushConstantSlotCollision`  | WebGPU/WESL push-constant lowering collides with an existing `@group(G) @binding(B)` | ``WebGPU push-constant lowering collides with existing `@group({group}) @binding({binding})` declaration; move the binding or set `webgpu-push-slot:` in frontmatter``                                          |
| `InvalidWeslImport`          | a WESL `import` or `public`/`private` modifier is malformed or lowered to non-WESL   | ``invalid WESL `import` statement: {message}``                                                                                                                                                                  |
| `InvalidWeslCondAttr`        | a WESL `@if`/`@elif`/`@else` attribute or block-scoped directive violates WESL rules | ``malformed WESL `{attr}` attribute: {reason}``                                                                                                                                                                 |
| `DeclarationInWeslCondAttr`  | a frontmatter declaration or generated enum `const` appears inside `@if`/`@elif`     | ``frontmatter declaration `{name}` cannot appear in WESL `{attr}(...)`: WESL conditional attributes evaluate link-time feature flags rather than `const`/`alias`/`override` items; use `//!if` or `//!match` `` |

### Structure

| `ErrorKind`                | Fires when                                                               | Message                                                                                                                                                                                                          |
| :------------------------- | :----------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `UnknownDirective`         | a `//!` line is not one of the eleven keywords or fails directive syntax | ``unknown directive `//!{directive}` ``                                                                                                                                                                          |
| `DanglingElse`             | `//!else` with no open block                                             | `` `//!else` without a matching `//!if` or `//!match` ``                                                                                                                                                         |
| `DanglingElif`             | `//!elif` with no open `//!if`                                           | `` `//!elif` without a matching `//!if` ``                                                                                                                                                                       |
| `DanglingEndif`            | `//!endif` with no open `//!if`                                          | `` `//!endif` without a matching `//!if` ``                                                                                                                                                                      |
| `RepeatedElse`             | a second `//!else` in one block                                          | ``a second `//!else` in the same block``                                                                                                                                                                         |
| `ElifAfterElse`            | `//!elif` after the `//!else` arm                                        | `` `//!elif` after `//!else` in the same block ``                                                                                                                                                                |
| `UnterminatedConditional`  | an `//!if` is still open at end of file                                  | ``{count} unterminated `//!if` block(s)``                                                                                                                                                                        |
| `DanglingCase`             | `//!case` outside a `//!match`                                           | `` `//!case` without a matching `//!match` ``                                                                                                                                                                    |
| `DanglingEndMatch`         | `//!endmatch` with no open `//!match`                                    | `` `//!endmatch` without a matching `//!match` ``                                                                                                                                                                |
| `CaseAfterElse`            | `//!case` after the match's `//!else`                                    | `` `//!case` after `//!else` in the same `//!match` block ``                                                                                                                                                     |
| `UnterminatedMatch`        | a `//!match` is still open at end of file                                | ``unterminated `//!match` block``                                                                                                                                                                                |
| `UnknownInclude`           | `//!include` names an unregistered fragment                              | `unknown include {name:?} (available: {available})`                                                                                                                                                              |
| `IncludeCycle`             | an `//!include` chain returns to an open fragment                        | `` `//!include` cycle: {chain}; a fragment cannot include itself, directly or through another fragment ``                                                                                                        |
| `IncludeInsideBlock`       | `//!include` appears inside a `{ ... }` block                            | `` `//!include {target:?}` is inside a `{ ... }` block; `//!include` is only permitted at module scope (define top-level structs and functions in the included fragment instead of splicing statement blocks) `` |
| `ImportInsideBlock`        | a WESL `import` statement appears inside a `{ ... }` block               | ``WESL `import` statement `{statement}` is inside a `{ ... }` block; `import` is only permitted at module scope``                                                                                                |
| `UnterminatedPlaceholder`  | `{{` with no closing `}}`                                                | ``unterminated `{{` placeholder``                                                                                                                                                                                |
| `StrayPlaceholderClose`    | `}}` in a `//!panic` or `//!assert` message with no `{{`                 | ``stray `}}` in a `//!panic` or `//!assert` message with no matching `{{` ``                                                                                                                                     |
| `EmptyPlaceholder`         | `{{}}`                                                                   | ``empty `{{}}` placeholder``                                                                                                                                                                                     |
| `InvalidPlaceholder`       | a placeholder name is not a WGSL identifier                              | ``invalid placeholder name `{{name}}` ``                                                                                                                                                                         |
| `UnboundPanicPlaceholder`  | a diagnostic placeholder names no declaration of that unit               | ``diagnostic message references unbound `{{name}}` (in scope: {available})``                                                                                                                                     |
| `UnterminatedBlockComment` | a `/* ... */` block comment is still open at end of file                 | ``unterminated `/* ... */` block comment``                                                                                                                                                                       |

### Codegen

| `ErrorKind`        | Fires when                                                                     | Message                                                                                 |
| :----------------- | :----------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------- |
| `NotARustModule`   | a shader stem or outer module name is not a legal `snake_case` Rust identifier | ``shader stem `{name}` is not a lowercase Rust identifier, so it cannot name a module`` |
| `FieldCollision`   | two declarations lower to the same `snake_case` `Params` field                 | `` `{first}` and `{second}` both lower to the Rust field `{field}`; rename one ``       |
| `ReservedRustName` | a declaration lowers to an unrawable keyword, a generated item, or `build`     | `` `{name}` lowers to Rust `{lowered}`, which is reserved: {reason} ``                  |

### I/O and capability fallbacks

| `ErrorKind`               | Fires when                                                                                   | Message                                                                                                                                |
| :------------------------ | :------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------- |
| `Io`                      | a `build_support` or disk-cache helper cannot read or write a file                           | `{message}`                                                                                                                            |
| `DuplicateStem`           | two shaders across mounted directories/libraries share a file stem                           | ``two shaders share the stem `{stem}` ({first} and {second}); stems are the `//!include` namespace and must be unique``                |
| `NoSupportedFallback`     | no candidate shader variant fits the device's available `DeviceFeatures`                     | ``no variant of shader `{shader}` is supported on device features [{available}] ({missing_summary})``                                  |
| `MissingPortableFallback` | `fallback: required` is declared, yet every `test-matrix:` point needs optional GPU features | ``shader `{shader}` declares `fallback: required`, but every `test-matrix:` point requires optional GPU features ({missing_summary})`` |
| `DeclarationsMutated`     | a hot-reloaded template altered its `types:`, `params:`, or `overrides:` contract            | `frontmatter declarations mutated on reload: {details}`                                                                                |

Sixty-seven of the eighty-three `ErrorKind` variants return `true` from
`ErrorKind::is_validation_reachable()` (`ErrorKind::VALIDATION_REACHABLE_COUNT`).
The remaining sixteen (`MissingTestMatrix`, `ValueTypeMismatch`, `BindingKindMismatch`,
`NonFiniteValue`, `ConflictingDeclaration`, `ExplicitPanic`, `AssertionFailed`, `IncludeCycle`,
`NotARustModule`, `FieldCollision`, `ReservedRustName`, `Io`, `DuplicateStem`,
`NoSupportedFallback`, `MissingPortableFallback`, and `DeclarationsMutated`) require runtime
binding/expansion, hot-reload contract validation, capability fallback selection, Rust codegen, or
multi-file directory sweeps.

---

## 9. Build-time validation, typed codegen, and runtime expansion

`build_support::embed_shader_dir(dir, module_name)` runs from a crate's `build.rs` and
performs two jobs before `rustc` compiles the crate (`build_support::lint_shader_dir(dir)`
runs the same directory sweep and validation without stopping at the first error):

### 9.1 Static template validation (`validate_source`)

Every `<stem>.tmpl.{wgsl,wesl,metal,glsl}` in `dir` and `dir/include/` is checked by
`validate_source(unit, source, known)`, where `known` holds the parsed header of every
shader in `dir`, so any template defect fails `cargo build` immediately rather than waiting
for a GPU test:

- the filename ends with `.tmpl.wgsl`, `.tmpl.wesl`, `.tmpl.metal`, or `.tmpl.glsl`
  (`NotATemplate` on plain `.wgsl`, `.wesl`, `.metal`, or `.glsl`);
- the frontmatter parses, and `name:` matches the file stem (`NameMismatch`);
- casing, WGSL/WESL reserved names, duplicates, annotations, and default ranges;
- no declaration is unused (`UnusedParam`), and no body item shadows one (`RedeclaredParam`);
- `{{...}}` appears only inside a `//!panic` or `//!assert` diagnostic with balanced braces;
- every `//!if` condition parses and type-checks — it is evaluated with each parameter
  bound to its type's zero, which finds every condition error because none depends on a
  value — and every `//!match` names a declared type or closed-domain `enum(...)` parameter
  with exhaustive arms;
- WESL `import` statements appear only at module scope in `.tmpl.wesl` / `.tmpl.wgsl` with
  valid WESL path/collection syntax (`ImportInsideBlock`, `InvalidWeslImport`), and WESL
  `@if` / `@elif` / `@else` attributes obey WESL's boolean feature-flag grammar without
  referencing frontmatter declarations (`InvalidWeslCondAttr`, `DeclarationInWeslCondAttr`);
- every `//!include` target is registered and its `with K = V` bindings fit the target's
  declarations — each `K` is declared, each `V` is a literal of the right type or a caller
  declaration of the same kind, type, and (for type parameters) a domain no wider than the
  target's, and nothing required is omitted ([§6](#6-includes));
- every `params:`, GPU `types:`, `overrides:`, and `consts:` declaration is referenced in code,
  a directive, frontmatter expression, or an included fragment's `requires:` contract (`UnusedParam`);
  a name mentioned only inside a `//` line comment or nested `/* ... */` block comment does not count as a use;
- every conditional, match block, and `/* ... */` block comment is balanced;
- every `test-matrix:` specialization point (plus the default point for zero-required-parameter
  kernels) is expanded across its target dialects (`Vulkan` + `WebGpu` for `.tmpl.wgsl`,
  `Wesl` for `.tmpl.wesl`, `Msl` for `.tmpl.metal`, `Glsl` for `.tmpl.glsl`) at build time,
  so active `//!panic` / `//!assert` failures, `//!include` cycles (`IncludeCycle`),
  push-constant slot collisions (`PushConstantSlotCollision`), and cross-fragment declaration
  conflicts (`ConflictingDeclaration`) fail `cargo build` and `lint_shader_dir` immediately
  rather than surfacing at runtime.

The build-time include namespace comprises every stem in `dir`, mounted `with_include_dir` roots,
and registered `FragmentLibrary` bundles (all deduplicated by stem via `DuplicateStem`). Generated
`Params::template()` automatically registers `FRAGMENTS`, cross-crate libraries, and any transitive
sibling kernels referenced via `//!include`, `<stem>.<Type>`, or `<stem>.<PARAM>`, and sets the
native default dialect (while rejecting cross-language `TargetDialect` mismatches in `expand_for`).
Callers constructing `Template::new(SOURCE)` directly must register included units via
`.include(..)` / `.include_all(..)`.

**Both sides of every conditional are walked.** Expansion emits one arm; validation checks
them all. Otherwise a defect in the arm nobody currently selects would sit undetected until
the day someone flips the flag.

### 9.2 Typed `Params` code generation (`codegen`)

After validating the directory, `embed_shader_dir` writes `$OUT_DIR/<module_name>.rs`
containing `pub mod <module_name>`:

- If `dir/include/` exists, `pub const FRAGMENTS: &[(&str, &str)]` lists every shared
  fragment, and every generated kernel's `Params::template(self)` automatically calls
  `.include_all(super::FRAGMENTS.iter().copied())`. Callers never maintain a fragment list
  by hand.
- `pub const ALL_KERNEL_SOURCES: &[(&str, &str)]` and `pub const ALL_KERNELS: &[KernelMatrixEntry]`
  list every top-level kernel alongside its `test-matrix:` point count, `render_point`
  hook, and reflected binding/push-constant metadata.
- For each shader `<stem>.tmpl.{wgsl,wesl,metal,glsl}` in `dir`, a `pub mod <stem>` submodule
  is generated with:
  - `pub const NAME: &str`, `pub const DESCRIPTION: &str`, `pub const SOURCE: &str`,
    `pub const OVERRIDES: &[OverrideSpec]` (plus `pub mod override_ids` and strongly-typed
    `pub struct Overrides` using generated enum types for symbolic/integer-enum overrides, with
    `is_empty()`, `is_valid()`, `validate()`, fallible `try_to_wgpu_constants()` /
    `try_to_id_values()`, `to_wgpu_constants()` emitting W3C WebGPU §10.2 `("<id>", f64)` pairs,
    `to_id_values()` paired with `SpecConstantBytes` (`2`-byte `binary16` for `f16`, `4`-byte LE
    otherwise), and `fingerprint_128()` when `overrides:` is non-empty), `pub mod bounds`
    (`<NAME>_MIN` / `<NAME>_MAX` for range-bounded `params:` and `overrides:`),
    `pub const TEST_MATRIX: &[Params]`, and `pub fn render_test_point(index: usize) -> Result<String>`.
  - `pub mod bindings` (`pub const <NAME>: u32 = <B>;`), `pub mod binding_slots`
    (`pub const <NAME>: BindingSlot` with `group`, `binding`, and `access`, omitting any name whose
    slot or spelling diverges across points/branches), `BINDINGS`, `NAMED_BINDINGS`, `WESL_IMPORTS`,
    `WESL_FEATURES` + `pub enum WeslFeature` (`ALL`, `as_str()`, and `matrix()` generating
    exhaustive `2^N` up to 8 flags or bounded `2N+2` covering rows), `PUSH_CONSTANT_BYTES`,
    `assert_push_constants<T>()`, `pub type PushConstants = <Struct>`, `POINT_BINDINGS`,
    `POINT_PUSH_CONSTANT_BYTES`, `POINT_REQUIRED_FEATURES`, `POINT_WEBGPU_REQUIRED_FEATURES`,
    `HAS_PORTABLE_FALLBACK`, `select_best_supported`, `verify_fallback_tiers`, and
    `PRECOMPILED_POINTS` (`PrecompiledPointsMode::{Lazy, TestOnly, Always}`, matched with bitwise
    float equality so `-0.0` and `+0.0` never alias).
  - Host-compatible `#[repr(C)]` struct mirrors (with `WGSL_SIZE`, `WGSL_ALIGN`,
    `assert_host_layout::<T>()`, `assert_host_size::<T>()`, optional
    `EmbedConfig::with_struct_derives`, `f16` -> `u16`, `array<vec3<T>, N>` ->
    `[PaddedVec3<T>; N]` / `[PaddedVec3F16; N]` or module-local derived `padded_vec3::Vec3*`
    mirrors when custom derives such as `bytemuck::Pod` are active, explicit inter-field/tail
    padding, and `@align`/`@size` const precedence `()` > `* / %` > `+ -` > `<< >>` > `&` > `^` > `|`,
    while omitting `bool`, local-only, WESL `@if`-conditional, and `override`-aligned structs, and
    never hoisting point-divergent structs to the outer module).
  - `pub const <CONST>: <T>` for every frontmatter `consts:` entry; `ENTRY_POINTS`, `EntryPoint`,
    `WeslFeature`, symbolic enums (`#[repr(u32)]`), `TypeParam` enums, and `ValueParam` enums all
    exposing `md-tmpl`'s uniform `ALL`, `VARIANT_NAMES`, `as_str()`, `Display`, and `FromStr`
    (plus `get()` / `TryFrom`, and opt-in `EmbedConfig::with_param_derives` across `Params`,
    `Overrides`, and generated enums); single-file `embed_shader_file*` helpers; `Params` +
    typestate `ParamsBuilder`; and
    `Params::{is_valid, validate, precompiled_for, template, expand, expand_for, expand_into, expand_for_into, validate_template, expand_reloaded, expand_reloaded_for, expand_file, expand_file_in, expand_cached, expand_cached_for, expand_cached_in, required_features, is_supported_on, select_from}`
    (paired with `CompiledTemplate` / `BoundTemplate`, `ReloadCache` / `ReloadedShader`, `Template::{compile, source_hash, define_enum, from_file, with_include_dir, parse_header, validate_against, reset_bindings, expand_into, expand_for_into}`, and `Header::{name, description, validate_contract_against}`).

Shared `types:` enums, shared symbolic unit enums (including fragment enums), shared `params:` and
`overrides:` value enums, and identical `#[repr(C)]` structs (including directive-free standalone
`include/` structs) are hoisted once to `pub mod <module_name>` and re-exported per kernel. `EmbedConfig` also
supports cross-directory fragments (`with_include_dir`), zero-copy cross-crate fragment libraries
(`with_library` / `FragmentLibrary`), and canonical `.wesl` package directory emission
(`with_wesl_out_dir` / `export_wesl_package_dir`).

### 9.3 Feature detection, explicit fallbacks, and multi-tier caching

- **Capabilities & fallbacks ([`features.rs`](src/features.rs))**: `detect_required_features`
  extracts unconditional `DeviceFeatures` across all 15 `ShaderFeature` flags (`F16`, `Bf16`,
  `Subgroups`, `SubgroupMatrix`, `Packed4x8IntegerDotProduct`, `UnrestrictedPointerParameters`,
  `PointerCompositeAccess`, `PushConstants`, `DualSourceBlending`, `ClipDistances`,
  `ReadWriteStorageTextures`, `BindingArray`, `ShaderInt64`, `ShaderFloat64`, and catch-all
  `VendorExtension`), keeping WESL `@if`-gated items out of baseline requirements.
  `select_best_supported` and `Params::select_from` return `FallbackSelection` recording every
  skipped fast path and its missing features (or `NoSupportedFallback`), while
  `verify_fallback_tiers` sweeps hardware ladders (`STANDARD_WGSL_TIERS`, `STANDARD_WESL_TIERS`).
- **Pre-compiled IR & five-tier caching ([`compiled/`](src/compiled/mod.rs), [`cache/`](src/cache/mod.rs), [`build_support/`](src/build_support/mod.rs))**:
  (1) `CompiledTemplate` coalesces static lines into zero-copy byte spans, pre-types/constant-folds
  conditions, memoizes `'static` sources, and writes `expand_into` in place with rollback on error;
  (2) bounded LRU `ReloadCache` (`global_reload_cache`) caches disk shaders via `(mtime, len)` +
  `source_hash()` + validated-contract tokens; (3) parallel build-time `.wgsl_tmpl_cache` plus
  checksummed offline SPIR-V/`.metallib` `prebake_spirv_module` with `spirv_sanitize`
  (`VUID-StandaloneSpirv-None-10684`); (4) bounded `Arc<str>` LRU `ExpansionCache` (`TemplateKey`);
  and (5) two-tier memory + atomic 128-bit-checksummed disk `CompiledShaderCache` (`CompiledShaderKey`).

---

## 10. Divergences from `md-tmpl`

`wgsl-tmpl` shares `md-tmpl`'s frontmatter layout (`name:`, `description:`, `#` comments, `types:`,
`consts:`, `params:`, checked `:= EXPR` initializers, `stem.Name` imports, symbolic unit
`enum(A, B)`), expression grammar (`!`, `&&`, `||`, arithmetic, comparisons, inline
`match X case A | B`), exhaustive/guarded `match`/`case ... && COND`/`else` and single-arm
`match X case A`, explicit-passing `include ... with K = V`, `panic "{{NAME}}"`, `Params::builder()`,
unit-enum traits (`ALL`, `VARIANT_NAMES`, `as_str`, `Display`, `FromStr`), `pub const` exports,
`CompiledTemplate`, `source_hash()`, `ReloadCache`, `validate_template` / `expand_reloaded` /
`expand_into`, and Damerau-Levenshtein `"did you mean"` plus `md-tmpl` migration hints wherever the
two differ because the target is a statically compiled GPU shader language:

| Divergence                                                                                                           | Justification                                                                                                                                                              |
| :------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `/*! --- ... --- */` frontmatter and `//!keyword` (`endif`, `endmatch`) directives instead of `---` and `{% %}`.     | Unexpanded templates remain syntactically valid shader files for editors, LSPs, and formatters.                                                                            |
| `types:` supports **GPU type parameters** (`enum(f32, f16, struct S)`) alongside `md-tmpl` symbolic unit enums.      | WGSL has no user generics; binding an `alias` is how a shader specializes over scalar, vector, matrix, or struct layouts.                                                  |
| Exact GPU scalar types (`u32`, `i32`, `f32`, `f16`, `bool`); no `str`, `list`, `in`, or `for` loop unrolling.        | Shaders operate on fixed-width GPU scalars and buffers, and native shader `for` loops compile directly against lowered `const` bounds.                                     |
| Bare literals (`//!if 1`, `1 == 1`) are rejected; `{{NAME}}` is legal only in `//!panic` and `//!assert`.            | Declarations lower to real typed `alias`/`const`/`override` items, eliminating untyped string pasting and dead literal conditions.                                         |
| Zero unused-parameter waivers (neither `allow_unused:` nor per-item waivers); no higher-order `tmpl(...)` parameter. | Dead shader parameters are always a defect and must be removed; see below on `tmpl(...)`. Both `wgsl-tmpl` and `md-tmpl` share the zero-dependency `tmpl-core` foundation. |

### Why there is no `tmpl` parameter

`md-tmpl` has a `tmpl(...)` parameter kind: a template can declare that it takes _another
template_ as an argument, with a checked signature. It needs this because `md-tmpl`
templates compose at **render** time, against callers the template author cannot
enumerate. The contract has to be written down because there is no other point at which
the two sides meet.

`wgsl-tmpl` composes at **pipeline-build** time. The Rust caller must already enumerate
every variant it wants, because each one becomes a distinct pipeline object it has to mint
and hold. That is a closed world: the set of instantiations is a list in the caller's
source, visible to the compiler.

A WGSL-level `tmpl(fn combine(a: Scalar) -> Scalar)` contract could only be checked
textually, before `naga` ever sees the module — which is strictly weaker than what already
exists. `//!match` over a declared `enum` domain injects behaviour _with exhaustiveness
checking_, and the result is then type-checked by `naga` as ordinary WGSL.

Shared activation and lane-reduction fragments bear this out: each injects expressions or
helper functions selected from a closed variant set. Neither needs a higher-order callable
passed in; both need the injected implementation to be checked against a finite set of
alternatives, which is what `//!match` provides.

---

## 11. Removed in v2

Each v1 construct below was superseded in v2 for a stated reason.

### Frontmatter

- `generics:` — superseded by `types:`, which additionally carries a checked domain (note:
  `md-tmpl`-style immutable `consts:` with mandatory `:= VALUE` is supported in [§3](#3-declarations-and-the-casing-contract)).
- `allow_unused:` — a file-wide lint suppression; see [§7](#7-unused-declarations).
- `includes:` — a hand-maintained registry that could disagree with the directory. The
  build script enumerates the fragment directory instead, so a new fragment is includable
  the moment the file exists.
- `@generic` — an annotation form for what is now a first-class `types:` declaration.
- `NAME: TYPE = D` — rejected; the canonical declaration spelling is `- NAME = TYPE [:= D]`,
  matching `md-tmpl` (bare `- NAME: TYPE` without `=` is retained solely as a migration alias).
- `[a, b]` and `a|b` domains — three spellings of one concept. Only `enum(a, b)` remains.
- `str`, `string`, `int`, `uint`, `float`, `usize` — none of these is a WGSL type. The
  accepted spellings are the WGSL ones.
- The abstract native-declaration dialect (`type X: a|b;`, valueless `const X: u32;`) —
  neither form is valid WGSL, so a template using them did not parse unexpanded, which
  defeats the reason directives are comments. It had no users.

### Directives

- `//!define`, `//!set` — a template that can invent its own parameters mid-body defeats
  the declaration; every knob is declared in the frontmatter.
- `//!ifnot`, `//!elifnot`, `//!elseif`, `//!elseifnot` — four spellings for two
  directives. Negation is `!`, as in `md-tmpl`.
- `//! /match` — an alternate spelling of `//!endmatch`.
- `//!repeat`/`//!endrepeat`, `//!for`/`//!endfor` — loops existed only to paste indices
  via `{{}}` and saw zero real-world kernel use. Removing them removed the last shader-side
  consumer of textual substitution. A shader that needs a loop writes a WGSL loop, which
  the compiler can unroll against the `const` bound.

### API

- `define`, `flag`, `flag_if` — stringly-typed setters that could not tell a `u32` from a
  `bool`. Replaced by `define_type`, `define_struct_type`, `define_enum`, `define_u32`,
  `define_i32`, `define_f32`, `define_f16`, `define_bool`.
- The implicit `F16` flag — an invisible parameter every template had whether it wanted one
  or not. A template that branches on precision declares a `types:` parameter and uses
  `//!match`.
- `{{PARAM}}` pasting — see [§4.4](#44-panic-and-assert).
- The `shader!("stem")` / `shader_includes!()` macros generated by `build_support` — they
  handed out raw source text, so every binding was a runtime string match. Replaced by the
  generated `shader::<stem>::Params` module ([§9.2](#92-typed-params-code-generation-codegen));
  `shader::<stem>::SOURCE` remains as the explicit escape hatch into the untyped `Template`.
- `names::{SCALAR, WORKGROUP_SIZE, SUBGROUP, BOUNDS_CHECK}` and per-crate `*_KEY` string
  constants — a parameter is now a typed field, so a shared name table has nothing left to
  keep in sync. `names` retains only the casing contract ([§3](#3-declarations-and-the-casing-contract))
  and the WGSL reserved-word list.
