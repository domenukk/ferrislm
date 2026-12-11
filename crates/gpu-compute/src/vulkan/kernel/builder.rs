//! Kernel builder and specialization constants.

use std::mem::size_of;

#[cfg(feature = "wgsl")]
use crate::vulkan::Template;
#[cfg(feature = "wgsl")]
use crate::vulkan::layout::ReflectedType;
use crate::vulkan::{
    BindingType, Context, Error, Result,
    kernel::Kernel,
    layout::{BindingInfo, ShaderType},
};

/// A specialization constant for customizing compute pipeline compilation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecializationConstant {
    /// Constant ID (matches `@id(N)` or the specialization constant index).
    pub id: u32,
    /// Raw byte data of the constant value.
    pub data: Vec<u8>,
}

impl SpecializationConstant {
    /// Creates a specialization constant from any plain-old-data value.
    pub fn new<T: bytemuck::Pod>(id: u32, value: T) -> Self {
        Self {
            id,
            data: bytemuck::bytes_of(&value).to_vec(),
        }
    }

    /// Creates a boolean specialization constant (represented as a 32-bit `VkBool32`).
    #[must_use]
    pub fn bool(id: u32, value: bool) -> Self {
        Self::new(id, u32::from(value))
    }

    /// Creates a `u32` specialization constant.
    #[must_use]
    pub fn u32(id: u32, value: u32) -> Self {
        Self::new(id, value)
    }

    /// Creates an `i32` specialization constant.
    #[must_use]
    pub fn i32(id: u32, value: i32) -> Self {
        Self::new(id, value)
    }

    /// Creates an `f32` specialization constant.
    #[must_use]
    pub fn f32(id: u32, value: f32) -> Self {
        Self::new(id, value)
    }
}

/// Shader code accepted by [`KernelBuilder`].
#[derive(Debug, Clone)]
enum Source<'a> {
    #[cfg(feature = "wgsl")]
    Wgsl(&'a str),
    #[cfg(feature = "wgsl")]
    Template(&'a Template),
    SpirV(&'a [u32]),
}

const DEFAULT_KERNEL_ID_STR: &str = "kernel";
const DEFAULT_KERNEL_ID: crate::kernel::KernelId =
    crate::kernel::KernelId::new(DEFAULT_KERNEL_ID_STR);

/// Configures how a [`Kernel`] is built.
///
/// When the source is WGSL, the descriptor layout, push constant size and workgroup
/// size are reflected from the shader and need not be supplied. When the source is raw
/// SPIR-V there is nothing to reflect, so [`Self::bindings`] and
/// [`Self::workgroup_size`] become mandatory.
#[derive(Debug, Clone)]
pub struct KernelBuilder<'a> {
    ctx: &'a Context,
    id: Option<crate::kernel::KernelId>,
    source: Option<Source<'a>>,
    entry_point: Option<&'a str>,
    bindings: Option<Vec<BindingType>>,
    push_constant_size: Option<u32>,
    workgroup_size: Option<[u32; 3]>,
    spec_constants: Vec<SpecializationConstant>,
}

impl<'a> KernelBuilder<'a> {
    pub(crate) const fn new(ctx: &'a Context) -> Self {
        Self {
            ctx,
            id: None,
            source: None,
            entry_point: None,
            bindings: None,
            push_constant_size: None,
            workgroup_size: None,
            spec_constants: Vec::new(),
        }
    }

    /// Sets a stable identifier for the compiled kernel.
    #[must_use]
    pub const fn id(mut self, id: crate::kernel::KernelId) -> Self {
        self.id = Some(id);
        self
    }

    /// Uses WGSL source, translated to SPIR-V and reflected at build time.
    ///
    /// The source still passes through [`Template`], so `var<push_constant>` works
    /// regardless of the `naga` version in use.
    #[cfg(feature = "wgsl")]
    #[must_use]
    pub const fn wgsl(mut self, source: &'a str) -> Self {
        self.source = Some(Source::Wgsl(source));
        self
    }

    /// Uses a [`Template`], expanding its includes, conditionals and substitutions
    /// before compiling.
    #[cfg(feature = "wgsl")]
    #[must_use]
    pub const fn template(mut self, template: &'a Template) -> Self {
        self.source = Some(Source::Template(template));
        self
    }

    /// Uses pre-compiled SPIR-V words, for example from `glslc` or `slangc`.
    ///
    /// Requires [`Self::bindings`] and [`Self::workgroup_size`] to be set as well.
    #[must_use]
    pub const fn spirv(mut self, words: &'a [u32]) -> Self {
        self.source = Some(Source::SpirV(words));
        self
    }

    /// Selects the entry point to compile. Defaults to the shader's only compute
    /// entry point for WGSL, and to `"main"` for SPIR-V.
    #[must_use]
    pub const fn entry_point(mut self, name: &'a str) -> Self {
        self.entry_point = Some(name);
        self
    }

    /// Declares the descriptor layout explicitly, overriding reflection.
    #[must_use]
    pub fn bindings(mut self, bindings: impl Into<Vec<BindingType>>) -> Self {
        self.bindings = Some(bindings.into());
        self
    }

    /// Declares the push constant block size in bytes, overriding reflection.
    #[must_use]
    pub const fn push_constant_size(mut self, bytes: u32) -> Self {
        self.push_constant_size = Some(bytes);
        self
    }

    /// Declares the push constant block by type, overriding reflection.
    ///
    /// A `P` larger than `u32::MAX` cannot be expressed in Vulkan at all. Rather than
    /// making this builder method fallible for a case no real type hits, the size
    /// saturates to `u32::MAX`, which is far above every device's
    /// `maxPushConstantsSize` and so is always rejected by [`Self::build`] with
    /// [`Error::PushConstantLimit`].
    #[must_use]
    pub fn push_constants<P: ShaderType>(self) -> Self {
        let size = match u32::try_from(size_of::<P>()) {
            Ok(s) => s,
            Err(err) => {
                tracing::trace!(error = %err, "Push constants size exceeds u32; clamping to u32::MAX");
                u32::MAX
            }
        };
        self.push_constant_size(size)
    }

    /// Declares the shader's `@workgroup_size`, overriding reflection.
    ///
    /// Only used to translate item counts into workgroup counts in
    /// [`Kernel::linear`] and [`Kernel::grid`].
    #[must_use]
    pub const fn workgroup_size(mut self, size: [u32; 3]) -> Self {
        self.workgroup_size = Some(size);
        self
    }

    /// Sets a specialization constant for this kernel.
    #[must_use]
    pub fn spec_constant<T: bytemuck::Pod>(mut self, id: u32, value: T) -> Self {
        self.spec_constants
            .push(SpecializationConstant::new(id, value));
        self
    }

    /// Sets multiple specialization constants for this kernel.
    #[must_use]
    pub fn spec_constants(
        mut self,
        constants: impl IntoIterator<Item = SpecializationConstant>,
    ) -> Self {
        self.spec_constants.extend(constants);
        self
    }

    /// Compiles the shader and creates the compute pipeline.
    ///
    /// # Errors
    ///
    /// Returns [`Error::MissingKernelInfo`] if required information was not supplied,
    /// [`Error::ShaderCompilation`] or [`Error::Reflection`] if the shader is invalid,
    /// [`Error::PushConstantLimit`] if the push constant block is too large for the
    /// device, and [`Error::Vulkan`] if pipeline creation fails.
    pub fn build(self) -> Result<Kernel> {
        let source = self.source.clone().ok_or(Error::MissingKernelInfo {
            field: "wgsl` or `spirv",
        })?;

        let built = match source {
            #[cfg(feature = "wgsl")]
            Source::Wgsl(src) => self.compile_wgsl(
                &wgsl_tmpl::lower_dialect(src, wgsl_tmpl::TargetDialect::Vulkan).source,
            )?,
            #[cfg(feature = "wgsl")]
            Source::Template(template) => self.compile_wgsl(
                &template
                    .expand_for(wgsl_tmpl::TargetDialect::Vulkan)?
                    .source,
            )?,
            Source::SpirV(words) => Built {
                id: self.id.unwrap_or(DEFAULT_KERNEL_ID),
                words: words.to_vec(),
                bindings: self
                    .bindings
                    .clone()
                    .ok_or(Error::MissingKernelInfo { field: "bindings" })?
                    .into_iter()
                    // Raw SPIR-V is not reflected, so all we know is the descriptor
                    // class the caller declared. Names and types stay unknown, which
                    // disables name-checked dispatch and layout checking for this
                    // kernel rather than pretending to verify something.
                    .map(|kind| BindingInfo {
                        name: None,
                        kind: kind.canonical_descriptor_kind(),
                        is_write: kind.is_write_default(),
                        ty: None,
                    })
                    .collect(),
                // "Not declared" can only mean "this shader has no push constants".
                // Declaring a block the shader does not have would be rejected by the
                // driver at pipeline creation.
                push_constant_size: self.push_constant_size.unwrap_or_else(|| {
                    tracing::trace!("No push constants declared in SPIR-V; defaulting to 0");
                    0
                }),
                #[cfg(feature = "wgsl")]
                push_constants: None,
                workgroup_size: self.workgroup_size.ok_or(Error::MissingKernelInfo {
                    field: "workgroup_size",
                })?,
                // `main` is the near-universal convention for a SPIR-V entry point. If
                // the module does not contain one, pipeline creation fails with a
                // driver error naming the missing entry point.
                entry_point: self.entry_point.unwrap_or("main").to_owned(),
                spec_constants: self.spec_constants.clone(),
            },
        };

        Kernel::create(&self.ctx.inner, &built)
    }

    /// Compiles expanded WGSL, letting explicit builder settings override reflection.
    #[cfg(feature = "wgsl")]
    fn compile_wgsl(&self, source: &str) -> Result<Built> {
        let (words, layout) = crate::vulkan::reflect::compile_wgsl_with_cache(
            self.ctx.inner.prebaked_spirv_tables(),
            self.ctx.inner.spirv_cache_dir(),
            source,
            self.entry_point,
        )?;

        // An explicit `bindings` override replaces the reflected descriptor classes.
        // The reflected types are dropped along with them: they describe the shader the
        // caller has just told us to disregard, so checking against them would report
        // mismatches the caller deliberately opted out of.
        let bindings = match self.bindings.clone() {
            Some(kinds) => kinds
                .into_iter()
                .map(|kind| BindingInfo {
                    name: None,
                    kind: kind.canonical_descriptor_kind(),
                    is_write: kind.is_write_default(),
                    ty: None,
                })
                .collect(),
            None => layout.bindings,
        };

        let (push_constant_size, push_constants) = match self.push_constant_size {
            Some(size) => (size, None),
            None => (
                reflected_push_constant_size(layout.push_constants.as_ref())?,
                layout.push_constants,
            ),
        };

        Ok(Built {
            id: self.id.unwrap_or(DEFAULT_KERNEL_ID),
            words,
            bindings,
            push_constant_size,
            push_constants,
            workgroup_size: self.workgroup_size.unwrap_or(layout.workgroup_size),
            entry_point: layout.entry_point,
            spec_constants: self.spec_constants.clone(),
        })
    }
}

use super::Built;

/// Size of a reflected push constant block, in the `u32` Vulkan expects.
#[cfg(feature = "wgsl")]
fn reflected_push_constant_size(block: Option<&ReflectedType>) -> Result<u32> {
    let Some(block) = block else {
        return Ok(0);
    };
    let size = block.size().ok_or_else(|| {
        Error::Reflection(
            "a push constant block must be a sized type, but this one is \
             runtime-sized"
                .to_owned(),
        )
    })?;
    u32::try_from(size).map_err(|_err| Error::PushConstantLimit {
        size: u32::MAX,
        limit: u32::MAX,
    })
}
