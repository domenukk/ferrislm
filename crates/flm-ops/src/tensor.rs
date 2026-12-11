//! GPU Tensor representations and memory bindings.

use std::sync::Arc;

use flm_common::{DType, Error, Result, Shape, TokenId};
use gpu_compute::{
    Binding,
    buffer::{BufferDesc, BufferRef, DeviceBuffer},
    device::ComputeDevice,
    layout::{BindingType, ShaderType, TypeLayout},
};

const ERR_MISMATCH_NUMEL_DATA: &str = "shape numel does not match data length";
const ERR_SIZE_OVERFLOW: &str = "tensor size in bytes exceeds addressable range";
const ERR_NOT_F32: &str = "tensor is not F32";
#[cfg(feature = "f16")]
const ERR_NOT_F16: &str = "tensor is not F16";
const ERR_NOT_U32: &str = "tensor is not U32";

const TYPE_NAME_F32: &str = "f32";
const TYPE_NAME_F16: &str = "f16";
const TYPE_NAME_BF16: &str = "bf16";
const TYPE_NAME_U32: &str = "u32";
const TYPE_NAME_I32: &str = "i32";
const TYPE_NAME_U8: &str = "u8";

/// Backing storage for a GPU tensor, backed by a [`DeviceBuffer`].
pub type TensorStorage = Arc<dyn DeviceBuffer>;

/// A typed, shaped tensor resident on a compute device.
#[derive(Debug, Clone)]
pub struct GpuTensor {
    /// Context that created and owns the memory.
    pub context: Arc<dyn ComputeDevice>,
    /// Underlying storage buffer.
    pub storage: Arc<dyn DeviceBuffer>,
    /// Offset within the buffer in bytes.
    pub offset: u64,
    /// Tensor data type.
    pub dtype: DType,
    /// Tensor shape.
    pub shape: Shape,
}

impl Binding for GpuTensor {
    fn binding_type(&self) -> BindingType {
        BindingType::Storage
    }

    fn buffer(&self) -> &dyn DeviceBuffer {
        self.storage.as_ref()
    }

    fn offset_bytes(&self) -> u64 {
        self.offset
    }

    fn size_bytes(&self) -> u64 {
        match u64::try_from(self.size_bytes()) {
            Ok(bytes) => bytes,
            Err(err) => {
                tracing::error!("Tensor size_bytes overflow: {err}");
                0
            }
        }
    }

    fn element_layout(&self) -> &'static TypeLayout {
        Self::element_layout_for_dtype(self.dtype)
    }

    fn element_count(&self) -> usize {
        self.numel()
    }

    fn element_type_name(&self) -> &'static str {
        Self::element_type_name_for_dtype(self.dtype)
    }
}

impl GpuTensor {
    const fn element_layout_for_dtype(dtype: DType) -> &'static TypeLayout {
        match dtype {
            DType::F32 => &f32::LAYOUT,
            #[cfg(feature = "f16")]
            DType::F16 => &half::f16::LAYOUT,
            DType::U32 => &u32::LAYOUT,
            DType::I32 => &i32::LAYOUT,
            DType::U8 => &u8::LAYOUT,
            _ => &u8::LAYOUT,
        }
    }

    const fn element_type_name_for_dtype(dtype: DType) -> &'static str {
        match dtype {
            DType::F32 => TYPE_NAME_F32,
            DType::F16 => TYPE_NAME_F16,
            DType::BF16 => TYPE_NAME_BF16,
            DType::U32 => TYPE_NAME_U32,
            DType::I32 => TYPE_NAME_I32,
            DType::U8 => TYPE_NAME_U8,
            _ => dtype.as_safetensors_str(),
        }
    }

    /// Allocate an uninitialized tensor for the given [`DType`].
    ///
    /// # Errors
    /// Returns an error if GPU buffer allocation fails.
    pub fn alloc_dtype(
        context: Arc<dyn ComputeDevice>,
        shape: Shape,
        dtype: DType,
    ) -> Result<Self> {
        let num_elements = shape.numel()?;
        let sz = num_elements
            .checked_mul(dtype.size_bytes())
            .ok_or_else(|| Error::Compute(ERR_SIZE_OVERFLOW.to_owned()))?;
        let size_bytes = u64::try_from(sz)
            .map_err(|err| Error::Compute(format!("{ERR_SIZE_OVERFLOW}: {err}")))?;

        let desc = BufferDesc::storage(size_bytes);
        let storage = context.alloc(&desc)?;

        Ok(Self {
            context,
            storage,
            offset: 0,
            dtype,
            shape,
        })
    }

    /// Allocate an uninitialized / zeroed F32 tensor on the GPU.
    ///
    /// # Errors
    /// Returns an error if GPU buffer allocation fails.
    pub fn alloc_f32(context: Arc<dyn ComputeDevice>, shape: Shape) -> Result<Self> {
        Self::alloc_dtype(context, shape, DType::F32)
    }

    /// Allocate an uninitialized / zeroed F16 tensor on the GPU.
    ///
    /// # Errors
    /// Returns an error if GPU buffer allocation fails.
    #[cfg(feature = "f16")]
    pub fn alloc_f16(context: Arc<dyn ComputeDevice>, shape: Shape) -> Result<Self> {
        Self::alloc_dtype(context, shape, DType::F16)
    }

    /// Allocate an uninitialized / zeroed U32 tensor on the GPU.
    ///
    /// # Errors
    /// Returns an error if GPU buffer allocation fails.
    pub fn alloc_u32(context: Arc<dyn ComputeDevice>, shape: Shape) -> Result<Self> {
        Self::alloc_dtype(context, shape, DType::U32)
    }

    fn from_bytes(
        context: Arc<dyn ComputeDevice>,
        shape: Shape,
        dtype: DType,
        bytes: &[u8],
    ) -> Result<Self> {
        let tensor = Self::alloc_dtype(context, shape, dtype)?;
        tensor.storage.write_bytes(tensor.offset, bytes)?;
        Ok(tensor)
    }

    /// Allocate a new F32 tensor initialized from host slice.
    ///
    /// # Errors
    /// Returns an error if shape numel does not match data length or buffer allocation fails.
    pub fn from_f32(context: Arc<dyn ComputeDevice>, shape: Shape, data: &[f32]) -> Result<Self> {
        let n = shape.numel()?;
        if n != data.len() {
            return Err(Error::InvalidShape(format!(
                "{ERR_MISMATCH_NUMEL_DATA}: {n} != {}",
                data.len()
            )));
        }
        Self::from_bytes(context, shape, DType::F32, bytemuck::cast_slice(data))
    }

    /// Allocate a new F16 tensor initialized from host slice.
    ///
    /// # Errors
    /// Returns an error if shape numel does not match data length or buffer allocation fails.
    #[cfg(feature = "f16")]
    pub fn from_f16(
        context: Arc<dyn ComputeDevice>,
        shape: Shape,
        data: &[half::f16],
    ) -> Result<Self> {
        let n = shape.numel()?;
        if n != data.len() {
            return Err(Error::InvalidShape(format!(
                "{ERR_MISMATCH_NUMEL_DATA}: {n} != {}",
                data.len()
            )));
        }
        Self::from_bytes(context, shape, DType::F16, bytemuck::cast_slice(data))
    }

    /// Allocate a new U32 tensor initialized from host slice.
    ///
    /// # Errors
    /// Returns an error if shape numel does not match data length or buffer allocation fails.
    pub fn from_u32(context: Arc<dyn ComputeDevice>, shape: Shape, data: &[u32]) -> Result<Self> {
        let n = shape.numel()?;
        if n != data.len() {
            return Err(Error::InvalidShape(format!(
                "{ERR_MISMATCH_NUMEL_DATA}: {n} != {}",
                data.len()
            )));
        }
        Self::from_bytes(context, shape, DType::U32, bytemuck::cast_slice(data))
    }

    /// Allocate a new U32 tensor initialized from a slice of strongly-typed [`TokenId`]s.
    ///
    /// # Errors
    /// Returns an error if shape numel does not match data length or buffer allocation fails.
    pub fn from_tokens(
        context: Arc<dyn ComputeDevice>,
        shape: Shape,
        tokens: &[TokenId],
    ) -> Result<Self> {
        let u32_data: Vec<u32> = tokens.iter().copied().map(u32::from).collect();
        Self::from_u32(context, shape, &u32_data)
    }

    /// Write F32 data into the GPU tensor.
    ///
    /// # Errors
    /// Returns an error if dtype is not F32, data length exceeds tensor capacity, or write fails.
    pub fn write_f32(&self, data: &[f32]) -> Result<()> {
        if self.dtype != DType::F32 {
            return Err(Error::InvalidDType(ERR_NOT_F32.to_owned()));
        }
        self.storage
            .write_bytes(self.offset, bytemuck::cast_slice(data))?;
        Ok(())
    }

    fn read_into_bytes(
        &self,
        expected: DType,
        err_msg: &'static str,
        out: &mut [u8],
    ) -> Result<()> {
        if self.dtype != expected {
            return Err(Error::InvalidDType(err_msg.to_owned()));
        }
        self.storage.read_bytes(self.offset, out)?;
        Ok(())
    }

    /// Read all elements back to the host as `Vec<f32>`.
    ///
    /// # Errors
    /// Returns an error if the tensor dtype is not F32 or reading from GPU buffer fails.
    pub fn read_f32(&self) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; self.numel()];
        self.read_into_bytes(DType::F32, ERR_NOT_F32, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    /// Read all elements back to the host as `Vec<half::f16>`.
    ///
    /// # Errors
    /// Returns an error if the tensor dtype is not F16 or reading from GPU buffer fails.
    #[cfg(feature = "f16")]
    pub fn read_f16(&self) -> Result<Vec<half::f16>> {
        let mut out = vec![half::f16::ZERO; self.numel()];
        self.read_into_bytes(DType::F16, ERR_NOT_F16, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    /// Read all elements back to the host as `Vec<u32>`.
    ///
    /// # Errors
    /// Returns an error if the tensor dtype is not U32 or reading from GPU buffer fails.
    pub fn read_u32(&self) -> Result<Vec<u32>> {
        let mut out = vec![0u32; self.numel()];
        self.read_into_bytes(DType::U32, ERR_NOT_U32, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    /// Read all elements back to the host as strongly-typed `Vec<TokenId>`.
    ///
    /// # Errors
    /// Returns an error if the tensor dtype is not U32 or reading from GPU buffer fails.
    pub fn read_tokens(&self) -> Result<Vec<TokenId>> {
        let u32s = self.read_u32()?;
        Ok(u32s.into_iter().map(TokenId::new).collect())
    }

    /// Returns the compute device associated with this tensor.
    #[must_use]
    pub const fn device(&self) -> &Arc<dyn ComputeDevice> {
        &self.context
    }

    /// Total number of elements.
    #[must_use]
    pub fn numel(&self) -> usize {
        match self.shape.numel() {
            Ok(n) => n,
            Err(err) => {
                tracing::error!("Failed to compute tensor numel: {err}");
                0
            }
        }
    }

    /// Total size in bytes.
    #[must_use]
    pub fn size_bytes(&self) -> usize {
        self.numel() * self.dtype.size_bytes()
    }

    /// Access the underlying [`DeviceBuffer`].
    #[must_use]
    pub fn device_buffer(&self) -> &dyn DeviceBuffer {
        self.storage.as_ref()
    }

    /// Returns a [`BufferRef`] representing this tensor's bound slice.
    #[must_use]
    pub fn as_buffer_ref(&self) -> BufferRef<'_> {
        let len_bytes = match u64::try_from(self.size_bytes()) {
            Ok(bytes) => bytes,
            Err(err) => {
                tracing::error!("Tensor len_bytes overflow: {err}");
                0
            }
        };
        BufferRef {
            buffer: self.storage.as_ref(),
            offset_bytes: self.offset,
            len_bytes,
        }
    }
}
