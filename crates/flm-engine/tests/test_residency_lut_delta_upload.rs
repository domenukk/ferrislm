// verification-level: V5
//! Acceptance test for `L100.E.1`: Delta upload of the device residency LUT.
//!
//! Asserts H2D bytes per sync == `changed_rows × 512 B` (byte-counting mock device)
//! and identical device LUT contents versus full upload.
#![cfg(test)]

use std::sync::{
    Arc, RwLock,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};

use flm_common::{ExpertId, LayerIdx, SlotId};
use flm_engine::GpuDecodeState;
use flm_stream::DeviceResidencyLut;
use gpu_compute::{BindingType, BufferHandle, DeviceBuffer, DeviceError, TypedBuffer};

/// Byte-counting mock device buffer tracking all host-to-device writes.
#[derive(Debug)]
struct ByteCountingDeviceBuffer {
    data: RwLock<Vec<u8>>,
    size_bytes: u64,
    h2d_bytes_transferred: AtomicUsize,
}

impl ByteCountingDeviceBuffer {
    fn new(size_bytes: usize) -> Self {
        Self {
            data: RwLock::new(vec![0u8; size_bytes]),
            size_bytes: size_bytes as u64,
            h2d_bytes_transferred: AtomicUsize::new(0),
        }
    }

    fn reset_bytes_transferred(&self) {
        self.h2d_bytes_transferred.store(0, Ordering::SeqCst);
    }

    fn bytes_transferred(&self) -> usize {
        self.h2d_bytes_transferred.load(Ordering::SeqCst)
    }

    fn read_contents_u32(&self) -> Vec<u32> {
        let guard = self
            .data
            .read()
            .expect("ByteCountingDeviceBuffer lock poisoned");
        bytemuck::cast_slice(&guard).to_vec()
    }
}

impl DeviceBuffer for ByteCountingDeviceBuffer {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn handle(&self) -> BufferHandle {
        BufferHandle(0xBEEF_100E)
    }

    fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    fn write_bytes(&self, offset: u64, data: &[u8]) -> Result<(), DeviceError> {
        let Ok(start) = usize::try_from(offset) else {
            return Err(DeviceError::OutOfBounds {
                offset,
                size: u64::try_from(data.len()).expect("data.len() fits in u64"),
                buffer_size: self.size_bytes,
            });
        };
        let end = start.saturating_add(data.len());
        let Ok(buffer_size_usize) = usize::try_from(self.size_bytes) else {
            return Err(DeviceError::OutOfBounds {
                offset,
                size: u64::try_from(data.len()).expect("data.len() fits in u64"),
                buffer_size: self.size_bytes,
            });
        };
        if end > buffer_size_usize {
            return Err(DeviceError::OutOfBounds {
                offset,
                size: u64::try_from(data.len()).expect("data.len() fits in u64"),
                buffer_size: self.size_bytes,
            });
        }
        self.data
            .write()
            .expect("ByteCountingDeviceBuffer lock poisoned")[start..end]
            .copy_from_slice(data);
        self.h2d_bytes_transferred
            .fetch_add(data.len(), Ordering::SeqCst);
        Ok(())
    }

    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), DeviceError> {
        let Ok(start) = usize::try_from(offset) else {
            return Err(DeviceError::OutOfBounds {
                offset,
                size: u64::try_from(out.len()).expect("out.len() fits in u64"),
                buffer_size: self.size_bytes,
            });
        };
        let end = start.saturating_add(out.len());
        let Ok(buffer_size_usize) = usize::try_from(self.size_bytes) else {
            return Err(DeviceError::OutOfBounds {
                offset,
                size: u64::try_from(out.len()).expect("out.len() fits in u64"),
                buffer_size: self.size_bytes,
            });
        };
        if end > buffer_size_usize {
            return Err(DeviceError::OutOfBounds {
                offset,
                size: u64::try_from(out.len()).expect("out.len() fits in u64"),
                buffer_size: self.size_bytes,
            });
        }
        out.copy_from_slice(
            &self
                .data
                .read()
                .expect("ByteCountingDeviceBuffer lock poisoned")[start..end],
        );
        Ok(())
    }
}

const TEST_NUM_LAYERS: usize = 16;
const EXPERTS_PER_LAYER: usize = 128;
const BYTES_PER_U32: usize = 4;
const ROW_BYTES: usize = EXPERTS_PER_LAYER * BYTES_PER_U32; // 512 B per layer

#[test]
fn test_residency_lut_delta_upload() -> flm_common::Result<()> {
    let total_elements = TEST_NUM_LAYERS * EXPERTS_PER_LAYER;
    let total_bytes = total_elements * BYTES_PER_U32;
    assert_eq!(ROW_BYTES, 512, "Row bytes must be 512 B for 128 experts");

    let counting_device = Arc::new(ByteCountingDeviceBuffer::new(total_bytes));
    let typed_buf = TypedBuffer::<u32>::from_raw(counting_device.clone(), BindingType::Storage)
        .map_err(|e| flm_common::Error::Compute(format!("from_raw failed: {e}")))?;
    let synced_gen = AtomicU64::new(0);

    let mut lut = DeviceResidencyLut::new(TEST_NUM_LAYERS, EXPERTS_PER_LAYER);

    // Initial sync: uploads all 16 layers (full table)
    let uploaded = GpuDecodeState::sync_residency_lut_into(&typed_buf, &synced_gen, &lut)?;
    assert_eq!(uploaded, TEST_NUM_LAYERS);
    assert_eq!(
        counting_device.bytes_transferred(),
        TEST_NUM_LAYERS * ROW_BYTES,
        "Initial sync must transfer entire LUT ({total_bytes} bytes)"
    );

    // No-mutation sync: 0 rows changed, 0 bytes transferred
    counting_device.reset_bytes_transferred();
    let uploaded = GpuDecodeState::sync_residency_lut_into(&typed_buf, &synced_gen, &lut)?;
    assert_eq!(uploaded, 0);
    assert_eq!(
        counting_device.bytes_transferred(),
        0,
        "No-op sync must transfer 0 bytes"
    );

    // Mutate 1 layer: admit expert 42 in layer 3
    lut.admit(LayerIdx::new(3), ExpertId::new(42), SlotId::new(10));
    counting_device.reset_bytes_transferred();
    let uploaded = GpuDecodeState::sync_residency_lut_into(&typed_buf, &synced_gen, &lut)?;
    assert_eq!(uploaded, 1);
    assert_eq!(
        counting_device.bytes_transferred(),
        ROW_BYTES,
        "Mutating 1 layer must transfer exactly 1 x 512 B = 512 B"
    );

    // Mutate 2 layers: admit in layer 5, evict in layer 3 (was admitted above)
    lut.admit(LayerIdx::new(5), ExpertId::new(17), SlotId::new(24));
    lut.evict(LayerIdx::new(3), ExpertId::new(42));
    counting_device.reset_bytes_transferred();
    let uploaded = GpuDecodeState::sync_residency_lut_into(&typed_buf, &synced_gen, &lut)?;
    assert_eq!(uploaded, 2);
    assert_eq!(
        counting_device.bytes_transferred(),
        2 * ROW_BYTES,
        "Mutating 2 layers must transfer exactly 2 x 512 B = 1024 B"
    );

    // Mutate 3 layers: admit in layer 0, layer 7, layer 15
    lut.admit(LayerIdx::new(0), ExpertId::new(1), SlotId::new(1));
    lut.admit(LayerIdx::new(7), ExpertId::new(2), SlotId::new(2));
    lut.admit(LayerIdx::new(15), ExpertId::new(3), SlotId::new(3));
    counting_device.reset_bytes_transferred();
    let uploaded = GpuDecodeState::sync_residency_lut_into(&typed_buf, &synced_gen, &lut)?;
    assert_eq!(uploaded, 3);
    assert_eq!(
        counting_device.bytes_transferred(),
        3 * ROW_BYTES,
        "Mutating 3 layers must transfer exactly 3 x 512 B = 1536 B"
    );

    // Device buffer contents after delta upload must match host LUT slice
    let delta_contents = counting_device.read_contents_u32();
    assert_eq!(
        delta_contents.as_slice(),
        lut.as_slice(),
        "Delta-uploaded device buffer must match host LUT contents"
    );

    // Verify identical device contents versus full upload baseline
    let full_counting_device = Arc::new(ByteCountingDeviceBuffer::new(total_bytes));
    let full_typed_buf =
        TypedBuffer::<u32>::from_raw(full_counting_device.clone(), BindingType::Storage)
            .map_err(|e| flm_common::Error::Compute(format!("from_raw failed: {e}")))?;
    let full_synced_gen = AtomicU64::new(0);

    let full_uploaded =
        GpuDecodeState::sync_residency_lut_full_into(&full_typed_buf, &full_synced_gen, &lut)?;
    assert_eq!(full_uploaded, TEST_NUM_LAYERS);
    assert_eq!(
        full_counting_device.bytes_transferred(),
        TEST_NUM_LAYERS * ROW_BYTES,
        "Full upload must transfer all layers ({total_bytes} bytes)"
    );

    let full_contents = full_counting_device.read_contents_u32();
    assert_eq!(
        delta_contents, full_contents,
        "Device LUT contents from delta upload must be byte-for-byte identical to full upload"
    );

    // Generation counter wrap recovery: if synced_gen > lut.generation, falls back to full upload
    synced_gen.store(lut.generation().saturating_add(100), Ordering::SeqCst);
    counting_device.reset_bytes_transferred();
    let uploaded = GpuDecodeState::sync_residency_lut_into(&typed_buf, &synced_gen, &lut)?;
    assert_eq!(
        uploaded, TEST_NUM_LAYERS,
        "Generation counter wrap must trigger full upload fallback"
    );
    assert_eq!(
        counting_device.bytes_transferred(),
        TEST_NUM_LAYERS * ROW_BYTES
    );
    assert_eq!(counting_device.read_contents_u32(), full_contents);

    Ok(())
}
