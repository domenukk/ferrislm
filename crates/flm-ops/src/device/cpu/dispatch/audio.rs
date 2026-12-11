//! CPU dispatch for audio processing kernels (STFT and Mel filterbank projection).

use gpu_compute::{buffer::BufferRef, error::DeviceError};

use super::common::{extract_params, get_binding, read_f32_vec, write_f32_slice};
use crate::kernels::stft_mel::{StftMelParams, stft_mel_cpu};

const ERR_STFT_MEL_FAIL: &str = "stft_mel CPU execution failed";

pub(super) fn dispatch_stft_mel(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: StftMelParams = extract_params(params)?;
    let in_audio_ref = get_binding(bindings, 0)?;
    let mel_filters_ref = get_binding(bindings, 1)?;
    let out_mel_ref = get_binding(bindings, 2)?;

    let audio = read_f32_vec(in_audio_ref)?;
    let mel_filters = read_f32_vec(mel_filters_ref)?;

    let total_required = (p.num_frames as usize).saturating_mul(p.n_mels as usize);
    let mut out_mel = vec![0.0f32; total_required];

    stft_mel_cpu(&audio, &mel_filters, &p, &mut out_mel).map_err(|err| {
        DeviceError::ExecutionFailed {
            reason: format!("{ERR_STFT_MEL_FAIL}: {err}"),
        }
    })?;

    write_f32_slice(out_mel_ref, &out_mel)?;
    Ok(())
}
