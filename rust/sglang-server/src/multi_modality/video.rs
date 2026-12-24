//! In-process FFmpeg video decoding. The C shim owns FFmpeg's ABI; Rust only
//! borrows each packed RGB frame for the duration of the callback.

pub(crate) struct Frame<'a> {
    pub rgb: &'a [u8],
    pub width: usize,
    pub height: usize,
    pub sample_index: usize,
    pub sample_count: usize,
    pub time_s: f64,
}

#[cfg(penny_video)]
mod native {
    use super::Frame;
    use std::ffi::c_void;
    use std::os::raw::{c_char, c_int};
    use std::panic::{AssertUnwindSafe, catch_unwind};

    unsafe extern "C" {
        fn penny_video_decode(
            data: *const u8,
            size: i64,
            use_device: c_int,
            device: u32,
            callback: Option<
                unsafe extern "C" fn(
                    rgb: *const u8,
                    width: c_int,
                    height: c_int,
                    sample_index: u64,
                    sample_count: u64,
                    time_s: f64,
                    opaque: *mut c_void,
                ) -> c_int,
            >,
            opaque: *mut c_void,
            error: *mut c_char,
            error_size: usize,
        ) -> c_int;
    }

    struct CallbackState<'a> {
        on_frame: &'a mut dyn FnMut(Frame<'_>) -> Result<(), String>,
        error: Option<String>,
    }

    // C calls this function synchronously. Catch every panic so no Rust
    // unwind can cross the C ABI; the C side stops decoding on a nonzero return.
    unsafe extern "C" fn frame_callback(
        rgb: *const u8,
        width: c_int,
        height: c_int,
        sample_index: u64,
        sample_count: u64,
        time_s: f64,
        opaque: *mut c_void,
    ) -> c_int {
        if opaque.is_null() {
            return -1;
        }
        catch_unwind(AssertUnwindSafe(|| {
            let state = unsafe { &mut *(opaque as *mut CallbackState) };
            let result = (|| -> Result<(), String> {
                if rgb.is_null() {
                    return Err("native decoder returned a null RGB buffer".into());
                }
                let width = usize::try_from(width)
                    .map_err(|_| "native decoder returned a negative width".to_string())?;
                let height = usize::try_from(height)
                    .map_err(|_| "native decoder returned a negative height".to_string())?;
                if width == 0 || height == 0 {
                    return Err("native decoder returned empty dimensions".into());
                }
                let sample_index = usize::try_from(sample_index)
                    .map_err(|_| "native sample index does not fit usize".to_string())?;
                let sample_count = usize::try_from(sample_count)
                    .map_err(|_| "native sample count does not fit usize".to_string())?;
                if !time_s.is_finite() || time_s < 0.0 {
                    return Err("native decoder returned an invalid frame time".into());
                }
                let len = width
                    .checked_mul(height)
                    .and_then(|pixels| pixels.checked_mul(3))
                    .ok_or_else(|| "native RGB dimensions overflow".to_string())?;
                let rgb = unsafe { std::slice::from_raw_parts(rgb, len) };
                (state.on_frame)(Frame {
                    rgb,
                    width,
                    height,
                    sample_index,
                    sample_count,
                    time_s,
                })
            })();
            match result {
                Ok(()) => 0,
                Err(error) => {
                    state.error = Some(error);
                    -1
                }
            }
        }))
        .unwrap_or(-1)
    }

    pub(super) fn decode(
        bytes: &[u8],
        device: Option<u32>,
        on_frame: &mut dyn FnMut(Frame<'_>) -> Result<(), String>,
    ) -> Result<(), String> {
        static DECODE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = DECODE_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let size = i64::try_from(bytes.len())
            .map_err(|_| "video input is too large for the native decoder".to_string())?;
        let mut state = CallbackState {
            on_frame,
            error: None,
        };
        let mut error = vec![0u8; 2048];
        let status = unsafe {
            penny_video_decode(
                bytes.as_ptr(),
                size,
                if device.is_some() { 1 } else { 0 },
                device.unwrap_or(0),
                Some(frame_callback),
                &mut state as *mut CallbackState as *mut c_void,
                error.as_mut_ptr().cast::<c_char>(),
                error.len(),
            )
        };
        if let Some(error) = state.error.take() {
            return Err(error);
        }
        if status != 0 {
            let end = error
                .iter()
                .position(|byte| *byte == 0)
                .unwrap_or(error.len());
            let message = String::from_utf8_lossy(&error[..end]);
            return Err(if message.is_empty() {
                "native video decoding failed".to_string()
            } else {
                message.into_owned()
            });
        }
        Ok(())
    }
}

pub(crate) fn decode(
    bytes: &[u8],
    device: Option<u32>,
    on_frame: &mut dyn FnMut(Frame<'_>) -> Result<(), String>,
) -> Result<(), String> {
    #[cfg(penny_video)]
    {
        native::decode(bytes, device, on_frame)
    }
    #[cfg(not(penny_video))]
    {
        let _ = (bytes, device, on_frame);
        Err("video decoding unavailable: the server was built without FFmpeg development headers; install libavformat, libavcodec, libavutil and libswscale headers (pkg-config or C_INCLUDE_PATH) and rebuild".into())
    }
}
