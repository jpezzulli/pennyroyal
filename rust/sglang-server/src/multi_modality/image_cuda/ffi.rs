use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::ptr::{null, null_mut};

/// A dlopen handle is kept as an integer so the owning backend remains Send.
pub(super) struct Library {
    handle: usize,
}

impl Library {
    pub(super) fn open(names: &[&str], label: &str) -> Result<Self, String> {
        let mut errors = Vec::new();
        for name in names {
            let name_c = CString::new(*name).expect("static library name");
            let handle =
                unsafe { libc::dlopen(name_c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if !handle.is_null() {
                return Ok(Self {
                    handle: handle as usize,
                });
            }
            let error = unsafe { libc::dlerror() };
            let message = if error.is_null() {
                "unknown loader error".to_string()
            } else {
                unsafe { CStr::from_ptr(error) }
                    .to_string_lossy()
                    .into_owned()
            };
            errors.push(format!("{name}: {message}"));
        }
        Err(format!(
            "unable to load {label}; tried {}",
            errors.join(", ")
        ))
    }

    fn symbol(&self, name: &str) -> Result<*mut c_void, String> {
        let name_c = CString::new(name).expect("static symbol name");
        let pointer = unsafe { libc::dlsym(self.handle as *mut c_void, name_c.as_ptr()) };
        if pointer.is_null() {
            Err(format!("missing dynamic symbol {name}"))
        } else {
            Ok(pointer)
        }
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        if self.handle != 0 {
            unsafe {
                libc::dlclose(self.handle as *mut c_void);
            }
        }
    }
}

macro_rules! symbol {
    ($library:expr, $name:literal, $ty:ty) => {{
        let pointer = $library.symbol($name)?;
        unsafe { std::mem::transmute::<*mut c_void, $ty>(pointer) }
    }};
}

#[derive(Clone, Copy)]
pub(super) struct CudaApi {
    pub init: unsafe extern "C" fn(c_uint) -> c_int,
    pub device_get: unsafe extern "C" fn(*mut c_int, c_int) -> c_int,
    pub device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int,
    pub primary_ctx_retain: unsafe extern "C" fn(*mut *mut c_void, c_int) -> c_int,
    pub primary_ctx_release: unsafe extern "C" fn(c_int) -> c_int,
    pub ctx_get_current: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
    pub ctx_set_current: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub mem_alloc: unsafe extern "C" fn(*mut u64, usize) -> c_int,
    pub mem_free: unsafe extern "C" fn(u64) -> c_int,
    pub memcpy_hto_d_async: unsafe extern "C" fn(u64, *const c_void, usize, *mut c_void) -> c_int,
    pub memcpy_dto_h_async: unsafe extern "C" fn(*mut c_void, u64, usize, *mut c_void) -> c_int,
    pub module_load_data: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int,
    pub module_unload: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub module_get_function:
        unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int,
    pub stream_create: unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int,
    pub stream_destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub stream_synchronize: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub launch_kernel: unsafe extern "C" fn(
        *mut c_void,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> c_int,
    pub get_error_string: unsafe extern "C" fn(c_int, *mut *const c_char) -> c_int,
}

impl CudaApi {
    pub(super) fn load(library: &Library) -> Result<Self, String> {
        Ok(Self {
            init: symbol!(library, "cuInit", unsafe extern "C" fn(c_uint) -> c_int),
            device_get: symbol!(
                library,
                "cuDeviceGet",
                unsafe extern "C" fn(*mut c_int, c_int) -> c_int
            ),
            device_get_attribute: symbol!(
                library,
                "cuDeviceGetAttribute",
                unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int
            ),
            primary_ctx_retain: symbol!(
                library,
                "cuDevicePrimaryCtxRetain",
                unsafe extern "C" fn(*mut *mut c_void, c_int) -> c_int
            ),
            primary_ctx_release: symbol!(
                library,
                "cuDevicePrimaryCtxRelease_v2",
                unsafe extern "C" fn(c_int) -> c_int
            ),
            ctx_get_current: symbol!(
                library,
                "cuCtxGetCurrent",
                unsafe extern "C" fn(*mut *mut c_void) -> c_int
            ),
            ctx_set_current: symbol!(
                library,
                "cuCtxSetCurrent",
                unsafe extern "C" fn(*mut c_void) -> c_int
            ),
            mem_alloc: symbol!(
                library,
                "cuMemAlloc_v2",
                unsafe extern "C" fn(*mut u64, usize) -> c_int
            ),
            mem_free: symbol!(library, "cuMemFree_v2", unsafe extern "C" fn(u64) -> c_int),
            memcpy_hto_d_async: symbol!(
                library,
                "cuMemcpyHtoDAsync_v2",
                unsafe extern "C" fn(u64, *const c_void, usize, *mut c_void) -> c_int
            ),
            memcpy_dto_h_async: symbol!(
                library,
                "cuMemcpyDtoHAsync_v2",
                unsafe extern "C" fn(*mut c_void, u64, usize, *mut c_void) -> c_int
            ),
            module_load_data: symbol!(
                library,
                "cuModuleLoadData",
                unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int
            ),
            module_unload: symbol!(
                library,
                "cuModuleUnload",
                unsafe extern "C" fn(*mut c_void) -> c_int
            ),
            module_get_function: symbol!(
                library,
                "cuModuleGetFunction",
                unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int
            ),
            stream_create: symbol!(
                library,
                "cuStreamCreate",
                unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int
            ),
            stream_destroy: symbol!(
                library,
                "cuStreamDestroy_v2",
                unsafe extern "C" fn(*mut c_void) -> c_int
            ),
            stream_synchronize: symbol!(
                library,
                "cuStreamSynchronize",
                unsafe extern "C" fn(*mut c_void) -> c_int
            ),
            launch_kernel: symbol!(
                library,
                "cuLaunchKernel",
                unsafe extern "C" fn(
                    *mut c_void,
                    c_uint,
                    c_uint,
                    c_uint,
                    c_uint,
                    c_uint,
                    c_uint,
                    c_uint,
                    *mut c_void,
                    *mut *mut c_void,
                    *mut *mut c_void,
                ) -> c_int
            ),
            get_error_string: symbol!(
                library,
                "cuGetErrorString",
                unsafe extern "C" fn(c_int, *mut *const c_char) -> c_int
            ),
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct NvrtcApi {
    create_program: unsafe extern "C" fn(
        *mut *mut c_void,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int,
    compile_program: unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int,
    get_program_log_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int,
    get_program_log: unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int,
    get_ptx_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int,
    get_ptx: unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int,
    destroy_program: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
    get_error_string: unsafe extern "C" fn(c_int) -> *const c_char,
}

impl NvrtcApi {
    pub(super) fn load(library: &Library) -> Result<Self, String> {
        Ok(Self {
            create_program: symbol!(
                library,
                "nvrtcCreateProgram",
                unsafe extern "C" fn(
                    *mut *mut c_void,
                    *const c_char,
                    *const c_char,
                    c_int,
                    *const *const c_char,
                    *const *const c_char,
                ) -> c_int
            ),
            compile_program: symbol!(
                library,
                "nvrtcCompileProgram",
                unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int
            ),
            get_program_log_size: symbol!(
                library,
                "nvrtcGetProgramLogSize",
                unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int
            ),
            get_program_log: symbol!(
                library,
                "nvrtcGetProgramLog",
                unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int
            ),
            get_ptx_size: symbol!(
                library,
                "nvrtcGetPTXSize",
                unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int
            ),
            get_ptx: symbol!(
                library,
                "nvrtcGetPTX",
                unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int
            ),
            destroy_program: symbol!(
                library,
                "nvrtcDestroyProgram",
                unsafe extern "C" fn(*mut *mut c_void) -> c_int
            ),
            get_error_string: symbol!(
                library,
                "nvrtcGetErrorString",
                unsafe extern "C" fn(c_int) -> *const c_char
            ),
        })
    }
}

#[repr(C)]
pub(super) struct NvjpegImage {
    pub channel: [*mut u8; 4],
    pub pitch: [usize; 4],
}

impl NvjpegImage {
    pub(super) fn new(pointer: u64, pitch: usize) -> Self {
        Self {
            channel: [pointer as *mut u8, null_mut(), null_mut(), null_mut()],
            pitch: [pitch, 0, 0, 0],
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct NvjpegApi {
    pub create: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
    pub destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub jpeg_state_create: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> c_int,
    pub jpeg_state_destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub get_image_info: unsafe extern "C" fn(
        *mut c_void,
        *const u8,
        usize,
        *mut c_int,
        *mut c_int,
        *mut c_int,
        *mut c_int,
    ) -> c_int,
    pub decode: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *const u8,
        usize,
        c_int,
        *mut NvjpegImage,
        *mut c_void,
    ) -> c_int,
}

impl NvjpegApi {
    pub(super) fn load(library: &Library) -> Result<Self, String> {
        Ok(Self {
            create: symbol!(
                library,
                "nvjpegCreateSimple",
                unsafe extern "C" fn(*mut *mut c_void) -> c_int
            ),
            destroy: symbol!(
                library,
                "nvjpegDestroy",
                unsafe extern "C" fn(*mut c_void) -> c_int
            ),
            jpeg_state_create: symbol!(
                library,
                "nvjpegJpegStateCreate",
                unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> c_int
            ),
            jpeg_state_destroy: symbol!(
                library,
                "nvjpegJpegStateDestroy",
                unsafe extern "C" fn(*mut c_void) -> c_int
            ),
            get_image_info: symbol!(
                library,
                "nvjpegGetImageInfo",
                unsafe extern "C" fn(
                    *mut c_void,
                    *const u8,
                    usize,
                    *mut c_int,
                    *mut c_int,
                    *mut c_int,
                    *mut c_int,
                ) -> c_int
            ),
            decode: symbol!(
                library,
                "nvjpegDecode",
                unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    *const u8,
                    usize,
                    c_int,
                    *mut NvjpegImage,
                    *mut c_void,
                ) -> c_int
            ),
        })
    }
}

pub(super) fn cuda_error(api: &CudaApi, operation: &str, code: c_int) -> String {
    let mut message = null();
    let ok = unsafe { (api.get_error_string)(code, &mut message) };
    if ok == 0 && !message.is_null() {
        if let Ok(message) = unsafe { CStr::from_ptr(message) }.to_str() {
            return format!("CUDA {operation} failed: {message} ({code})");
        }
    }
    format!("CUDA {operation} failed with error {code}")
}

pub(super) fn cuda_check(api: &CudaApi, operation: &str, code: c_int) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(cuda_error(api, operation, code))
    }
}

fn nvrtc_error(api: &NvrtcApi, operation: &str, code: c_int) -> String {
    let message = unsafe { (api.get_error_string)(code) };
    if message.is_null() {
        format!("NVRTC {operation} failed with error {code}")
    } else {
        format!(
            "NVRTC {operation} failed: {} ({code})",
            unsafe { CStr::from_ptr(message) }.to_string_lossy()
        )
    }
}

fn nvrtc_check(api: &NvrtcApi, operation: &str, code: c_int) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(nvrtc_error(api, operation, code))
    }
}

pub(super) fn nvjpeg_error(api: &NvjpegApi, operation: &str, status: c_int) -> String {
    let _ = api;
    format!("nvJPEG {operation} failed with status {status}")
}

pub(super) fn nvjpeg_check(api: &NvjpegApi, operation: &str, status: c_int) -> Result<(), String> {
    if status == 0 {
        Ok(())
    } else {
        Err(nvjpeg_error(api, operation, status))
    }
}

/// Only these statuses mean that the CPU decoder should retry the image.
/// CUDA execution, allocator, architecture, and initialization failures stay errors.
pub(super) fn nvjpeg_unsupported(status: c_int) -> bool {
    matches!(status, 3 | 4 | 9 | 10)
}

pub(super) fn sync_stream(api: &CudaApi, stream: usize) -> Result<(), String> {
    if stream == 0 {
        return Ok(());
    }
    let status = unsafe { (api.stream_synchronize)(stream as *mut c_void) };
    cuda_check(api, "cuStreamSynchronize", status)
}

struct ContextGuard<'a> {
    api: &'a CudaApi,
    previous: usize,
    armed: bool,
}

impl<'a> ContextGuard<'a> {
    fn new(api: &'a CudaApi, context: usize) -> Result<Self, String> {
        let mut previous = null_mut();
        let status = unsafe { (api.ctx_get_current)(&mut previous) };
        cuda_check(api, "cuCtxGetCurrent", status)?;
        let status = unsafe { (api.ctx_set_current)(context as *mut c_void) };
        cuda_check(api, "cuCtxSetCurrent", status)?;
        Ok(Self {
            api,
            previous: previous as usize,
            armed: true,
        })
    }

    fn restore(mut self) -> Result<(), String> {
        let status = unsafe { (self.api.ctx_set_current)(self.previous as *mut c_void) };
        let result = cuda_check(self.api, "cuCtxSetCurrent(previous)", status);
        if result.is_ok() {
            self.armed = false;
        }
        result
    }
}

impl Drop for ContextGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            unsafe {
                (self.api.ctx_set_current)(self.previous as *mut c_void);
            }
        }
    }
}

/// Set the selected primary context for one operation and restore the caller's
/// context on both normal and early-error exits.
pub(super) fn with_context<T>(
    api: &CudaApi,
    context: usize,
    operation: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    let guard = ContextGuard::new(api, context)?;
    let result = operation();
    let restored = guard.restore();
    match (result, restored) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(error), Ok(())) => Err(error),
        (Ok(_), Err(error)) => Err(error),
        (Err(error), Err(restore)) => Err(format!("{error}; {restore}")),
    }
}

/// Synchronizes on early return while host buffers declared before this guard
/// are still alive. `finish` reports synchronization failures on the normal path.
pub(super) struct SyncGuard<'a> {
    api: &'a CudaApi,
    stream: usize,
    armed: bool,
}

impl<'a> SyncGuard<'a> {
    pub(super) fn new(api: &'a CudaApi, stream: usize) -> Self {
        Self {
            api,
            stream,
            armed: true,
        }
    }

    pub(super) fn finish(mut self) -> Result<(), String> {
        let result = sync_stream(self.api, self.stream);
        if result.is_ok() {
            self.armed = false;
        }
        result
    }
}

impl Drop for SyncGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = sync_stream(self.api, self.stream);
        }
    }
}

pub(super) fn launch_1d(
    api: &CudaApi,
    function: usize,
    stream: usize,
    total: usize,
    params: *mut c_void,
) -> Result<(), String> {
    if total == 0 {
        return Ok(());
    }
    let total = u64::try_from(total).map_err(|_| "CUDA launch size does not fit u64")?;
    let grid = total
        .checked_add(255)
        .ok_or("CUDA launch grid size overflow")?
        / 256;
    if grid > 2_147_483_647 {
        return Err("CUDA launch grid exceeds the driver limit".into());
    }
    let grid = c_uint::try_from(grid).map_err(|_| "CUDA launch grid does not fit u32")?;
    let mut kernel_params = [params];
    let status = unsafe {
        (api.launch_kernel)(
            function as *mut c_void,
            grid,
            1,
            1,
            256,
            1,
            1,
            0,
            stream as *mut c_void,
            kernel_params.as_mut_ptr(),
            null_mut(),
        )
    };
    cuda_check(api, "cuLaunchKernel", status)
}

struct ProgramGuard<'a> {
    api: &'a NvrtcApi,
    program: *mut c_void,
    armed: bool,
}

impl ProgramGuard<'_> {
    fn destroy(mut self) -> Result<(), String> {
        let mut program = self.program;
        let status = unsafe { (self.api.destroy_program)(&mut program) };
        let result = nvrtc_check(self.api, "nvrtcDestroyProgram", status);
        if result.is_ok() {
            self.armed = false;
        }
        result
    }
}

impl Drop for ProgramGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let mut program = self.program;
            unsafe {
                (self.api.destroy_program)(&mut program);
            }
        }
    }
}

fn program_log(api: &NvrtcApi, program: *mut c_void) -> String {
    let mut size = 0usize;
    let status = unsafe { (api.get_program_log_size)(program, &mut size) };
    if status != 0 || size == 0 {
        return "<program log unavailable>".into();
    }
    let mut log = vec![0u8; size];
    let status = unsafe { (api.get_program_log)(program, log.as_mut_ptr().cast()) };
    if status != 0 {
        return "<program log unavailable>".into();
    }
    if let Some(last) = log.last_mut() {
        *last = 0;
    }
    String::from_utf8_lossy(&log)
        .trim_end_matches('\0')
        .to_string()
}

/// Compile once for the selected device. PTX lets cuModuleLoadData JIT for that
/// exact primary context; --fmad=false is also required by the Mistral path.
pub(super) fn compile_module(
    api: &NvrtcApi,
    major: c_int,
    minor: c_int,
) -> Result<Vec<u8>, String> {
    let source = CString::new(include_str!("kernels.cu"))
        .map_err(|error| format!("embedded CUDA source contains NUL: {error}"))?;
    let name = CString::new("pennyroyal_image_cuda").expect("static CUDA source name");
    let arch = CString::new(format!("-arch=compute_{major}{minor}"))
        .map_err(|error| format!("CUDA architecture option contains NUL: {error}"))?;
    let fmad = CString::new("--fmad=false").expect("static NVRTC option");
    let options = [arch.as_ptr(), fmad.as_ptr()];
    let mut program = null_mut();
    let status = unsafe {
        (api.create_program)(
            &mut program,
            source.as_ptr(),
            name.as_ptr(),
            0,
            null(),
            null(),
        )
    };
    nvrtc_check(api, "nvrtcCreateProgram", status)?;
    if program.is_null() {
        return Err("nvrtcCreateProgram returned a null program".into());
    }
    let guard = ProgramGuard {
        api,
        program,
        armed: true,
    };
    let result = (|| {
        let status = unsafe { (api.compile_program)(program, 2, options.as_ptr()) };
        if status != 0 {
            let log = program_log(api, program);
            return Err(format!(
                "{}; program log: {log}",
                nvrtc_error(api, "nvrtcCompileProgram", status)
            ));
        }
        let mut size = 0usize;
        let status = unsafe { (api.get_ptx_size)(program, &mut size) };
        nvrtc_check(api, "nvrtcGetPTXSize", status)?;
        if size == 0 {
            return Err("NVRTC returned an empty PTX image".into());
        }
        let mut ptx = vec![0u8; size];
        let status = unsafe { (api.get_ptx)(program, ptx.as_mut_ptr().cast()) };
        nvrtc_check(api, "nvrtcGetPTX", status)?;
        Ok(ptx)
    })();
    let destroyed = guard.destroy();
    match (result, destroyed) {
        (Ok(ptx), Ok(())) => Ok(ptx),
        (Err(error), Ok(())) => Err(error),
        (Ok(_), Err(error)) => Err(error),
        (Err(error), Err(destroy)) => Err(format!("{error}; {destroy}")),
    }
}
