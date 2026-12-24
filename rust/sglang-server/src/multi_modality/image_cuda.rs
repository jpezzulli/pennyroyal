mod ffi;

use std::ffi::{CString, c_int, c_void};
use std::ptr::null_mut;
use std::sync::Mutex;

use sglang_mm::pipeline::{CubicTap, ImageDevice, MistralImage, QwenImage, ResizeAxis};

use self::ffi::{
    CudaApi, Library, NvjpegApi, NvjpegImage, NvrtcApi, SyncGuard, compile_module, cuda_check,
    launch_1d, nvjpeg_check, nvjpeg_error, nvjpeg_unsupported, sync_stream, with_context,
};

pub(super) struct CudaImages {
    // Drop fields in declaration order: CUDA objects must die before their
    // dynamically loaded libraries. Pool also releases the retained primary
    // context after synchronizing and destroying its stream and allocations.
    pool: Mutex<Pool>,
    _driver_library: Library,
    _nvrtc_library: Library,
    _nvjpeg_library: Option<Library>,
}

impl CudaImages {
    pub(super) fn new(device: u32, qwen: bool) -> Result<Self, String> {
        let driver_library = Library::open(&["libcuda.so.1", "libcuda.so"], "CUDA driver")?;
        let api = CudaApi::load(&driver_library)?;
        let nvrtc_library = Library::open(
            &[
                "libnvrtc.so.13",
                "libnvrtc.so.12",
                "libnvrtc.so.11",
                "libnvrtc.so",
            ],
            "NVRTC",
        )?;
        let nvrtc_api = NvrtcApi::load(&nvrtc_library)?;
        let nvjpeg_library = if qwen {
            Some(Library::open(
                &[
                    "libnvjpeg.so.13",
                    "libnvjpeg.so.12",
                    "libnvjpeg.so.11",
                    "libnvjpeg.so",
                ],
                "nvJPEG (required for Qwen)",
            )?)
        } else {
            None
        };
        let nvjpeg_api = match &nvjpeg_library {
            Some(library) => Some(NvjpegApi::load(library)?),
            None => None,
        };

        let status = unsafe { (api.init)(0) };
        cuda_check(&api, "cuInit", status)?;
        let ordinal =
            c_int::try_from(device).map_err(|_| "CUDA device ordinal does not fit c_int")?;
        let mut cuda_device = 0;
        let status = unsafe { (api.device_get)(&mut cuda_device, ordinal) };
        cuda_check(&api, "cuDeviceGet", status)?;
        let mut context = null_mut();
        let status = unsafe { (api.primary_ctx_retain)(&mut context, cuda_device) };
        cuda_check(&api, "cuDevicePrimaryCtxRetain", status)?;
        if context.is_null() {
            unsafe {
                (api.primary_ctx_release)(cuda_device);
            }
            return Err("cuDevicePrimaryCtxRetain returned a null context".into());
        }
        let context = context as usize;
        let mut pool = Pool::new(api, nvjpeg_api, cuda_device, context);
        with_context(&api, context, || pool.initialize(&nvrtc_api))?;
        Ok(Self {
            pool: Mutex::new(pool),
            _driver_library: driver_library,
            _nvrtc_library: nvrtc_library,
            _nvjpeg_library: nvjpeg_library,
        })
    }
}

#[derive(Clone, Copy, Default)]
struct Functions {
    horizontal: usize,
    vertical: usize,
    patch: usize,
    mistral: usize,
}

#[derive(Default)]
struct Scratch {
    input: DeviceBuffer,
    horizontal: DeviceBuffer,
    vertical: DeviceBuffer,
    lut: DeviceBuffer,
    axis_h: DeviceBuffer,
    axis_v: DeviceBuffer,
    taps_h: DeviceBuffer,
    taps_v: DeviceBuffer,
    output: DeviceBuffer,
}

const SCRATCH_RETENTION_LIMIT: usize = 64 * 1024 * 1024;

impl Scratch {
    fn clear(&mut self, api: &CudaApi) -> Result<(), String> {
        let mut first_error = None;
        for buffer in [
            &mut self.input,
            &mut self.horizontal,
            &mut self.vertical,
            &mut self.lut,
            &mut self.axis_h,
            &mut self.axis_v,
            &mut self.taps_h,
            &mut self.taps_v,
            &mut self.output,
        ] {
            if let Err(error) = buffer.clear(api) {
                if first_error.is_none() {
                    first_error = Some(error);
                }
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn trim(&mut self, api: &CudaApi) -> Result<(), String> {
        let retained = [
            self.input.capacity,
            self.horizontal.capacity,
            self.vertical.capacity,
            self.lut.capacity,
            self.axis_h.capacity,
            self.axis_v.capacity,
            self.taps_h.capacity,
            self.taps_v.capacity,
            self.output.capacity,
        ]
        .into_iter()
        .fold(0usize, usize::saturating_add);
        if retained > SCRATCH_RETENTION_LIMIT {
            self.clear(api)
        } else {
            Ok(())
        }
    }
}

struct Pool {
    api: CudaApi,
    nvjpeg_api: Option<NvjpegApi>,
    device: c_int,
    context: usize,
    stream: usize,
    module: usize,
    functions: Functions,
    scratch: Scratch,
    nvjpeg_handle: usize,
    nvjpeg_state: usize,
}

impl Pool {
    fn new(api: CudaApi, nvjpeg_api: Option<NvjpegApi>, device: c_int, context: usize) -> Self {
        Self {
            api,
            nvjpeg_api,
            device,
            context,
            stream: 0,
            module: 0,
            functions: Functions::default(),
            scratch: Scratch::default(),
            nvjpeg_handle: 0,
            nvjpeg_state: 0,
        }
    }

    fn initialize(&mut self, nvrtc: &NvrtcApi) -> Result<(), String> {
        // CUDA driver attribute IDs for compute capability major/minor.
        let mut major = 0;
        let status = unsafe { (self.api.device_get_attribute)(&mut major, 75, self.device) };
        cuda_check(&self.api, "cuDeviceGetAttribute(major)", status)?;
        let mut minor = 0;
        let status = unsafe { (self.api.device_get_attribute)(&mut minor, 76, self.device) };
        cuda_check(&self.api, "cuDeviceGetAttribute(minor)", status)?;
        let ptx = compile_module(nvrtc, major, minor)?;

        let mut module = null_mut();
        let status =
            unsafe { (self.api.module_load_data)(&mut module, ptx.as_ptr() as *const c_void) };
        cuda_check(&self.api, "cuModuleLoadData", status)?;
        self.module = module as usize;
        if self.module == 0 {
            return Err("cuModuleLoadData returned a null module".into());
        }
        self.functions = Functions {
            horizontal: module_function(&self.api, self.module, "qwen_horizontal")?,
            vertical: module_function(&self.api, self.module, "qwen_vertical")?,
            patch: module_function(&self.api, self.module, "qwen_patch")?,
            mistral: module_function(&self.api, self.module, "mistral_cubic")?,
        };

        let mut stream = null_mut();
        let status = unsafe {
            // CU_STREAM_NON_BLOCKING; no legacy/default-stream dependencies.
            (self.api.stream_create)(&mut stream, 1)
        };
        cuda_check(&self.api, "cuStreamCreate", status)?;
        self.stream = stream as usize;
        if self.stream == 0 {
            return Err("cuStreamCreate returned a null stream".into());
        }

        if let Some(api) = self.nvjpeg_api {
            let mut handle = null_mut();
            let status = unsafe { (api.create)(&mut handle) };
            nvjpeg_check(&api, "nvjpegCreateSimple", status)?;
            self.nvjpeg_handle = handle as usize;
            if self.nvjpeg_handle == 0 {
                return Err("nvjpegCreateSimple returned a null handle".into());
            }
            let mut state = null_mut();
            let status =
                unsafe { (api.jpeg_state_create)(self.nvjpeg_handle as *mut c_void, &mut state) };
            nvjpeg_check(&api, "nvjpegJpegStateCreate", status)?;
            self.nvjpeg_state = state as usize;
            if self.nvjpeg_state == 0 {
                return Err("nvjpegJpegStateCreate returned a null state".into());
            }
        }
        Ok(())
    }

    fn sync(&self) -> Result<(), String> {
        sync_stream(&self.api, self.stream)
    }

    fn cleanup_error<T>(&mut self, error: String) -> Result<T, String> {
        if let Err(sync_error) = self.sync() {
            return Err(format!("{error}; {sync_error}"));
        }
        if let Err(cleanup_error) = self.scratch.clear(&self.api) {
            return Err(format!("{error}; scratch cleanup failed: {cleanup_error}"));
        }
        Err(error)
    }

    fn nvjpeg(&self) -> Result<NvjpegApi, String> {
        let api = self
            .nvjpeg_api
            .ok_or_else(|| "nvJPEG support was not initialized".to_string())?;
        if self.nvjpeg_handle == 0 || self.nvjpeg_state == 0 {
            return Err("nvJPEG handles are not initialized".into());
        }
        Ok(api)
    }

    fn jpeg_info(
        &self,
        bytes: &[u8],
        expected_height: usize,
        expected_width: usize,
    ) -> Result<bool, String> {
        let api = self.nvjpeg()?;
        let mut components = 0;
        let mut subsampling = 0;
        let mut widths = [0i32; 4];
        let mut heights = [0i32; 4];
        let status = unsafe {
            (api.get_image_info)(
                self.nvjpeg_handle as *mut c_void,
                bytes.as_ptr(),
                bytes.len(),
                &mut components,
                &mut subsampling,
                widths.as_mut_ptr(),
                heights.as_mut_ptr(),
            )
        };
        if status != 0 {
            if nvjpeg_unsupported(status) {
                return Ok(false);
            }
            return Err(nvjpeg_error(&api, "nvjpegGetImageInfo", status));
        }
        if widths[0] <= 0 || heights[0] <= 0 {
            return Err("nvJPEG returned non-positive image dimensions".into());
        }
        if !matches!(components, 1 | 3 | 4) {
            return Err("nvJPEG returned an invalid component count".into());
        }
        if widths[0] as usize != expected_width || heights[0] as usize != expected_height {
            return Err(format!(
                "JPEG dimensions {}x{} disagree with requested {}x{}",
                widths[0], heights[0], expected_width, expected_height
            ));
        }
        // Grayscale and CMYK need the family decoder's color conversion. The
        // native path is specifically interleaved three-channel RGB.
        if components != 3 {
            return Ok(false);
        }
        Ok(true)
    }

    fn decode_jpeg(
        &self,
        bytes: &[u8],
        input: &DeviceBuffer,
        width: usize,
        image: &mut NvjpegImage,
    ) -> Result<bool, String> {
        let api = self.nvjpeg()?;
        let pitch = width
            .checked_mul(3)
            .ok_or_else(|| "JPEG row pitch overflow".to_string())?;
        *image = NvjpegImage::new(input.pointer, pitch);
        let status = unsafe {
            // NVJPEG_OUTPUT_RGBI: one interleaved RGB channel with a tight pitch.
            (api.decode)(
                self.nvjpeg_handle as *mut c_void,
                self.nvjpeg_state as *mut c_void,
                bytes.as_ptr(),
                bytes.len(),
                5,
                image,
                self.stream as *mut c_void,
            )
        };
        if status != 0 {
            if nvjpeg_unsupported(status) {
                return Ok(false);
            }
            return Err(nvjpeg_error(&api, "nvjpegDecode", status));
        }
        Ok(true)
    }

    fn qwen(&mut self, image: QwenImage<'_>) -> Result<Option<Vec<f32>>, String> {
        self.sync()?;
        if image.height == 0 || image.width == 0 || image.out_h == 0 || image.out_w == 0 {
            return Err("Qwen image dimensions must be positive".into());
        }
        if image.patch == 0 || image.merge == 0 || image.temporal == 0 {
            return Err("Qwen patch, merge, and temporal sizes must be positive".into());
        }
        let height = dimension(image.height, "source height")?;
        let width = dimension(image.width, "source width")?;
        let out_h = dimension(image.out_h, "output height")?;
        let out_w = dimension(image.out_w, "output width")?;
        let patch = dimension(image.patch, "patch size")?;
        let merge = dimension(image.merge, "merge size")?;
        let temporal = dimension(image.temporal, "temporal size")?;
        let input_size = rgb_len(image.height, image.width, "Qwen input")?;
        if !image.jpeg && image.bytes.len() != input_size {
            return Err(format!(
                "Qwen RGB length {} does not match {}x{}x3",
                image.bytes.len(),
                image.height,
                image.width
            ));
        }
        if image.out_h % image.patch != 0 || image.out_w % image.patch != 0 {
            return Err("Qwen output dimensions are not divisible by patch size".into());
        }
        let grid_h = image.out_h / image.patch;
        let grid_w = image.out_w / image.patch;
        if grid_h == 0 || grid_w == 0 || grid_h % image.merge != 0 || grid_w % image.merge != 0 {
            return Err("Qwen patch grid is empty or not divisible by merge size".into());
        }
        let patches = grid_h
            .checked_mul(grid_w)
            .ok_or_else(|| "Qwen patch count overflow".to_string())?;
        let dim = image
            .temporal
            .checked_mul(image.patch)
            .and_then(|v| v.checked_mul(image.patch))
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| "Qwen feature row overflow".to_string())?;
        let output_len = patches
            .checked_mul(dim)
            .ok_or_else(|| "Qwen output length overflow".to_string())?;
        let output_bytes = output_len
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| "Qwen output allocation overflow".to_string())?;

        if image.jpeg && !self.jpeg_info(image.bytes, image.height, image.width)? {
            return Ok(None);
        }

        // Pack every coefficient explicitly. In particular, do not pass Rust
        // slice or array representations directly to a CUDA kernel.
        let horizontal_packed = match image.horizontal.as_ref() {
            Some(axis) => Some(pack_axis(axis, image.width, image.out_w, "horizontal")?),
            None if image.out_w != image.width => {
                return Err("Qwen horizontal axis is missing for a resized width".into());
            }
            None => None,
        };
        let vertical_packed = match image.vertical.as_ref() {
            Some(axis) => Some(pack_axis(axis, image.height, image.out_h, "vertical")?),
            None if image.out_h != image.height => {
                return Err("Qwen vertical axis is missing for a resized height".into());
            }
            None => None,
        };
        let mut lut = Vec::with_capacity(3 * 256);
        for channel in 0..3 {
            for value in 0..256 {
                lut.push(image.lut[channel][value]);
            }
        }
        // nvJPEG may retain the descriptor address until its stream work
        // completes. Declare it before SyncGuard along with the D2H destination.
        let mut jpeg_image = NvjpegImage::new(0, 0);
        let mut output = f32_buffer(output_len)?;
        let api = self.api;
        let stream = self.stream;
        let functions = self.functions;
        let sync = SyncGuard::new(&api, stream);

        self.scratch.input.ensure(input_size, &api)?;
        if image.jpeg {
            if !self.decode_jpeg(
                image.bytes,
                &self.scratch.input,
                image.width,
                &mut jpeg_image,
            )? {
                sync.finish()?;
                return Ok(None);
            }
        } else {
            self.scratch.input.write(image.bytes, &api, stream)?;
        }
        self.scratch.lut.write(&lut, &api, stream)?;
        let horizontal_axis = match &horizontal_packed {
            Some(packed) => {
                self.scratch.axis_h.write(&packed.bytes, &api, stream)?;
                Some(device_axis(&self.scratch.axis_h, packed)?)
            }
            None => None,
        };
        let vertical_axis = match &vertical_packed {
            Some(packed) => {
                self.scratch.axis_v.write(&packed.bytes, &api, stream)?;
                Some(device_axis(&self.scratch.axis_v, packed)?)
            }
            None => None,
        };

        let mut current = self.scratch.input.pointer;
        let mut current_width = image.width;
        if let Some(axis) = horizontal_axis {
            let horizontal_size = rgb_len(image.height, image.out_w, "Qwen horizontal")?;
            let total = image
                .height
                .checked_mul(image.out_w)
                .ok_or_else(|| "Qwen horizontal launch size overflow".to_string())?;
            self.scratch.horizontal.ensure(horizontal_size, &api)?;
            let mut params = DeviceQwenHorizontalParams {
                src: current,
                dst: self.scratch.horizontal.pointer,
                axis,
                height,
                width,
                out_width: out_w,
            };
            launch_1d(
                &api,
                functions.horizontal,
                stream,
                total,
                (&mut params as *mut DeviceQwenHorizontalParams).cast(),
            )?;
            current = self.scratch.horizontal.pointer;
            current_width = image.out_w;
        }
        if let Some(axis) = vertical_axis {
            let vertical_size = rgb_len(image.out_h, current_width, "Qwen vertical")?;
            let total = image
                .out_h
                .checked_mul(current_width)
                .ok_or_else(|| "Qwen vertical launch size overflow".to_string())?;
            let vertical_width = dimension(current_width, "vertical source width")?;
            self.scratch.vertical.ensure(vertical_size, &api)?;
            let mut params = DeviceQwenVerticalParams {
                src: current,
                dst: self.scratch.vertical.pointer,
                axis,
                height,
                width: vertical_width,
                out_height: out_h,
            };
            launch_1d(
                &api,
                functions.vertical,
                stream,
                total,
                (&mut params as *mut DeviceQwenVerticalParams).cast(),
            )?;
            current = self.scratch.vertical.pointer;
            current_width = image.out_w;
        }
        if current_width != image.out_w {
            return Err("Qwen resize axes produced an inconsistent width".into());
        }

        self.scratch.output.ensure(output_bytes, &api)?;
        let mut params = DeviceQwenPatchParams {
            src: current,
            dst: self.scratch.output.pointer,
            lut: self.scratch.lut.pointer,
            height: out_h,
            width: out_w,
            patch,
            merge,
            temporal,
        };
        launch_1d(
            &api,
            functions.patch,
            stream,
            output_len,
            (&mut params as *mut DeviceQwenPatchParams).cast(),
        )?;
        self.scratch.output.read(&mut output, &api, stream)?;
        sync.finish()?;
        Ok(Some(output))
    }

    fn mistral(&mut self, image: MistralImage<'_>) -> Result<Vec<f32>, String> {
        self.sync()?;
        if image.height == 0 || image.width == 0 {
            return Err("Mistral source dimensions must be positive".into());
        }
        if image.horizontal.is_empty() || image.vertical.is_empty() {
            return Err("Mistral output dimensions must be positive".into());
        }
        let input_size = rgb_len(image.height, image.width, "Mistral input")?;
        if image.rgb.len() != input_size {
            return Err(format!(
                "Mistral RGB length {} does not match {}x{}x3",
                image.rgb.len(),
                image.height,
                image.width
            ));
        }
        let out_h = image.vertical.len();
        let out_w = image.horizontal.len();
        let height = dimension(image.height, "Mistral source height")?;
        let width = dimension(image.width, "Mistral source width")?;
        let out_height = dimension(out_h, "Mistral output height")?;
        let out_width = dimension(out_w, "Mistral output width")?;
        let area = out_h
            .checked_mul(out_w)
            .ok_or_else(|| "Mistral output area overflow".to_string())?;
        let output_len = area
            .checked_mul(3)
            .ok_or_else(|| "Mistral output length overflow".to_string())?;
        let output_bytes = output_len
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| "Mistral output allocation overflow".to_string())?;
        let horizontal = pack_taps(image.horizontal, image.width, "horizontal")?;
        let vertical = pack_taps(image.vertical, image.height, "vertical")?;
        // Keep both host coefficient arrays and the D2H destination alive until
        // SyncGuard has synchronized the stream.
        let mut output = f32_buffer(output_len)?;
        let api = self.api;
        let stream = self.stream;
        let function = self.functions.mistral;
        let sync = SyncGuard::new(&api, stream);

        self.scratch.input.write(image.rgb, &api, stream)?;
        self.scratch.taps_h.write(&horizontal, &api, stream)?;
        self.scratch.taps_v.write(&vertical, &api, stream)?;
        self.scratch.output.ensure(output_bytes, &api)?;
        let mut params = DeviceMistralParams {
            rgb: self.scratch.input.pointer,
            horizontal: self.scratch.taps_h.pointer,
            vertical: self.scratch.taps_v.pointer,
            out: self.scratch.output.pointer,
            height,
            width,
            out_height,
            out_width,
            mean: image.mean,
            std: image.std,
        };
        launch_1d(
            &api,
            function,
            stream,
            area,
            (&mut params as *mut DeviceMistralParams).cast(),
        )?;
        self.scratch.output.read(&mut output, &api, stream)?;
        sync.finish()?;
        Ok(output)
    }

    fn clear(&mut self) {
        let _ = self.sync();
        if let Some(api) = self.nvjpeg_api {
            if self.nvjpeg_state != 0 {
                unsafe {
                    (api.jpeg_state_destroy)(self.nvjpeg_state as *mut c_void);
                }
                self.nvjpeg_state = 0;
            }
            if self.nvjpeg_handle != 0 {
                unsafe {
                    (api.destroy)(self.nvjpeg_handle as *mut c_void);
                }
                self.nvjpeg_handle = 0;
            }
        }
        let _ = self.scratch.clear(&self.api);
        if self.stream != 0 {
            unsafe {
                (self.api.stream_destroy)(self.stream as *mut c_void);
            }
            self.stream = 0;
        }
        if self.module != 0 {
            unsafe {
                (self.api.module_unload)(self.module as *mut c_void);
            }
            self.module = 0;
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        let api = self.api;
        let context = self.context;
        // with_context restores the caller's context. If binding fails, do not
        // issue unguarded CUDA calls or clear objects under another context.
        let _ = with_context(&api, context, || {
            self.clear();
            Ok(())
        });
        if context != 0 {
            unsafe {
                (api.primary_ctx_release)(self.device);
            }
        }
    }
}

impl ImageDevice for CudaImages {
    fn qwen(&self, image: QwenImage<'_>) -> Result<Option<Vec<f32>>, String> {
        let mut pool = self
            .pool
            .lock()
            .map_err(|_| "CUDA image pool mutex is poisoned".to_string())?;
        let api = pool.api;
        let context = pool.context;
        with_context(&api, context, || match pool.qwen(image) {
            Ok(None) => {
                pool.scratch.clear(&api)?;
                Ok(None)
            }
            Ok(Some(output)) => {
                pool.scratch.trim(&api)?;
                Ok(Some(output))
            }
            Err(error) => pool.cleanup_error(error),
        })
    }

    fn mistral(&self, image: MistralImage<'_>) -> Result<Vec<f32>, String> {
        let mut pool = self
            .pool
            .lock()
            .map_err(|_| "CUDA image pool mutex is poisoned".to_string())?;
        let api = pool.api;
        let context = pool.context;
        with_context(&api, context, || match pool.mistral(image) {
            Ok(output) => {
                pool.scratch.trim(&api)?;
                Ok(output)
            }
            Err(error) => pool.cleanup_error(error),
        })
    }
}

#[derive(Default)]
struct DeviceBuffer {
    pointer: u64,
    capacity: usize,
}

impl DeviceBuffer {
    fn ensure(&mut self, bytes: usize, api: &CudaApi) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        if self.pointer != 0 && bytes <= self.capacity {
            return Ok(());
        }
        if self.pointer != 0 {
            let status = unsafe { (api.mem_free)(self.pointer) };
            cuda_check(api, "cuMemFree", status)?;
            self.pointer = 0;
            self.capacity = 0;
        }
        let mut pointer = 0;
        let status = unsafe { (api.mem_alloc)(&mut pointer, bytes) };
        cuda_check(api, "cuMemAlloc", status)?;
        self.pointer = pointer;
        if self.pointer == 0 {
            return Err("cuMemAlloc returned a null device allocation".into());
        }
        self.capacity = bytes;
        Ok(())
    }

    fn write<T>(&mut self, data: &[T], api: &CudaApi, stream: usize) -> Result<(), String> {
        let bytes = std::mem::size_of::<T>()
            .checked_mul(data.len())
            .ok_or_else(|| "CUDA host upload size overflow".to_string())?;
        self.ensure(bytes, api)?;
        if bytes == 0 {
            return Ok(());
        }
        let status = unsafe {
            (api.memcpy_hto_d_async)(
                self.pointer,
                data.as_ptr() as *const c_void,
                bytes,
                stream as *mut c_void,
            )
        };
        cuda_check(api, "cuMemcpyHtoDAsync", status)
    }

    fn read<T>(&mut self, data: &mut [T], api: &CudaApi, stream: usize) -> Result<(), String> {
        let bytes = std::mem::size_of::<T>()
            .checked_mul(data.len())
            .ok_or_else(|| "CUDA host download size overflow".to_string())?;
        if bytes == 0 {
            return Ok(());
        }
        if self.pointer == 0 || bytes > self.capacity {
            return Err("CUDA download exceeds the device allocation".into());
        }
        let status = unsafe {
            (api.memcpy_dto_h_async)(
                data.as_mut_ptr() as *mut c_void,
                self.pointer,
                bytes,
                stream as *mut c_void,
            )
        };
        cuda_check(api, "cuMemcpyDtoHAsync", status)
    }

    fn clear(&mut self, api: &CudaApi) -> Result<(), String> {
        if self.pointer == 0 {
            self.capacity = 0;
            return Ok(());
        }
        let status = unsafe { (api.mem_free)(self.pointer) };
        cuda_check(api, "cuMemFree", status)?;
        self.pointer = 0;
        self.capacity = 0;
        Ok(())
    }
}

struct PackedAxis {
    bytes: Vec<u8>,
    weights_offset: usize,
    ksize: u32,
    precision: u32,
}

fn pack_axis(
    axis: &ResizeAxis<'_>,
    input_len: usize,
    output_len: usize,
    name: &str,
) -> Result<PackedAxis, String> {
    if axis.ksize == 0 {
        return Err(format!("Qwen {name} resize has zero coefficient stride"));
    }
    // resize.rs uses at most 22 bits; clip8's 1 << (precision + 8) stays in i32.
    if !(1..=22).contains(&axis.precision) {
        return Err(format!("Qwen {name} resize precision is outside 1..=22"));
    }
    if axis.bounds.len() != output_len {
        return Err(format!(
            "Qwen {name} resize bounds length {} != output length {output_len}",
            axis.bounds.len()
        ));
    }
    let ksize = u32::try_from(axis.ksize)
        .map_err(|_| format!("Qwen {name} resize stride does not fit u32"))?;
    let expected_weights = output_len
        .checked_mul(axis.ksize)
        .ok_or_else(|| format!("Qwen {name} resize weight length overflow"))?;
    if axis.weights.len() != expected_weights {
        return Err(format!(
            "Qwen {name} resize weights length {} != {expected_weights}",
            axis.weights.len()
        ));
    }
    let bounds_bytes = output_len
        .checked_mul(2 * std::mem::size_of::<u32>())
        .ok_or_else(|| format!("Qwen {name} resize bounds size overflow"))?;
    let weights_bytes = axis
        .weights
        .len()
        .checked_mul(std::mem::size_of::<i32>())
        .ok_or_else(|| format!("Qwen {name} resize weights size overflow"))?;
    let total = bounds_bytes
        .checked_add(weights_bytes)
        .ok_or_else(|| format!("Qwen {name} resize packed size overflow"))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(total)
        .map_err(|error| format!("Qwen {name} resize host allocation failed: {error}"))?;
    for (index, &(start, count)) in axis.bounds.iter().enumerate() {
        if count > axis.ksize {
            return Err(format!(
                "Qwen {name} resize bound {index} exceeds coefficient stride"
            ));
        }
        let end = start
            .checked_add(count)
            .ok_or_else(|| format!("Qwen {name} resize bound {index} overflow"))?;
        if end > input_len {
            return Err(format!(
                "Qwen {name} resize bound {index} ends at {end}, beyond input length {input_len}"
            ));
        }
        let start = u32::try_from(start)
            .map_err(|_| format!("Qwen {name} resize source start does not fit u32"))?;
        let count = u32::try_from(count)
            .map_err(|_| format!("Qwen {name} resize source count does not fit u32"))?;
        bytes.extend_from_slice(&start.to_ne_bytes());
        bytes.extend_from_slice(&count.to_ne_bytes());
    }
    for &weight in axis.weights {
        bytes.extend_from_slice(&weight.to_ne_bytes());
    }
    Ok(PackedAxis {
        bytes,
        weights_offset: bounds_bytes,
        ksize,
        precision: axis.precision,
    })
}

fn pack_taps(
    taps: &[CubicTap],
    input_len: usize,
    name: &str,
) -> Result<Vec<DeviceCubicTap>, String> {
    // The kernel dimensions are u32 even when an individual tap happens to fit.
    u32::try_from(input_len)
        .map_err(|_| format!("Mistral {name} input dimension does not fit u32"))?;
    taps.iter()
        .enumerate()
        .map(|(index, tap)| {
            let mut indices = [0u32; 4];
            for (tap_index, &source) in tap.indices.iter().enumerate() {
                if source >= input_len {
                    return Err(format!(
                        "Mistral {name} tap {index} index {tap_index} is {source}, beyond input length {input_len}"
                    ));
                }
                indices[tap_index] = u32::try_from(source).map_err(|_| {
                    format!("Mistral {name} tap index does not fit u32")
                })?;
            }
            Ok(DeviceCubicTap {
                indices,
                weights: tap.weights,
            })
        })
        .collect()
}

fn device_axis(buffer: &DeviceBuffer, packed: &PackedAxis) -> Result<DeviceAxis, String> {
    if buffer.pointer == 0
        || packed.bytes.len() > buffer.capacity
        || packed.weights_offset >= packed.bytes.len()
    {
        return Err("Qwen axis device allocation is empty or too small".into());
    }
    let offset = u64::try_from(packed.weights_offset)
        .map_err(|_| "Qwen axis weight offset does not fit u64".to_string())?;
    let weights = buffer
        .pointer
        .checked_add(offset)
        .ok_or_else(|| "Qwen axis device pointer overflow".to_string())?;
    Ok(DeviceAxis {
        bounds: buffer.pointer,
        weights,
        ksize: packed.ksize,
        precision: packed.precision,
    })
}

fn f32_buffer(len: usize) -> Result<Vec<f32>, String> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|error| format!("image host output allocation failed: {error}"))?;
    values.resize(len, 0.0);
    Ok(values)
}

fn rgb_len(height: usize, width: usize, name: &str) -> Result<usize, String> {
    height
        .checked_mul(width)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| format!("{name} RGB length overflow"))
}

fn dimension(value: usize, name: &str) -> Result<u32, String> {
    u32::try_from(value).map_err(|_| format!("{name} does not fit CUDA u32"))
}

fn module_function(api: &CudaApi, module: usize, name: &'static str) -> Result<usize, String> {
    let name_c = CString::new(name).expect("static CUDA function name");
    let mut function = null_mut();
    let status =
        unsafe { (api.module_get_function)(&mut function, module as *mut c_void, name_c.as_ptr()) };
    cuda_check(api, "cuModuleGetFunction", status)?;
    if function.is_null() {
        return Err(format!("CUDA module returned a null function for {name}"));
    }
    Ok(function as usize)
}

#[repr(C)]
struct DeviceAxis {
    bounds: u64,
    weights: u64,
    ksize: u32,
    precision: u32,
}

#[repr(C)]
struct DeviceQwenHorizontalParams {
    src: u64,
    dst: u64,
    axis: DeviceAxis,
    height: u32,
    width: u32,
    out_width: u32,
}

#[repr(C)]
struct DeviceQwenVerticalParams {
    src: u64,
    dst: u64,
    axis: DeviceAxis,
    height: u32,
    width: u32,
    out_height: u32,
}

#[repr(C)]
struct DeviceQwenPatchParams {
    src: u64,
    dst: u64,
    lut: u64,
    height: u32,
    width: u32,
    patch: u32,
    merge: u32,
    temporal: u32,
}

#[repr(C)]
struct DeviceCubicTap {
    indices: [u32; 4],
    weights: [f32; 4],
}

#[repr(C)]
struct DeviceMistralParams {
    rgb: u64,
    horizontal: u64,
    vertical: u64,
    out: u64,
    height: u32,
    width: u32,
    out_height: u32,
    out_width: u32,
    mean: [f32; 3],
    std: [f32; 3],
}
