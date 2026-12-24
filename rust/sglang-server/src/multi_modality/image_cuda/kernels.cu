// These structs are mirrored by #[repr(C)] parameter structs in image_cuda.rs.
// Device addresses are u64 on both sides; no Rust slice representation crosses
// the CUDA boundary.
struct Axis {
  unsigned long long bounds;
  unsigned long long weights;
  unsigned int ksize;
  unsigned int precision;
};

struct QwenHorizontalParams {
  unsigned long long src;
  unsigned long long dst;
  Axis axis;
  unsigned int height;
  unsigned int width;
  unsigned int out_width;
};

struct QwenVerticalParams {
  unsigned long long src;
  unsigned long long dst;
  Axis axis;
  unsigned int height;
  unsigned int width;
  unsigned int out_height;
};

struct QwenPatchParams {
  unsigned long long src;
  unsigned long long dst;
  unsigned long long lut;
  unsigned int height;
  unsigned int width;
  unsigned int patch;
  unsigned int merge;
  unsigned int temporal;
};

struct CubicTap {
  unsigned int indices[4];
  float weights[4];
};

struct MistralParams {
  unsigned long long rgb;
  unsigned long long horizontal;
  unsigned long long vertical;
  unsigned long long out;
  unsigned int height;
  unsigned int width;
  unsigned int out_height;
  unsigned int out_width;
  float mean[3];
  float std[3];
};

__device__ __forceinline__ unsigned char clip8(int value,
                                               unsigned int precision) {
  if (value >= (1 << (precision + 8))) {
    return 255;
  }
  if (value <= 0) {
    return 0;
  }
  return (unsigned char)(value >> precision);
}

extern "C" __global__ void qwen_horizontal(QwenHorizontalParams p) {
  unsigned long long total = (unsigned long long)p.height * p.out_width;
  unsigned long long index =
      (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= total) {
    return;
  }
  const unsigned char *src = (const unsigned char *)p.src;
  unsigned char *dst = (unsigned char *)p.dst;
  unsigned int y = (unsigned int)(index / p.out_width);
  unsigned int x = (unsigned int)(index - (unsigned long long)y * p.out_width);
  unsigned long long bound = (unsigned long long)x * 2;
  unsigned int start = ((unsigned int *)p.axis.bounds)[bound];
  unsigned int count = ((unsigned int *)p.axis.bounds)[bound + 1];
  const int *weights =
      (const int *)p.axis.weights + (unsigned long long)x * p.axis.ksize;
  int sums[3] = {1 << (p.axis.precision - 1), 1 << (p.axis.precision - 1),
                 1 << (p.axis.precision - 1)};
  for (unsigned int k = 0; k < count; ++k) {
    unsigned long long source =
        ((unsigned long long)y * p.width + start + (unsigned long long)k) * 3;
    int coefficient = weights[k];
    sums[0] += (int)src[source] * coefficient;
    sums[1] += (int)src[source + 1] * coefficient;
    sums[2] += (int)src[source + 2] * coefficient;
  }
  unsigned long long output = index * 3;
  dst[output] = clip8(sums[0], p.axis.precision);
  dst[output + 1] = clip8(sums[1], p.axis.precision);
  dst[output + 2] = clip8(sums[2], p.axis.precision);
}

extern "C" __global__ void qwen_vertical(QwenVerticalParams p) {
  unsigned long long total = (unsigned long long)p.out_height * p.width;
  unsigned long long index =
      (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= total) {
    return;
  }
  const unsigned char *src = (const unsigned char *)p.src;
  unsigned char *dst = (unsigned char *)p.dst;
  unsigned int y = (unsigned int)(index / p.width);
  unsigned int x = (unsigned int)(index - (unsigned long long)y * p.width);
  unsigned long long bound = (unsigned long long)y * 2;
  unsigned int start = ((unsigned int *)p.axis.bounds)[bound];
  unsigned int count = ((unsigned int *)p.axis.bounds)[bound + 1];
  const int *weights =
      (const int *)p.axis.weights + (unsigned long long)y * p.axis.ksize;
  int sums[3] = {1 << (p.axis.precision - 1), 1 << (p.axis.precision - 1),
                 1 << (p.axis.precision - 1)};
  for (unsigned int k = 0; k < count; ++k) {
    unsigned long long source =
        (((unsigned long long)start + k) * p.width + x) * 3;
    int coefficient = weights[k];
    sums[0] += (int)src[source] * coefficient;
    sums[1] += (int)src[source + 1] * coefficient;
    sums[2] += (int)src[source + 2] * coefficient;
  }
  unsigned long long output = index * 3;
  dst[output] = clip8(sums[0], p.axis.precision);
  dst[output + 1] = clip8(sums[1], p.axis.precision);
  dst[output + 2] = clip8(sums[2], p.axis.precision);
}

extern "C" __global__ void qwen_patch(QwenPatchParams p) {
  unsigned int grid_h = p.height / p.patch;
  unsigned int grid_w = p.width / p.patch;
  unsigned long long dim = 3ULL * p.temporal * p.patch * p.patch;
  unsigned long long total = (unsigned long long)grid_h * grid_w * dim;
  unsigned long long index =
      (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= total) {
    return;
  }
  unsigned long long patch = index / dim;
  unsigned long long within = index - patch * dim;
  unsigned long long plane = (unsigned long long)p.temporal * p.patch * p.patch;
  unsigned int channel = (unsigned int)(within / plane);
  unsigned long long remainder = within - (unsigned long long)channel * plane;
  unsigned long long patch_plane = (unsigned long long)p.patch * p.patch;
  // Keep the temporal index explicit: still-image temporal copies read the
  // same source pixel, just as the host patchify copies them.
  unsigned long long temporal = remainder / patch_plane;
  unsigned long long in_temporal = remainder - temporal * patch_plane;
  (void)temporal;
  unsigned int py = (unsigned int)(in_temporal / p.patch);
  unsigned int px =
      (unsigned int)(in_temporal - (unsigned long long)py * p.patch);
  unsigned int blocks_per_row = grid_w / p.merge;
  unsigned long long block_patches = (unsigned long long)p.merge * p.merge;
  unsigned long long block_row =
      patch / ((unsigned long long)blocks_per_row * block_patches);
  unsigned long long block_remainder =
      patch - block_row * (unsigned long long)blocks_per_row * block_patches;
  unsigned int block_col = (unsigned int)(block_remainder / block_patches);
  unsigned int in_block =
      (unsigned int)(block_remainder -
                     (unsigned long long)block_col * block_patches);
  unsigned int mh = in_block / p.merge;
  unsigned int mw = in_block - mh * p.merge;
  unsigned int y0 = (block_row * p.merge + mh) * p.patch;
  unsigned int x0 = (block_col * p.merge + mw) * p.patch;
  unsigned long long source =
      (((unsigned long long)(y0 + py) * p.width + x0 + px) * 3) + channel;
  const unsigned char *src = (const unsigned char *)p.src;
  const float *lut = (const float *)p.lut;
  ((float *)p.dst)[index] =
      lut[(unsigned long long)channel * 256 + src[source]];
}

__device__ __forceinline__ float
horizontal_channel(const unsigned char *rgb, unsigned int width,
                   const CubicTap *horizontal, unsigned int source_y,
                   unsigned int x, unsigned int channel) {
  CubicTap tap = horizontal[x];
  unsigned long long row = (unsigned long long)source_y * width;
  // NVRTC is compiled with --fmad=false. Keep the host's left-to-right
  // multiplication/addition order and avoid any header-only intrinsics.
  float v0 = (float)rgb[(row + tap.indices[0]) * 3 + channel] * tap.weights[0];
  float v1 = (float)rgb[(row + tap.indices[1]) * 3 + channel] * tap.weights[1];
  float v2 = (float)rgb[(row + tap.indices[2]) * 3 + channel] * tap.weights[2];
  float v3 = (float)rgb[(row + tap.indices[3]) * 3 + channel] * tap.weights[3];
  return v0 + v1 + v2 + v3;
}

extern "C" __global__ void mistral_cubic(MistralParams p) {
  unsigned long long total = (unsigned long long)p.out_height * p.out_width;
  unsigned long long index =
      (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= total) {
    return;
  }
  const unsigned char *rgb = (const unsigned char *)p.rgb;
  const CubicTap *horizontal = (const CubicTap *)p.horizontal;
  const CubicTap *vertical = (const CubicTap *)p.vertical;
  unsigned int y = (unsigned int)(index / p.out_width);
  unsigned int x = (unsigned int)(index - (unsigned long long)y * p.out_width);
  CubicTap vy = vertical[y];
  // Recompute four horizontal rows per output pixel; add a four-row
  // cache only if profiling shows this costs more than the saved memory.
  float horizontal_values[4][3];
  for (unsigned int tap = 0; tap < 4; ++tap) {
    unsigned int source_y = vy.indices[tap];
    for (unsigned int channel = 0; channel < 3; ++channel) {
      horizontal_values[tap][channel] =
          horizontal_channel(rgb, p.width, horizontal, source_y, x, channel);
    }
  }
  unsigned long long output_area = total;
  for (unsigned int channel = 0; channel < 3; ++channel) {
    float v0 = horizontal_values[0][channel] * vy.weights[0];
    float v1 = horizontal_values[1][channel] * vy.weights[1];
    float v2 = horizontal_values[2][channel] * vy.weights[2];
    float v3 = horizontal_values[3][channel] * vy.weights[3];
    float value = v0 + v1 + v2 + v3;
    value = value / 255.0f;
    value = value - p.mean[channel];
    value = value / p.std[channel];
    ((float *)p.out)[(unsigned long long)channel * output_area + index] = value;
  }
}
