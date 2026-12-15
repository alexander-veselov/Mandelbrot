#include "mandelbrot/core/cuda/mandelbrot_set.h"

#include "mandelbrot/core/algorithms.h"
#include "mandelbrot/core/cuda/coloring.h"
#include "mandelbrot/core/cuda/gpu_memory_pool.h"

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdexcept>

namespace mandelbrot {
namespace cuda {

template <typename T>
__device__ __forceinline__
static bool CardioidCheck(T x, T y) {
  const T y2 = y * y;

  if ((x + T{1}) * (x + T{1}) + y2 <= T{0.0625}) {
    return true;
  }

  const T q = (x - T{ 0.25 }) * (x - T{0.25}) + y2;
  const T q_test = q * (q + (x - T{0.25}));

  if (q_test <= T{0.25} * y2) {
    return true;
  }

  return false;
}

template <typename T>
__global__ void KernelMandelbrotSet(float_t* data, uint32_t width,
                                    uint32_t height, T center_real,
                                    T center_imag, T scale,
                                    uint32_t max_iterations,
                                    bool smoothing_step = false) {

  const auto pixel_index = blockIdx.x * blockDim.x + threadIdx.x;

  if (pixel_index < width * height) {
    const auto x = pixel_index % width - width  / T{2};
    const auto y = pixel_index / width - height / T{2};

    const auto real0 = center_real + x * scale;
    const auto imag0 = center_imag + y * scale;

    if (CardioidCheck(real0, imag0)) {
      data[pixel_index] = static_cast<float_t>(max_iterations);
      return;
    }

    auto real = real0;
    auto imag = imag0;
    auto iterations = max_iterations;

    auto limit = T{4};
    if (smoothing_step) {
      limit = T{16};
    }

    for (auto i = uint32_t{0}; i < max_iterations; ++i) {
      const auto real_squared = real * real;
      const auto imag_squared = imag * imag;

      if (real_squared + imag_squared > limit) {
        iterations = i;
        break;
      }

      imag = T{2} * real * imag + imag0;
      real = real_squared - imag_squared + real0;
    }

    if (smoothing_step && iterations < max_iterations) {
      const auto log_zn = logf(real * real + imag * imag) * 0.5f;
      const auto nu = log2f(log_zn);
      data[pixel_index] = static_cast<float_t>(iterations) + 1.f - nu;
    } else {
      data[pixel_index] = static_cast<float_t>(iterations);
    }
  }
}

void VisualizeNaive(uint32_t* image, uint32_t image_width, uint32_t image_height,
                    Float center_real, Float center_imag, Float zoom_factor,
                    uint32_t max_iterations, uint32_t coloring_mode,
                    uint32_t palette, bool smoothing) {

  constexpr auto kMemoryPoolSize = 256 << 20;
  static auto memory_pool = GPUMemoryPool{kMemoryPoolSize}; // 256 MB
  memory_pool.Reset();

  const auto image_size = image_width * image_height;

  const auto data_bytes = image_size * sizeof(float_t);
  const auto color_bytes = image_size * sizeof(uint32_t);

  auto device_data = static_cast<float_t*>(memory_pool.Alloc(data_bytes));
  auto device_color = static_cast<uint32_t*>(memory_pool.Alloc(color_bytes));

  constexpr auto kThreadsPerBlock = 512;
  const auto kBlocksPerGrid = (image_size - 1) / kThreadsPerBlock + 1;

  constexpr static auto kMandelbrotSetWidth  = 3.0;  // [-2, 1]
  constexpr static auto kMandelbrotSetHeight = 2.0;  // [-1, 1]
  const auto scale =
    1.0 / std::fmin(image_width  * static_cast<double_t>(zoom_factor) / kMandelbrotSetWidth,
                    image_height * static_cast<double_t>(zoom_factor) / kMandelbrotSetHeight);

  KernelMandelbrotSet<double_t><<<kBlocksPerGrid, kThreadsPerBlock>>>(
      device_data, image_width, image_height,
      static_cast<double_t>(center_real), static_cast<double_t>(center_imag),
      scale, max_iterations, smoothing);

  cuda::KenrelColor<<<kBlocksPerGrid, kThreadsPerBlock>>>(
      device_data, device_color, image_width, image_height,
      max_iterations, coloring_mode, palette);

  CUDA_CHECK(cudaPeekAtLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaMemcpy(image, device_color, color_bytes,
                        cudaMemcpyDeviceToHost));
}

template <typename T>
struct ComplexGpuT {
  using value_type = T;
  T real;
  T imag;
};

using ComplexGPU = ComplexGpuT<double_t>;

template <uint32_t kFactor>
__global__ void KernelDownsampleNxN(
  const uint32_t* __restrict__ src_color,
  uint32_t* __restrict__ dst_color,
  uint32_t dst_width, uint32_t dst_height) {

  const auto x = blockIdx.x * blockDim.x + threadIdx.x;
  const auto y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x >= dst_width || y >= dst_height) {
    return;
  }

  const uint32_t src_width = dst_width * kFactor;
  const uint32_t sx = x * kFactor;
  const uint32_t sy = y * kFactor;

  uint32_t r = 0;
  uint32_t g = 0;
  uint32_t b = 0;
  uint32_t a = 0;

#pragma unroll
  for (uint32_t dy = 0; dy < kFactor; ++dy) {
    const uint32_t row_offset = (sy + dy) * src_width + sx;
#pragma unroll
    for (uint32_t dx = 0; dx < kFactor; ++dx) {
      const uint32_t c = src_color[row_offset + dx];
      r += (c >> 0) & 0xFFu;
      g += (c >> 8) & 0xFFu;
      b += (c >> 16) & 0xFFu;
      a += (c >> 24) & 0xFFu;
    }
  }

  constexpr uint32_t kSamples = kFactor * kFactor;
  constexpr uint32_t kRound = kSamples / 2;

  r = (r + kRound) / kSamples;
  g = (g + kRound) / kSamples;
  b = (b + kRound) / kSamples;
  a = (a + kRound) / kSamples;

  dst_color[y * dst_width + x] = (a << 24) | (b << 16) | (g << 8) | r;
}

template <typename T>
__global__ void KernelMandelbrotSetPerturbation(
  float_t* data, uint32_t width, uint32_t height,
  ComplexGPU* orbit, uint32_t orbit_size,
  T center_real, T center_imag, T scale,
  uint32_t max_iterations, bool smoothing_step = false) {

  const auto x = blockIdx.x * blockDim.x + threadIdx.x;
  const auto y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x >= width || y >= height) {
    return;
  }

  const auto pixel_index = y * width + x;

  // Sub-pixel jitter within each 4x4 block (reuses rotated pattern on 2x2 sub-tiles)
  constexpr T kJitter[2][2][2] = {
    { { T{ -0.125 }, T{ 0.125 } },{ T{ 0.125 }, T{ -0.125 } } },
    { { T{ -0.125 }, T{ -0.125 } },{ T{ 0.125 }, T{ 0.125 } } }
  };
  const auto jx = kJitter[y & 1u][x & 1u][0];
  const auto jy = kJitter[y & 1u][x & 1u][1];

  const auto real0 = (static_cast<T>(x) + T{ 0.5 } + jx - static_cast<T>(width) * T { 0.5 })* scale;
  const auto imag0 = (static_cast<T>(y) + T{ 0.5 } + jy - static_cast<T>(height) * T { 0.5 })* scale;

  if (CardioidCheck(center_real + real0, center_imag + imag0)) {
    data[pixel_index] = static_cast<float_t>(max_iterations);
    return;
  }

  auto real = T{ 0 };
  auto imag = T{ 0 };
  auto iterations = max_iterations;

  auto limit = T{ 4 };
  if (smoothing_step) {
    limit = T{ 16 };
  }

  auto orbit_index = uint32_t{ 0 };
  for (auto i = uint32_t{ 0 }; i < max_iterations; ++i) {
    auto Zr = orbit[orbit_index].real;
    auto Zi = orbit[orbit_index].imag;

    ++orbit_index;

    const auto dr2 = real * real - imag * imag;
    const auto di2 = 2.0 * real * imag;

    const auto tdr = 2.0 * (Zr * real - Zi * imag);
    const auto tdi = 2.0 * (Zr * imag + Zi * real);

    real = tdr + dr2 + real0;
    imag = tdi + di2 + imag0;

    Zr = orbit[orbit_index].real;
    Zi = orbit[orbit_index].imag;

    const auto zr = Zr + real;
    const auto zi = Zi + imag;

    if (zr * zr + zi * zi > limit) {
      iterations = i;
      break;
    }

    const auto dz2 = real * real + imag * imag;
    const auto Z2 = Zr * Zr + Zi * Zi;

    if (dz2 > Z2 || orbit_index == orbit_size) {
      real = zr;
      imag = zi;
      orbit_index = 0;
    }
  }

  if (smoothing_step && iterations < max_iterations) {
    const auto zr = orbit[orbit_index].real + real;
    const auto zi = orbit[orbit_index].imag + imag;
    const auto log_zn = log(zr * zr + zi * zi) * T { 0.5 };
    const auto nu = log2(log_zn);
    data[pixel_index] = static_cast<float_t>(iterations) + 1.f - nu;
  }
  else {
    data[pixel_index] = static_cast<float_t>(iterations);
  }
}

void VisualizePerturbation(
  uint32_t* image, uint32_t image_width, uint32_t image_height,
  Float center_real, Float center_imag, Float zoom_factor,
  uint32_t max_iterations, uint32_t coloring_mode,
  uint32_t palette, bool smoothing) {

  constexpr auto kMemoryPoolSize = 512 << 20;  // 512 MB for 4x4 SSAA headroom
  static auto memory_pool = GPUMemoryPool{ kMemoryPoolSize };
  memory_pool.Reset();

  auto orbit = ComputeReferenceOrbit(Complex{ center_real, center_imag }, max_iterations, smoothing);
  auto orbit_gpu = std::vector<ComplexGPU>(orbit.size());

  for (auto i = uint32_t{ 0 }; i < orbit.size(); ++i) {
    orbit_gpu[i].real = static_cast<double_t>(orbit[i].real);
    orbit_gpu[i].imag = static_cast<double_t>(orbit[i].imag);
  }

  constexpr uint32_t kSuperSampleFactor = 4;  // 4x4 = 16 samples per pixel
  const auto ss_width = image_width * kSuperSampleFactor;
  const auto ss_height = image_height * kSuperSampleFactor;
  const auto ss_size = ss_width * ss_height;
  const auto out_size = image_width * image_height;

  const auto ss_data_bytes = ss_size * sizeof(float_t);
  const auto ss_color_bytes = ss_size * sizeof(uint32_t);
  const auto out_color_bytes = out_size * sizeof(uint32_t);
  const auto orbit_bytes = orbit_gpu.size() * sizeof(ComplexGPU);

  auto device_ss_data = static_cast<float_t*>(memory_pool.Alloc(ss_data_bytes));
  auto device_ss_color = static_cast<uint32_t*>(memory_pool.Alloc(ss_color_bytes));
  auto device_out_color = static_cast<uint32_t*>(memory_pool.Alloc(out_color_bytes));
  auto device_orbit = static_cast<ComplexGPU*>(memory_pool.Alloc(orbit_bytes));

  cudaMemcpy(device_orbit, orbit_gpu.data(), orbit_bytes, cudaMemcpyHostToDevice);

  constexpr auto kBlockSize = dim3(8, 8);
  const auto kSSGridSize = dim3(
    (ss_width + kBlockSize.x - 1) / kBlockSize.x,
    (ss_height + kBlockSize.y - 1) / kBlockSize.y
  );

  constexpr static auto kMandelbrotSetWidth = 3.0;  // [-2, 1]
  constexpr static auto kMandelbrotSetHeight = 2.0;  // [-1, 1]
  const auto base_ppu = std::fmin(ss_width / kMandelbrotSetWidth,
    ss_height / kMandelbrotSetHeight);
  const auto scale = static_cast<double_t>(Float{ 1.0 } / (Float{ base_ppu } * zoom_factor));

  KernelMandelbrotSetPerturbation<ComplexGPU::value_type> << <kSSGridSize, kBlockSize >> > (
    device_ss_data, ss_width, ss_height,
    device_orbit, static_cast<uint32_t>(orbit.size()) - 1,
    static_cast<double_t>(center_real), static_cast<double_t>(center_imag),
    scale, max_iterations, smoothing
    );

  constexpr auto kThreadsPerBlock = 512;
  const auto kSSBlocksPerGrid = (ss_size - 1) / kThreadsPerBlock + 1;

  cuda::KenrelColor << <kSSBlocksPerGrid, kThreadsPerBlock >> > (
    device_ss_data, device_ss_color, ss_width, ss_height,
    max_iterations, coloring_mode, palette);

  const auto kOutGridSize = dim3(
    (image_width + kBlockSize.x - 1) / kBlockSize.x,
    (image_height + kBlockSize.y - 1) / kBlockSize.y
  );

  KernelDownsampleNxN<kSuperSampleFactor> << <kOutGridSize, kBlockSize >> > (
    device_ss_color, device_out_color, image_width, image_height);

  CUDA_CHECK(cudaPeekAtLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaMemcpy(image, device_out_color, out_color_bytes,
    cudaMemcpyDeviceToHost));
}



}  // namespace cuda
}  // namespace mandelbrot