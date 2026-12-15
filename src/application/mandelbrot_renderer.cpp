#include "mandelbrot/application/mandelbrot_renderer.h"

#include "mandelbrot/core/cuda/mandelbrot_set.h"

namespace mandelbrot {

MandelbrotRenderer::MandelbrotRenderer(const Size& size)
    : image_{size}, staging_image_{ size }, center_{}, zoom_{}, image_center_{},
   image_zoom_{} {}

void MandelbrotRenderer::Render(const Complex& center, Float zoom,
                                const RenderOptions& render_options) {
  // 1. If a background CUDA render finished, swap its result into image_
  if (render_future_.valid() &&
      render_future_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    render_future_.get();
    std::swap(image_, staging_image_);
    image_center_ = pending_center_;
    image_zoom_ = pending_zoom_;
    float z = (float)image_zoom_;
    int i = 0;
  }

  // 2. If no render is currently running and parameters changed, launch a new async job
  const bool isBusy = render_future_.valid();
  const bool needsUpdate = (center != image_center_ || zoom != image_zoom_ ||
                            IsDirty(center, zoom, render_options));

  if (!isBusy && needsUpdate) {
    pending_center_ = center;
    pending_zoom_ = zoom;
    pending_options_ = render_options;

    render_future_ = std::async(
        std::launch::async,
        [this, c = pending_center_, z = pending_zoom_, opts = pending_options_]() {
          cuda::VisualizePerturbation(
              staging_image_.GetData(), staging_image_.GetWidth(),
              staging_image_.GetHeight(), c.real, c.imag, z,
              opts.max_iterations, static_cast<int32_t>(opts.coloring_mode),
              static_cast<int32_t>(opts.palette), opts.smoothing);
        });
  }

  // 3. Update current target camera state and draw immediately without blocking
  center_ = center;
  zoom_ = zoom;
  render_options_ = render_options;

  RenderImage(image_);
}


}  // namespace mandelbrot