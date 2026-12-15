#pragma once

#include <atomic>
#include <future>

#include "mandelbrot/core/coloring_mode.h"
#include "mandelbrot/core/complex.h"
#include "mandelbrot/core/image.h"
#include "mandelbrot/core/render_options.h"
#include "mandelbrot/core/size.h"

namespace mandelbrot {

class MandelbrotRenderer {
 public:
  MandelbrotRenderer(const Size& size);

  void Render(const Complex& center, Float zoom,
              const RenderOptions& render_options);

 protected:
  virtual bool IsDirty(const Complex& center, Float zoom,
                       const RenderOptions& render_options) const = 0;
  virtual void RenderImage(const Image& image) const = 0;

 protected:
  Image image_;
  Image staging_image_;  // Background thread writes here
  Complex image_center_;
  Float image_zoom_;

  Complex center_;
  Float zoom_;
  RenderOptions render_options_;

   private:
  std::future<void> render_future_;
  std::atomic<bool> is_rendering_{false};
  Complex pending_center_;
  Float pending_zoom_;
  RenderOptions pending_options_;
};

}  // namespace mandelbrot