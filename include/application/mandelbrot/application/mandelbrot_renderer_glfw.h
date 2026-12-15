#pragma once

#include <GLFW/glfw3.h>

#include "mandelbrot/core/image.h"
#include "mandelbrot/core/render_options.h"
#include "mandelbrot/core/size.h"

#include "mandelbrot/application/mandelbrot_renderer.h"

namespace mandelbrot {

class MandelbrotRendererGLFW : public MandelbrotRenderer {
 public:
  MandelbrotRendererGLFW(const Size& size);

 protected:
  bool IsDirty(const Complex& center, Float zoom,
               const RenderOptions& render_options) const override;
  void RenderImage(const Image& image) const override;

 private:
  mutable GLuint m_textureID = 0;
  mutable int m_texWidth = 0;
  mutable int m_texHeight = 0;
};

}  // namespace mandelbrot