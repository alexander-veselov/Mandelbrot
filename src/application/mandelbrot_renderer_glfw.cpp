#include "mandelbrot/application/mandelbrot_renderer_glfw.h"

#include "mandelbrot/core/cuda/mandelbrot_set.h"

namespace mandelbrot {

MandelbrotRendererGLFW::MandelbrotRendererGLFW(const Size& size)
    : MandelbrotRenderer{size} {}

bool MandelbrotRendererGLFW::IsDirty(
    const Complex& center, Float zoom,
    const RenderOptions& render_options) const {
  return center != center_ || zoom != zoom_ || render_options != render_options_;
}

#ifndef GL_GENERATE_MIPMAP
#define GL_GENERATE_MIPMAP 0x8191
#endif

void MandelbrotRendererGLFW::RenderImage(const Image& image) const {
  static_assert(std::is_same_v<Image::Type, uint32_t>,
    "Image::Type must be uint32_t");

  if (image_zoom_ == Float{ 0 }) {
    return;
  }

  const float kScale = static_cast<float>(zoom_ / image_zoom_);

  const int width = image.GetWidth();
  const int height = image.GetHeight();

  // 1. Lazy-initialize the texture once with trilinear mipmapping & linear mag filtering
  if (m_textureID == 0) {
    glGenTextures(1, &m_textureID);
    glBindTexture(GL_TEXTURE_2D, m_textureID);
    glTexParameteri(GL_TEXTURE_2D, GL_GENERATE_MIPMAP, GL_TRUE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP);
  }
  else {
    glBindTexture(GL_TEXTURE_2D, m_textureID);
  }

  // 2. Allocate storage only on first frame or image resize; otherwise stream pixels
  if (width != m_texWidth || height != m_texHeight) {
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA,
      GL_UNSIGNED_BYTE, image.GetData());
    m_texWidth = width;
    m_texHeight = height;
  }
  else {
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RGBA,
      GL_UNSIGNED_BYTE, image.GetData());
  }

  // 3. Draw a scaled and shifted quad centered on the screen
  const float fWidth = static_cast<float>(width);
  const float fHeight = static_cast<float>(height);
  const float scaledWidth = fWidth * kScale;
  const float scaledHeight = fHeight * kScale;

  const float centerOffsetX = (fWidth - scaledWidth) * 0.5f;
  const float centerOffsetY = (fHeight - scaledHeight) * 0.5f;

  // Match VisualizePerturbation's exact pixelsPerUnit (1.0 / scale)
  constexpr double kMandelbrotSetWidth = 3.0;  // [-2, 1]
  constexpr double kMandelbrotSetHeight = 2.0;  // [-1, 1]
  const double basePixelsPerUnit = std::min(
    static_cast<double>(width) / kMandelbrotSetWidth,
    static_cast<double>(height) / kMandelbrotSetHeight);

  const Float pixelsPerUnit = Float{ basePixelsPerUnit } * zoom_;

  const float panX = -static_cast<float>((center_.real - image_center_.real) * pixelsPerUnit);
  const float panY = -static_cast<float>((center_.imag - image_center_.imag) * pixelsPerUnit);

  const float offsetX = centerOffsetX + panX;
  const float offsetY = centerOffsetY + panY;

  glEnable(GL_TEXTURE_2D);
  glBegin(GL_QUADS);
  glTexCoord2f(0.0f, 0.0f); glVertex2f(offsetX, offsetY);
  glTexCoord2f(1.0f, 0.0f); glVertex2f(offsetX + scaledWidth, offsetY);
  glTexCoord2f(1.0f, 1.0f); glVertex2f(offsetX + scaledWidth, offsetY + scaledHeight);
  glTexCoord2f(0.0f, 1.0f); glVertex2f(offsetX, offsetY + scaledHeight);
  glEnd();
  glDisable(GL_TEXTURE_2D);
}





}  // namespace mandelbrot