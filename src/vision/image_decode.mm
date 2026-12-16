// Image decoding with ImageIO (vision/image.h).
//
// Pixels are taken from the decoded CGImage as stored, without colour management, like PIL (which
// ignores ICC profiles): 8-bit RGB / RGBA / gray / gray+alpha in any of CoreGraphics' 8-bit layouts.
// Anything else (16-bit, float, CMYK, indexed) is drawn into an 8-bit sRGB bitmap on white instead.
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include <fstream>
#include <sstream>
#include <stdexcept>

#include "util/common.h"
#include "vision/image.h"

namespace g4 {

namespace {

constexpr double kMaxPixels = 100e6;

template <typename T>
struct CF {  // owns a CoreFoundation reference
  T ref = nullptr;
  explicit CF(T r) : ref(r) {}
  ~CF() {
    if (ref) CFRelease(ref);
  }
  CF(const CF&) = delete;
  CF& operator=(const CF&) = delete;
  operator T() const { return ref; }
};

int orientation_of(CGImageSourceRef src) {
  CF<CFDictionaryRef> props(CGImageSourceCopyPropertiesAtIndex(src, 0, nullptr));
  if (!props) return 1;
  CFNumberRef n = (CFNumberRef)CFDictionaryGetValue(props, kCGImagePropertyOrientation);
  int o = 1;
  if (n) CFNumberGetValue(n, kCFNumberIntType, &o);
  return o;
}

// 8-bit layouts read directly. Returns false if the image needs the drawing fallback.
bool read_direct(CGImageRef img, std::vector<uint8_t>* rgba, int w, int h) {
  if (CGImageGetBitsPerComponent(img) != 8) return false;
  const CGColorSpaceModel model = CGColorSpaceGetModel(CGImageGetColorSpace(img));
  if (model != kCGColorSpaceModelRGB && model != kCGColorSpaceModelMonochrome) return false;
  const size_t bpp = CGImageGetBitsPerPixel(img), bpr = CGImageGetBytesPerRow(img);
  const CGImageAlphaInfo alpha = CGImageGetAlphaInfo(img);
  const uint32_t order = CGImageGetBitmapInfo(img) & kCGBitmapByteOrderMask;
  if (CGImageGetBitmapInfo(img) & kCGBitmapFloatComponents) return false;
  const int ncomp = model == kCGColorSpaceModelRGB ? 3 : 1;
  const bool has_alpha = alpha != kCGImageAlphaNone && alpha != kCGImageAlphaNoneSkipLast &&
                         alpha != kCGImageAlphaNoneSkipFirst;
  const bool first = alpha == kCGImageAlphaFirst || alpha == kCGImageAlphaPremultipliedFirst ||
                     alpha == kCGImageAlphaNoneSkipFirst;
  const bool premul = alpha == kCGImageAlphaPremultipliedFirst || alpha == kCGImageAlphaPremultipliedLast;
  const bool pad = alpha != kCGImageAlphaNone;  // a 4th (or 2nd) byte, alpha or skipped
  const int bytes = ncomp + (pad ? 1 : 0);
  if (bpp != (size_t)bytes * 8 || alpha == kCGImageAlphaOnly) return false;
  bool reversed = false;
  if (order == kCGBitmapByteOrder32Little && bytes == 4) reversed = true;
  else if (order == kCGBitmapByteOrder16Little && bytes == 2) reversed = true;
  else if (order != kCGBitmapByteOrderDefault && order != kCGBitmapByteOrder32Big && order != kCGBitmapByteOrder16Big)
    return false;

  CF<CFDataRef> data(CGDataProviderCopyData(CGImageGetDataProvider(img)));
  if (!data || (size_t)CFDataGetLength(data) < bpr * (h - 1) + (size_t)w * bytes) return false;
  const uint8_t* base = CFDataGetBytePtr(data);
  rgba->resize((size_t)w * h * 4);
  for (int y = 0; y < h; ++y) {
    const uint8_t* row = base + bpr * y;
    for (int x = 0; x < w; ++x) {
      uint8_t b[4];
      for (int k = 0; k < bytes; ++k) b[k] = row[x * bytes + (reversed ? bytes - 1 - k : k)];
      const uint8_t* c = first && pad ? b + 1 : b;  // colour components
      const uint8_t a = !has_alpha ? 255 : first ? b[0] : b[bytes - 1];
      uint8_t* o = &(*rgba)[((size_t)y * w + x) * 4];
      for (int k = 0; k < 3; ++k) o[k] = c[ncomp == 3 ? k : 0];
      o[3] = a;
      if (premul && a < 255)
        for (int k = 0; k < 3; ++k) o[k] = a ? (uint8_t)std::min(255, (o[k] * 255 + a / 2) / a) : 0;
    }
  }
  return true;
}

// Fallback: let CoreGraphics convert into 8-bit RGB on a white background.
void draw_on_white(CGImageRef img, std::vector<uint8_t>* rgba, int w, int h) {
  CGColorSpaceRef cs = CGImageGetColorSpace(img);
  CF<CGColorSpaceRef> srgb(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
  if (!cs || CGColorSpaceGetModel(cs) != kCGColorSpaceModelRGB) cs = srgb;
  rgba->assign((size_t)w * h * 4, 255);
  CF<CGContextRef> ctx(CGBitmapContextCreate(rgba->data(), w, h, 8, (size_t)w * 4, cs,
                                             (uint32_t)kCGImageAlphaNoneSkipLast | (uint32_t)kCGBitmapByteOrder32Big));
  if (!ctx) throw std::runtime_error("cannot convert the image to 8-bit RGB");
  CGContextSetRGBFillColor(ctx, 1, 1, 1, 1);
  CGContextFillRect(ctx, CGRectMake(0, 0, w, h));
  CGContextSetInterpolationQuality(ctx, kCGInterpolationNone);
  CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), img);
  for (size_t i = 0; i < (size_t)w * h; ++i) (*rgba)[i * 4 + 3] = 255;
}

}  // namespace

RgbImage decode_image(const uint8_t* bytes, size_t n) {
  @autoreleasepool {
    CF<CFDataRef> data(CFDataCreateWithBytesNoCopy(nullptr, bytes, (CFIndex)n, kCFAllocatorNull));
    CF<CGImageSourceRef> src(CGImageSourceCreateWithData(data, nullptr));
    if (!src || CGImageSourceGetCount(src) < 1) throw std::runtime_error("not a decodable image");
    CF<CGImageRef> img(CGImageSourceCreateImageAtIndex(src, 0, nullptr));
    if (!img) throw std::runtime_error("cannot decode the image");
    const int w = (int)CGImageGetWidth(img), h = (int)CGImageGetHeight(img);
    if (w <= 0 || h <= 0) throw std::runtime_error("empty image");
    if ((double)w * h > kMaxPixels) throw std::runtime_error(strf("image too large (%dx%d)", w, h));

    std::vector<uint8_t> rgba;
    if (!read_direct(img, &rgba, w, h)) draw_on_white(img, &rgba, w, h);
    int ow, oh;
    rgba = apply_orientation(rgba, w, h, 4, orientation_of(src), &ow, &oh);
    RgbImage out{ow, oh, std::vector<uint8_t>((size_t)ow * oh * 3)};
    composite_on_white(rgba.data(), ow * oh, out.px.data());
    return out;
  }
}

RgbImage load_image(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string s = ss.str();
  return decode_image((const uint8_t*)s.data(), s.size());
}

}  // namespace g4
