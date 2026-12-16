#include "vision/image.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "model/vision.h"
#include "util/common.h"

namespace g4 {

void composite_on_white(const uint8_t* rgba, int n_px, uint8_t* rgb) {
  // PIL AlphaComposite.c, dst = (255, 255, 255, 255): 7 extra bits of precision, rounded /255.
  constexpr uint32_t P = 7;
  auto div255 = [](uint32_t a) { return ((a >> 8) + a) >> 8; };
  for (int i = 0; i < n_px; ++i) {
    const uint8_t* s = rgba + 4 * i;
    uint8_t* o = rgb + 3 * i;
    const uint32_t a = s[3];
    if (a == 0) {
      o[0] = o[1] = o[2] = 255;
      continue;
    }
    const uint32_t blend = 255 * (255 - a);
    const uint32_t outa255 = a * 255 + blend;
    const uint32_t coef1 = a * 255 * 255 * (1u << P) / outa255;
    const uint32_t coef2 = 255 * (1u << P) - coef1;
    for (int c = 0; c < 3; ++c) o[c] = (uint8_t)(div255(s[c] * coef1 + 255 * coef2 + (0x80u << P)) >> P);
  }
}

std::vector<uint8_t> apply_orientation(const std::vector<uint8_t>& px, int w, int h, int ch, int o, int* ow,
                                       int* oh) {
  if (o < 2 || o > 8) {
    *ow = w, *oh = h;
    return px;
  }
  const bool swap = o >= 5;
  const int W = swap ? h : w, H = swap ? w : h;
  std::vector<uint8_t> out((size_t)W * H * ch);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      int sx = x, sy = y;
      switch (o) {
        case 2: sx = w - 1 - x; break;                  // mirror
        case 3: sx = w - 1 - x, sy = h - 1 - y; break;  // 180
        case 4: sy = h - 1 - y; break;                  // flip
        case 5: sx = y, sy = x; break;                  // transpose
        case 6: sx = y, sy = h - 1 - x; break;          // 90 clockwise
        case 7: sx = w - 1 - y, sy = h - 1 - x; break;  // transverse
        case 8: sx = w - 1 - y, sy = x; break;          // 90 counter-clockwise
      }
      std::copy_n(&px[((size_t)sy * w + sx) * ch], ch, &out[((size_t)y * W + x) * ch]);
    }
  *ow = W, *oh = H;
  return out;
}

void image_target_size(int h, int w, int patch, int max_soft_tokens, int pool, int* th, int* tw) {
  const int max_patches = max_soft_tokens * pool * pool;
  const double target_px = (double)max_patches * patch * patch;
  const double factor = std::sqrt(target_px / ((double)h * w));
  const int side = pool * patch;
  int H = (int)std::floor(factor * h / side) * side;
  int W = (int)std::floor(factor * w / side) * side;
  if (H == 0 && W == 0) throw std::runtime_error("image too small");
  const int max_side = (max_patches / (pool * pool)) * side;
  if (H == 0) {
    H = side;
    W = std::min((int)std::floor((double)w / h) * side, max_side);
  } else if (W == 0) {
    W = side;
    H = std::min((int)std::floor((double)h / w) * side, max_side);
  }
  if ((double)H * W > target_px) throw std::runtime_error(strf("cannot fit a %dx%d image into %d patches", w, h, max_patches));
  *th = H, *tw = W;
}

namespace {

// Taps of one output pixel: first input index and int16 fixed-point weights.
struct Taps {
  std::vector<int> lo, n;
  std::vector<int32_t> w;  // n_out * max_taps
  int max_taps = 0, prec = 0;
};

// ATen _compute_index_ranges_int16_weights for bicubic antialias (PIL's filter, a = -0.5).
Taps bicubic_taps(int n_in, int n_out) {
  const double scale = (double)n_in / n_out;
  const double fs = std::max(scale, 1.0);
  const double support = 2.0 * fs;
  auto filt = [](double x) {
    const double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
  };
  Taps t;
  t.max_taps = (int)std::ceil(support) * 2 + 1;
  t.lo.resize(n_out);
  t.n.resize(n_out);
  std::vector<double> wd((size_t)n_out * t.max_taps, 0.0);
  double wmax = 0;
  for (int i = 0; i < n_out; ++i) {
    const double center = (i + 0.5) * scale;
    const int lo = std::max((int)(center - support + 0.5), 0);
    const int hi = std::min((int)(center + support + 0.5), n_in);
    const int n = std::min(hi - lo, t.max_taps);
    double sum = 0;
    double* w = &wd[(size_t)i * t.max_taps];
    for (int j = 0; j < n; ++j) sum += (w[j] = filt((j + lo - center + 0.5) / fs));
    if (sum != 0)
      for (int j = 0; j < n; ++j) w[j] /= sum;
    for (int j = 0; j < n; ++j) wmax = std::max(wmax, w[j]);
    t.lo[i] = lo, t.n[i] = n;
  }
  while (t.prec < 22 && (int)(0.5 + wmax * (1 << (t.prec + 1))) < (1 << 15)) ++t.prec;
  t.w.resize(wd.size());
  for (size_t k = 0; k < wd.size(); ++k) {
    const double v = wd[k] * (1 << t.prec);
    t.w[k] = (int32_t)(v < 0 ? v - 0.5 : v + 0.5);
  }
  return t;
}

// Resample along one axis of an interleaved uint8 image (3 channels).
void resample(const uint8_t* in, int w, int h, bool horizontal, int n_out, uint8_t* out) {
  const int n_in = horizontal ? w : h;
  const Taps t = bicubic_taps(n_in, n_out);
  const int64_t half = 1ll << (t.prec - 1);
  const int ow = horizontal ? n_out : w, oh = horizontal ? h : n_out;
  for (int y = 0; y < oh; ++y)
    for (int x = 0; x < ow; ++x) {
      const int i = horizontal ? x : y;
      const int32_t* wt = &t.w[(size_t)i * t.max_taps];
      for (int c = 0; c < 3; ++c) {
        int64_t acc = half;
        for (int j = 0; j < t.n[i]; ++j) {
          const int sx = horizontal ? t.lo[i] + j : x, sy = horizontal ? y : t.lo[i] + j;
          acc += (int64_t)wt[j] * in[((size_t)sy * w + sx) * 3 + c];
        }
        out[((size_t)y * ow + x) * 3 + c] = (uint8_t)std::clamp<int64_t>(acc >> t.prec, 0, 255);
      }
    }
}

}  // namespace

RgbImage resize_bicubic_aa(const RgbImage& in, int th, int tw) {
  RgbImage cur = in;
  if (cur.w != tw) {
    RgbImage o{tw, cur.h, std::vector<uint8_t>((size_t)tw * cur.h * 3)};
    resample(cur.px.data(), cur.w, cur.h, true, tw, o.px.data());
    cur = std::move(o);
  }
  if (cur.h != th) {
    RgbImage o{cur.w, th, std::vector<uint8_t>((size_t)cur.w * th * 3)};
    resample(cur.px.data(), cur.w, cur.h, false, th, o.px.data());
    cur = std::move(o);
  }
  return cur;
}

ImagePatches preprocess_image(const RgbImage& img, const VisionConfig& vc, int max_soft_tokens) {
  if (!valid_soft_tokens(max_soft_tokens))
    throw std::runtime_error(strf("image tokens must be 70, 140, 280, 560 or 1120 (got %d)", max_soft_tokens));
  int th, tw;
  image_target_size(img.h, img.w, vc.patch, max_soft_tokens, vc.pool, &th, &tw);
  ImagePatches p;
  p.resized = (th == img.h && tw == img.w) ? img : resize_bicubic_aa(img, th, tw);
  p.ph = th / vc.patch;
  p.pw = tw / vc.patch;
  p.n_soft = p.n_patches() / (vc.pool * vc.pool);
  return p;
}

std::vector<float> patch_values(const ImagePatches& p, int patch) {
  const int vals = patch * patch * 3;
  const float k = (float)(1.0 / 255.0);
  std::vector<float> out((size_t)p.n_patches() * vals);
  const int W = p.resized.w;
  for (int py = 0; py < p.ph; ++py)
    for (int px = 0; px < p.pw; ++px) {
      float* o = &out[((size_t)py * p.pw + px) * vals];
      for (int r = 0; r < patch; ++r) {
        const uint8_t* row = &p.resized.px[(((size_t)py * patch + r) * W + (size_t)px * patch) * 3];
        for (int i = 0; i < patch * 3; ++i) *o++ = row[i] * k;
      }
    }
  return out;
}

}  // namespace g4
