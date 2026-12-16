// Re-rotating cached sliding-layer K vectors for context shifting (Engine::shift).
//
// qkv_prep stores K = rope(k, pos) with rotate_half pairs (j, j + D/2) for all D/2 pairs and
// inv_freq_j = theta^(-2j/D) (fp32). RoPE angles add, so rotating a stored vector by
// -n * inv_freq_j gives exactly rope(k, pos - n). Q8 vectors are dequantised, rotated and
// requantised the way qkv_prep quantises (fp16 scale = absmax/127 per 32 elements).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace g4 {

// cos/sin of the rotation by -n positions for each of the D/2 pairs.
inline void rope_shift_table(int D, float theta, int n, float* cs, float* sn) {
  for (int j = 0; j < D / 2; ++j) {
    const float inv_freq = 1.0f / powf(theta, (float)(2 * j) / (float)D);  // as in qkv_prep
    const double ang = -(double)n * (double)inv_freq;
    cs[j] = (float)cos(ang);
    sn[j] = (float)sin(ang);
  }
}

inline void rope_rotate(float* v, int D, const float* cs, const float* sn) {
  const int half = D / 2;
  for (int j = 0; j < half; ++j) {
    const float x = v[j], y = v[j + half];
    v[j] = x * cs[j] - y * sn[j];
    v[j + half] = y * cs[j] + x * sn[j];
  }
}

// One Q8 vector: data[D] int8, scales[D/32] fp16. tmp: D floats.
inline void rerotate_q8(int8_t* d, _Float16* s, int D, const float* cs, const float* sn, float* tmp) {
  for (int e = 0; e < D; ++e) tmp[e] = (float)s[e / 32] * d[e];
  rope_rotate(tmp, D, cs, sn);
  for (int g = 0; g < D / 32; ++g) {
    float amax = 0;
    for (int e = 0; e < 32; ++e) amax = std::max(amax, std::fabs(tmp[g * 32 + e]));
    const _Float16 sc = (_Float16)(amax / 127.0f);
    const float isc = (float)sc > 0 ? 1.0f / (float)sc : 0.0f;
    s[g] = sc;
    for (int e = 0; e < 32; ++e) d[g * 32 + e] = (int8_t)std::clamp(rintf(tmp[g * 32 + e] * isc), -127.0f, 127.0f);
  }
}

inline void rerotate_f16(_Float16* d, int D, const float* cs, const float* sn, float* tmp) {
  for (int e = 0; e < D; ++e) tmp[e] = (float)d[e];
  rope_rotate(tmp, D, cs, sn);
  for (int e = 0; e < D; ++e) d[e] = (_Float16)tmp[e];
}

}  // namespace g4
