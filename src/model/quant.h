// Weight quantization format shared by the converter (CPU) and the Metal kernels.
//
// A quantized matrix W[rows][cols] (cols = input dim, contiguous) is stored as three arrays:
//   q      : rows * cols * bits / 8 bytes. Each group of 32 consecutive values along a row is a
//            little-endian bitstream of `bits` uint32 words; value j occupies bits [j*b, j*b+b).
//            (b=4: word w nibble k = value 8w+k;  b=8: byte k = value k.)
//   scales : rows * (cols / group) fp16
//   biases : rows * (cols / group) fp16   — affine only.
// Dequant: affine  w = scale * q + bias
//          sym     w = scale * (q - 2^(b-1))           (q4 sym/g32 == llama.cpp q4_0 == Gemma QAT)
// `group` (32/64/128) is the scale granularity; packing is always in 32-value blocks so a group
// is a whole number of blocks.
//
// group == 256 is "q4k" (bits 4, affine; llama.cpp Q4_K-style super-blocks of 256 values):
//   scales : rows * (cols / 256) * 2 fp16  — (d, dmin) per super-block
//   biases : rows * (cols / 256) * 3 uint32 — 8 six-bit scales sc_j (bits 6j..) then 8 six-bit
//            mins m_j (bits 48 + 6j..) for the super-block's 32-value blocks j
//   Dequant block j: w = d * sc_j * q - dmin * m_j.   4.5 bits per weight, like q4a_g64, but with
//   scale and offset per 32 values (quantized) instead of per 64 (fp16).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace g4 {

struct QuantSpec {
  int bits = 4;   // 4, 5, 6, 8
  int group = 64; // 32, 64, 128; 256 = q4k super-blocks (bits 4 only)
  bool sym = false;

  bool kq() const { return group == 256; }
  uint64_t q_bytes(int64_t rows, int64_t cols) const { return (uint64_t)rows * cols * bits / 8; }
  uint64_t s_bytes(int64_t rows, int64_t cols) const {
    return kq() ? (uint64_t)rows * (cols / 256) * 4 : (uint64_t)rows * (cols / group) * 2;
  }
  uint64_t b_bytes(int64_t rows, int64_t cols) const {
    return sym ? 0 : kq() ? (uint64_t)rows * (cols / 256) * 12 : s_bytes(rows, cols);
  }
  double bpw() const { return kq() ? 4.5 : bits + (sym ? 16.0 : 32.0) / group; }
  std::string str() const;
};

struct QuantStats {
  double sq_err = 0, sq_ref = 0;  // for relative RMSE
  int64_t groups = 0, exact_groups = 0;
};

// Quantize `rows` rows of fp32 input (row stride = cols) into the output arrays (already sized).
// Multithreaded. Returns error statistics (unweighted).
//   col_weight: importance per input column (cols floats, e.g. E[x^2] from calibration; nullptr =
//               uniform): each group minimises sum_k col_weight[k] * (w_k - w^_k)^2.
//   search:     affine groups also try refined scales with a weighted least-squares fit.
QuantStats quantize_rows(const float* w, int64_t rows, int64_t cols, const QuantSpec& spec, uint8_t* q,
                         uint16_t* scales, uint16_t* biases, const float* col_weight = nullptr,
                         bool search = false);

// Returns true if (nearly) every group lies on a symmetric `bits`-bit grid with group size `group`
// — i.e. the checkpoint was quantization-aware-trained for that format. Samples rows for speed.
bool detect_sym_grid(const float* w, int64_t rows, int64_t cols, int bits, int group);

// q4k: quantize one 256-value super-block x (importance w, nullptr = uniform) into 32 packed
// words (q), (d, dmin) fp16 and 3 packed uint32 of six-bit scales / mins. Returns the weighted
// squared error; deq (optional) receives the dequantized values.
double quantize_q4k_superblock(const float* x, const float* w, uint32_t* q, uint16_t* ds, uint32_t* packed,
                               float* deq = nullptr);

// Reference dequantization of one row (tests / CPU reference).
void dequantize_row(const uint8_t* q, const uint16_t* scales, const uint16_t* biases, int64_t cols,
                    const QuantSpec& spec, float* out);

}  // namespace g4
