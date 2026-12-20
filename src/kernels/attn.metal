// Attention over the quantised KV cache (flash-decoding style).
//
// One threadgroup = one KV head x one key split x one query token, NSG = 4 simdgroups. Keys are
// processed in blocks of 128 (32 per simdgroup) in three phases:
//   1. scores:  each lane owns one key and computes q.k for all G query heads sharing this KV head.
//               K is fetched (sliding) or re-derived as rope(V * k_norm_w) (full layers,
//               attention_k_eq_v) once per key and reused for all G heads; no per-key reductions.
//   2. softmax: per head, block max / exp / sum with simd reductions; running (m, l) and the
//               rescale factor live in threadgroup memory.
//   3. P.V:     lanes own head dimensions; each simdgroup accumulates its (head, dim-slice) over
//               the block's keys reading probabilities from threadgroup memory.
// Scale is 1.0 (Gemma 4 folds it into the q/k norms); no attention softcap.
//
// n_splits == 1: writes normalised output directly (prefill, short decode).
// n_splits  > 1: writes partials {m, l, acc[hd]} for attn_reduce (decode split-K).
//
// Grid: (kv_heads, n_splits, T). Threadgroup: 128 threads.
#include "kvcache.h"
#include "shared.h"

constant constexpr float NEG_BIG = -1e30f;  // finite "-inf" (fast-math assumes no infinities)
constant constexpr int NSG = 4;             // simdgroups per threadgroup
constant constexpr int BK = 32 * NSG;       // keys per block

// N consecutive cache elements of vector `vec` starting at e (N divides 32, e aligned to N).
template <int KVT, int N>
inline void kv_load(const device uchar* data, const device half* scales, uint vec, uint hd, uint e,
                    thread float* out) {
  if (KVT == G4_KV_Q8) {
    const float s = (float)scales[(ulong)vec * (hd / 32) + e / 32];
    const device char* p = (const device char*)data + (ulong)vec * hd + e;
    if (N % 16 == 0) {
      for (int c = 0; c < N / 16; ++c) {
        char4 a = ((const device char4*)p)[4 * c], b = ((const device char4*)p)[4 * c + 1],
              d = ((const device char4*)p)[4 * c + 2], f = ((const device char4*)p)[4 * c + 3];
        float4 fa = float4(a) * s, fb = float4(b) * s, fd = float4(d) * s, ff = float4(f) * s;
        for (int i = 0; i < 4; ++i) {
          out[16 * c + i] = fa[i];
          out[16 * c + 4 + i] = fb[i];
          out[16 * c + 8 + i] = fd[i];
          out[16 * c + 12 + i] = ff[i];
        }
      }
    } else {
      for (int i = 0; i < N; i += 4) {
        float4 v = float4(((const device char4*)p)[i / 4]) * s;
        out[i] = v.x; out[i + 1] = v.y; out[i + 2] = v.z; out[i + 3] = v.w;
      }
    }
  } else {
    const device half4* p = (const device half4*)((const device half*)data + (ulong)vec * hd + e);
    for (int i = 0; i < N / 4; ++i) {
      float4 v = float4(p[i]);
      out[4 * i] = v.x; out[4 * i + 1] = v.y; out[4 * i + 2] = v.z; out[4 * i + 3] = v.w;
    }
  }
}

template <int KVT, int HD, int G, bool PVS = false>
kernel void attn(const device float* qkv [[buffer(0)]],
                 const device uchar* k_data [[buffer(1)]],
                 const device half* k_scale [[buffer(2)]],
                 const device uchar* v_data [[buffer(3)]],
                 const device half* v_scale [[buffer(4)]],
                 const device float* k_norm_w [[buffer(5)]],
                 const device half2* rope [[buffer(6)]],
                 device float* out [[buffer(7)]],
                 device float* part [[buffer(8)]],
                 constant AttnParams& p [[buffer(9)]],
                 const device TreeInfo& tr [[buffer(10)]],
                 uint3 tg [[threadgroup_position_in_grid]],
                 uint tid [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]]) {
  constexpr int HALF = HD / 2;
  // P.V work split: heads per simdgroup (HPS) x dim slices (NSL); CD dims per lane.
  // PVS: every simdgroup takes a dim slice of all G heads (each V element unpacked once per key).
  constexpr int HPS = PVS ? G : G >= NSG ? G / NSG : 1;
  constexpr int NSL = PVS ? NSG : G >= NSG ? 1 : NSG / G;
  constexpr int HST = PVS ? 1 : NSG;  // head stride within a simdgroup
  constexpr int CD = HD / (32 * NSL);

  threadgroup float qs[G * HD];
  threadgroup float kw[HD];
  threadgroup float sc[G * BK];
  threadgroup float m_st[G], l_st[G], c_st[G];

  const uint kvh = tg.x, split = tg.y, t = tg.z;
  // Tree mode (TreeInfo): query at tpos[t]; keys before pos0 plus the chunk keys in mask[t].
  const uint qp = p.tree ? tr.tpos[t] : p.pos0 + t;
  const uint tmask = p.tree ? tr.mask[t] : 0u;
  const uint hi_end = p.tree ? p.pos0 + (tmask ? 32u - clz(tmask) : 0u) : qp + 1;
  const uint lo_start = (p.window && qp + 1 > p.window) ? qp + 1 - p.window : 0;
  const uint s0 = lo_start + split * p.split_len;
  // min(hi_end, s0 + split_len) without 32-bit overflow (a single split has split_len = ~0u)
  const uint s1 = s0 >= hi_end ? s0 : hi_end - s0 <= p.split_len ? hi_end : s0 + p.split_len;

  const device float* q = qkv + t * p.qkv_stride + kvh * G * HD;
  for (uint i = tid; i < G * HD; i += 32 * NSG) qs[i] = q[i];
  if (p.derive_k)
    for (uint i = tid; i < HD; i += 32 * NSG) kw[i] = k_norm_w[i];
  if (tid < G) {
    m_st[tid] = NEG_BIG;
    l_st[tid] = 0.0f;
  }
  if (p.derive_k) {
    // K = rope(V * k_norm_w): fold k_norm_w into q on the dims RoPE leaves alone, so those keys
    // need no per-element multiply (q.(w*v) = (q*w).v).
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < G * HD; i += 32 * NSG) {
      const uint j = i % HD;
      if (j % HALF >= p.rope_pairs) qs[i] *= k_norm_w[j];
    }
  }

  float acc[HPS][CD];
  for (int h = 0; h < HPS; ++h)
    for (int d = 0; d < CD; ++d) acc[h][d] = 0.0f;
  const uint pv_g0 = PVS ? 0 : G >= NSG ? sg : sg % G;  // first head of this simdgroup
  const uint pv_d0 = (PVS ? sg * (HD / NSL) : G >= NSG ? 0 : (sg / G) * (HD / NSL)) + lane * CD;  // first dim

  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint kb = s0; kb < s1; kb += BK) {
    // ---- 1. scores: lane owns key kp ----
    {
      const uint kp = kb + sg * 32 + lane;
      float s[G];
      for (int g = 0; g < G; ++g) s[g] = NEG_BIG;
      if (kp < s1 && (kp < p.pos0 || !p.tree || ((tmask >> (kp - p.pos0)) & 1u))) {
        for (int g = 0; g < G; ++g) s[g] = 0.0f;
        const uint vec = kvh * p.cap + (p.ring ? kp % p.cap : kp);
        const uint rp = (p.tree && kp >= p.pos0) ? tr.tpos[kp - p.pos0] : kp;  // RoPE position of the key
        for (int e = 0; e < HALF; e += 16) {
          float lo[16], hi[16];
          if (p.derive_k) {
            kv_load<KVT, 16>(v_data, v_scale, vec, HD, e, lo);
            kv_load<KVT, 16>(v_data, v_scale, vec, HD, HALF + e, hi);
            if ((uint)e < p.rope_pairs) {  // rope_pairs is a multiple of 16; other dims: w folded into q
              for (int i = 0; i < 16; ++i) {
                const float a = lo[i] * kw[e + i], b = hi[i] * kw[HALF + e + i];
                const float2 cs = float2(rope[(ulong)rp * p.rope_pairs + e + i]);
                lo[i] = a * cs.x - b * cs.y;
                hi[i] = b * cs.x + a * cs.y;
              }
            }
          } else {
            kv_load<KVT, 16>(k_data, k_scale, vec, HD, e, lo);
            kv_load<KVT, 16>(k_data, k_scale, vec, HD, HALF + e, hi);
          }
          const threadgroup float4* q4 = (const threadgroup float4*)qs;
          for (int g = 0; g < G; ++g) {
            float4 d4 = 0.0f;
            for (int i = 0; i < 4; ++i) {
              d4 = fma(q4[(g * HD + e) / 4 + i], float4(lo[4 * i], lo[4 * i + 1], lo[4 * i + 2], lo[4 * i + 3]), d4);
              d4 = fma(q4[(g * HD + HALF + e) / 4 + i], float4(hi[4 * i], hi[4 * i + 1], hi[4 * i + 2], hi[4 * i + 3]), d4);
            }
            s[g] += (d4.x + d4.y) + (d4.z + d4.w);
          }
        }
      }
      for (int g = 0; g < G; ++g) sc[g * BK + sg * 32 + lane] = s[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- 2. softmax statistics per head ----
    for (uint g = sg; g < (uint)G; g += NSG) {
      float v[BK / 32];
      float mb = NEG_BIG;
      for (int k = 0; k < BK / 32; ++k) {
        v[k] = sc[g * BK + k * 32 + lane];
        mb = max(mb, v[k]);
      }
      mb = simd_max(mb);
      const float m_old = m_st[g], m_new = max(m_old, mb);
      float ps = 0.0f;
      for (int k = 0; k < BK / 32; ++k) {
        float e = exp(v[k] - m_new);
        sc[g * BK + k * 32 + lane] = e;
        ps += e;
      }
      ps = simd_sum(ps);
      if (lane == 0) {
        const float corr = exp(m_old - m_new);
        c_st[g] = corr;
        l_st[g] = l_st[g] * corr + ps;
        m_st[g] = m_new;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- 3. P.V: lanes own dims ----
    {
      for (int h = 0; h < HPS; ++h) {
        const float corr = c_st[pv_g0 + h * HST];
        for (int d = 0; d < CD; ++d) acc[h][d] *= corr;
      }
      const uint nk = min((uint)BK, s1 - kb);
#pragma unroll(4)
      for (uint k = 0; k < nk; ++k) {
        const uint kp = kb + k;
        const uint vec = kvh * p.cap + (p.ring ? kp % p.cap : kp);
        float v[CD];
        kv_load<KVT, CD>(v_data, v_scale, vec, HD, pv_d0, v);
        for (int h = 0; h < HPS; ++h) {
          const float pr = sc[(pv_g0 + h * HST) * BK + k];
          for (int d = 0; d < CD; ++d) acc[h][d] = fma(pr, v[d], acc[h][d]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int h = 0; h < HPS; ++h) {
    const uint g = pv_g0 + h * HST;
    const uint qh = kvh * G + g;
    if (p.n_splits == 1) {
      device float* o = out + t * p.out_stride + qh * HD + pv_d0;
      const float inv = l_st[g] > 0.0f ? 1.0f / l_st[g] : 0.0f;
      for (int d = 0; d < CD; ++d) o[d] = acc[h][d] * inv;
    } else {
      device float* pp = part + ((ulong)(t * p.n_heads + qh) * p.n_splits + split) * (HD + 2);
      if (pv_d0 == 0) {
        pp[0] = m_st[g];
        pp[1] = l_st[g];
      }
      for (int d = 0; d < CD; ++d) pp[2 + pv_d0 + d] = acc[h][d];
    }
  }
}

#define ATTN_INST(KVT, HD, G, PVS, TAG)                                                           \
  template [[host_name("attn_" TAG)]] kernel void attn<KVT, HD, G, PVS>(                        \
      const device float*, const device uchar*, const device half*, const device uchar*,         \
      const device half*, const device float*, const device half2*, device float*, device float*, \
      constant AttnParams&, const device TreeInfo&, uint3, uint, uint, uint);
// Full layers (G = 8): P.V split by dims (PVS), 8% faster at 2K-32K than heads per simdgroup.
ATTN_INST(G4_KV_Q8, 256, 2, false, "q8_swa")
ATTN_INST(G4_KV_Q8, 512, 8, true, "q8_full")
ATTN_INST(G4_KV_F16, 256, 2, false, "f16_swa")
ATTN_INST(G4_KV_F16, 512, 8, true, "f16_full")

// Combine split partials. Grid: (n_heads, T). Threadgroup: 256 threads.
kernel void attn_reduce(const device float* part [[buffer(0)]],
                        device float* out [[buffer(1)]],
                        constant AttnParams& p [[buffer(2)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint2 tid2 [[thread_position_in_threadgroup]]) {
  const uint h = tg.x, t = tg.y, tid = tid2.x;
  const uint hd = p.head_dim, ns = p.n_splits;
  const device float* base = part + (ulong)(t * p.n_heads + h) * ns * (hd + 2);
  float M = NEG_BIG;
  for (uint s = 0; s < ns; ++s) M = max(M, base[s * (hd + 2)]);
  float L = 0.0f;
  for (uint s = 0; s < ns; ++s) L += base[s * (hd + 2) + 1] * exp(base[s * (hd + 2)] - M);
  const float inv = L > 0.0f ? 1.0f / L : 0.0f;
  device float* o = out + t * p.out_stride + h * hd;
  for (uint e = tid; e < hd; e += 256) {
    float acc = 0.0f;
    for (uint s = 0; s < ns; ++s) acc += base[s * (hd + 2) + 2 + e] * exp(base[s * (hd + 2)] - M);
    o[e] = acc * inv;
  }
}

// ---------------------------------------------------------------------------------------------
// Decode attention v2 (T = 1 per query row): every simdgroup owns HG query heads of one KV head
// over one split of split_len keys (a multiple of 32) and runs online softmax in registers, with
// no threadgroup barriers in the key loop. Per 32-key block: lane = key for q.k (K fetched, or
// re-derived as rope(V * k_norm_w) for full layers), softmax statistics via simd_max / simd_sum,
// then P.V with lanes owning HD/32 dims and the block's probabilities broadcast by simd_shuffle.
// A threadgroup's 4 simdgroups cover the G / HG head groups of SPT = 4 / (G / HG) consecutive
// splits of the same KV head and share q / k_norm_w in threadgroup memory. With HG < G a key's
// K is derived by several simdgroups (the repeated reads hit the cache), which keeps the P.V
// accumulators (HG x HD/32 floats) in registers.
// Output: as attn (normalised when n_splits == 1, else partials for attn_reduce).
// Grid: (kv_heads, ceil(n_splits / SPT), T). Threadgroup: 128 threads.
template <int KVT, int HD, int G, int HG>
kernel void attn2(const device float* qkv [[buffer(0)]],
                  const device uchar* k_data [[buffer(1)]],
                  const device half* k_scale [[buffer(2)]],
                  const device uchar* v_data [[buffer(3)]],
                  const device half* v_scale [[buffer(4)]],
                  const device float* k_norm_w [[buffer(5)]],
                  const device half2* rope [[buffer(6)]],
                  device float* out [[buffer(7)]],
                  device float* part [[buffer(8)]],
                  constant AttnParams& p [[buffer(9)]],
                  uint3 tg [[threadgroup_position_in_grid]],
                  uint tid [[thread_index_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
  constexpr int HALF = HD / 2;
  constexpr int CD = HD / 32;     // P.V dims per lane
  constexpr int NHG = G / HG;     // head groups per KV head
  constexpr int SPT = NSG / NHG;  // splits per threadgroup
  threadgroup float qs[G * HD];
  threadgroup float kw[HD];

  const uint kvh = tg.x, t = tg.z;
  const uint split = tg.y * SPT + sg / NHG, g0 = (sg % NHG) * HG;
  const uint qp = p.pos0 + t;
  const uint hi_end = qp + 1;
  const uint lo_start = (p.window && hi_end > p.window) ? hi_end - p.window : 0;
  const uint s0 = lo_start + split * p.split_len;
  // min(hi_end, s0 + split_len) without 32-bit overflow (a single split has split_len = ~0u)
  const uint s1 = s0 >= hi_end ? s0 : hi_end - s0 <= p.split_len ? hi_end : s0 + p.split_len;

  const device float* q = qkv + t * p.qkv_stride + kvh * G * HD;
  for (uint i = tid; i < G * HD; i += 32 * NSG) qs[i] = q[i];
  if (p.derive_k)
    for (uint i = tid; i < HD; i += 32 * NSG) kw[i] = k_norm_w[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool active = split < p.n_splits;
  const threadgroup float* qg = qs + g0 * HD;

  float m[HG], l[HG], acc[HG][CD];
  for (int g = 0; g < HG; ++g) {
    m[g] = NEG_BIG;
    l[g] = 0.0f;
    for (int d = 0; d < CD; ++d) acc[g][d] = 0.0f;
  }
  const uint d0 = lane * CD;

  for (uint kb = s0; active && kb < s1; kb += 32) {
    // q.k: lane owns key kb + lane.
    const uint kp = kb + lane;
    const bool valid = kp < s1;
    float s[HG];
    for (int g = 0; g < HG; ++g) s[g] = 0.0f;
    if (valid) {
      const uint vec = kvh * p.cap + (p.ring ? kp % p.cap : kp);
      for (int e = 0; e < HALF; e += 16) {
        float lo[16], hi[16];
        if (p.derive_k) {
          kv_load<KVT, 16>(v_data, v_scale, vec, HD, e, lo);
          kv_load<KVT, 16>(v_data, v_scale, vec, HD, HALF + e, hi);
          const bool rot = (uint)e < p.rope_pairs;
          for (int i = 0; i < 16; ++i) {
            float a = lo[i] * kw[e + i], b = hi[i] * kw[HALF + e + i];
            if (rot) {
              float2 cs = float2(rope[(ulong)kp * p.rope_pairs + e + i]);
              lo[i] = a * cs.x - b * cs.y;
              hi[i] = b * cs.x + a * cs.y;
            } else {
              lo[i] = a;
              hi[i] = b;
            }
          }
        } else {
          kv_load<KVT, 16>(k_data, k_scale, vec, HD, e, lo);
          kv_load<KVT, 16>(k_data, k_scale, vec, HD, HALF + e, hi);
        }
        for (int g = 0; g < HG; ++g) {
          float d = 0.0f;
          for (int i = 0; i < 16; ++i) d = fma(qg[g * HD + e + i], lo[i], fma(qg[g * HD + HALF + e + i], hi[i], d));
          s[g] += d;
        }
      }
    }
    // Online softmax over the block (lane 0's key is always valid, so the block max is finite).
    float pr[HG];
    for (int g = 0; g < HG; ++g) {
      const float sv = valid ? s[g] : NEG_BIG;
      const float m_new = max(m[g], simd_max(sv));
      const float corr = exp(m[g] - m_new);
      pr[g] = valid ? exp(sv - m_new) : 0.0f;
      l[g] = l[g] * corr + simd_sum(pr[g]);
      m[g] = m_new;
      for (int d = 0; d < CD; ++d) acc[g][d] *= corr;
    }
    // P.V: lanes own dims [d0, d0 + CD).
    const uint nk = min(32u, s1 - kb);
#pragma unroll(4)
    for (uint k = 0; k < nk; ++k) {
      const uint kpk = kb + k;
      const uint vec = kvh * p.cap + (p.ring ? kpk % p.cap : kpk);
      float v[CD];
      kv_load<KVT, CD>(v_data, v_scale, vec, HD, d0, v);
      for (int g = 0; g < HG; ++g) {
        const float pk = simd_shuffle(pr[g], (ushort)k);
        for (int d = 0; d < CD; ++d) acc[g][d] = fma(pk, v[d], acc[g][d]);
      }
    }
  }

  for (int g = 0; active && g < HG; ++g) {
    const uint qh = kvh * G + g0 + g;
    if (p.n_splits == 1) {
      device float* o = out + t * p.out_stride + qh * HD + d0;
      const float inv = l[g] > 0.0f ? 1.0f / l[g] : 0.0f;
      for (int d = 0; d < CD; ++d) o[d] = acc[g][d] * inv;
    } else {
      device float* pp = part + ((ulong)(t * p.n_heads + qh) * p.n_splits + split) * (HD + 2);
      if (lane == 0) {
        pp[0] = m[g];
        pp[1] = l[g];
      }
      for (int d = 0; d < CD; ++d) pp[2 + d0 + d] = acc[g][d];
    }
  }
}

#define ATTN2_INST(KVT, HD, G, HG, TAG)                                                           \
  template [[host_name("attn2_" TAG)]] kernel void attn2<KVT, HD, G, HG>(                       \
      const device float*, const device uchar*, const device half*, const device uchar*,         \
      const device half*, const device float*, const device half2*, device float*, device float*, \
      constant AttnParams&, uint3, uint, uint, uint);
ATTN2_INST(G4_KV_Q8, 256, 2, 2, "q8_swa")
ATTN2_INST(G4_KV_Q8, 512, 8, 2, "q8_full")
ATTN2_INST(G4_KV_F16, 256, 2, 2, "f16_swa")
ATTN2_INST(G4_KV_F16, 512, 8, 2, "f16_full")
