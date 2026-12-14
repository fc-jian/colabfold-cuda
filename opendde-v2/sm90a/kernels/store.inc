  half2 ga[MT][D / 8], gb[MT][D / 8];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int i0 = ib(mt), i1 = i0 + 8;
    {
#pragma unroll
      for (int et = 0; et < D / 8; ++et) {
        int e = et * 8 + tig * 2;
        ga[mt][et] = i0 < n ? *reinterpret_cast<const half2*>(base + (size_t)i0 * posStride + 3 * Wd + e) : half2{};
        gb[mt][et] = i1 < n ? *reinterpret_cast<const half2*>(base + (size_t)i1 * posStride + 3 * Wd + e) : half2{};
      }
    }
  }
  if constexpr (!GATE_SM && !ONE) __syncthreads();
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
#pragma unroll
    for (int et = 0; et < D / 8; ++et) {
      int e = et * 8 + tig * 2;
      float2 a = __half22float2(ga[mt][et]), b2 = __half22float2(gb[mt][et]);
      float o0, o1, o2, o3;
      if constexpr (ACC16) {
        const float2 f0 = __half22float2(asH2(o[mt][et][0])), f1 = __half22float2(asH2(o[mt][et][1]));
        o0 = f0.x; o1 = f0.y; o2 = f1.x; o3 = f1.y;
      } else { o0 = o[mt][et][0]; o1 = o[mt][et][1]; o2 = o[mt][et][2]; o3 = o[mt][et][3]; }
      // staged in the warp's own slice of the (now idle) stage memory, written below as whole rows
      half* Ys = (half*)smem + (size_t)(threadIdx.x >> 5) * (16 * MT) * (D + 8);
      auto cv = [](float x, float y) {
        if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y); else return __floats2bfloat162_rn(x, y);
      };
      using OT2 = decltype(cv(0.f, 0.f));
      *reinterpret_cast<OT2*>(Ys + (mt * 16 + g) * (D + 8) + e) =
          cv(o0 * inv0 * sigm(a.x), o1 * inv0 * sigm(a.y));
      *reinterpret_cast<OT2*>(Ys + (mt * 16 + g + 8) * (D + 8) + e) =
          cv(o2 * inv1 * sigm(b2.x), o3 * inv1 * sigm(b2.y));
    }
  }
  // the warp's 16 MT rows of this head, 2 D bytes each, as 16-byte stores (D / 8 lanes a row) rather than
  // 4 bytes in each of 8 rows; every warp is past the loop's last barrier, so the stages are free
  static_assert((size_t)WARPS * RR * 16 * MT * (D + 8) * 2 <= 2 * STAGE, "the output staging fits in the stages");
  __syncwarp();
  {
    const half* Ys = (const half*)smem + (size_t)(threadIdx.x >> 5) * (16 * MT) * (D + 8);
    constexpr int PER = D / 8, ROWS_AT = 32 / PER;
#pragma unroll
    for (int r0 = 0; r0 < 16 * MT; r0 += ROWS_AT) {
      int r = r0 + lane / PER, c = (lane % PER) * 8;
      int i = q0 + warp * 16 * MT + r;
      if (live && i < n) *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c) = *reinterpret_cast<const uint4*>(Ys + r * (D + 8) + c);
    }
  }
}
