    uint32_t kb[2][4];
    if constexpr (D == 32 || D == 64) ldsm4(kb[0], K + fa2Kv<D>(lane & 7, (lane >> 3) * 8));
    else if constexpr (D == 16) ldsm4(kb[0], K + fa2Kv<D>((lane >> 4) * 8 + (lane & 7), ((lane >> 3) & 1) * 8));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int nt = 0; nt < BK / 8; ++nt) {
        int jj = nt * 8 + tig * 2;
        if constexpr (NB) { sh[mt][nt][0] = 0u; sh[mt][nt][1] = 0u; }
        if (tile == tiles - 1) {
          int jg = tile * BK + jj;
          if (jg >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
        }
      }
    }
    if constexpr (D == 8) {
#pragma unroll
      for (int nt = 0; nt < BK / 8; nt += 4) {
        uint32_t kb8[4];                                   // four key tiles' B fragments (k 2 tig, key g)
        ldsm4(kb8, K + fa2Kv<D>((nt + (lane >> 3)) * 8 + (lane & 7), 0));
#pragma unroll
        for (int q = 0; q < 4; ++q) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) mma1688h(sh[mt][nt + q], qa[mt][0][0], qa[mt][0][1], kb8[q]);
        }
      }
    }
    if constexpr (D == 32) {
#pragma unroll
      for (int nt = 0; nt < BK / 8; ++nt) {
        const int cur = nt & 1;
        if (nt + 1 < BK / 8) ldsm4(kb[cur ^ 1], K + fa2Kv<D>((nt + 1) * 8 + (lane & 7), (lane >> 3) * 8));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816h(sh[mt][nt], qa[mt][0], kb[cur][0], kb[cur][1]);
          mma16816h(sh[mt][nt], qa[mt][1], kb[cur][2], kb[cur][3]);
        }
      }
    }
    // (skipping the rescale when no row of the warp moved its max - a vote, each factor then exactly 1 - is
    // byte-identical and slower: 2211 -> 2251 ms of AF3's grid attention at 1,044 tokens, 111 -> 123 ms of
    // AF2's MSA column attention)
    // SPEC (speculative softmax, BioIR's ClaudeKit kernel's idea): a tile whose every row stays within 2^8 of the warp's
    // running maximum keeps it - its P exponentiated against the stale maximum (at most 2^8, an f16), the cross-lane
    // maximum, the two rescale exponentials and the O and l rescale skipped; any row past it takes the full step for
    // the warp (the first tile always). o / l is the same softmax whichever reference P was taken against
    __half2 hn[MT][2];
    float t0_[MT], t1_[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < BK / 8; ++nt) { x0 = __hmax2(x0, asH2(sh[mt][nt][0])); x1 = __hmax2(x1, asH2(sh[mt][nt][1])); }
      t0_[mt] = fmaxf(__low2float(x0), __high2float(x0)); t1_[mt] = fmaxf(__low2float(x1), __high2float(x1));
    }
    bool full = true;
    if constexpr (SPEC) {
      if (tile > 0) {
        bool over = false;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) over |= t0_[mt] > mx[mt][0] + 8.f || t1_[mt] > mx[mt][1] + 8.f;
        full = __any_sync(~0u, over);
        if (!full) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) { hn[mt][0] = __float2half2_rn(mx[mt][0] + (ACC16 ? 8.f : 0.f)); hn[mt][1] = __float2half2_rn(mx[mt][1] + (ACC16 ? 8.f : 0.f)); }
        }
      }
    }
    uint32_t v8[4], vb[2][4];
    if constexpr (D != 8) ldsm4t(vb[0], V + fa2Kv<D>(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8));
    if (full) {
  #pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        float t0 = t0_[mt], t1 = t1_[mt];
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
        if (tile == 0) {
          float n0 = __half2float(__float2half(t0)), n1 = __half2float(__float2half(t1));
          mx[mt][0] = n0; mx[mt][1] = n1;
          hn[mt][0] = __float2half2_rn(n0 + (ACC16 ? 8.f : 0.f)); hn[mt][1] = __float2half2_rn(n1 + (ACC16 ? 8.f : 0.f));
        } else {
          float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0))), n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
          float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
          mx[mt][0] = n0; mx[mt][1] = n1;
          if constexpr (ACC16) {
            const __half2 h0 = __float2half2_rn(c0), h1 = __float2half2_rn(c1);
  #pragma unroll
            for (int et = 0; et < D / 8; ++et) { o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), h0)); o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), h1)); }
          } else {
  #pragma unroll
            for (int et = 0; et < D / 8; ++et) { o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1; }
          }
          lsum0[mt] *= c0; lsum2[mt] *= c1;
          hn[mt][0] = __float2half2_rn(n0 + (ACC16 ? 8.f : 0.f)); hn[mt][1] = __float2half2_rn(n1 + (ACC16 ? 8.f : 0.f));
        }
      }
    }
#pragma unroll
    for (int t = 0; t < BK / 16; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        // (a quarter to all of these on the FMA pipe instead of the MUFU - 2^x as a cubic in f16, 2^round(x) laid into
        // the exponent; relRMS 3.5-4.0e-4 from the f32 reference against 3.3e-4 - was measured 1-14% SLOWER at 1,000
        // and 4,000 tokens: the MUFU is busy as often as the tensor pipe, but neither binds, and the cubic's nine
        // instructions a pair cost more issue than the MUFU's waits)
        pa[mt][0] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][0]), hn[mt][0])));
        pa[mt][1] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][1]), hn[mt][1])));
        pa[mt][2] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][0]), hn[mt][0])));
        pa[mt][3] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][1]), hn[mt][1])));
        mma16816_lsum(lsum0[mt], lsum2[mt], pa[mt], ONES_H2, ONES_H2);
      }
      if constexpr (D == 8) {
        if (t % 2 == 0) ldsm4t(v8, V + fa2Kv<D>((t + (lane >> 4)) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), 0));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(o[mt][0], pa[mt], v8[(t % 2) * 2], v8[(t % 2) * 2 + 1]);
      }
#pragma unroll
      for (int et = 0; et < (D == 8 ? 0 : D / 8); et += 2) {
        const int cur = (t * (D / 16) + (et >> 1)) & 1;
        if (et + 2 < D / 8) ldsm4t(vb[cur ^ 1], V + fa2Kv<D>(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (et + 2 + (lane >> 4)) * 8));
        else if (t + 1 < BK / 16) ldsm4t(vb[cur ^ 1], V + fa2Kv<D>((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          { mma16816(o[mt][et], pa[mt], vb[cur][0], vb[cur][1]); mma16816(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]); }
        }
      }
    }
    }
