  auto q2 = [&](int i, int e) -> uint32_t {
    if (i >= n) return 0u;
    half2 v = *reinterpret_cast<const half2*>(base + (size_t)i * posStride + e);
    float2 f = __half22float2(v);
    if (qBias) { f.x += qBias[h * D + e]; f.y += qBias[h * D + e + 1]; }
    return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
  };
  auto ib = [&](int mt) { return q0 + warp * 16 * MT + mt * 16 + g; };
  const bool warpLive = q0 + warp * 16 * MT < n;
  // D 8: one m16n8k8 A fragment a tile (rows g and g + 8, k 2 tig and one more) in qa[mt][0][0..1]
  static_assert(D != 8 || BK % 32 == 0, "an 8-wide head's K and V are read four key tiles an ldmatrix");
  uint32_t qa[MT][(D + 15) / 16][4];
  if constexpr (D == 8) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) { qa[mt][0][0] = q2(ib(mt), tig * 2); qa[mt][0][1] = q2(ib(mt) + 8, tig * 2); }
  } else {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int ks = 0; ks < D / 16; ++ks) {
        int e = ks * 16 + tig * 2;
        qa[mt][ks][0] = q2(ib(mt), e); qa[mt][ks][1] = q2(ib(mt) + 8, e);
        qa[mt][ks][2] = q2(ib(mt), e + 8); qa[mt][ks][3] = q2(ib(mt) + 8, e + 8);
      }
    }
  }
  constexpr bool ACC16 = (HALFACC || LF_ACC16) && D == 32 && !ONE;
  using OA = std::conditional_t<ACC16, uint32_t, float>;
  OA o[MT][D / 8][ACC16 ? 2 : 4] = {};
  float mx[MT][2], lsum0[MT] = {}, lsum2[MT] = {};
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  int tiles = (n + BK - 1) / BK;
