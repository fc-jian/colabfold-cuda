"""Specialize the shared attention kernels for native-precision pair widths."""
from pathlib import Path

def once(s,a,b,n=1):
    if s.count(a)!=n:
        raise ValueError((a,n,s.count(a)))
    return s.replace(a,b)

def specialize(code,hopper):
    # Every stride in the Q,K,V,G tensor is based on the actual width, even for a partial stripe.
    code=once(code,'Wd=512,','Wd=C,')
    code=once(code,'posStride=2048','posStride=4*C')
    if not hopper:
        return once(code,'template<int BK,class OT>','template<int C,int BK,class OT>')
    for x,y,k in [
        ('template<int BK,','template<int C,int BK,',1),('template<int K,int W,','template<int C,int K,int W,',1),
        ('tiled<K,W,','tiled<C,K,W,',2),('512+h*D','C+h*D',1),('1024+h*D','2*C+h*D',1),
        ('(nr+R-1)/R,16','(nr+R-1)/R,C/32',1),('flip?512:512*n,flip?512*n:512','flip?C:C*n,flip?C*n:C',1),
        ('inline CUtensorMap biasMap','template<int C> inline CUtensorMap biasMap',1),
        ('cuuint64_t(n),16','cuuint64_t(n),C/32',1)]:
        code=once(code,x,y,k)
    return code

def patch(code,hopper):
    code=once(code,'#include "multigpu.cuh"','#include "multigpu.cuh"\n#include "mol23.h"')
    # The tensor used by the bias GEMM follows the normalization layout.
    # Correct the permutation in biasLayoutK, leaving the head-major path unchanged.
    point='    lnPairRows<T>(pair, r0, norm + r0 * C, rows, C, pre + ".leftNormInputScale", pre + ".leftNormInputOffset");'
    code=once(code,point,'''    if (std::is_same_v<T,half> && (mol23::ops()&16) && PAIR16 && (C==320||C==448)
        && n>=192 && n<=1024 && !mg::splitting(pair) && pre.rfind("trunk.",0)==0)
      mol23::normRows(pair,(half*)(norm+r0*C),r0,rows,C,W(pre+".leftNormInputScale"),
                       W(pre+".leftNormInputOffset"),n,false,STREAM);
    else '''+point.strip())
    code=once(code,'  bool headMajor = false, normTransposed = false;',
              '  bool headMajor = false, normTransposed = false, swapped23 = false;')
    point='      lnPairRows<T>(pair, 0, norm, pairs, C, pre + ".actNormScale", pre + ".actNormOffset");'
    code=once(code,point,'''      if (std::is_same_v<T,half> && (mol23::ops()&16) && PAIR16 && (C==320||C==448)
          && n>=192 && n<=1024 && !mg::splitting(pair) && pre.rfind("trunk.",0)==0) {
        mol23::normRows(pair,(half*)norm,0,pairs,C,W(pre+".actNormScale"),W(pre+".actNormOffset"),n,tr,STREAM);
        normTransposed=swapped23=tr;
      } else '''+point.strip())
    # Preserve the original 8-way sum and variance order in centerNormK.
    point='  switch (C) {\n    case 64: run(std::integral_constant<int, 64>{}); return;'
    code=once(code,point,'''  if ((mol23::ops()&2) && (C==320 || C==448) && n>=192 && n<=1024) {
    mol23::mark(C,2,0,n);
    if(C==320)run(std::integral_constant<int,320>{});
    else run(std::integral_constant<int,448>{});
    return;
  }
'''+point)
    point='    if (std::is_same_v<T, half> && r0 == 0 && rows == pairs && (HW & 31) == 0 && (np & 1) == 0) {'
    code=once(code,point,'''    if constexpr(std::is_same_v<T,half>){
      if ((mol23::ops()&4) && HW==C && (C==256||C==320||C==448||C==512) && PAIR16 && MASK_ALL_ONES &&
          n>=192 && n<=1024 && !r0 && rows==pairs && np%8==0 && pre.rfind("trunk.",0)==0) {
        mol23::gate(pgOut,a,b,n,np,C,STREAM);
        continue;
      }
    }
'''+point)
    point='  int stride = (n + 7) / 8 * 8;\n  constexpr bool fast = std::is_same_v<T, half>;'
    code=once(code,point,point+'''
  const bool wide23=flash2RWideKeysFor(n);
  const bool tile23=fast && (mol23::ops()&1) && PAIR16 && (C==256||C==320||C==448||C==512) &&
      C==Wd && heads*32==C && D==32 && n>=192 && n<=1024 && !FLASH_QHI && !flashRegStaged() &&
      !RESIDUAL_UNTRANSPOSED && !mg::splitting(pair) && MASK_ALL_ONES &&
      pre.rfind("trunk.",0)==0'''+('' if hopper else ' && (!wide23 || (mol23::ops()&8))')+''';
  if(tile23){const int k=wide23?64:48;stride=(n+k-1)/k*k;}''')
    for fn in ('biasLayoutK','biasLayoutHeadMajorK'):
        x=code.index('__global__ void '+fn+'(')
        y=code.index('\n}',x)
        segment=code[x:y]
        edited=once(segment,'float scale) {','float scale,bool pad23=false) {')
        edited=once(edited,' : 0.f;',' : (pad23 ? -INFINITY : 0.f);')
        code=once(code,segment,edited)
    point='raw, bias, n, stride, heads, tr && swapBias, fast ? LOG2E : 1.f);'
    code=once(code,point,point[:-2]+',tile23);',2)
    code=once(code,'raw, bias, n, stride, heads, tr && swapBias, fast ? LOG2E : 1.f,tile23);',
                   'raw, bias, n, stride, heads, (tr && swapBias)!=swapped23, fast ? LOG2E : 1.f,tile23);',2)
    point='if (flashGrid2RDirect<B16>(qkvgOut, bias, stride, m, g16, n, heads, D, rows, scale, trOut)) {'
    code=once(code,point,'''if ((tile23 && mol23::attention(qkvgOut,bias,stride,g16,n,rows,C,scale,tr,trOut,wide23,STREAM))
            || flashGrid2RDirect<B16>(qkvgOut, bias, stride, m, g16, n, heads, D, rows, scale, trOut)) {''')
    point='    flashGrid<T>(qkvgOut, bias, stride, MASK_ALL_ONES ? nullptr : mask, gathered, n, heads, D,'
    return once(code,point,'''    bool ran23=false;
    if constexpr(std::is_same_v<T,half>){
      if(tile23 && tr && !outBias && rows<(size_t)n)
        ran23=mol23::attention(qkvgOut,bias,stride,gathered,n,rows,C,scale,tr,false,wide23,STREAM);
    }
    if(!ran23) '''+point.strip())
