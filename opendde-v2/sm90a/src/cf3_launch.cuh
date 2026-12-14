// Included after the generated main loop in the q90 namespace.
template<bool TRI,bool DOWN=false,int C=512> inline void launch(const __nv_bfloat16* x,const std::string& key,int rows,int width,
                const float* gamma,const float* beta,int n,int np,__nv_bfloat16* a,__nv_bfloat16* b,half* t2){
  auto wt=cf3::plan.rotate?cf3::weights<TRI,true,C>(key,width,gamma,beta):cf3::weights<TRI,false,C>(key,width,gamma,beta);
  cf3::E* data=scratch<cf3::E>("cf3.x",size_t(rows)*512);
  float* xs=scratch<float>("cf3.scale",rows);
  if(cf3::plan.rotate)cf3::packRows<true,TRI,C><<<(rows+7)/8,256,0,STREAM>>>(x,data,xs,rows,n,np);
  else cf3::packRows<false,TRI,C><<<(rows+7)/8,256,0,STREAM>>>(x,data,xs,rows,n,np);
  Params p{};
  uint64_t r=rows,w=width;
  p.tm_x=tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8,data,{512,r,1},{512,r*512},{KC,BM,1},CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w=tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8,wt.w,{512,w,1},{512,w*512},{KC,BN,1},CU_TENSOR_MAP_SWIZZLE_128B);
  if constexpr(DOWN)p.tm_o=tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8,a,{w/2,r,1},{w/2,r*w/2},{128,64,1},CU_TENSOR_MAP_SWIZZLE_NONE);
  else if constexpr(!TRI)p.tm_o=tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,a,{w/2,r,1},{w,r*w},{64,64,1},CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mul=DOWN?cf4::gain(key,2):4.f;p.rows=r;p.xs=xs;p.colsum=wt.scale;p.bias=wt.bias;p.n=n;p.np=np;p.a=a;p.b=b;p.t2=t2;
  p.tiles_n=width/BN;p.kc=4;p.num_tiles=((rows+63)/64)*p.tiles_n;
  static int sm=[] {int d,v; CK(cudaGetDevice(&d));CK(cudaDeviceGetAttribute(&v,cudaDevAttrMultiProcessorCount,d));return v;}();
  static LF_TLS bool attr=false;
  if(!attr){smemAttrNamed(q90K<TRI,DOWN,C>,(size_t)SMEM,"q90K");attr=true;}
  bool ran17=false;
  if constexpr(C==512 && (TRI || DOWN)){
    if((TRI && n>=192 && n<=1024 && np%8==0 && rows==np*np && width==2560) ||
       (DOWN && rows>=64 && width%256==0)){
      auto ref=[](const void* obj,int sms,cudaStream_t st){
        const Params& q=*static_cast<const Params*>(obj);
        q90K<TRI,DOWN,C><<<std::min(sms,q.num_tiles),NTHR,SMEM,st>>>(q);
      };
      ran17=cf17::project(TRI?cf17::TRI8:cf17::GLU8,&p,sm,ref,STREAM);
    }
  }
  if(!ran17)q90K<TRI,DOWN,C><<<std::min(sm,p.num_tiles),NTHR,SMEM,STREAM>>>(p);
  if(TRI)++cf3::plan.tri;else ++cf3::plan.up;
}
} // q90

