// SPDX-License-Identifier: Apache-2.0
// Included inside mhc_pair_impl in mhc_pair.cu.
template<int R,int B,int G,int P>
struct Stage8 {
  static_assert(G==8 || G==16 || G==32 || G==64);
  static_assert(G%(2*P)==0 && R+B<=48*1024/(G*32*4*2));
  static constexpr int N=G/(2*P);
  float2 weights[R][G*16], x[B][G*16];
  struct Packet {
    __half2 data[B];
    __half scale[R];
    short code[R];
  };
  struct Queue {
    Packet a[N];
    __device__ __forceinline__ void load(const uint8_t* const* row,const __half2* x,int tile) {
      const int t=threadIdx.x;
#pragma unroll
      for(int j=0;j<N;++j) {
        const int g=tile*G+2*P*j+(t>>4);
#pragma unroll
        for(int b=0;b<B;++b) a[j].data[b]=x[b*4096+g*16+(t&15)];
#pragma unroll
        for(int r=0;r<R;++r) {
          const auto* src=row[r]+g*34;
          a[j].scale[r]=*reinterpret_cast<const __half*>(src);
          a[j].code[r]=reinterpret_cast<const short*>(src+2)[t&15];
        }
      }
    }
    __device__ __forceinline__ void write(Stage8& tile) const {
#pragma unroll
      for(int j=0;j<N;++j) {
        const int i=j*P*32+threadIdx.x;
#pragma unroll
        for(int r=0;r<R;++r) {
          const float d=__half2float(a[j].scale[r]);
          const int c=a[j].code[r];
          tile.weights[r][i]=make_float2(d*int8_t(c),d*(c>>8));
        }
#pragma unroll
        for(int b=0;b<B;++b) tile.x[b][i]=__half22float2(a[j].data[b]);
      }
    }
  };
  template<int Rows>
  __device__ __forceinline__ void consume(int r,int b,int lane,float (&v)[Rows]) const {
#pragma unroll
    for(int j=0;j<G;++j) {
      const float a=reinterpret_cast<const float*>(x[b])[32*j+lane];
#pragma unroll
      for(int i=0;i<Rows;++i)
        v[i]=__fmaf_rn(reinterpret_cast<const float*>(weights[r+i])[32*j+lane],a,v[i]);
    }
  }
};

template<int R,int B,int G,int P,int Rows>
__global__ void DownEight(const __half* __restrict__ x,const uint8_t* __restrict__ packed,
                          const int2* __restrict__ rows,__half* act,__half* raw) {
  static_assert(R%Rows==0 && B%2==0 && 8%B==0 && 260%R==0);
  using Tile=Stage8<R,B,G,P>;
  constexpr int count=256/G;
  x+=blockIdx.y*B*8192;
  act+=blockIdx.y*B*256;
  if(raw)raw+=blockIdx.y*B*4;
  const int first=blockIdx.x*R, warp=threadIdx.x/32, lane=threadIdx.x&31;
  const uint8_t* row[R];
  bool fast=true;
#pragma unroll
  for(int r=0;r<R;++r){
    const auto d=rows[first+r];
    row[r]=packed+(d.x>=0?d.x:0);
    fast &= d.x>=0 && d.y==kQ8_0 && !(uintptr_t(row[r])&1);
  }
  if(!fast){
    if(warp<R)for(int b=0;b<B;b+=2)
      cold_pair(x+b*8192,packed,rows[first+warp],first+warp,act+b*256,raw?raw+b*4:nullptr);
    return;
  }
  __shared__ Tile tiles[2];
  typename Tile::Queue queue[count];
  const bool load=warp<P;
  const int r=(warp-P)/B*Rows, b=(warp-P)&(B-1);
  float v[Rows]={};
  const auto* pairs=reinterpret_cast<const __half2*>(x);
  if(load)queue[0].load(row,pairs,0);
#pragma unroll
  for(int i=0;i<count;++i){
    if(load){
      if(i+1<count)queue[i+1].load(row,pairs,i+1);
      queue[i].write(tiles[i&1]);
    } else if(i) tiles[(i-1)&1].template consume<Rows>(r,b,lane,v);
    __syncthreads();
  }
  if(!load) {
    tiles[1].template consume<Rows>(r,b,lane,v);
#pragma unroll
    for(int i=0;i<Rows;++i)finish_row(v[i],b,lane,first+r+i,act,raw);
  }
}
