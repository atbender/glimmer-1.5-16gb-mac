"""Fuse contiguous split reductions, EXL3 scales and normalized 128-point Hadamards."""

import mlx.core as mx
from functools import lru_cache

SOURCE = r"""
    uint pos=thread_position_in_grid.x;
    uint lane=thread_index_in_simdgroup;
    uint q=pos%(N/4), row=pos/(N/4);
    float4 v;
    float4 s=float4(((const device half4*)scale)[q]);
    if(PRE){
        v=float4(((const device half4*)x)[pos])*s;
    }else{
        v=float4(0.0f);
        #pragma unroll
        for(uint a=0;a<S;a++) v+=((const device float4*)x)[(row*S+a)*(N/4)+q];
    }
    float4 u=float4(v.x+v.y,v.x-v.y,v.z+v.w,v.z-v.w);
    v=float4(u.xy+u.zw,u.xy-u.zw);
    #pragma unroll
    for(uint step=1;step<32;step*=2){
        float4 other=simd_shuffle_xor(v,step);
        v=(lane&step)?other-v:v+other;
    }
    v*=0.08838834764831845f;
    if(!PRE)v*=s;
    ((device half4*)out)[pos]=half4(v);
"""


@lru_cache(None)
def kernel():
    return mx.fast.metal_kernel(
        name="glim_hadamard",
        input_names=["x", "scale"],
        output_names=["out"],
        source=SOURCE,
    )


def transform(x, s, pre):
    n = s.size
    m = x.size // n if pre else x.shape[0]
    split = 1 if pre else x.shape[1]
    assert x.dtype == (mx.float16 if pre else mx.float32)
    assert n % 128 == 0 and s.dtype == mx.float16
    return kernel()(
        inputs=[x, s],
        template=[("PRE", pre), ("S", split), ("N", n)],
        grid=(m * n // 4, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[mx.float16],
    )[0]


if __name__ == "__main__":
    from metal import rot

    for n in (256, 6656, 19968, 32768):
        s = mx.random.normal((n,)).astype(mx.float16)
        for pre in [True, False]:
            x = mx.random.normal((8, n) if pre else (8, 2, n))
            if pre:
                x = x.astype(mx.float16)
            y = transform(x, s, pre)
            z = rot(x.astype(mx.float32) * s) if pre else rot(x.sum(axis=1)) * s
            print(
                n,
                pre,
                (y != z.astype(mx.float16)).sum().item(),
                mx.abs(y - z.astype(mx.float16)).max().item(),
            )
