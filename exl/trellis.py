"""Packed trellis projections for Glimmer 1.5 on Apple Silicon."""

from functools import lru_cache
import mlx.core as mx
from fuse_rot import transform

SOURCE = r"""
    uint lane=thread_index_in_simdgroup;
    uint q=lane/4;
    uint i=(q&4)+(lane/2%4),j=(q&2)*2+lane%2*2;
    uint t=4*i+j/2;
    uint group=thread_position_in_grid.x/32;
    uint n=group/SPLIT, s=group%SPLIT;
    constexpr uint words=8*B;
    simdgroup_float8x8 a[R],b[R];
    #pragma unroll
    for(uint m=0;m<R;m++){
        a[m]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
        b[m]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    }

    for (uint k=s*(K/16/SPLIT);k<(s+1)*(K/16/SPLIT);k++){
        const device uint* p=mat+(n*(K/16)+k)*words;


        half vals[8];
        uint off=(8*t*B)%32;
        uint q0=8*t*B/32;
        uint prev=p[(q0+words-1)%words],cur=p[q0],next=p[(q0+1)%words];
        uint u=(prev<<off) | (off ? cur>>(32-off) : 0u);
        uint v=(cur<<off) | (off ? next>>(32-off) : 0u);
        uint front=(u<<16)|(v>>16);
        uint back=off ? next : ((cur<<16)|(next>>16));
        #pragma unroll
        for(uint j=0;j<8;j++){
            uint end=(j+1)*B;
            uint code;
            if(end<=16) code=ushort(front>>(16-end));
            else if(end<=32) code=ushort(v>>(32-end));
            else code=ushort(back>>(48-end));
            if (MCG) {
                half2 v2=as_type<half2>(((code*0xcbac1fedu)&0x8fff8fffu)^0x3b603b60u);
                vals[j]=v2.x+v2.y;
            } else {
                uint h=code*0x83dcd12du;
                uint both=(h&0xff00ffu)+((h>>8)&0xff00ffu);
                ushort s=ushort(both+(both>>16));
                vals[j]=fma(as_type<half>(ushort(0x6400+s)),as_type<half>(ushort(0x1eee)),as_type<half>(ushort(0xc931)));
            }
        }

        #pragma unroll
        for(uint r=0;r<2;r++){
            simdgroup_half8x8 l,h;
            l.thread_elements()[0]=vals[2*r];l.thread_elements()[1]=vals[2*r+1];
            h.thread_elements()[0]=vals[2*r+4];h.thread_elements()[1]=vals[2*r+5];
            #pragma unroll
            for(uint m=0;m<R;m++){
                simdgroup_half8x8 x;
                x.thread_elements()[0]=inp[(8*m+j)*K+k*16+i+r*8];
                x.thread_elements()[1]=inp[(8*m+j+1)*K+k*16+i+r*8];
                simdgroup_multiply_accumulate(a[m],l,x,a[m]);
                simdgroup_multiply_accumulate(b[m],h,x,b[m]);
            }
        }
    }
    #pragma unroll
    for(uint m=0;m<R;m++){
        #pragma unroll
        for(uint r=0;r<2;r++){
            uint base=((8*m+j+r)*SPLIT+s)*N+n*16+i;
            out[base]=a[m].thread_elements()[r];out[base+8]=b[m].thread_elements()[r];
        }
    }
"""


# Hold the next packed tile in registers while processing this one.
def preload(s):
    a = s.index("    for (uint k=")
    b = s.index("        uint u=", a)
    c = s.index("        uint off=", a)
    return (
        s[:a]
        + """
    const device uint* p=mat+(n*(K/16)+s*(K/16/SPLIT))*words;
"""
        + s[c:b]
        + """
    for(uint k=s*(K/16/SPLIT);k<(s+1)*(K/16/SPLIT);k++){
        uint pp=prev,cc=cur,nn=next;
        if(k+1<(s+1)*(K/16/SPLIT))p+=words;
        prev=p[(q0+words-1)%words];cur=p[q0];next=p[(q0+1)%words];
        half vals[8];
"""
        + s[b:].replace("prev", "pp").replace("cur", "cc").replace("next", "nn")
    )


@lru_cache(None)
def kernel(prefetch):
    return mx.fast.metal_kernel(
        name="glim_pipe" if prefetch else "glim_regular",
        input_names=["mat", "inp"],
        output_names=["out"],
        header="#include <metal_simdgroup_matrix>\n",
        source=preload(SOURCE) if prefetch else SOURCE,
    )


@lru_cache(None)
def layout(m, k, n, bits, mcg):
    r = (m + 7) // 8
    split = (2 if m <= 8 else 4) if n >= 6144 else 8 if n >= 2048 else 32
    assert 1 <= r <= 4 and k % (16 * split) == 0
    return dict(
        template=[
            ("B", bits),
            ("MCG", mcg),
            ("K", k),
            ("N", n),
            ("SPLIT", split),
            ("R", r),
        ],
        grid=(n * 2 * split, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(8 * r, split, n)],
        output_dtypes=[mx.float32],
    )


def project(self, x, *, include_three_bit=True):
    z = transform(x, self.su, True)
    m = z.shape[0]
    if m % 8:
        z = mx.pad(z, ((0, 8 - m % 8), (0, 0)))
    parts = []
    start = 0
    for w in self.ws:
        n = w.shape[0] * 16
        v = kernel((include_three_bit or self.bits >= 4) and m <= 8 and self.k == 6656)(
            inputs=[w, z], **layout(m, self.k, n, self.bits, self.mcg)
        )[0]
        scales = self.sv if n == self.n else self.sv[start : start + n]
        # Match the reference reduction order for wider splits.
        if m % 8:
            v = v[:m]
        if v.shape[1] > 2:
            v = v.sum(axis=1, keepdims=True)
        parts.append(transform(v, scales, False))
        start += n
    return (parts[0] if len(parts) == 1 else mx.concatenate(parts, -1)).reshape(
        *x.shape[:-1], self.n
    )
