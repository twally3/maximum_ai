#include <metal_stdlib>
using namespace metal;
struct AttentionShape {
    uint rows, keys, heads, kv_heads, dim, groups;
    uint start, tile, score_stride;
    int causal;
    float scale;
};
kernel void pack_queries(device const float *input [[buffer(0)]],
                         device float *output [[buffer(1)]],
                         constant AttentionShape &p [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    if (i>=p.heads*p.tile*p.dim) return;
    uint d=i%p.dim, r=(i/p.dim)%p.tile;
    uint head=i/(p.dim*p.tile);
    output[i]=input[(p.start+r)*p.heads*p.dim+head*p.dim+d];
}
kernel void pack_keys_values(device const float *key [[buffer(0)]],
                             device const float *value [[buffer(1)]],
                             device float *packed_key [[buffer(2)]],
                             device float *packed_value [[buffer(3)]],
                             constant AttentionShape &p [[buffer(4)]],
                             uint i [[thread_position_in_grid]]) {
    if (i>=p.kv_heads*p.keys*p.dim) return;
    uint d=i%p.dim, r=(i/p.dim)%p.keys, head=i/(p.dim*p.keys);
    uint source=r*p.kv_heads*p.dim+head*p.dim+d;
    packed_key[i]=key[source]; packed_value[i]=value[source];
}
kernel void attention_softmax(device float *scores [[buffer(0)]],
                              constant AttentionShape &p [[buffer(1)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float reduction[256];
    uint query=p.start+(row%(p.groups*p.tile))%p.tile;
    uint visible=p.causal<0 ? p.keys : min(p.keys,uint(p.causal)+query+1);
    device float *data=scores+row*p.score_stride;
    float maximum=-INFINITY;
    for (uint i=lane;i<visible;i+=256) maximum=max(maximum,data[i]*p.scale);
    reduction[lane]=maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint span=128;span>0;span>>=1) {
        if (lane<span) reduction[lane]=max(reduction[lane],reduction[lane+span]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    maximum=reduction[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total=0;
    for (uint i=lane;i<p.keys;i+=256) {
        float v=i<visible ? exp(data[i]*p.scale-maximum) : 0;
        data[i]=v; total+=v;
    }
    reduction[lane]=total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint span=128;span>0;span>>=1) {
        if (lane<span) reduction[lane]+=reduction[lane+span];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    total=reduction[0];
    for (uint i=lane;i<p.keys;i+=256) data[i]/=total;
}
kernel void unpack_attention(device const float *input [[buffer(0)]],
                             device float *output [[buffer(1)]],
                             constant AttentionShape &p [[buffer(2)]],
                             uint i [[thread_position_in_grid]]) {
    if (i>=p.heads*p.tile*p.dim) return;
    uint d=i%p.dim, r=(i/p.dim)%p.tile, head=i/(p.dim*p.tile);
    uint bits=as_type<uint>(input[i]);
    bits=(bits&0x7fffffff)>0x7f800000 ? (bits&0xffff0000)|0x00400000
        : (bits+0x7fff+((bits>>16)&1))&0xffff0000;
    output[(p.start+r)*p.heads*p.dim+head*p.dim+d]=as_type<float>(bits);
}
