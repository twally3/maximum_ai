// Exact streaming softmax for 128-wide attention. Store K-transpose and V in
// the native lane order of an 8x8 SIMD matrix. One cache line supplies a
// complete matrix, including when the sequence is much longer than L2.
// Rows beyond the last token are zeroed and masked in the final tile.
kernel void tile_kv(PARAM,IN(k,1),IN(v,2),device half *tk [[buffer(3)]],device half *tv [[buffer(4)]],
                    uint2 gid [[thread_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    uint tile=gid.x/32, head=gid.y;
    uint row=(lane/4&4)+(lane/2&1)+(lane/4&1)*2;
    uint col=(lane/4&2)*2+(lane&1)*2;
    uint base=(tile/16)*8, d=(tile%16)*8+head*128, stride=p[1]*128;
    uint i=(head*p[2]*16+tile)*64+lane*2;
    uint a=base+col, b=base+row;
    tk[i]  =a<p[0]?half(k[a*stride+d+row]):half(0);
    tk[i+1]=a+1<p[0]?half(k[(a+1)*stride+d+row]):half(0);
    tv[i]  =b<p[0]?half(v[b*stride+d+col]):half(0);
    tv[i+1]=b<p[0]?half(v[b*stride+d+col+1]):half(0);
}

// Each SIMD group streams 16-key tiles for eight query rows. Per-row limits
// cover causal text, bidirectional image blocks and fully visible target rows.
// The 8x8 matrix fragment on Apple GPUs distributes each row across four lanes.
template<int D,bool Tiled,bool Masked>
inline void attend(device const B *q,device const B *k,device const B *v,device B *out,
    device const uint *limits,constant uint *p,uint2 group,uint lane){
    uint head=group.y, start=group.x*8;
    if(start>=p[0])return;
    uint qstride=p[1]*D,kstride=p[2]*D;
    uint kvhead=head/(p[1]/p[2]);
    uint row=(lane/4&4)+(lane/2&1)+(lane/4&1)*2;
    uint col=(lane/4&2)*2+(lane&1)*2;
    uint idx=min(start+row,p[0]-1);
    uint end=Masked?limits[idx]:p[3], tile_end=Masked?simd_max(end):p[3];
    uint base=Tiled?kvhead*p[4]*16*32+lane:0;
    simdgroup_float8x8 acc[D/8];
    simdgroup_half8x8 query[D/8];
    for(int j=0;j<D/8;j++){
        query[j].thread_elements().xy=half2(*((device const bfloat2*)(q+idx*qstride+head*D+j*8+col)));
        acc[j].thread_elements().xy=float2(0);
    }
    float peak=-INFINITY, denom=0;
    for(uint t=0;t<tile_end;t+=16){
        simdgroup_float8x8 score[2];
        for(int m=0;m<2;m++) score[m].thread_elements().xy=float2(0);
        for(int j=0;j<D/8;j++){
            for(int m=0;m<2;m++){
                simdgroup_half8x8 key;
                if(Tiled){
                    key.thread_elements().xy=((device const half2*)k)[base+(16*m+j)*32];
                }else{
                    uint r=min(t+m*8+col,p[3]-1);
                    uint r2=min(t+m*8+col+1,p[3]-1);
                    uint a=kvhead*D+j*8+row;
                    key.thread_elements().xy=half2(half(k[r*kstride+a]),half(k[r2*kstride+a]));
                }
                simdgroup_multiply_accumulate(score[m],query[j],key,score[m]);
            }
        }
        float top=peak;
        for(int m=0;m<2;m++){
            float2 s=score[m].thread_elements().xy*(1.44269504f*rsqrt(float(D)));
            if(Masked || t+16>p[3]) s=select(float2(-INFINITY),s,uint2(t+m*8+col)+uint2(0,1)<end);
            score[m].thread_elements().xy=s;
            top=max(top,max(s.x,s.y));
        }
        top=max(top,simd_shuffle_xor(top,1));
        top=max(top,simd_shuffle_xor(top,8));
        float rescale=exp2(peak-top);
        peak=top;
        float sum=0;
        simdgroup_half8x8 probs[2];
        for(int m=0;m<2;m++){
            float2 e=exp2(score[m].thread_elements().xy-top);
            sum+=e.x+e.y;
            probs[m].thread_elements().xy=half2(e);
        }
        sum+=simd_shuffle_xor(sum,1);
        sum+=simd_shuffle_xor(sum,8);
        denom=denom*rescale+sum;
        for(int j=0;j<D/8;j++){
            acc[j].thread_elements().xy*=rescale;
            for(int m=0;m<2;m++){
                simdgroup_half8x8 val;
                if(Tiled){
                    val.thread_elements().xy=((device const half2*)v)[base+(16*m+j)*32];
                }else{
                    uint r=min(t+m*8+row,p[3]-1);
                    val.thread_elements().xy=half2(*((device const bfloat2*)(v+r*kstride+kvhead*D+j*8+col)));
                }
                simdgroup_multiply_accumulate(acc[j],probs[m],val,acc[j]);
            }
        }
        if(Tiled)base+=2*16*32;
    }
    if(start+row<p[0]){
        for(int j=0;j<D/8;j++)
            *((device bfloat2*)(out+idx*qstride+head*D+j*8+col))=bfloat2(acc[j].thread_elements().xy/denom);
    }
}
#define ATTENTION(name,D,tiled,masked) \
kernel void name(PARAM,IN(q,1),IN(k,2),IN(v,3),OUT(y,4),device const uint *limits [[buffer(5)]], \
                 uint2 gid [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){ \
    attend<D,tiled,masked>(q,k,v,y,limits,p,uint2(gid.x/32,gid.y),lane); \
}
ATTENTION(attn128,128,false,true)
ATTENTION(attn72,72,false,true)
ATTENTION(stream_mask,128,true,true)
ATTENTION(stream_full,128,true,false)
