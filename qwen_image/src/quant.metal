// Weight-only quantization. Assign one thread to a 32-row group in one
// output channel. The channel dimension stays contiguous for every access.
// Store exact BF16 endpoints, followed by 16 or 8 words of packed indices.
template<uint Bits>
inline void compress_weights(device const B *x,device ushort *out,constant uint *p,uint i) {
    if(i>=p[0]) return;
    constexpr uint per_word=16/Bits, words=32/per_word, levels=(1u<<Bits)-1;
    uint d=p[1], group=i/d, channel=i%d;
    uint src=group*32*d+channel, dst=group*(words+2)*d+channel;
    float lo=INFINITY, hi=-INFINITY;
    float values[32];
    for(uint j=0;j<32;j++){
        float f=float(x[src+j*d]);
        values[j]=f;
        lo=min(lo,f);
        hi=max(hi,f);
    }
    out[dst]=as_type<ushort>(B(lo));
    out[dst+d]=as_type<ushort>(B(hi));
    float scale=hi>lo?float(levels)/(hi-lo):0.f;
    for(uint w=0;w<words;w++){
        uint bits=0;
        for(uint j=0;j<per_word;j++){
            float code=rint((values[w*per_word+j]-lo)*scale);
            bits|=uint(clamp(code,0.f,float(levels)))<<(j*Bits);
        }
        out[dst+(2+w)*d]=ushort(bits);
    }
}

template<uint Bits>
inline void expand_weights(device const ushort *x,device B *out,constant uint *p,uint i) {
    if(i>=p[0]) return;
    constexpr uint per_word=16/Bits, words=32/per_word, levels=(1u<<Bits)-1;
    uint d=p[1], group=i/d, channel=i%d;
    uint src=group*(words+2)*d+channel, dst=group*32*d+channel;
    float lo=float(as_type<B>(x[src])),hi=float(as_type<B>(x[src+d]));
    float scale=(hi-lo)/float(levels);
    for(uint w=0;w<words;w++){
        uint bits=x[src+(2+w)*d];
        for(uint j=0;j<per_word;j++){
            uint code=(bits>>(j*Bits))&levels;
            out[dst+(w*per_word+j)*d]=B(lo+scale*float(code));
        }
    }
}

kernel void compress8(PARAM,IN(x,1),device ushort *y [[buffer(2)]],ID){ compress_weights<8>(x,y,p,i); }
kernel void compress4(PARAM,IN(x,1),device ushort *y [[buffer(2)]],ID){ compress_weights<4>(x,y,p,i); }
kernel void expand8(PARAM,device const ushort *x [[buffer(1)]],OUT(y,2),ID){ expand_weights<8>(x,y,p,i); }
kernel void expand4(PARAM,device const ushort *x [[buffer(1)]],OUT(y,2),ID){ expand_weights<4>(x,y,p,i); }
