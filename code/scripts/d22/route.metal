#include <metal_stdlib>
using namespace metal;

// One GPU thread owns an independent maze, including the symbol wave and
// sparse lists. Nothing in this kernel receives a target or a path length.
struct Params {
    uint n, mode, seed, tracing;
    uint write[3];
    float beta, weight[5], noise[2];
};
struct Cell {
    float h, z, y, v;
    uint queue, current, incoming, work, tag, workTag, symbol;
};
struct Result { uint tick, columns, extra, error; float drift, spread; };
enum Method { Stay, JVP, Look, Residual, Noise };

inline uint column(device Cell *s, uint i, uint n) {
    return 5u * (s[i].symbol + 4*s[i-n].symbol + 16*s[i+n].symbol
                 + 64*s[i-1].symbol + 256*s[i+1].symbol);
}

inline uint scramble(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

inline float normal(uint seed, uint id, uint t) {
    uint a = scramble(seed ^ scramble(id)) + 2*t;
    float u = (float(scramble(a) >> 9) + .5f) / 8388608.f;
    float v = (float(scramble(a+1) >> 9) + .5f) / 8388608.f;
    return sqrt(-2.f * log(u)) * cos(6.28318530718f * v);
}

inline float transform(float x, float sum, float b) {
    if (b == 0) return x;
    return (1-b)*x + b*x*x/sum;
}

kernel void simulate(device const uchar *inputs [[buffer(0)]],
                     device const float *p [[buffer(1)]],
                     device Cell *storage [[buffer(2)]],
                     device int *output [[buffer(3)]],
                     device Result *records [[buffer(4)]],
                     device float4 *logits [[buffer(5)]],
                     constant Params &a [[buffer(6)]],
                     uint id [[thread_position_in_grid]]) {
    const uint n=a.n, area=n*n;
    const int off[5]={-int(n),int(n),-1,1,0};
    device Cell *s=storage+id*area;
    device const uchar *x=inputs+id*area;
    device int *marks=output+id*area;
    Result result={0,0,0,0,0,0};
    uint start=0, goal=0;
    for (uint i=0; i<area; ++i) {
        s[i].h=0; s[i].symbol=0; s[i].tag=0; s[i].workTag=0;
        marks[i]=0;
        if (x[i] && (i<n || i>=area-n || i%n==0 || i%n==n-1 || x[i]>3))
            result.error=1;
        if (x[i]==2) { if (start) result.error=1; start=i; }
        if (x[i]==3) { if (goal) result.error=1; goal=i; }
    }
    if (result.error || !start || !goal) {
        result.error=1; records[id]=result; return;
    }
    s[goal].symbol=1; s[0].queue=goal;
    uint begin=0, end=1, count=1;
    s[start].h=1; s[0].current=start;
    marks[start]=1;
    float previous=0;
    const uint limit=a.tracing ? 20 : 2*area+1;
    for (uint t=2; t<=limit; ++t) {
        uint size=0;
        for (uint k=0; k<count; ++k) {
            uint i=s[k].current;
            float h=s[i].h;
            if (!h) continue;
            ++result.columns;
            uint base=column(s,i,n);
            for (uint j=0; j<5; ++j) {
                float prob=p[base+j];
                if (!prob && j!=4) continue;
                uint u=uint(int(i)+off[j]);
                if (s[u].tag!=t) {
                    s[size++].incoming=u; s[u].tag=t; s[u].z=0;
                }
                s[u].z+=prob*h;
            }
        }
        float sum=0;
        if (a.beta!=0) {
            for (uint k=0; k<size; ++k) {
                float z=s[s[k].incoming].z;
                sum+=z*z;
            }
        }
        float state=0, d2=0, stay=0, mass=0, peak=0;
        for (uint k=0; k<size; ++k) {
            uint i=s[k].incoming;
            float y=transform(s[i].z,sum,a.beta), delta=y-s[i].h;
            s[i].y=y; state+=y*y; d2+=delta*delta;
            mass+=y; peak=max(peak,y);
            if (y>.5f && !marks[i]) marks[i]=int(t);
            if (a.mode==Stay) stay+=y*p[column(s,i,n)+4];
        }
        if (!isfinite(mass) || abs(mass-1)>.01f) { result.error=2; break; }
        result.drift=max(result.drift,abs(mass-1));
        result.spread=max(result.spread,1-peak);
        float delta=sqrt(d2), denom=max(delta,1.e-6f);
        float feature=1-stay;
        if (a.mode==Residual) feature=d2;
        if (a.mode==Noise) feature=a.noise[0]+a.noise[1]*normal(a.seed,id,t);
        if (a.mode==JVP || a.mode==Look) {
            uint size2=0;
            for (uint k=0; k<size; ++k) {
                uint i=s[k].incoming;
                float u=a.mode==JVP ? (s[i].y-s[i].h)/denom : s[i].y;
                // Include all z coordinates for the derivative of normalization.
                if (s[i].workTag!=t) {
                    s[size2++].work=i; s[i].workTag=t; s[i].v=0;
                }
                if (!u) continue;
                ++result.extra;
                uint base=column(s,i,n);
                for (uint j=0; j<5; ++j) {
                    float prob=p[base+j];
                    if (!prob) continue;
                    uint dest=uint(int(i)+off[j]);
                    if (s[dest].workTag!=t) {
                        s[size2++].work=dest; s[dest].workTag=t; s[dest].v=0;
                    }
                    s[dest].v+=u*prob;
                }
            }
            float inner=0;
            for (uint k=0; k<size2; ++k) {
                uint i=s[k].work;
                float z=s[i].tag==t ? s[i].z : 0, v=s[i].v;
                inner+=a.mode==JVP ? z*v : v*v;
            }
            float sq=0;
            for (uint k=0; k<size2; ++k) {
                uint i=s[k].work;
                float z=s[i].tag==t ? s[i].z : 0, v=s[i].v;
                float value;
                if (a.mode==JVP) {
                    value=(1-a.beta)*v;
                    if (a.beta!=0) value+=2*a.beta*z/sum*(v-z*inner/sum);
                } else {
                    value=(transform(v,inner,a.beta)-(s[i].tag==t ? s[i].y : 0))/denom;
                }
                sq+=value*value;
            }
            feature=sqrt(sq);
        }
        float4 f=float4(sqrt(state)-1,delta,max(previous,delta),feature);
        if (!all(isfinite(f))) { result.error=3; break; }
        if (a.tracing) logits[id*19+t-2]=f;
        else if (a.weight[0]*f.x + a.weight[1]*f.y + a.weight[2]*f.z
                 + a.weight[3]*f.w + a.weight[4]>0) { result.tick=t; break; }
        previous=delta;
        uint frontier=end;
        while (begin<frontier) {
            uint i=s[begin++].queue;
            for (uint j=0; j<4; ++j) {
                uint u=uint(int(i)+off[j]);
                if (x[u] && !s[u].symbol) {
                    s[u].symbol=a.write[s[i].symbol-1]+1;
                    s[end++].queue=u;
                }
            }
        }
        // The touched list includes each previous nonzero cell, even when
        // a float32 diagonal underflows. No probability cutoff is applied.
        count=size;
        for (uint k=0; k<size; ++k) {
            uint i=s[k].incoming;
            s[k].current=i; s[i].h=s[i].y;
        }
    }
    records[id]=result;
}
