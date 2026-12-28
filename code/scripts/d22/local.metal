// Compiled after route.metal. Owners never share a field, queue or mass.
#ifdef BYTE_FIELD
typedef uchar Field;
#else
typedef ushort Field;
#endif
inline uint localColumn(threadgroup const Field *f, uint i, uint n) {
    return 5*((f[i]&3) + 4*(f[i-n]&3) + 16*(f[i+n]&3)
               + 64*(f[i-1]&3) + 256*(f[i+1]&3));
}

kernel void compact(device const uchar *inputs [[buffer(0)]],
                    device const float *p [[buffer(1)]],
                    device int *output [[buffer(3)]],
                    device Result *records [[buffer(4)]],
                    constant Params &a [[buffer(6)]],
                    uint id [[thread_position_in_grid]],
                    uint lane [[thread_index_in_threadgroup]]) {
#ifdef BYTE_FIELD
    constexpr uint owners=PACK_WIDTH, side=PACK_SIDE, capacity=63, slots=256, shift=2;
#elif defined(PACK_WIDTH)
    constexpr uint owners=PACK_WIDTH, side=PACK_SIDE, capacity=256, slots=512, shift=4;
#else
    constexpr uint owners=1, side=65, capacity=768, slots=65*65, shift=4;
#endif
    // Low two bits are the symbol. Walls (4) and blanks (0) never receive
    // mass after motion starts. Only labeled cells get transient slots.
    // The wider version also caches the marked flag at bit 3.
    struct Scratch {
        Field field[side*side];
        ushort queue[slots];
        ushort current[capacity], incoming[capacity];
        float h[capacity], z[capacity], old[capacity];
    };
    threadgroup Scratch group[owners];
    threadgroup auto &mine=group[lane];
    threadgroup auto *f=mine.field;
    threadgroup auto *queue=mine.queue;
    threadgroup auto *current=mine.current, *incoming=mine.incoming;
    threadgroup auto *h=mine.h, *z=mine.z, *old=mine.old;
    const uint n=a.n, area=n*n;
    const int off[5]={-int(n),int(n),-1,1,0};
    device const uchar *x=inputs+id*area;
    device int *marks=output+id*area;
    Result result={0,0,0,0,0,0};
    if (n>side || a.tracing || a.mode!=Stay) {
        result.error=5; records[id]=result; return;
    }
    uint start=0, goal=0;
    for (uint i=0; i<area; ++i) {
        uchar token=x[i];
        f[i]=token ? 0 : 4;
        marks[i]=0;
        if (token && (i<n || i>=area-n || i%n==0 || i%n==n-1 || token>3))
            result.error=1;
        if (token==2) { if (start) result.error=1; start=i; }
        if (token==3) { if (goal) result.error=1; goal=i; }
    }
    if (result.error || !start || !goal) {
        result.error=1; records[id]=result; return;
    }
    f[goal]=1; queue[0]=ushort(goal);
    uint begin=0, end=1, count=1;
    h[0]=1; current[0]=ushort(start);
    marks[start]=1;
    if (shift==4) f[start]|=8;
    float prev=0;
    for (uint t=2;t<=2*area+1;++t) {
        if (!(f[start]&3)) {
            // Old field blank at the start. Unit mass stays at the start.
            if (a.weight[4]>0) { result.tick=t; break; }
        } else {
            uint size=0;
            for (uint k=0;k<count;++k) {
                if (!h[k]) continue;
                ++result.columns;
                uint i=current[k], base=localColumn(f,i,n);
                for (uint j=0; j<5; ++j) {
                    float prob=p[base+j];
                    if (!prob && j!=4) continue;
                    uint v=uint(int(i)+off[j]);
                    uint slot=f[v]>>shift;
                    if (!slot) {
                        if (size>=capacity) { result.error=4; records[id]=result; return; }
                        incoming[size]=ushort(v); old[size]=0; z[size]=0;
                        slot=++size;
                        f[v]|=Field(slot<<shift);
                    }
                    z[slot-1]+=h[k]*prob;
                }
                old[(f[i]>>shift)-1]=h[k];
            }
            float sum=0;
            if (a.beta!=0) for (uint k=0;k<size;++k) sum+=z[k]*z[k];
            float state=0, d2=0, stay=0, mass=0, peak=0;
            count=0;
            for (uint k=0;k<size;++k) {
                uint i=incoming[k];
                f[i]&=Field((1u<<shift)-1);
                float y=transform(z[k],sum,a.beta);
                float d=y-old[k];
                d2+=d*d;
                if (y==0) continue;
                state+=y*y; mass+=y; peak=max(peak,y);
                if (y>.5f) {
                    if (shift==4) {
                        if (!(f[i]&8)) { marks[i]=int(t); f[i]|=8; }
                    } else if (!marks[i]) marks[i]=int(t);
                }
                stay+=y*p[localColumn(f,i,n)+4];
                h[count]=y; current[count++]=ushort(i);
            }
            if (!isfinite(mass) || abs(mass-1)>.01f) { result.error=2; break; }
            result.drift=max(result.drift,abs(mass-1));
            result.spread=max(result.spread,1-peak);
            float delta=sqrt(d2);
            if (a.weight[0]*(sqrt(state)-1) + a.weight[1]*delta +
                a.weight[2]*max(prev,delta) + a.weight[3]*(1-stay) + a.weight[4]>0) {
                result.tick=t; break;
            }
            prev=delta;
        }
        uint frontier=end;
        while (begin<frontier) {
            uint i=queue[begin++ % slots];
            for (uint j=0;j<4;++j) {
                uint v=uint(int(i)+off[j]);
                if (!(f[v]&7)) {
                    f[v]|=Field(a.write[(f[i]&3)-1]+1);
                    if (end-begin>=slots) { result.error=6; records[id]=result; return; }
                    queue[end++ % slots]=ushort(v);
                }
            }
        }
    }
    records[id]=result;
}
