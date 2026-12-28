// A fixed symbol configuration defines a linear column-stochastic operator.
// Sparse lists skip exact zeros only. The local table includes every action.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace {
enum Mode { TRACE, JGAR, RESIDUAL, RANDOM_PROBE, RESIDUAL_JVP, LOOKAHEAD, STAY };
using Column = std::array<double, 5>;

std::array<Column, 1024> kernel(const double *s, const double *b, double temp) {
  std::array<Column, 1024> table{};
  for (int code = 0; code < 1024; ++code) {
    Column &p = table[code];
    const int a = code % 4;
    double best = 0;
    for (int j = 0; j < 4; ++j) {
      int v = (code >> (2*j+2)) & 3;
      p[j] = a && v ? s[3*(a-1)+v-1]+b[j] : -INFINITY;
      best = std::max(best, p[j]);
    }
    p[4] = 0; // Stay is always an option, including at the wave source.
    double total = 0;
    for (auto &z : p) {
      z = std::exp((z-best)/temp);
      total += z;
    }
    for (auto &z : p) z /= total;
  }
  return table;
}

// A touched list is needed even when signed tangent contributions cancel.
struct Sparse {
  std::vector<double> value;
  std::vector<int> cells;
  std::vector<uint8_t> seen;
  explicit Sparse(int size) : value(size), seen(size) {}
  void add(int i, double v) {
    if (!seen[i]) {
      seen[i] = 1;
      cells.push_back(i);
    }
    value[i] += v;
  }
  void clear() {
    for (int i : cells) {
      value[i] = 0;
      seen[i] = 0;
    }
    cells.clear();
  }
};
}

extern "C" int simulate(const uint8_t *x, int n, int count, const int32_t *write,
                       const double *scores, const double *bearing, double temp,
                       int mode, int limit, int window, const double *weights, const double *noise,
                       uint64_t seed, int32_t *marks, int32_t *ticks, double *stats,
                       double *trace) {
  const int area=n*n;
  const int off[]={-n,n,-1,1,0};
  const auto table=kernel(scores,bearing,temp);
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> normal;
  std::vector<int> q(area),queue(area);
  Sparse h(area),y(area),z(area);
  auto column = [&](int i) -> const Column& {
    return table[q[i]+4*q[i-n]+16*q[i+n]+64*q[i-1]+256*q[i+1]];
  };
  auto apply = [&](int i,double v,Sparse &out) {
    const Column &p=column(i);
    for (int j=0;j<5;j++) if (p[j]) out.add(i+off[j],v*p[j]);
  };
  for (int b=0;b<count;b++,x+=area,marks+=area,stats+=4) {
    int goal=-1,start=-1;
    std::fill(q.begin(),q.end(),0);
    for (int i=0;i<area;i++) {
      if (!x[i]) continue;
      if (i<n || i>=area-n || i%n==0 || i%n==n-1 || x[i]>3) return 1;
      if (x[i]==3) {
        if (goal!=-1) return 1;
        goal=i;
      } else if (x[i]==2) {
        if (start!=-1) return 1;
        start=i;
      }
    }
    if (goal<0 || start<0) return 1;
    q[goal]=1;
    queue[0]=goal;
    int begin=0,end=1;
    h.clear();
    y.clear();
    h.add(start,1);
    marks[start]=1;
    double prev=0;
    for (int t=2;t<=limit;t++) {
      for (int i : h.cells) if (h.value[i]!=0) {
        apply(i,h.value[i],y);
        ++stats[0];
      }
      double norm2=0,delta2=0,mass=0,peak=0,stay=0;
      // Stay has positive probability, so y.cells covers support(h) too.
      for (int i : y.cells) {
        double a=y.value[i], v=a-h.value[i];
        norm2+=a*a;
        delta2+=v*v;
        mass+=a;
        peak=std::max(peak,a);
        if (a>0.5 && !marks[i]) marks[i]=t;
        if (mode==TRACE || mode==STAY) stay+=a*column(i)[4];
      }
      if (!std::isfinite(mass) || std::abs(mass-1)>1e-7) return 2;
      stats[2]=std::max(stats[2],1-peak);
      stats[3]=std::max(stats[3],std::abs(mass-1));
      const double delta=std::sqrt(delta2), denom=std::max(delta,1e-6);
      double jf=0,jg=0,look=0;
      if (mode==TRACE || mode==JGAR || mode==RESIDUAL_JVP) {
        for (int i : y.cells) {
          double u=(y.value[i]-h.value[i])/denom;
          if (u!=0) {
            apply(i,u,z);
            ++stats[1];
          }
        }
        for (int i : z.cells) {
          const double a=z.value[i], u=(y.value[i]-h.value[i])/denom;
          jf+=a*a;
          if (mode!=JGAR) jg+=(a-u)*(a-u);
        }
        z.clear();
        jf=std::sqrt(jf);
        jg=std::sqrt(jg);
      }
      if (mode==TRACE || mode==LOOKAHEAD) {
        for (int i : y.cells) if (y.value[i]!=0) {
          apply(i,y.value[i],z);
          ++stats[1];
        }
        for (int i : z.cells) {
          double a=z.value[i]-y.value[i];
          look+=a*a;
        }
        look=std::sqrt(look)/denom;
        z.clear();
      }
      const double state=std::sqrt(norm2)-1;
      const double history=window ? std::max(prev,delta) : prev;
      if (mode==TRACE) {
        for (double v : {state,delta,history,jf,jg,look,1-stay}) *trace++=v;
      } else {
        double feature=jf;
        if (mode==RESIDUAL) feature=delta2;
        if (mode==RANDOM_PROBE) feature=noise[0]+noise[1]*normal(rng);
        if (mode==RESIDUAL_JVP) feature=jg;
        if (mode==LOOKAHEAD) feature=look;
        if (mode==STAY) feature=1-stay;
        if (weights[0]*state + weights[1]*delta + weights[2]*history
            + weights[3]*feature + weights[4] > 0) {
          ticks[b]=t;
          break;
        }
      }
      prev=delta;
      if (t==limit) break;
      // Only now expose symbols written during this step to the next step.
      const int last=end;
      while (begin<last) {
        int i=queue[begin++];
        for (int j=0;j<4;j++) {
          int v=i+off[j];
          if (x[v] && !q[v]) {
            q[v]=write[q[i]-1]+1;
            queue[end++]=v;
          }
        }
      }
      h.clear();
      std::swap(h,y);
    }
  }
  return 0;
}
