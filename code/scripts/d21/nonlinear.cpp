// The route tables and sparse buffers are shared with the linear experiment.
#include "../d20/columns.hpp"

namespace {
constexpr int FIXED = -1, DEADLINE = -2;

double norm2(const Sparse &x) {
  double sum = 0;
  for (int i : x.cells) sum += x.value[i] * x.value[i];
  return sum;
}

double sharpen(double v, double sum, double b) {
  return (1 - b) * v + b * v * v / sum;
}
}

// Only the ungated path diagnostic receives deadlines. No targets enter here.
extern "C" int simulate(const uint8_t *x, int rows, int n, int count,
                       const int32_t *write, const double *scores, const double *bearing,
                       double temp, double b, int mode, int limit, const int32_t *deadlines,
                       const double *weights, const double *noise, uint64_t seed,
                       int32_t *marks, int32_t *ticks, double *stats, double *trace) {
  const int area = rows * n;
  const int off[] = {-n, n, -1, 1, 0};
  const auto table = kernel(scores, bearing, temp);
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> normal;
  std::vector<int> q(area), queue(area);
  Sparse h(area), z(area), y(area), work(area);
  auto column = [&](int i) -> const Column& {
    return table[q[i] + 4*q[i-n] + 16*q[i+n] + 64*q[i-1] + 256*q[i+1]];
  };
  auto apply = [&](int i, double v, Sparse &out) {
    const auto &p = column(i);
    for (int j = 0; j < 5; ++j) if (p[j]) out.add(i + off[j], v * p[j]);
  };
  for (int k = 0; k < count; ++k, x += area, marks += area, stats += 4) {
    int goal = -1, start = -1;
    std::fill(q.begin(), q.end(), 0);
    for (int i = 0; i < area; ++i) {
      if (!x[i]) continue;
      if (i < n || i >= area-n || i%n == 0 || i%n == n-1 || x[i] > 3) return 1;
      if (x[i] == 3) {
        if (goal != -1) return 1;
        goal = i;
      } else if (x[i] == 2) {
        if (start != -1) return 1;
        start = i;
      }
    }
    if (goal < 0 || start < 0) return 1;
    q[goal] = 1;
    queue[0] = goal;
    int begin = 0, end = 1;
    h.clear();
    h.add(start, 1);
    marks[start] = 1;
    double prev = 0;
    const int last = mode == DEADLINE ? deadlines[k] : limit;
    for (int t = 2; t <= last; ++t) {
      z.clear();
      y.clear();
      for (int i : h.cells) if (h.value[i]) {
        apply(i, h.value[i], z);
        ++stats[0];
      }
      const double sum = norm2(z);
      double state2 = 0, delta2 = 0, mass = 0, peak = 0, stay = 0;
      // The diagonal is positive, so touched z entries also cover support(h).
      for (int i : z.cells) {
        const double a = sharpen(z.value[i], sum, b);
        y.add(i, a);
        const double v = a - h.value[i];
        state2 += a*a;
        delta2 += v*v;
        mass += a;
        peak = std::max(peak, a);
        if (a > 0.5 && !marks[i]) marks[i] = t;
        if (mode == TRACE || mode == STAY || mode == FIXED) stay += a * column(i)[4];
      }
      if (!std::isfinite(mass) || std::abs(mass-1) > 1e-7) return 2;
      stats[2] = std::max(stats[2], 1-peak);
      stats[3] = std::max(stats[3], std::abs(mass-1));
      const double delta = std::sqrt(delta2), denom = std::max(delta, 1e-6);
      double jf = 0, jg = 0, look = 0;
      if (mode == TRACE || mode == JGAR || mode == RESIDUAL_JVP) {
        // v = P u. Differentiating z^2 / sum requires the inner product z.v
        // and can produce a tangent even at entries where v itself is zero.
        work.clear();
        for (int i : y.cells) {
          const double u = (y.value[i] - h.value[i]) / denom;
          if (u) {
            apply(i, u, work);
            ++stats[1];
          }
        }
        double dot = 0;
        for (int i : z.cells) {
          work.add(i, 0);
          dot += z.value[i] * work.value[i];
        }
        for (int i : work.cells) {
          const double a = z.value[i], v = work.value[i];
          const double j = (1-b)*v + 2*b*a/sum * (v - a*dot/sum);
          jf += j*j;
          if (mode != JGAR) {
            const double r = j - (y.value[i] - h.value[i]) / denom;
            jg += r*r;
          }
        }
        jf = std::sqrt(jf);
        jg = std::sqrt(jg);
      }
      if (mode == TRACE || mode == LOOKAHEAD) {
        work.clear();
        for (int i : y.cells) if (y.value[i]) {
          apply(i, y.value[i], work);
          ++stats[1];
        }
        const double s = norm2(work);
        for (int i : work.cells) {
          const double v = sharpen(work.value[i], s, b) - y.value[i];
          look += v*v;
        }
        look = std::sqrt(look) / denom;
      }
      const double state = std::sqrt(state2) - 1, history = std::max(prev, delta);
      if (mode == TRACE) {
        for (double v : {state, delta, history, jf, jg, look, 1-stay}) *trace++ = v;
      } else if (mode == DEADLINE) {
        if (t == last) ticks[k] = t;
      } else if (mode == FIXED) {
        if (delta > .5 && 1-stay < .5) {
          ticks[k] = t;
          break;
        }
      } else {
        double feature = jf;
        if (mode == RESIDUAL) feature = delta2;
        if (mode == RANDOM_PROBE) feature = noise[0] + noise[1]*normal(rng);
        if (mode == RESIDUAL_JVP) feature = jg;
        if (mode == LOOKAHEAD) feature = look;
        if (mode == STAY) feature = 1-stay;
        if (weights[0]*state + weights[1]*delta + weights[2]*history
              + weights[3]*feature + weights[4] > 0) {
          ticks[k] = t;
          break;
        }
      }
      prev = delta;
      if (t == last) break;
      const int frontier = end;
      while (begin < frontier) {
        int i = queue[begin++];
        for (int j = 0; j < 4; ++j) {
          const int v = i + off[j];
          if (x[v] && !q[v]) {
            q[v] = write[q[i]-1] + 1;
            queue[end++] = v;
          }
        }
      }
      std::swap(h, y);
    }
  }
  return 0;
}
