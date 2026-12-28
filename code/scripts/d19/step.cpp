// One old-state token step and one synchronous wave layer per tick.
// Training can export the local observation and token position. No labels enter.
#include <algorithm>
#include <cstdint>
#include <vector>

extern "C" int run(const uint8_t *x, int n, int count, int source,
                   const int32_t *write, const double *scores, const double *bias,
                   int limit, int stop_at, const uint8_t *gate,
                   uint8_t *masks, int32_t *ticks, int32_t *trace) {
  const int area = n * n;
  std::vector<int> q(area), queue(area);
  const int offset[] = {-n, n, -1, 1};
  auto neighbor = [&](int u, int d) {
    if ((d == 2 && u % n == 0) || (d == 3 && u % n == n - 1))
      return -1;
    int v = u + offset[d];
    return v < 0 || v >= area ? -1 : v;
  };
  for (int b = 0; b < count; ++b, x += area, masks += area) {
    int root = -1, token = -1;
    std::fill(q.begin(), q.end(), -1);
    for (int i = 0; i < area; ++i) {
      if (x[i] == source) {
        if (root >= 0) return 1;
        root = i;
      } else if (x[i] == 5 - source) {
        if (token >= 0) return 1;
        token = i;
      } else if (x[i] > 1) return 1;
    }
    if (root < 0 || token < 0) return 1;
    q[root] = 0;
    masks[token] = 1;
    int begin = 0, end = 1;
    queue[0] = root;
    for (int t = 1; t <= limit; ++t) {
      int dest = token, bits = 0;
      double best = 0;
      for (int d = 0; d < 4; ++d) {
        int v = neighbor(token, d);
        if (v < 0 || q[v] < 0) continue;
        bits |= 1 << q[v];
        if (q[token] < 0) continue;
        double z = scores[3 * q[token] + q[v]] + bias[d];
        if (z > best) {
          best = z;
          dest = v;
        }
      }
      const int obs = (q[token] + 1) * 8 + bits;
      if (trace) {
        *trace++ = obs;
        *trace++ = token;
      }
      // -1 selects the hand-written stay control, zero disables a deadline.
      if ((gate && gate[obs]) || t == stop_at ||
          (stop_at == -1 && q[token] >= 0 && dest == token)) {
        ticks[b] = t;
        break;
      }
      if (t == limit) break;  // ticks[b] remains zero on timeout
      // Expand only the previous frontier. Simultaneous first arrivals
      // always share the same symbol, even for non-cyclic writers.
      int last = end;
      while (begin < last) {
        int u = queue[begin++];
        for (int d = 0; d < 4; ++d) {
          int v = neighbor(u, d);
          if (v < 0 || !x[v] || q[v] >= 0) continue;
          q[v] = write[q[u]];
          queue[end++] = v;
        }
      }
      token = dest;
      masks[token] = 1;
    }
  }
  return 0;
}
