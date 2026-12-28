// Event-driven evaluation of the hard neural readout. No labels or distances.
// The queue batches one synchronous write layer at a time. All writes arriving
// at the same cell have the same symbol, so their average is that symbol.
#include <algorithm>
#include <cstdint>
#include <vector>

extern "C" int route(const uint8_t *x, int n, int count, int source,
                     const int32_t *write, const double *scores,
                     const double *bias, uint8_t *masks, int32_t *ticks) {
  const int area = n * n;
  std::vector<int> q(area), queue(area);
  auto neighbor = [n, area](int u, int d) {
    if (d == 0)
      return u >= n ? u - n : -1;
    if (d == 1)
      return u < area - n ? u + n : -1;
    if (d == 2)
      return u % n ? u - 1 : -1;
    return (u + 1) % n ? u + 1 : -1;
  };
  for (int b = 0; b < count; ++b, x += area, masks += area, ticks += 2) {
    std::fill(q.begin(), q.end(), -1);
    int wave = -1, token = -1;
    for (int i = 0; i < area; ++i) {
      if (x[i] == source)
        wave = i;
      if (x[i] == 5 - source)
        token = i;
    }
    if (wave < 0 || token < 0)
      return -1;
    q[wave] = 0;
    queue[0] = wave;
    int begin = 0, end = 1;
    ticks[0] = 1;
    while (begin < end) {
      int stop = end;
      ++ticks[0];
      while (begin < stop) {
        int u = queue[begin++];
        for (int d = 0; d < 4; ++d) {
          int v = neighbor(u, d);
          if (v < 0 || !x[v] || q[v] >= 0)
            continue;
          q[v] = write[q[u]];
          queue[end++] = v;
        }
      }
    }
    masks[token] = 1;
    ticks[1] = 0;
    while (true) {
      ++ticks[1];
      int dest = token;
      double best = 0;
      if (q[token] >= 0) {
        for (int d = 0; d < 4; ++d) {
          int v = neighbor(token, d);
          if (v < 0 || q[v] < 0)
            continue;
          double z = scores[q[token] * 3 + q[v]] + bias[d];
          if (z > best) {
            best = z;
            dest = v;
          }
        }
      }
      if (masks[dest])
        break;
      token = dest;
      masks[token] = 1;
    }
  }
  return 0;
}
