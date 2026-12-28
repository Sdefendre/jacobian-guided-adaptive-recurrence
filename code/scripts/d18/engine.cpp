// Packed 11x11 D1.7 tick used only to count exact training matches.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
using W = __uint128_t;
using Four = std::array<W, 4>;
struct Input {
  W open = 0, endpoint[2]{};
};
struct State {
  Four q{};
  W p = 0;
};
struct Rule {
  int source, mark, write[4]{}, allow[4]{};
  std::array<int, 4> order{0, 1, 2, 3};
  bool all;
  Rule(int k, int a, int b, int f, int table, int choice)
      : source(a - 2), mark(b - 2), all(!choice) {
    for (int i = 1; i <= k; ++i) {
      write[i] = f % (k + 1);
      f /= k + 1;
      allow[i] = table & ((1 << k) - 1);
      table >>= k;
    }
    for (int j = 1; j < choice; ++j)
      std::next_permutation(order.begin(), order.end());
  }
};
inline W around(W x) { return (x << 11) | (x >> 11) | (x << 1) | (x >> 1); }
inline W permitted(const State &s, int mask) {
  return ((mask & 1) ? s.q[1] : 0) | ((mask & 2) ? s.q[2] : 0) |
         ((mask & 4) ? s.q[3] : 0);
}
inline void step(const Input &g, const State &s, State &next, const Rule &r) {
  W blank = g.open & ~(s.q[1] | s.q[2] | s.q[3]);
  next.q = s.q;
  next.q[1] |= g.endpoint[r.source];
  for (int i = 1; i <= 3; ++i) {
    W adj = around(s.q[i]);
    if (r.write[i])
      next.q[r.write[i]] |= adj & blank;
    blank &= ~adj;
  }
  next.p = s.p | g.endpoint[r.mark];
  Four send{};
  for (int i = 1; i <= 3; ++i) {
    W active = s.p & s.q[i];
    if (!active || !r.allow[i])
      continue;
    W here = permitted(s, r.allow[i]);
    const W test[]{here << 11, here >> 11, here << 1, here >> 1};
    for (int d : r.order) {
      send[d] |= active & test[d];
      if (!r.all)
        active &= ~test[d];
    }
  }
  next.p |= (send[2] >> 1) | (send[3] << 1) | (send[0] >> 11) | (send[1] << 11);
}
inline bool same(const State &a, const State &b) {
  return a.p == b.p && a.q == b.q;
}
static Input read(const uint8_t *x) {
  Input g;
  for (int i = 0; i < 121; i++) {
    W bit = W(1) << i;
    if (x[i])
      g.open |= bit;
    if (x[i] == 2 || x[i] == 3)
      g.endpoint[x[i] - 2] |= bit;
  }
  return g;
}
static W predict(const Input &g, const Rule &r) {
  State s{};
  for (int t = 0; t < 32; t++) {
    State z{};
    step(g, s, z, r);
    if (same(s, z))
      break;
    s = z;
  }
  return s.p;
}
struct Example {
  Input g;
  W label;
};

extern "C" void score(const uint8_t *data, int n, const int *codes, int m,
                      int32_t *out) {
  std::vector<Example> rows;
  rows.reserve(n);
  for (int i = 0; i < n; ++i, data += 242)
    rows.push_back({read(data), read(data + 121).open});
  for (int p = 0; p < m; ++p, codes += 6) {
    Rule r(codes[0], codes[1], codes[2], codes[3], codes[4], codes[5]);
    int hits = 0;
    for (const auto &row : rows)
      hits += predict(row.g, r) == row.label;
    out[p] = hits;
  }
}
