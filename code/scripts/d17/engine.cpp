// Compile with C++17. A word represents a bordered training grid or one test
// row. q[1..3] are disjoint bit planes for a single symbol. No edge state is
// stored.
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

inline W around(W x, W above, W below) {
  return above | below | (x << 1) | (x >> 1);
}
inline W permitted(const State &s, int mask) {
  return ((mask & 1) ? s.q[1] : 0) | ((mask & 2) ? s.q[2] : 0) |
         ((mask & 4) ? s.q[3] : 0);
}
// Read old states only. Updates to neighboring marks are combined by OR.
template <bool packed>
inline void step(const Input &g, const State *s, State *next, const Rule &r) {
  W blank = g.open & ~(s->q[1] | s->q[2] | s->q[3]);
  next->q = s->q;
  next->q[1] |= g.endpoint[r.source];
  for (int i = 1; i <= 3; ++i) {
    W x = s->q[i];
    W adj =
        packed ? around(x, x << 11, x >> 11) : around(x, s[-1].q[i], s[1].q[i]);
    if (r.write[i])
      next->q[r.write[i]] |= adj & blank;
    blank &= ~adj;
  }
  next->p |= s->p | g.endpoint[r.mark];
  Four send{};
  for (int i = 1; i <= 3; ++i) {
    W active = s->p & s->q[i];
    if (!active || !r.allow[i])
      continue;
    int mask = r.allow[i];
    W here = permitted(*s, mask);
    const W test[]{packed ? here << 11 : permitted(s[-1], mask),
                   packed ? here >> 11 : permitted(s[1], mask), here << 1,
                   here >> 1};
    for (int d : r.order) {
      send[d] |= active & test[d];
      if (!r.all)
        active &= ~test[d];
    }
  }
  next->p |= (send[2] >> 1) | (send[3] << 1);
  if constexpr (packed)
    next->p |= (send[0] >> 11) | (send[1] << 11);
  else {
    next[-1].p |= send[0];
    next[1].p |= send[1];
  }
}
inline bool same(const State &a, const State &b) {
  return a.p == b.p && a.q == b.q;
}
static Input read(const uint8_t *x, int n) {
  Input g;
  for (int i = 0; i < n; i++) {
    W bit = W(1) << i;
    if (x[i])
      g.open |= bit;
    if (x[i] == 2 || x[i] == 3)
      g.endpoint[x[i] - 2] |= bit;
  }
  return g;
}
struct Example {
  Input g;
  W label;
};
static W predict(const Input &g, const Rule &r) {
  State s{};
  for (int t = 0; t < 32; t++) {
    State z{};
    step<true>(g, &s, &z, r);
    if (same(s, z))
      break;
    s = z;
  }
  return s.p;
}

// Result rows contain K, both endpoint choices, writer, permissions, order.
extern "C" int search(const uint8_t *data, int half, int maxk, int *out,
                      int capacity, int64_t *stats) {
  std::vector<Example> rows;
  for (int i = 0; i < half * 2; ++i, data += 242)
    rows.push_back({read(data, 121), read(data + 121, 121).open});
  int size = 0;
  for (int k = 1; k <= maxk; ++k) {
    int writers = 1;
    for (int i = 0; i < k; ++i)
      writers *= k + 1;
    for (int a = 2; a <= 3; ++a)
      for (int b = 2; b <= 3; ++b)
        for (int f = 0; f < writers; ++f)
          for (int table = 0; table < (1 << (k * k)); ++table) {
            Rule r(k, a, b, f, table, 0);
            for (int choice = 0; choice <= 24; ++choice) {
              r.all = choice == 0;
              if (choice > 1)
                std::next_permutation(r.order.begin(), r.order.end());
              ++stats[0];
              int i = 0;
              for (; i < half * 2; ++i) {
                ++stats[3];
                if (predict(rows[i].g, r) != rows[i].label)
                  break;
              }
              if (i >= half)
                ++stats[1];
              if (i == half * 2) {
                ++stats[2];
                if (size >= capacity)
                  return -1;
                for (int v : {k, a, b, f, table, choice})
                  *out++ = v;
                ++size;
              }
            }
          }
    stats += 4;
  }
  return size;
}

using Features = std::array<W, 6>;
static Features observe(const State *s) {
  Features x{s->p, s->q[1] | s->q[3], s->q[2] | s->q[3]};
  for (int i = 1; i <= 3; ++i)
    x[2 + i] = around(s->q[i], s[-1].q[i], s[1].q[i]);
  return x;
}
static bool match(W active, const int8_t *condition, const Features &fields) {
  for (int i = 0; i < 6; ++i) {
    if (condition[i] == 1)
      active &= fields[i];
    if (condition[i] == 0)
      active &= ~fields[i];
  }
  return active != 0;
}

// Consumers can read the mask only at their own first signal, never the label.
extern "C" void simulate(const uint8_t *tokens, int n, const int *code,
                         const int8_t *tests, int draw, int cap, int fixed,
                         int32_t *times, uint8_t *masks) {
  Rule rule(code[0], code[1], code[2], code[3], code[4], code[5]);
  std::vector<Input> g(n + 2);
  std::vector<State> a(n + 2), b(n + 2);
  for (int i = 1; i <= n; ++i)
    g[i] = read(tokens + (i - 1) * n, n);
  auto record = [&](int j, int tick) {
    times[j] = tick;
    auto dst = masks + j * n * n;
    for (int i = 1; i <= n; ++i)
      for (int c = 0; c < n; ++c)
        *dst++ = (b[i].p >> c) & 1;
  };
  for (int tick = 1; tick <= cap; ++tick) {
    for (auto &s : b)
      s.p = 0;
    for (int i = 1; i <= n; ++i)
      step<false>(g[i], &a[i], &b[i], rule);
    bool stable = true;
    for (int i = 1; i <= n; ++i) {
      stable &= same(a[i], b[i]);
      if (times[0] && times[1])
        continue;
      auto x = observe(&b[i]);
      if (!times[0] && match(g[i].open, tests, x))
        record(0, tick);
      if (!times[1]) {
        auto old = observe(&a[i]);
        for (int j = 0; j < 6; ++j)
          x[j] ^= old[j];
        if (match(g[i].open, tests + 6, x))
          record(1, tick);
      }
    }
    if (draw == tick)
      record(2, tick);
    if (fixed == tick)
      record(4, tick);
    if (stable) {
      record(3, tick);
      if (draw > tick && draw <= cap)
        record(2, draw);
      if (fixed > tick)
        record(4, fixed);
      break;
    }
    a.swap(b);
  }
}
