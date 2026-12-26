// One bit per column. The simulator receives no reference mask or distance.
#include "gate.hpp"
#include <vector>

struct Row {
  Pair cell{};
  Ports link{};
};
struct Input {
  Word floor = 0, src = 0, dst = 0;
};
static bool match(const int8_t *test, Word floor, const Pair &cells,
                  const Pair &links) {
  const Word fields[]{cells[0], cells[1], links[0], links[1]};
  for (int k = 0; k < 4; ++k) {
    if (test[k] == 0)
      floor &= ~fields[k];
    if (test[k] == 1)
      floor &= fields[k];
  }
  return floor != 0;
}

// Outputs in order: learned, residual_only, random_probe, convergence, fixed.
// The reset mask clamps selected registers to zero after every update.
extern "C" int rollout(const uint8_t *tokens, int n, const uint8_t *gates,
                       const int8_t *tests, int random_tick, int cap,
                       int fixed_tick, int reset, int32_t *times,
                       uint8_t *masks) {
  if (n < 1 || n > 128 || fixed_tick > cap || fixed_tick < 1 || cap < 1)
    return -1;
  Rule rule;
  for (auto &e : rule) {
    if (gates[0] > 3 || gates[1] > 3 || gates[2] > 3 || gates[3] > 1)
      return -2;
    e = {gates[0], gates[1], gates[2], gates[3]};
    gates += 4;
  }
  std::vector<Input> grid(n + 2);
  for (int r = 1; r <= n; r++) {
    for (int c = 0; c < n; c++) {
      auto token = *tokens++;
      Word bit = Word(1) << c;
      if (token)
        grid[r].floor |= bit;
      if (token == 2)
        grid[r].src |= bit;
      if (token == 3)
        grid[r].dst |= bit;
    }
  }
  std::vector<Row> a(n + 2), b(n + 2);
  auto record = [&](int index, int t) {
    times[index] = t;
    auto *out = masks + index * n * n;
    for (int r = 1; r <= n; ++r)
      for (int c = 0; c < n; ++c)
        *out++ = (a[r].cell[0] >> c) & 1;
  };
  for (int t = 1; t <= cap; t++) {
    bool signal = false, residual = false, changed = false;
    for (int r = 1; r <= n; r++) {
      auto &g = grid[r];
      if (!g.floor)
        continue;
      auto &s = a[r];
      auto &next = b[r];
      const Word local[]{g.src, g.dst, s.cell[0], s.cell[1]};
      auto adjacent = [&](int i) -> std::array<Word, 4> {
        return {a[r - 1].cell[i], a[r + 1].cell[i], s.cell[i] << 1,
                s.cell[i] >> 1};
      };
      auto incoming = [&](int i) {
        return a[r - 1].link[1][i] | a[r + 1].link[0][i] | (s.link[3][i] << 1) |
               (s.link[2][i] >> 1);
      };
      auto x = adjacent(0), y = adjacent(1);
      const Word summary[]{x[0] | x[1] | x[2] | x[3], y[0] | y[1] | y[2] | y[3],
                           incoming(0), incoming(1)};
      Pair delta{}, out{}, delta_out{};
      for (int h = 0; h < 2; h++) {
        auto e = rule[h];
        next.cell[h] =
            (reset & (1 << h))
                ? 0
                : g.floor & e.apply(local[e.i], summary[e.j], s.cell[h]);
        delta[h] = s.cell[h] ^ next.cell[h];
      }
      for (int d = 0; d < 4; d++) {
        const Word remote[]{x[d], y[d], s.link[d][0], s.link[d][1]};
        for (int h = 0; h < 2; h++) {
          auto e = rule[h + 2];
          auto old = s.link[d][h];
          Word z = (reset & (4 << h))
                       ? 0
                       : g.floor & e.apply(local[e.i], remote[e.j], old);
          next.link[d][h] = z;
          out[h] |= z;
          delta_out[h] |= z ^ old;
        }
      }
      changed |= bool(delta[0] | delta[1] | delta_out[0] | delta_out[1]);
      if (!times[0] && !signal)
        signal = match(tests, g.floor, next.cell, out);
      if (!times[1] && !residual)
        residual = match(tests + 4, g.floor, delta, delta_out);
    }
    a.swap(b);
    if (signal)
      record(0, t);
    if (residual)
      record(1, t);
    if (random_tick == t)
      record(2, t);
    if (fixed_tick == t)
      record(4, t);
    if (!changed) {
      record(3, t);
      // Future masks equal this one. Charge the policy's own tick, even if
      // later.
      if (random_tick > t && random_tick <= cap)
        record(2, random_tick);
      if (fixed_tick > t)
        record(4, fixed_tick);
      break;
    }
  }
  return 0;
}
