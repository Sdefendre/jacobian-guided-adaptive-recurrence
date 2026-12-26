// Batched interpreter for bordered 11x11 training examples, one word per
// register.
#include "gate.hpp"
#include <vector>

struct Grid {
  Word open = 0, src = 0, dst = 0, answer = 0;
};

inline std::array<Word, 4> neighbors(Word u) {
  return {u << 11, u >> 11, u << 1, u >> 1};
}
static Word execute(const Grid &g, const Rule &rule, int cap) {
  Pair cell{};
  Ports links{};
  for (int t = 0; t < cap; ++t) {
    const auto a = neighbors(cell[0]), b = neighbors(cell[1]);
    auto incoming = [&](int i) {
      return (links[1][i] << 11) | (links[0][i] >> 11) | (links[3][i] << 1) |
             (links[2][i] >> 1);
    };
    const Word local[]{g.src, g.dst, cell[0], cell[1]};
    const Word summary[]{a[0] | a[1] | a[2] | a[3], b[0] | b[1] | b[2] | b[3],
                         incoming(0), incoming(1)};
    Pair next;
    Word changed = 0;
    for (int h = 0; h < 2; ++h) {
      auto e = rule[h];
      next[h] = g.open & e.apply(local[e.i], summary[e.j], cell[h]);
      changed |= cell[h] ^ next[h];
    }
    for (int d = 0; d < 4; ++d) {
      const Word remote[]{a[d], b[d], links[d][0], links[d][1]};
      for (int h = 0; h < 2; ++h) {
        auto e = rule[h + 2];
        Word old = links[d][h];
        links[d][h] = g.open & e.apply(local[e.i], remote[e.j], old);
        changed |= old ^ links[d][h];
      }
    }
    cell = next;
    if (!changed)
      break;
  }
  return cell[0];
}

extern "C" int score(const uint8_t *data, int rows, const uint8_t *gates,
                     int count, int cap, float *out) {
  std::vector<Grid> grids(rows);
  for (auto &g : grids) {
    for (int i = 0; i < 121; i++) {
      Word bit = Word(1) << i;
      if (data[i] > 3 || data[121 + i] > 1 ||
          (data[i] && (i < 11 || i >= 110 || i % 11 == 0 || i % 11 == 10)))
        return -1;
      if (data[i])
        g.open |= bit;
      if (data[i] == 2)
        g.src |= bit;
      if (data[i] == 3)
        g.dst |= bit;
      if (data[121 + i])
        g.answer |= bit;
    }
    if (!g.answer || !g.src || !g.dst)
      return -1;
    data += 242;
  }
  for (int i = 0; i < count; i++) {
    Rule rule;
    for (auto &e : rule) {
      if (gates[0] > 3 || gates[1] > 3 || gates[2] > 3 || gates[3] > 1)
        return -2;
      e = {gates[0], gates[1], gates[2], gates[3]};
      gates += 4;
    }
    for (auto &g : grids) {
      Word pred = execute(g, rule, cap);
      auto pop = [](Word v) {
        return __builtin_popcountll(v) + __builtin_popcountll(v >> 64);
      };
      *out++ = 2.f * pop(pred & g.answer) / (pop(pred) + pop(g.answer));
    }
  }
  return 0;
}
