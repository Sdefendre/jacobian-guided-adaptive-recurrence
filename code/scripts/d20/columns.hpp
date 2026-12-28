#pragma once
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
