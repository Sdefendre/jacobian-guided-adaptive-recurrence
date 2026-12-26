#pragma once
#include <cstdint>
#include <array>

using Word = __uint128_t;
using Pair = std::array<Word, 2>;
using Ports = std::array<Pair, 4>;
struct Gate {
  uint8_t i, j, op, keep;
  Word apply(Word x, Word y, Word old) const {
    Word z = op == 0 ? x & y : op == 1 ? x | y : op == 2 ? x & ~y : y & ~x;
    return keep ? old | z : z;
  }
};
using Rule = std::array<Gate, 4>;

