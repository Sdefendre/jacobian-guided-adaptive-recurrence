"""Tier 1 synthetic variable-depth reasoning tasks with exact ground-truth depth d*(x).

Pure Python (standard library only) so contributors can inspect, test, and adapt
benchmarks before installing PyTorch or JAX. Each sample records its exact
algorithmic depth `depth` to evaluate Hypothesis H2 (difficulty correlation) and
Hypothesis H3 (out-of-distribution depth extrapolation).
"""

from __future__ import annotations

import random
from typing import Dict, List, TypedDict


class SyntheticExample(TypedDict):
    tokens: List[int]
    label: int
    depth: int  # Analytical ground-truth difficulty / required reasoning depth d*(x)
    meta: Dict[str, int]


def generate_parity_dataset(
    num_samples: int,
    seq_len: int = 32,
    min_active_bits: int = 1,
    max_active_bits: int | None = None,
    seed: int = 42,
) -> List[SyntheticExample]:
    """Variable-Density Binary Parity (Graves, 2016; Banino et al., 2021).

    Vocabulary:
      0 = padding / inactive bit
      1 = bit 0 (active)
      2 = bit 1 (active)

    The ground-truth `depth` is the number of active bits (Hamming support size),
    creating wide instance-to-instance variation in reasoning complexity.
    """
    rng = random.Random(seed)
    upper = seq_len if max_active_bits is None else min(seq_len, max_active_bits)
    if min_active_bits < 1 or min_active_bits > upper:
        raise ValueError("Require 1 <= min_active_bits <= max_active_bits <= seq_len")

    data: List[SyntheticExample] = []
    for _ in range(num_samples):
        n_active = rng.randint(min_active_bits, upper)
        positions = rng.sample(range(seq_len), n_active)
        tokens = [0] * seq_len
        ones = 0
        for pos in positions:
            bit = rng.randint(0, 1)
            tokens[pos] = 1 + bit
            ones += bit
        data.append(
            SyntheticExample(
                tokens=tokens,
                label=ones % 2,
                depth=n_active,
                meta={"n_active": n_active, "n_ones": ones},
            )
        )
    return data


def _max_carry_chain(a_digits: List[int], b_digits: List[int]) -> int:
    """Return longest consecutive carry propagation chain for LSB-first decimal digits."""
    carry = 0
    current_chain = 0
    max_chain = 0
    for da, db in zip(a_digits, b_digits):
        s = da + db + carry
        if s >= 10:
            carry = 1
            current_chain += 1
            if current_chain > max_chain:
                max_chain = current_chain
        else:
            carry = 0
            current_chain = 0
    return max_chain


def generate_carry_addition_dataset(
    num_samples: int,
    num_digits: int = 8,
    target_carry_min: int = 0,
    target_carry_max: int | None = None,
    seed: int = 42,
) -> List[SyntheticExample]:
    """Multi-Digit Addition stratified by exact carry-chain length c in [0, num_digits].

    Classification task: predict whether adding two `num_digits`-digit numbers
    triggers an overflow carry out of the most significant digit (binary label),
    while storing exact carry-chain length `depth` = c.

    Vocabulary:
      0..9  = decimal digits
      10    = '+' separator token
      Sequence layout: [a_{L-1}, ..., a_0, 10, b_{L-1}, ..., b_0] (MSB first).
    """
    rng = random.Random(seed)
    c_max = num_digits if target_carry_max is None else min(num_digits, target_carry_max)
    if target_carry_min < 0 or target_carry_min > c_max:
        raise ValueError("Require 0 <= target_carry_min <= target_carry_max <= num_digits")

    data: List[SyntheticExample] = []
    for _ in range(num_samples):
        # Construct an exact carry chain of requested length c for balanced difficulty
        c = rng.randint(target_carry_min, c_max)
        a_lsb = [0] * num_digits
        b_lsb = [0] * num_digits

        if c == 0:
            for i in range(num_digits):
                da = rng.randint(0, 9)
                db = rng.randint(0, 9 - da)
                a_lsb[i], b_lsb[i] = da, db
        else:
            # Place a chain of length c starting at a random valid index
            start = rng.randint(0, num_digits - c)
            # Fill positions before start with non-carrying digits
            for i in range(start):
                da = rng.randint(0, 9)
                db = rng.randint(0, 9 - da)
                a_lsb[i], b_lsb[i] = da, db
            # Position `start` initiates carry: da + db >= 10
            da = rng.randint(1, 9)
            db = rng.randint(10 - da, 9)
            a_lsb[start], b_lsb[start] = da, db
            # Next c - 1 positions propagate carry: da + db + 1 >= 10 -> da + db >= 9
            for i in range(start + 1, start + c):
                da = rng.randint(0, 9)
                db = rng.randint(max(0, 9 - da), 9)
                a_lsb[i], b_lsb[i] = da, db
            # Position right after chain terminates carry: da + db + 1 <= 9 -> da + db <= 8
            if start + c < num_digits:
                da = rng.randint(0, 8)
                db = rng.randint(0, 8 - da)
                a_lsb[start + c], b_lsb[start + c] = da, db
            # Remaining upper digits do not carry
            for i in range(start + c + 1, num_digits):
                da = rng.randint(0, 9)
                db = rng.randint(0, 9 - da)
                a_lsb[i], b_lsb[i] = da, db

        a_val = sum(d * (10**i) for i, d in enumerate(a_lsb))
        b_val = sum(d * (10**i) for i, d in enumerate(b_lsb))
        overflow = int((a_val + b_val) >= (10**num_digits))
        actual_chain = _max_carry_chain(a_lsb, b_lsb)

        tokens = list(reversed(a_lsb)) + [10] + list(reversed(b_lsb))
        data.append(
            SyntheticExample(
                tokens=tokens,
                label=overflow,
                depth=actual_chain,
                meta={"carry_chain": actual_chain, "overflow": overflow},
            )
        )
    return data


def generate_pointer_chasing_dataset(
    num_samples: int,
    num_nodes: int = 16,
    min_hops: int = 1,
    max_hops: int = 8,
    seed: int = 42,
) -> List[SyntheticExample]:
    """Iterative k-Hop Pointer Chasing with exact hop depth k.

    Encodes a permutation pointer table `next[0..N-1]`, followed by a separator
    token, the start node, and the requested number of hops `k`.
    Target label is the node reached after following pointers `k` times.

    Vocabulary:
      0 .. num_nodes-1          : node IDs
      num_nodes                 : query separator token
      num_nodes+1 .. num_nodes+max_hops : hop-count tokens (encoding k in 1..max_hops)
    """
    rng = random.Random(seed)
    if min_hops < 1 or min_hops > max_hops:
        raise ValueError("Require 1 <= min_hops <= max_hops")

    sep_token = num_nodes
    data: List[SyntheticExample] = []

    for _ in range(num_samples):
        perm = list(range(num_nodes))
        rng.shuffle(perm)
        start = rng.randrange(num_nodes)
        hops = rng.randint(min_hops, max_hops)

        cur = start
        for _ in range(hops):
            cur = perm[cur]

        hop_token = num_nodes + hops
        tokens = perm + [sep_token, start, hop_token]
        data.append(
            SyntheticExample(
                tokens=tokens,
                label=cur,
                depth=hops,
                meta={"start": start, "hops": hops, "target": cur},
            )
        )
    return data
