"""Finite rule encoding and an independent NumPy simulator."""

from itertools import permutations, product

import numpy as np

from scripts.d16.stop import neighbors

ORDERS = [None, *permutations(range(4))]
RULE_COUNT = sum(100 * (k + 1) ** k * 2 ** (k * k) for k in range(1, 4))
CAP = 3 * 101**2 + 4
CONDITIONS = np.array(list(product((-1, 0, 1), repeat=6))[1:], dtype=np.int8)


def decode(code):
    k, source, mark, writer, allowed, order = map(int, code)
    if (
        k not in (1, 2, 3)
        or source not in (2, 3)
        or mark not in (2, 3)
        or not 0 <= writer < (k + 1) ** k
        or not 0 <= allowed < 2 ** (k * k)
        or not 0 <= order < len(ORDERS)
    ):
        raise ValueError("Invalid program")
    return dict(
        k=k,
        symbol_seed=source,
        mask_seed=mark,
        write=[writer // ((k + 1) ** i) % (k + 1) for i in range(k)],
        permit=[[(allowed >> (i * k + j)) & 1 for j in range(k)] for i in range(k)],
        priority=ORDERS[order],
    )


def trace(x, code, cap):
    """No arguments other than input tokens, program, and safety limit."""
    rule = decode(code)
    q = np.zeros_like(x, np.uint8)
    p = np.zeros_like(x, bool)
    lookup = np.array([0] + rule["write"] + [0], np.uint8)
    permit = np.pad(np.array(rule["permit"], bool), ((1, 0), (1, 0)))
    order = rule["priority"]

    def features():
        return [
            p,
            (q & 1) != 0,
            (q & 2) != 0,
            *[neighbors(q == i).any(0) for i in (1, 2, 3)],
        ]

    old = features()
    for _ in range(cap):
        adjacent = (
            neighbors(q > 0).astype(np.uint8) + neighbors(q > 1) + neighbors(q > 2)
        )
        z = lookup[np.where(adjacent, adjacent, rule["k"] + 1).min(0)]
        newq = np.where(
            x == rule["symbol_seed"], 1, np.where((q == 0) & (x != 0), z, q)
        ).astype(np.uint8)
        marked = p | (x == rule["mask_seed"])
        remaining = p.copy()
        for direction in order or range(4):
            send = remaining & permit[q, adjacent[direction]]
            if order is not None:
                remaining &= ~send
            # Send to the neighbor by reading in the opposite direction.
            marked |= neighbors(send)[direction ^ 1]
        q, p = newq, marked
        current = features()
        yield p, current, [a ^ b for a, b in zip(old, current)]
        old = current
