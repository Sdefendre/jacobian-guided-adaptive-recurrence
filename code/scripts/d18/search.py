"""Local discrete search over three-symbol D1.7 programs."""

import numpy as np

from .data import BUDGET, ORACLE

K = 3
FIELDS = ("source", "mark", "writer", "allowed", "order")
SIZES = dict(source=2, mark=2, writer=64, allowed=512, order=25)


def pack(source, mark, writer, allowed, order):
    return np.array([K, source, mark, writer, allowed, order], np.int32)


def unpack(code):
    return dict(source=int(code[1]), mark=int(code[2]), writer=int(code[3]),
                allowed=int(code[4]), order=int(code[5]))


def draw(rng):
    return pack(
        int(rng.integers(2, 4)),
        int(rng.integers(2, 4)),
        int(rng.integers(64)),
        int(rng.integers(512)),
        int(rng.integers(25)),
    )


def neighbors(code):
    u = unpack(code)
    out = []
    out.append(pack(5 - u["source"], u["mark"], u["writer"], u["allowed"], u["order"]))
    out.append(pack(u["source"], 5 - u["mark"], u["writer"], u["allowed"], u["order"]))
    place = 1
    for _ in range(K):
        cur = (u["writer"] // place) % 4
        for val in range(4):
            if val != cur:
                writer = u["writer"] - cur * place + val * place
                out.append(pack(u["source"], u["mark"], writer, u["allowed"], u["order"]))
        place *= 4
    for bit in range(9):
        out.append(pack(u["source"], u["mark"], u["writer"], u["allowed"] ^ (1 << bit), u["order"]))
    for order in range(25):
        if order != u["order"]:
            out.append(pack(u["source"], u["mark"], u["writer"], u["allowed"], order))
    return np.stack(out)


def _record(arm, seed, code, hits, n, used, first, history):
    return dict(
        arm=arm,
        seed=seed,
        code=None if code is None else [int(v) for v in code],
        hits=int(hits),
        n=int(n),
        evaluations=int(used),
        first_perfect=first,
        perfect=bool(code is not None and hits == n),
        oracle=ORACLE,
        history=history,
    )


def random_search(engine, rows, seed, budget=BUDGET):
    rng = np.random.default_rng(seed)
    n = len(rows)
    used = 0
    best, best_hits, first = None, -1, None
    history = []
    while used < budget:
        step = min(256, budget - used)
        codes = np.stack([draw(rng) for _ in range(step)])
        hits = engine.score(rows, codes)
        used += step
        idx = int(hits.argmax())
        if hits[idx] > best_hits:
            best_hits = int(hits[idx])
            best = codes[idx].copy()
            history.append(dict(evaluations=used, hits=best_hits))
        if first is None and (hits == n).any():
            first = used - step + int(np.argmax(hits == n)) + 1
            best = codes[hits == n][0].copy()
            best_hits = n
            break
    return _record("random", seed, best, best_hits, n, used, first, history)


def climb(engine, rows, seed, budget=BUDGET):
    rng = np.random.default_rng(seed)
    n = len(rows)
    used = 0
    current = draw(rng)
    current_hits = int(engine.score(rows, current)[0])
    used += 1
    best, best_hits, first = current.copy(), current_hits, None
    history = [dict(evaluations=used, hits=current_hits)]
    if current_hits == n:
        return _record("climb", seed, current, n, n, used, 1, history)
    while used < budget:
        cand = neighbors(current)
        take = min(len(cand), budget - used)
        order = rng.permutation(len(cand))[:take]
        hits = engine.score(rows, cand[order])
        used += take
        better = np.where(hits > current_hits)[0]
        if len(better):
            j = int(better[0])
            current = cand[order][j].copy()
            current_hits = int(hits[j])
            hit_at = used - take + j + 1
            if current_hits > best_hits:
                best, best_hits = current.copy(), current_hits
                history.append(dict(evaluations=hit_at, hits=best_hits))
            if current_hits == n:
                first = hit_at
                break
            continue
        if (hits == n).any():
            j = int(np.argmax(hits == n))
            current = cand[order][j].copy()
            current_hits = n
            first = used - take + j + 1
            best, best_hits = current.copy(), n
            history.append(dict(evaluations=first, hits=n))
            break
        current = draw(rng)
        current_hits = int(engine.score(rows, current)[0])
        used += 1
        if current_hits > best_hits:
            best, best_hits = current.copy(), current_hits
            history.append(dict(evaluations=used, hits=best_hits))
        if current_hits == n:
            first = used
            break
    return _record("climb", seed, best, best_hits, n, used, first, history)


def _logits_to_code(rng, logits):
    parts = []
    for name in FIELDS:
        p = np.exp(logits[name] - logits[name].max())
        p = p / p.sum()
        parts.append(int(rng.choice(len(p), p=p)))
    source, mark, writer, allowed, order = parts
    return pack(source + 2, mark + 2, writer, allowed, order), parts


def reinforce(engine, rows, seed, budget=BUDGET, lr=0.2, decay=0.9):
    rng = np.random.default_rng(seed)
    n = len(rows)
    logits = {name: np.zeros(size, np.float64) for name, size in SIZES.items()}
    used = 0
    best, best_hits, first = None, -1, None
    baseline = 0.0
    history = []
    while used < budget:
        code, parts = _logits_to_code(rng, logits)
        hits = int(engine.score(rows, code)[0])
        used += 1
        reward = hits / n
        baseline = decay * baseline + (1 - decay) * reward
        adv = reward - baseline
        for name, idx in zip(FIELDS, parts):
            centered = logits[name] - logits[name].max()
            probs = np.exp(centered)
            probs = probs / probs.sum()
            grad = -probs
            grad[idx] += 1.0
            logits[name] += lr * adv * grad
            logits[name] = np.clip(logits[name], -20.0, 20.0)
        if hits > best_hits:
            best_hits = hits
            best = code.copy()
            history.append(dict(evaluations=used, hits=best_hits))
        if hits == n:
            first = used
            break
    return _record("reinforce", seed, best, best_hits, n, used, first, history)
