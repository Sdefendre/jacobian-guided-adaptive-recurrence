"""Straight-through D1.7 tick. Forward is discrete; gradients use a softmax stand-in."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.d17.rules import ORDERS

from .search import pack

DIRS = 4
OPP = (1, 0, 3, 2)


def gather(t, d):
    if d == 0:
        return F.pad(t[:, :, :-1, :], (0, 0, 1, 0))
    if d == 1:
        return F.pad(t[:, :, 1:, :], (0, 0, 0, 1))
    if d == 2:
        return F.pad(t[:, :, :, :-1], (1, 0, 0, 0))
    if d == 3:
        return F.pad(t[:, :, :, 1:], (0, 1, 0, 0))
    raise ValueError(d)


def st_cat(logits, temp, dim=-1):
    p = F.softmax(logits / temp, dim=dim)
    idx = p.argmax(dim=dim, keepdim=True)
    hard = torch.zeros_like(p).scatter_(dim, idx, 1.0)
    return hard - p.detach() + p


def st_bin(logits, temp):
    p = torch.sigmoid(logits / temp)
    hard = (p > 0.5).float()
    return hard - p.detach() + p


class StraightThroughRule(nn.Module):
    def __init__(self, k=3):
        super().__init__()
        self.k = k
        self.write_logits = nn.Parameter(torch.zeros(k + 1, k + 1))
        self.permit_logits = nn.Parameter(torch.zeros(k, k))
        self.priority = nn.Parameter(torch.zeros(DIRS))
        self.sym_seed_logit = nn.Parameter(torch.zeros(2))
        self.mark_seed_logit = nn.Parameter(torch.zeros(2))
        with torch.no_grad():
            self.write_logits[0, 0] = 1.0
            self.write_logits[0, 1:] = -1.0

    def init_state(self, batch, height, width, device):
        q = torch.zeros(batch, self.k + 1, height, width, device=device)
        q[:, 0] = 1.0
        p = torch.zeros(batch, 1, height, width, device=device)
        return q, p

    def step(self, q, p, x, temp=0.3):
        batch, _, height, width = q.shape
        k = self.k
        walk = (x > 0).float().unsqueeze(1)
        start = (x == 2).float().unsqueeze(1)
        goal = (x == 3).float().unsqueeze(1)
        q_idx = q.argmax(dim=1, keepdim=True)
        q = torch.zeros_like(q).scatter_(1, q_idx, 1.0) - q.detach() + q
        p = (p > 0.5).float() - p.detach() + p
        nbrs = [gather(q, d) for d in range(DIRS)]
        has = []
        for symbol in range(1, k + 1):
            missing = torch.ones(batch, 1, height, width, device=q.device)
            for d in range(DIRS):
                missing = missing * (1.0 - nbrs[d][:, symbol : symbol + 1])
            has.append(1.0 - missing)
        weights, remaining = [], torch.ones(batch, 1, height, width, device=q.device)
        for symbol in range(k):
            weights.append(remaining * has[symbol])
            remaining = remaining * (1.0 - has[symbol])
        rows = st_cat(self.write_logits, temp, dim=-1)
        cand = remaining * rows[0].view(1, k + 1, 1, 1)
        for symbol in range(1, k + 1):
            cand = cand + weights[symbol - 1] * rows[symbol].view(1, k + 1, 1, 1)
        cand = torch.zeros_like(cand).scatter_(1, cand.argmax(dim=1, keepdim=True), 1.0) - cand.detach() + cand
        blank = q[:, 0:1]
        q_new = q * (1.0 - blank) + blank * cand
        seed_sym = st_cat(self.sym_seed_logit, temp, dim=0)
        pick = seed_sym[0] * goal + seed_sym[1] * start
        ones = torch.zeros_like(q_new)
        ones[:, 1:2] = 1.0
        q_new = (1.0 - pick) * q_new + pick * ones
        zeros = torch.zeros_like(q_new)
        zeros[:, 0:1] = 1.0
        q_new = walk * q_new + (1.0 - walk) * zeros
        q_new = torch.zeros_like(q_new).scatter_(1, q_new.argmax(dim=1, keepdim=True), 1.0) - q_new.detach() + q_new
        permit = st_bin(self.permit_logits, temp)
        elig = []
        for d in range(DIRS):
            qn = nbrs[d]
            dot = torch.zeros(batch, 1, height, width, device=q.device)
            for sender in range(1, k + 1):
                for recipient in range(1, k + 1):
                    dot = (
                        dot
                        + permit[sender - 1, recipient - 1]
                        * q[:, sender : sender + 1]
                        * qn[:, recipient : recipient + 1]
                    )
            elig.append(p * dot)
        valid = torch.stack([(e.detach() > 0.5) for e in elig], dim=0)
        scores = self.priority.view(DIRS, 1, 1, 1, 1).expand_as(valid)
        scores = scores.masked_fill(~valid, -1e4)
        att_soft = F.softmax(scores / temp, dim=0)
        att_hard = torch.zeros_like(att_soft).scatter_(0, scores.argmax(dim=0, keepdim=True), 1.0)
        att = (att_hard - att_soft.detach() + att_soft) * valid.any(0).unsqueeze(0).float()
        recvs = [gather(att[d] * p, OPP[d]) for d in range(DIRS)]
        recv = 1.0 - torch.stack([1.0 - r for r in recvs], 0).prod(0)
        seed_mark = st_cat(self.mark_seed_logit, temp, dim=0)
        born = seed_mark[0] * start + seed_mark[1] * goal
        p_new = walk * (1.0 - (1.0 - p) * (1.0 - born) * (1.0 - recv))
        p_new = (p_new > 0.5).float() - p_new.detach() + p_new
        return q_new, p_new


def load_oracle(model, scale=8.0):
    with torch.no_grad():
        model.write_logits.zero_()
        model.write_logits[0, 0] = scale
        for src, dst in enumerate((2, 3, 1), start=1):
            model.write_logits[src, dst] = scale
        table = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
        for i in range(3):
            for j in range(3):
                model.permit_logits[i, j] = scale if table[i][j] else -scale
        model.priority.copy_(torch.tensor([3.0, 2.0, 1.0, 0.0]) * scale / 3.0)
        model.sym_seed_logit.copy_(torch.tensor([scale, -scale]))
        model.mark_seed_logit.copy_(torch.tensor([scale, -scale]))


def decode(model):
    write = model.write_logits[1:, :].argmax(-1).tolist()
    writer = sum(v * (model.k + 1) ** i for i, v in enumerate(write))
    bits = (model.permit_logits > 0).cpu().numpy().astype(int)
    allowed = int(sum(int(bits[i, j]) << (i * model.k + j) for i in range(model.k) for j in range(model.k)))
    order_tuple = tuple(int(v) for v in model.priority.argsort(descending=True).tolist())
    order = ORDERS.index(order_tuple) if order_tuple in ORDERS else 1
    source = 3 if model.sym_seed_logit[0] >= model.sym_seed_logit[1] else 2
    mark = 2 if model.mark_seed_logit[0] >= model.mark_seed_logit[1] else 3
    return pack(source, mark, writer, allowed, order)


def train(model, x, y, seed, epochs=80, lr=0.05, device=None):
    torch.manual_seed(seed)
    np.random.seed(seed % 2**31)
    device = device or torch.device("cpu")
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    xt = torch.from_numpy(x).long().to(device)
    yt = torch.from_numpy(y).float().to(device)
    n = len(xt)
    log = []
    for epoch in range(1, epochs + 1):
        frac = (epoch - 1) / max(1, epochs - 1)
        temp = max(0.15, 1.0 * (0.15**frac))
        perm = torch.randperm(n, device=device)
        total, batches = 0.0, 0
        model.train()
        for i in range(0, n, 64):
            xb = xt[perm[i : i + 64]]
            yb = yt[perm[i : i + 64]]
            walk = (xb > 0).float()
            batch, height, width = xb.shape
            q, p = model.init_state(batch, height, width, device)
            steps = 22 + (epoch + i) % 11
            loss = 0.0
            for tick in range(steps):
                q, p = model.step(q, p, xb, temp=temp)
                if tick >= steps - 4:
                    mark = p[:, 0].clamp(1e-6, 1 - 1e-6)
                    cell = -(yb * mark.log() + (1 - yb) * (1 - mark).log())
                    loss = loss + (cell * walk).sum() / walk.sum().clamp_min(1.0) / 4.0
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            total += float(loss.item())
            batches += 1
        sched.step()
        if epoch in (1, 20, 40, 60, 80) or epoch == epochs:
            log.append(dict(epoch=epoch, temp=round(temp, 4), loss=round(total / max(batches, 1), 4)))
    return model, log
