"""Write-once neural CA. Only the final mask is a training target."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.d17.data import valid


def encode(x):
    return torch.stack([(x > 0).float(), (x == 2).float(), (x == 3).float()], 1)


def gather4(t):
    north = F.pad(t[:, :, :-1, :], (0, 0, 1, 0))
    south = F.pad(t[:, :, 1:, :], (0, 0, 0, 1))
    west = F.pad(t[:, :, :, :-1], (1, 0, 0, 0))
    east = F.pad(t[:, :, :, 1:], (0, 1, 0, 0))
    return torch.cat([t, north, south, west, east], 1)


class LatticeCA(nn.Module):
    def __init__(self, states=4, hidden=96, noise=0.03, mark_init=-8.0):
        super().__init__()
        self.states = states
        self.noise = noise
        self.mark_init = mark_init
        self.net = nn.Sequential(
            nn.Conv2d(5 * (states + 4), hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, states + 1, 1),
        )

    def init_state(self, batch, height, width, device):
        h = torch.zeros(batch, self.states + 1, height, width, device=device)
        h[:, 0] = 1.0
        h[:, self.states] = self.mark_init
        return h

    def step(self, h, x, train_noise=False, temp=1.0):
        walk = x[:, 0:1]
        old_sym = h[:, : self.states]
        old_mark = h[:, self.states : self.states + 1]
        out = self.net(gather4(torch.cat([old_sym, torch.sigmoid(old_mark), x], 1)))
        logits = out[:, : self.states]
        delta = out[:, self.states : self.states + 1]
        if train_noise and self.noise:
            logits = logits + self.noise * torch.randn_like(logits)
            delta = delta + self.noise * torch.randn_like(delta)
        cand = F.softmax(logits / temp, 1)
        blank = old_sym[:, 0:1]
        new_sym = old_sym * (1.0 - blank) + blank * cand
        new_sym = new_sym / new_sym.sum(1, keepdim=True).clamp_min(1e-8)
        zeros = torch.zeros_like(new_sym)
        zeros[:, 0:1] = 1.0
        new_sym = walk * new_sym + (1.0 - walk) * zeros
        new_mark = walk * (old_mark + delta) + (1.0 - walk) * self.mark_init
        return torch.cat([new_sym, new_mark], 1)


@torch.no_grad()
def score(model, xs, ys, ds, steps, device, temp=0.06, batch=32):
    model.eval()
    exact = []
    valid_flags = []
    for i in range(0, len(xs), batch):
        xb = torch.from_numpy(xs[i : i + batch]).long().to(device)
        yb = torch.from_numpy(ys[i : i + batch]).long().to(device)
        feat = encode(xb)
        h = model.init_state(feat.shape[0], feat.shape[2], feat.shape[3], device)
        for _ in range(steps):
            h = model.step(h, feat, temp=temp)
        pred = ((h[:, model.states] > 0) & (xb > 0)).long()
        match = (pred == yb).all(dim=(1, 2)).cpu().numpy()
        pred_np = pred.cpu().numpy().astype(np.uint8)
        for j, flag in enumerate(match):
            exact.append(bool(flag))
            valid_flags.append(bool(valid(xs[i + j], pred_np[j], int(ds[i + j]))))
    exact = np.array(exact)
    buckets = {
        "le8": ds <= 8,
        "mid": (ds > 8) & (ds <= 16),
        "gt16": ds > 16,
    }
    out = dict(exact=int(exact.sum()), n=len(xs), valid=int(sum(valid_flags)))
    for name, mask in buckets.items():
        out[name] = None if not mask.any() else [int(exact[mask].sum()), int(mask.sum())]
    return out


def train(model, x, y, seed, epochs=80, device=None):
    torch.manual_seed(seed)
    np.random.seed(seed % 2**31)
    device = device or torch.device("cpu")
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    xt = torch.from_numpy(x).long().to(device)
    yt = torch.from_numpy(y).float().to(device)
    n = len(xt)
    log = []
    for epoch in range(1, epochs + 1):
        frac = (epoch - 1) / max(1, epochs - 1)
        temp = max(0.06, 1.0 * (0.06**frac))
        perm = torch.randperm(n, device=device)
        total, batches = 0.0, 0
        model.train()
        for i in range(0, n, 64):
            xb = xt[perm[i : i + 64]]
            yb = yt[perm[i : i + 64]]
            feat = encode(xb)
            walk = feat[:, 0]
            h = model.init_state(feat.shape[0], feat.shape[2], feat.shape[3], device)
            steps = 22 + (epoch + i) % 11
            loss = 0.0
            for tick in range(steps):
                nxt = model.step(h, feat, train_noise=True, temp=temp)
                delta = nxt - h
                h = nxt
                if tick < steps - 3:
                    continue
                mark = h[:, model.states]
                cell = F.binary_cross_entropy_with_logits(mark, yb, reduction="none")
                loss = loss + (cell * walk).sum() / walk.sum().clamp_min(1.0) / 3.0
                if tick == steps - 1:
                    loss = loss + 0.02 * (delta.pow(2) * walk.unsqueeze(1)).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item())
            batches += 1
        sched.step()
        if epoch in (1, 20, 40, 60, 80) or epoch == epochs:
            log.append(dict(epoch=epoch, temp=round(temp, 4), loss=round(total / max(batches, 1), 4)))
    return model, log
