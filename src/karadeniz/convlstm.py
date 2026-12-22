"""ConvLSTM ağı. PyTorch gerektirir (`pip install -e ".[model]"`)."""

import torch
import torch.nn as nn


class Cell(nn.Module):
    def __init__(s, cin, ch, k=3):
        super().__init__()
        s.ch = ch
        s.conv = nn.Conv2d(cin + ch, 4 * ch, k, padding=k // 2)

    def forward(s, x, st):
        h, c = st
        i, f, o, g = torch.chunk(s.conv(torch.cat([x, h], 1)), 4, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        return torch.sigmoid(o) * torch.tanh(c), c


class ConvLSTM(nn.Module):
    def __init__(s, cin, ch, nout, layers=2, k=3):
        super().__init__()
        s.cells = nn.ModuleList([Cell(cin if l == 0 else ch, ch, k) for l in range(layers)])
        s.drop = nn.Dropout2d(0.1)
        s.head = nn.Conv2d(ch, nout, 1)

    def forward(s, x):  # (B,T,C,H,W)
        B, T, _, H, W = x.shape
        st = [(x.new_zeros(B, c.ch, H, W), x.new_zeros(B, c.ch, H, W)) for c in s.cells]
        for t in range(T):
            inp = x[:, t]
            for l, c in enumerate(s.cells):
                st[l] = c(inp, st[l])
                inp = st[l][0]
        return s.head(s.drop(inp))
