"""Frozen copy of the original model code (``src/model.py`` at commit a5cb9c9).

Only used by the tests, to check that the refactored models in
``unfolded_denoising.models`` give the same outputs as the code that produced
the released checkpoints. The logic is unchanged on purpose, including the
quirks documented in AUDIT.md (in-place parameter updates in ``ScCP.forward``,
partial He initialisation, ``BatchNorm2d(F, F)`` ...). Do not "fix" it.

Class names follow the names used inside the checkpoints' ``config.txt``:
``unfolded_CP_v2`` is the strongly convex CP (ScCP) and ``unfolded_CP_v3`` the
plain CP.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional


class DnCNN(nn.Module):
    def __init__(self, K, F):
        super().__init__()
        self.K = K
        self.F = F
        self.conv = nn.ModuleList()
        self.conv.append(nn.Conv2d(3, F, 3, padding=1))
        self.conv.extend([nn.Conv2d(F, F, 3, padding=1) for _ in range(K)])
        self.conv.append(nn.Conv2d(F, 3, 3, padding=1))
        for i in range(len(self.conv[:-1])):
            nn.init.kaiming_normal_(self.conv[i].weight.data, nonlinearity='relu')
        self.bn = nn.ModuleList()
        self.bn.extend([nn.BatchNorm2d(F, F) for _ in range(K)])
        for i in range(K):
            nn.init.constant_(self.bn[i].weight.data, 1.25 * np.sqrt(F))

    def forward(self, x):
        K = self.K
        h = functional.relu(self.conv[0](x))
        for i in range(K):
            h = functional.relu(self.bn[i](self.conv[i + 1](h)))
        return self.conv[K + 1](h) + x


class unfolded_ISTA(nn.Module):
    def __init__(self, K, F):
        super().__init__()
        self.K = K
        self.F = F
        self.conv = nn.ModuleList()
        for i in range(self.K):
            self.conv.append(nn.Conv2d(3, F, 3, padding=1, bias=False))
            self.conv.append(nn.Conv2d(F, 3, 3, padding=1, bias=False))

    def forward(self, x):
        K = self.K
        u = self.conv[0](x)
        for i in range(K):
            bk = self.conv[i * 2](x)
            h = u - self.conv[i * 2](self.conv[i * 2 + 1](u)) + bk
            u = functional.hardtanh(h)
        return x - self.conv[2 * K - 1](u)


class unfolded_FISTA(nn.Module):
    def __init__(self, K, F):
        super().__init__()
        self.K = K
        self.F = F
        self.conv = nn.ModuleList()
        for i in range(self.K):
            self.conv.append(nn.Conv2d(3, F, 3, padding=1, bias=False))
            self.conv.append(nn.Conv2d(F, 3, 3, padding=1, bias=False))
        self.multip = nn.Parameter(torch.ones(K))

    def forward(self, x):
        K = self.K
        u_prev = self.conv[0](x)
        y_prev = u_prev
        for i in range(K):
            temp = y_prev - self.conv[i * 2](self.conv[i * 2 + 1](y_prev)) + self.conv[i * 2](x)
            u_next = functional.hardtanh(temp)
            y_next = (torch.ones_like(u_next) + self.multip[i].expand_as(u_next)) * u_next \
                - self.multip[i].expand_as(u_next) * u_prev
            u_prev = u_next
            y_prev = y_next
        return x - self.conv[2 * K - 1](u_prev)


class unfolded_CP_v2(nn.Module):  # released as "unfolded_ScCP"
    def __init__(self, K, F):
        super().__init__()
        self.K = K
        self.F = F
        self.conv = nn.ModuleList()
        for i in range(self.K):
            self.conv.append(nn.Conv2d(3, F, 3, padding=1, bias=False))
            self.conv.append(nn.Conv2d(F, 3, 3, padding=1, bias=False))
        self.sigma = nn.Parameter(torch.ones(K))
        self.alpha = nn.Parameter(torch.ones(K))

    def forward(self, x):
        K = self.K
        x0 = x
        x1 = x
        u1 = self.conv[0](x)
        gamma = 1
        for i in range(K):
            if i >= 1:
                self.alpha.data[i - 1] = 1 / torch.sqrt(1 + 2 * gamma * self.sigma.data[i - 1])
                self.sigma.data[i] = self.alpha.data[i - 1] * self.sigma.data[i - 1]
            temp = (torch.ones_like(x1) + self.alpha[i].expand_as(x1)) * x1 - self.alpha[i].expand_as(x0) * x0
            u2 = functional.hardtanh(u1 + self.conv[i * 2](temp))
            x2 = (self.sigma[i] / (self.sigma[i] + 1)).expand_as(x) * x \
                + (1 / (1 + self.sigma[i])).expand_as(x1) * x1 \
                - (self.sigma[i] / (self.sigma[i] + 1)).expand_as(x) * self.conv[i * 2 + 1](u2)
            x0 = x1
            u1 = u2
            x1 = x2
        return x1


class unfolded_CP_v3(nn.Module):  # released as "unfolded_CP"
    def __init__(self, K, F):
        super().__init__()
        self.K = K
        self.F = F
        self.conv = nn.ModuleList()
        for i in range(self.K):
            self.conv.append(nn.Conv2d(3, F, 3, padding=1, bias=False))
            self.conv.append(nn.Conv2d(F, 3, 3, padding=1, bias=False))
        self.sigma = nn.Parameter(torch.ones(K))

    def forward(self, x):
        K = self.K
        x0 = x
        x1 = x
        u1 = self.conv[0](x)
        for i in range(K):
            temp = x1 - x0
            u2 = functional.hardtanh(u1 + self.conv[i * 2](temp))
            x2 = (self.sigma[i] / (self.sigma[i] + 1)).expand_as(x) * x \
                + (1 / (1 + self.sigma[i])).expand_as(x1) * x1 \
                - (self.sigma[i] / (self.sigma[i] + 1)).expand_as(x) * self.conv[i * 2 + 1](u2)
            x0 = x1
            u1 = u2
            x1 = x2
        return x1
