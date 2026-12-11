"""RV-Repair: our own one-step repair model for the map render (replaces the research-only Difix pass).

Trained from scratch on PandaSet (CC BY 4.0) pairs: the map is built with one camera withheld, rendered from that
camera's pose, and the real photo is the target. No pretrained generative weights are used. One forward pass per
frame, fully convolutional, so it runs at any resolution whose sides are multiples of 16.

Input channels: render RGB (3), coverage alpha (1), log depth (1), previous output warped into this view (3) and
its validity (1). The last four are zero when there is no history.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.w = nn.Parameter(torch.ones(1, c, 1, 1))
        self.b = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        m = x.mean(1, keepdim=True)
        v = (x - m).pow(2).mean(1, keepdim=True)
        return (x - m) / torch.sqrt(v + 1e-6) * self.w + self.b


class Block(nn.Module):
    """NAFNet-style block: depthwise conv + gated activation + channel attention, then a gated MLP."""

    def __init__(self, c: int):
        super().__init__()
        self.n1 = LayerNorm2d(c)
        self.c1 = nn.Conv2d(c, 2 * c, 1)
        self.dw = nn.Conv2d(2 * c, 2 * c, 3, padding=1, groups=2 * c)
        self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1))
        self.c2 = nn.Conv2d(c, c, 1)
        self.n2 = LayerNorm2d(c)
        self.c3 = nn.Conv2d(c, 2 * c, 1)
        self.c4 = nn.Conv2d(c, c, 1)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        a, b = self.dw(self.c1(self.n1(x))).chunk(2, 1)
        h = a * b
        h = self.c2(h * self.se(h))
        y = x + h * self.beta
        a, b = self.c3(self.n2(y)).chunk(2, 1)
        return y + self.c4(a * b) * self.gamma


class RVRepair(nn.Module):
    CIN = 9

    def __init__(self, ch=(64, 128, 256, 512), enc=(1, 2, 4), mid: int = 8, dec=(1, 1, 2)):
        super().__init__()
        self.inp = nn.Conv2d(self.CIN * 4, ch[0], 3, padding=1)  # after pixel-unshuffle x2
        self.enc = nn.ModuleList([nn.Sequential(*[Block(c) for _ in range(n)]) for c, n in zip(ch[:-1], enc)])
        self.down = nn.ModuleList([nn.Conv2d(ch[i], ch[i + 1], 2, stride=2) for i in range(len(ch) - 1)])
        self.mid = nn.Sequential(*[Block(ch[-1]) for _ in range(mid)])
        self.up = nn.ModuleList([nn.Sequential(nn.Conv2d(ch[i + 1], ch[i] * 4, 1), nn.PixelShuffle(2))
                                 for i in reversed(range(len(ch) - 1))])
        self.dec = nn.ModuleList([nn.Sequential(*[Block(c) for _ in range(n)]) for c, n in zip(reversed(ch[:-1]), dec)])
        self.out = nn.Sequential(nn.Conv2d(ch[0], 3 * 4, 3, padding=1), nn.PixelShuffle(2))
        nn.init.zeros_(self.out[0].weight)
        nn.init.zeros_(self.out[0].bias)

    @staticmethod
    def make_input(rgb, alpha, depth, prev=None, prev_valid=None):
        """rgb B3HW 0..1, alpha B1HW, depth B1HW metres (0 / inf = empty), prev B3HW, prev_valid B1HW."""
        d = torch.where(torch.isfinite(depth) & (depth > 0), depth, torch.full_like(depth, 300.0))
        logd = (torch.log(d.clamp(0.5, 300.0)) - 2.5) / 1.5
        if prev is None:
            prev, prev_valid = torch.zeros_like(rgb), torch.zeros_like(alpha)
        return torch.cat([rgb * 2 - 1, alpha * 2 - 1, logd, (prev * 2 - 1) * prev_valid, prev_valid], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x from make_input -> repaired RGB 0..1 (the render plus a learned correction)."""
        H, W = x.shape[-2:]
        ph, pw = (16 - H % 16) % 16, (16 - W % 16) % 16
        xp = F.pad(x, (0, pw, 0, ph), mode="replicate") if ph or pw else x
        h = self.inp(F.pixel_unshuffle(xp, 2))
        skips = []
        for e, d in zip(self.enc, self.down):
            h = e(h)
            skips.append(h)
            h = d(h)
        h = self.mid(h)
        for u, d, s in zip(self.up, self.dec, reversed(skips)):
            h = d(u(h) + s)
        y = (xp[:, :3] + 1) / 2 + self.out(h)
        return y[..., :H, :W]


class PatchDisc(nn.Module):
    """Patch discriminator with spectral norm: judges local realism (sharp, photo-like texture)."""

    def __init__(self, cin: int = 3, ch: int = 64):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(cin, ch, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(ch, ch * 2, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(ch * 2, ch * 4, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(ch * 4, ch * 8, 4, 1, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(ch * 8, 1, 4, 1, 1)),
        )

    def forward(self, x):
        return self.net(x * 2 - 1)


class DinoPerceptual(nn.Module):
    """Perceptual distance on frozen DINOv2-S features (Apache-2.0 weights), several layers."""

    def __init__(self, layers=(3, 6, 9, 12)):
        super().__init__()
        from transformers import AutoModel

        self.net = AutoModel.from_pretrained("facebook/dinov2-small").eval().requires_grad_(False)
        self.layers = layers
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1), persistent=False)

    def feats(self, x):
        hs = self.net(pixel_values=(x - self.mean) / self.std, output_hidden_states=True).hidden_states
        return [F.normalize(hs[i][:, 1:], dim=-1) for i in self.layers]

    def forward(self, pred, target):
        """Sides must be multiples of 14."""
        with torch.no_grad():
            ft = self.feats(target)
        return sum((a - b).abs().mean() for a, b in zip(self.feats(pred), ft)) / len(self.layers)


class RVRepairRefiner:
    """Runtime wrapper with the same call as the other repair passes: img H x W x 3 -> H x W x 3."""

    def __init__(self, device: torch.device, ckpt: str):
        import os

        self.dev = device
        self.net = RVRepair().to(device).eval()
        self.net.load_state_dict(torch.load(os.path.expanduser(ckpt), map_location=device))
        self.alpha = self.depth = None

    def set_aux(self, alpha: torch.Tensor, depth: torch.Tensor) -> None:
        """Coverage and depth of the map render for the next call (H x W each)."""
        self.alpha, self.depth = alpha, depth

    @torch.no_grad()
    def __call__(self, img: torch.Tensor, observed: torch.Tensor | None = None, feather: int = 9, ref=None) -> torch.Tensor:
        H, W = img.shape[:2]
        rgb = img.permute(2, 0, 1)[None].float().clamp(0, 1)
        a = self.alpha[None, None].float().clamp(0, 1) if self.alpha is not None else torch.ones(1, 1, H, W, device=img.device)
        d = self.depth[None, None].float() if self.depth is not None else torch.zeros(1, 1, H, W, device=img.device)
        d = torch.where(torch.isfinite(d), d, torch.zeros_like(d))
        d = F.interpolate(F.interpolate(d, scale_factor=0.25, mode="nearest"), size=(H, W), mode="nearest")  # as in training
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=img.is_cuda):
            out = self.net(RVRepair.make_input(rgb, a, d)).float().clamp(0, 1)[0].permute(1, 2, 0)
        if observed is None:
            return out
        m = observed[None, None].float()
        m = -F.max_pool2d(-m, feather, 1, feather // 2)
        m = F.avg_pool2d(m, feather, 1, feather // 2)[0, 0, ..., None]
        return img * m + out * (1 - m)
