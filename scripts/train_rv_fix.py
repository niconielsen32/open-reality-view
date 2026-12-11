#!/usr/bin/env python
"""Train RV-Fix: LoRA on Wan 2.1 1.3B (Apache-2.0) as a one-step repair model, on our PandaSet pairs.

  python scripts/train_rv_fix.py --pairs ~/data/repair_pairs/train --val ~/data/repair_pairs/val --name rvfix_v0
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_rv_repair as T  # noqa: E402  (pair dataset)
from rv.generator.rv_fix import RVFix  # noqa: E402
from rv.generator.rv_repair import DinoPerceptual, PatchDisc  # noqa: E402
from rv.runtime.run_dir import make_run_dir  # noqa: E402

T.CROP = 512  # multiple of 16 (VAE x8, patch x2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--name", default="rvfix")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--sigma", type=float, default=0.3)
    ap.add_argument("--w_lat", type=float, default=1.0)
    ap.add_argument("--w_pix", type=float, default=1.0)
    ap.add_argument("--w_perc", type=float, default=1.0)
    ap.add_argument("--agree", type=float, default=0.12)
    ap.add_argument("--w_out", type=float, default=0.03)
    ap.add_argument("--w_keep", type=float, default=0.0, help="outside the learning mask: stay at the render (no dark haze in the sky)")
    ap.add_argument("--w_gan", type=float, default=0.0)
    ap.add_argument("--gan_from", type=int, default=500)
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--duty", type=float, default=float(os.environ.get("RV_DUTY", 0.8)))
    ap.add_argument("--resume")
    ap.add_argument("--init", help="start from these LoRA weights (fix.pt) with a fresh optimiser and schedule")
    args = ap.parse_args()

    run = make_run_dir(args.name, vars(args))
    log = logging.getLogger("train")
    dev = torch.device("cuda")
    tr, va = T.Pairs(args.pairs, True), T.Pairs(args.val, False)
    log.info(f"train {len(tr)} pairs, val {len(va)} pairs")
    tl = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=6, drop_last=True, persistent_workers=True)
    M, P = RVFix(rank=args.rank, sigma=args.sigma).to(dev), DinoPerceptual().to(dev)
    M.net.train()
    params = M.trainable()
    log.info(f"trainable {sum(p.numel() for p in params) / 1e6:.1f} M params")
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    D = PatchDisc().to(dev)
    od = torch.optim.AdamW(D.parameters(), lr=2e-4, betas=(0.5, 0.99))
    step = 0
    if args.init:
        M.net.load_state_dict(torch.load(os.path.expanduser(args.init), map_location="cpu"), strict=False)
        log.info(f"initialised from {args.init}")
    if args.resume:
        s = torch.load(os.path.expanduser(args.resume), map_location="cpu")
        M.net.load_state_dict(s["lora"], strict=False); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"]); step = s["step"]
        log.info(f"resumed at step {step}")

    @torch.no_grad()
    def validate():
        M.net.eval()
        l1_in, l1_out, pc_in, pc_out, n, rows = 0.0, 0.0, 0.0, 0.0, 0, []
        idx = np.linspace(0, len(va) - 1, min(len(va), 32)).astype(int)
        for j, i in enumerate(idx):
            b = {k: v[None].to(dev) for k, v in va[int(i)].items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = M(b["render"]).float().clamp(0, 1)
                c = lambda v: v[..., 4:508, 8:1016]  # noqa: E731  (multiple of 14)
                pc_in += P(c(b["render"]), c(b["target"])).item(); pc_out += P(c(y), c(b["target"])).item()
            l1_in += (b["render"] - b["target"]).abs().mean().item(); l1_out += (y - b["target"]).abs().mean().item()
            n += 1
            if j % 5 == 0:
                rows.append(torch.cat([b["render"][0], y[0], b["target"][0]], 2))
        img = (torch.cat(rows, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)[..., ::-1]
        cv2.imwrite(str(run / f"val_{step:06d}.jpg"), cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA))
        M.net.train()
        return {"step": step, "l1_render": l1_in / n, "l1_ours": l1_out / n, "perc_render": pc_in / n, "perc_ours": pc_out / n}

    hist, t0 = [], time.time()
    while step < args.steps:
        for b in tl:
            if step >= args.steps:
                break
            ts = time.time()
            while T.hot() > 84:
                time.sleep(5)
            b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
            # learn only where the map covers the view and render and photo show the same thing (see train_rv_repair)
            cover = F.avg_pool2d(b["alpha"], 33, 1, 16) > 0.5
            agree = F.avg_pool2d((b["target"] - b["render"]).abs().mean(1, keepdim=True), 33, 1, 16) < args.agree
            agree = agree | (b["exact"].view(-1, 1, 1, 1) > 0.5)  # exact pairs: learn everything the map covers (fill holes in cars)
            w = (cover & agree).float().clamp(min=args.w_out)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    zr, zt = M.encode(b["render"]), M.encode(b["target"])
                z = M.fix_latent(zr)
                wl = F.avg_pool2d(w, 8)[:, :, None]
                lat = ((z.float() - zt.float()).abs() * wl).sum() / (wl.sum() * z.shape[1])
                # picture losses on a random 256 px window: decoding with gradients is the slow part of a step
                ly, lx = np.random.randint(0, T.CROP // 8 - 32 + 1, 2)
                y = M.decode(z[..., ly:ly + 32, lx:lx + 32]).float()
                tw, ww = b["target"][..., ly * 8:ly * 8 + 256, lx * 8:lx * 8 + 256], w[..., ly * 8:ly * 8 + 256, lx * 8:lx * 8 + 256]
                pix = (torch.sqrt((y - tw) ** 2 + 1e-6) * ww).sum() / (ww.sum() * 3)
                yc = y.clamp(0, 1) * ww + tw * (1 - ww)
                oy, ox = np.random.randint(0, 256 - 224 + 1, 2)
                perc = P(yc[..., oy:oy + 224, ox:ox + 224], tw[..., oy:oy + 224, ox:ox + 224])
                loss = args.w_lat * lat + args.w_pix * pix + args.w_perc * perc
                if args.w_keep > 0:
                    wk = 1 - (F.avg_pool2d(cover.float(), 8)[:, :, None] > 0.5).float()  # only where the map has nothing (sky, far)
                    loss = loss + args.w_keep * ((z.float() - zr.float()).abs() * wk).sum() / (wk.sum() * z.shape[1] + 1)
                gan = args.w_gan > 0 and step >= args.gan_from
                if gan:
                    loss = loss - args.w_gan * D(yc).float().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step()
            if args.w_gan > 0 and step >= args.gan_from - 200:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    d_loss = F.relu(1 - D(tw).float()).mean() + F.relu(1 + D(yc.detach()).float()).mean()
                od.zero_grad(set_to_none=True)
                d_loss.backward()
                od.step()
            step += 1
            if step % 50 == 0:
                log.info(f"step {step}/{args.steps} lat {lat.item():.4f} pix {pix.item():.4f} perc {perc.item():.4f}"
                         f" {(time.time() - t0) / 50:.2f}s/step {T.hot():.0f}C")
                t0 = time.time()
            if step % args.every == 0 or step == args.steps or step == 1:
                m = validate()
                hist.append(m)
                log.info(f"val {m}")
                (run / "metrics.json").write_text(json.dumps(hist, indent=2))
                torch.save({"lora": M.lora_state(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step}, run / "last.pt")
                torch.save(M.lora_state(), run / "fix.pt")
            if args.duty < 1:
                time.sleep((time.time() - ts) * (1 / args.duty - 1))
    log.info(f"done: {run}")


if __name__ == "__main__":
    main()
