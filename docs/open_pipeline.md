# The licence-clean pipeline

`configs/reality_view_pandaset.yaml` runs the whole system without any research-only or non-commercial part:

| Step | Part | Licence |
| --- | --- | --- |
| Input clips, 3D boxes | PandaSet | CC BY 4.0 (plus the PandaSet dataset terms) |
| Depth where the LiDAR has no return | Depth Anything V2 Small | Apache-2.0 |
| Final repair pass | RV-Fix: Wan 2.1 T2V 1.3B + our own LoRA | Apache-2.0 (base); the LoRA is ours |
| Feature loss while training RV-Fix | DINOv2 ViT-S | Apache-2.0 |

RV-Fix replaces NVIDIA Difix. It follows the same recipe on a clean base: the map render is encoded, treated as a
partly noisy latent (sigma 0.3), the transformer is called once, and the result is decoded. Only the LoRA
(rank 64, 87.5 M parameters) is trained. Nothing it was trained on comes from Argoverse 2 or from Difix outputs.

**The trained LoRA weights are not published yet.** Until they are, train them as below (about a day on a DGX
Spark, most of it pair generation).

## 1. Data and base model

- PandaSet: get it from [pandaset.org](https://pandaset.org) (or a mirror with the original layout) and unpack it so
  that each scene is `~/data/pandaset/<scene>/{camera,lidar,annotations,meta}`.
- Wan 2.1: `huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B-Diffusers --local-dir ~/data/models/wan21_t2v_1.3b`
  (or set `RV_WAN_BASE`). The text encoder is used once to cache one prompt embedding and can be deleted after.

## 2. Training pairs

Each pair is (map render, real photo) from a real camera's position. Three kinds, all made by `run_live.py`:

```bash
S=~/data/pandaset/019; C=front_camera; O=~/data/repair_pairs/train
# the camera is withheld from the map, then rendered: teaches filling what was never seen
python scripts/run_live.py --config configs/reality_view_pandaset_raw.yaml --log_path $S --headless \
  --hold_out $C --view_cam $C --pairs $O/019_$C --pairs_every 1 --pairs_from 8
# the camera is moved sideways, rendered, and the render is warped back: photo lines up exactly
python scripts/run_live.py --config configs/reality_view_pandaset_raw.yaml --log_path $S --headless \
  --pairs_shift 2 --view_cam $C --pairs $O/019_${C}_shift --pairs_every 1 --pairs_from 8
# the camera is raised 3 to 8 m and pitched down (the follow-camera viewpoint), then warped back
python scripts/run_live.py --config configs/reality_view_pandaset_raw.yaml --log_path $S --headless \
  --pairs_lift 8 --view_cam $C --pairs $O/019_${C}_lift --pairs_every 1 --pairs_from 8
```

Our set: 97 scenes with a withheld camera, the same 97 shifted, 40 raised, rotating through the cameras; six
scenes (122, 123, 124, 139, 149, 158) kept apart under `~/data/repair_pairs/val`.

## 3. Train

```bash
python scripts/train_rv_fix.py --pairs ~/data/repair_pairs/train --val ~/data/repair_pairs/val --name rvfix \
  --steps 6000 --batch 2 --w_keep 0.5 --w_lat 0.3 --w_pix 0.3 --w_perc 2.0 --w_gan 0.15 --gan_from 200
cp runs/*_rvfix/fix.pt ~/data/rvfix/fix.pt
```

The loss balance matters: weighting pixel accuracy high gives a steady but soft picture; the weights above
(feature and adversarial loss dominant) gave the sharp one. Training longer than this did not help.

## 4. Run

```bash
python scripts/run_live.py --config configs/reality_view_pandaset.yaml --log_path ~/data/pandaset/139 --headless
```

## Measured (10 Dec 2026)

Against Difix on four private test drives (not used for training), our model pops less from frame to frame on all
four and reaches about 90 % of Difix's sharpness on three and about 75 % on an overcast one. Still open: thin lane
markings far away, speckle in tree crowns, speed (3.9 s per frame at 1440x810), no previous-frame input.

## Not clean yet

- Moving objects still come from the dataset's 3D boxes (our own detector and tracker are not built).
- The camera-only path for Tesla footage uses non-commercial geometry models.
- The Argoverse 2 configs remain for comparison; they and their outputs are non-commercial.
