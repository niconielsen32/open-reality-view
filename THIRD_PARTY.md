# Third-party models, data and libraries

This repository's own code is under the [PolyForm Noncommercial License 1.0.0](LICENSE). That licence covers our
code only. The code downloads pretrained weights and a dataset that keep their own terms, and several of them
allow research or non-commercial use only. **Taken together, this project is for research and non-commercial
use.** Nothing listed here is redistributed in this repository; everything is downloaded from its publisher.

Licences were read from each publisher's own page on 1 December 2026. Check them again before relying on them.

## Licence-clean pipeline (`configs/reality_view_pandaset.yaml`, see `docs/open_pipeline.md`)

| Item | Role | Licence | Commercial use | Source |
| --- | --- | --- | --- | --- |
| PandaSet | Input clips, 3D boxes, training pairs for RV-Fix | CC BY 4.0 plus the PandaSet dataset terms (attribution; no re-identification of people; no use of the licensors' names for publicity) | Yes | [pandaset.org](https://pandaset.org) |
| `depth-anything/Depth-Anything-V2-Small-hf` | Depth where the LiDAR has no return | Apache-2.0 | Yes | [model card](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) |
| `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | Base of RV-Fix, our repair model (VAE + transformer; our LoRA on top) | Apache-2.0 | Yes | [model card](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) |
| `facebook/dinov2-small` | Feature loss while training RV-Fix (not needed to run) | Apache-2.0 | Yes | [model card](https://huggingface.co/facebook/dinov2-small) |

Pictures and videos rendered from PandaSet scenes must credit PandaSet (Scale AI and Hesai), CC BY 4.0.

## Needed by the Argoverse 2 pipeline (`configs/reality_view_av2.yaml`)

| Item | Role | Licence | Commercial use | Source |
| --- | --- | --- | --- | --- |
| Argoverse 2 Sensor Dataset | Input clips | CC BY-NC-SA 4.0 (data); MIT (API code) | No | [terms](https://www.argoverse.org/about.html#terms-of-use) |
| `depth-anything/Depth-Anything-V2-Large-hf` | Depth where the LiDAR has no return | CC BY-NC 4.0 | No | [model card](https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf) |
| `nvidia/difix` | Final repair pass | NVIDIA License (research or evaluation only), plus the Stability AI Community License of its base model | No | [LICENSE.txt](https://huggingface.co/nvidia/difix/blob/main/LICENSE.txt) |

Argoverse 2 obligations that apply to anything made with this pipeline from its clips:

- Pictures and videos rendered from Argoverse 2 clips are adapted material. They must carry the attribution
  "© 2021 Argo AI, LLC", link to the CC BY-NC-SA 4.0 text, and be shared under the same licence.
- Non-commercial only. A monetised video containing such renders is not cleared by the terms.
- No attempt to re-identify people in the data.

The images under `docs/reference/` that show Argoverse 2 scenes are such adapted material: © 2021 Argo AI, LLC,
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

Difix is built on Stability AI's SD-Turbo. Its licence forbids using the model or its outputs to create or improve
a foundational generative model. Do not use Difix outputs as training targets for a new generator.

## Optional paths (experiments, not needed for the default pipeline)

| Item | Used by | Licence | Commercial use | Source |
| --- | --- | --- | --- | --- |
| `nvidia/difix_ref` | Own repair model experiments (`scripts/train_rv_fixer.py`) | Same as `nvidia/difix` | No | [LICENSE.txt](https://huggingface.co/nvidia/difix_ref/blob/main/LICENSE.txt) |
| `stabilityai/sd-turbo` | Masked fill experiment (`rv/generator/diffusion_refine.py`) | Stability AI Community License | Conditional (registration, revenue limit) | [LICENSE.md](https://huggingface.co/stabilityai/sd-turbo/blob/main/LICENSE.md) |
| `depth-anything/DA3NESTED-GIANT-LARGE` | Camera-only geometry on Tesla footage | CC BY-NC 4.0 | No | [model card](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE) |
| `apple/DepthPro-hf` | Depth comparison script | Apple Machine Learning Research Model License (the card is inconsistent; treat as research only) | No | [model card](https://huggingface.co/apple/DepthPro-hf) |
| `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf` / `-Base-hf` | Benchmark script | Not declared on the cards. Upstream: Small is Apache-2.0, Base is CC BY-NC 4.0 | Small: likely yes. Base: treat as no | [upstream note](https://github.com/DepthAnything/Depth-Anything-V2#license) |
| `facebook/map-anything-apache` | Camera-only geometry experiment | Apache-2.0 (the default `facebook/map-anything` is CC BY-NC 4.0) | Yes | [model card](https://huggingface.co/facebook/map-anything-apache) |
| `facebook/dinov2-small` | Own geometry net backbone | Apache-2.0 | Yes | [model card](https://huggingface.co/facebook/dinov2-small) |
| Tesla FSD drive clip `cfahlgren1/tesla-fsd-drive-5min` | Camera-only target (`docs/tesla.md`) | CC BY 4.0 as stated on the dataset card (not re-checked on 1 December 2026) | See the card | [dataset card](https://huggingface.co/datasets/cfahlgren1/tesla-fsd-drive-5min) |

## Python libraries

| Library | Licence |
| --- | --- |
| PyTorch, torchvision | BSD-style / Apache-2.0 (see the packages) |
| diffusers, transformers, peft, accelerate, huggingface_hub | Apache-2.0 |
| gsplat | Apache-2.0 |
| lpips | BSD-2-Clause |
| NumPy, SciPy, pandas, pyarrow, OpenCV, PyYAML | BSD / Apache-2.0 / MIT |
| av2 (Argoverse 2 API) | MIT |
| depth-anything-3, map-anything (code, optional) | Apache-2.0 (weights are licensed separately, see above) |
| pycolmap (optional) | BSD-3-Clause |
| tensorrt (optional speed-up of the repair pass) | Proprietary NVIDIA licence; install it yourself, it is not bundled |

Not used: Ultralytics YOLO (AGPL-3.0). An early benchmark script that imported it has been removed, because AGPL
terms cannot be combined with this repository's non-commercial licence.

## Toward a version built only on our own or permissive parts

| Restricted part today | Permissive replacement to evaluate |
| --- | --- |
| Depth Anything V2 Large (CC BY-NC) | Depth Anything V2 Small (Apache-2.0) or our own geometry net |
| Difix (research only) | Our own one-step generator, trained on real camera photos rather than on Difix outputs |
| Argoverse 2 (non-commercial) | Our own recordings, or footage with a permissive licence |
