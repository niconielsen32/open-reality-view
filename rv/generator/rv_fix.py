"""RV-Fix: our own one-step repair model on a permissively licensed generator (replaces the research-only Difix).

Base: Wan 2.1 T2V 1.3B (Apache-2.0): its 16-channel VAE and its transformer. Recipe as in Difix, on a clean base:
the render's own latent is treated as a partly noisy latent at a fixed noise level, one transformer call predicts
the velocity, and the clean latent is  z - sigma * v.  Only LoRA weights are trained (on PandaSet pairs, CC BY 4.0),
so real detail in the render stays where it is and the pretrained model supplies the photo look.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

BASE = os.environ.get("RV_WAN_BASE", "~/data/models/wan21_t2v_1.3b")  # Wan-AI/Wan2.1-T2V-1.3B-Diffusers
PROMPT = "a sharp, clean photo of a city street with cars, buildings and trees, daylight, realistic"
LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0", "ffn.net.0.proj", "ffn.net.2"]


def prompt_embedding(base: str = BASE, length: int = 64) -> torch.Tensor:
    """1 x length x 4096 text embedding of PROMPT; computed once with the text encoder and cached next to the model."""
    base = os.path.expanduser(base)
    f = os.path.join(base, "rv_prompt.pt")
    if os.path.exists(f):
        return torch.load(f, map_location="cpu")
    from transformers import AutoTokenizer, UMT5EncoderModel

    tok = AutoTokenizer.from_pretrained(base, subfolder="tokenizer")
    enc = UMT5EncoderModel.from_pretrained(base, subfolder="text_encoder", torch_dtype=torch.bfloat16).cuda().eval()
    t = tok([PROMPT], padding="max_length", max_length=length, truncation=True, return_tensors="pt")
    with torch.no_grad():
        e = enc(t.input_ids.cuda(), t.attention_mask.cuda()).last_hidden_state.float().cpu()
    e = e * t.attention_mask[..., None]  # zeros after the prompt, as in the Wan pipeline
    torch.save(e, f)
    return e


class RVFix(torch.nn.Module):
    def __init__(self, base: str = BASE, rank: int = 64, sigma: float = 0.3):
        super().__init__()
        from diffusers import AutoencoderKLWan, WanTransformer3DModel

        base = os.path.expanduser(base)
        self.sigma = sigma
        self.vae = AutoencoderKLWan.from_pretrained(base, subfolder="vae", torch_dtype=torch.float32).eval().requires_grad_(False)
        self.net = WanTransformer3DModel.from_pretrained(base, subfolder="transformer", torch_dtype=torch.float32).requires_grad_(False)
        if rank > 0:
            from peft import LoraConfig

            self.net.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian", target_modules=LORA_TARGETS))
        self.register_buffer("mean", torch.tensor(self.vae.config.latents_mean).view(1, -1, 1, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(self.vae.config.latents_std).view(1, -1, 1, 1, 1), persistent=False)
        self.register_buffer("text", prompt_embedding(base), persistent=False)

    def trainable(self):
        return [p for p in self.net.parameters() if p.requires_grad]

    def lora_state(self):
        return {k: v for k, v in self.net.state_dict().items() if "lora" in k}

    def load_lora(self, path: str):
        missing = self.net.load_state_dict(torch.load(os.path.expanduser(path), map_location="cpu"), strict=False)
        assert not missing.unexpected_keys, missing.unexpected_keys[:3]

    def encode(self, rgb: torch.Tensor) -> torch.Tensor:
        """B3HW 0..1 (sides multiples of 16) -> normalised latent B,16,1,H/8,W/8."""
        z = self.vae.encode((rgb * 2 - 1)[:, :, None].float()).latent_dist.mode()
        return (z - self.mean) / self.std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return (self.vae.decode((z * self.std + self.mean).float()).sample[:, :, 0] + 1) / 2

    def fix_latent(self, z: torch.Tensor) -> torch.Tensor:
        t = torch.full((z.shape[0],), self.sigma * 1000, device=z.device)
        v = self.net(hidden_states=z, timestep=t, encoder_hidden_states=self.text.expand(z.shape[0], -1, -1).to(z.dtype),
                     return_dict=False)[0]
        return z - self.sigma * v

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        return self.decode(self.fix_latent(self.encode(rgb)))


class RVFixRefiner:
    """Runtime wrapper with the same call as the other repair passes: img H x W x 3 -> H x W x 3."""

    def __init__(self, device: torch.device, ckpt: str, base: str = BASE):
        self.m = RVFix(base).to(device).eval()
        self.m.load_lora(ckpt)

    @torch.no_grad()
    def __call__(self, img: torch.Tensor, observed: torch.Tensor | None = None, feather: int = 9, ref=None) -> torch.Tensor:
        H, W = img.shape[:2]
        x = img.permute(2, 0, 1)[None].float().clamp(0, 1)
        ph, pw = (16 - H % 16) % 16, (16 - W % 16) % 16
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=img.is_cuda):
            out = self.m(x).float().clamp(0, 1)[0, :, :H, :W].permute(1, 2, 0)
        if observed is None:
            return out
        m = observed[None, None].float()
        m = -F.max_pool2d(-m, feather, 1, feather // 2)
        m = F.avg_pool2d(m, feather, 1, feather // 2)[0, 0, ..., None]
        return img * m + out * (1 - m)
