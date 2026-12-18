"""MGL-DINOv2: Multi-Granularity Local-Global fusion on a LoRA-tuned DINOv2.

Three progressively richer configurations share this file:

    E1  DINOv2 (frozen) + LoRA(qkv, proj) + Linear([CLS])            + CE
    E2  DINOv2 (frozen) + LoRA(qkv, proj) + MGL head                 + CE
    E3  DINOv2 (frozen) + LoRA(qkv, proj) + MGL head                 + Logit-Adjusted CE

Design notes
------------
* LoRA is hand-written (no peft) so the module tree stays explicit and the
  checkpoint can be reloaded with ``strict=True``.
* The backbone is never given ``requires_grad=True``; only LoRA factors and the
  head are trainable. This keeps trainable params ~1.5% of the ViT.
* ``forward`` always returns *raw* logits. The logit-adjustment prior is added
  inside the loss only, so validation / test / ensembles all see clean logits.

Importing this module must stay sklearn-free: it is imported by the training
process on Windows, where a second sklearn import in a worker can exhaust the
paging file.
"""
import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

DINOV2_TIMM = "vit_base_patch14_dinov2.lvd142m"
EMBED_DIM = 768
N_LAST_BLOCKS = 4


# --------------------------------------------------------------------------- #
# LoRA
# --------------------------------------------------------------------------- #
class LoRALinear(nn.Module):
    """Frozen ``nn.Linear`` + low-rank update ``B @ A @ x`` scaled by alpha/r."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.1):
        super().__init__()
        if r <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False

        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        in_features, out_features = base.in_features, base.out_features
        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        # (..., in) -> (..., r) -> (..., out)
        delta = self.lora_dropout(x) @ self.lora_A.t() @ self.lora_B.t()
        return out + delta * self.scaling

    def extra_repr(self) -> str:
        return f"r={self.r}, alpha={self.alpha}, scaling={self.scaling:g}"


def inject_lora(backbone: nn.Module, r: int = 8, alpha: int = 16, dropout: float = 0.1) -> int:
    """Replace ``attn.qkv`` and ``attn.proj`` in every block. Returns count."""
    n_replaced = 0
    for blk in backbone.blocks:
        attn = blk.attn
        attn.qkv = LoRALinear(attn.qkv, r=r, alpha=alpha, dropout=dropout)
        attn.proj = LoRALinear(attn.proj, r=r, alpha=alpha, dropout=dropout)
        n_replaced += 2
    return n_replaced


# --------------------------------------------------------------------------- #
# MGL head
# --------------------------------------------------------------------------- #
class GatedAttentionPool(nn.Module):
    """``w = softmax(W2 (tanh(W1 P) * sigmoid(Wg P)))`` over the token axis."""

    def __init__(self, dim: int, hidden: int = None, dropout: float = 0.0):
        super().__init__()
        hidden = hidden or dim // 2
        self.proj = nn.Linear(dim, hidden)
        self.gate = nn.Linear(dim, hidden)
        self.score = nn.Linear(hidden, 1)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, tokens: torch.Tensor, return_weights: bool = False):
        a = torch.tanh(self.proj(tokens))
        g = torch.sigmoid(self.gate(tokens))
        s = self.score(self.drop(a * g)).squeeze(-1)          # (B, N)
        w = torch.softmax(s, dim=1)
        pooled = (w.unsqueeze(-1) * tokens).sum(dim=1)        # (B, D)
        return (pooled, w) if return_weights else pooled


class MGLHead(nn.Module):
    """Multi-granularity head over the last ``n_last`` block outputs.

    1. LayerNorm each of the last 4 block outputs, fuse with learnable
       softmax-normalised scalar weights.
    2. Split the fused sequence into the global ``[CLS]`` token and the
       spatial patch tokens.
    3. Gated attention pooling over patches -> ``F_local`` (fine texture).
    4. ``LayerNorm -> Dropout(0.3) -> Linear(2D, C)`` on ``[CLS] ; F_local``.
    """

    def __init__(self, dim: int = EMBED_DIM, num_classes: int = 7,
                 n_last: int = N_LAST_BLOCKS, dropout: float = 0.3,
                 pool_hidden: int = None):
        super().__init__()
        self.n_last = n_last
        self.block_w = nn.Parameter(torch.zeros(n_last))     # softmax -> uniform init
        self.pool = GatedAttentionPool(dim, hidden=pool_hidden)
        self.norm = nn.LayerNorm(dim * 2)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(dim * 2, num_classes)

    def fuse(self, block_feats):
        w = torch.softmax(self.block_w, dim=0)
        fused = 0.0
        for wi, f in zip(w, block_feats):
            fused = fused + wi * f
        return fused

    def embed(self, block_feats, return_weights: bool = False):
        """Attention-pooled 1536-d representation *before* the classifier.

        Added for stage-4 figures (t-SNE / attention maps); ``forward`` semantics
        are unchanged.
        """
        fused = self.fuse(block_feats)                       # (B, 1+N, D)
        cls = fused[:, 0]
        patches = fused[:, 1:]
        if return_weights:
            f_local, w = self.pool(patches, return_weights=True)
        else:
            f_local, w = self.pool(patches), None
        z = torch.cat([cls, f_local], dim=-1)                # (B, 2D) = 1536
        return self.norm(z), w

    def forward(self, block_feats, return_weights: bool = False):
        fused = self.fuse(block_feats)                       # (B, 1+N, D)
        cls = fused[:, 0]                                    # (B, D) global
        patches = fused[:, 1:]                               # (B, N, D) local
        if return_weights:
            f_local, w = self.pool(patches, return_weights=True)
        else:
            f_local = self.pool(patches)
        z = torch.cat([cls, f_local], dim=-1)                # (B, 2D) = 1536
        return self.fc(self.drop(self.norm(z))), w if return_weights else None


# --------------------------------------------------------------------------- #
# Full model
# --------------------------------------------------------------------------- #
class MGLDINOv2(nn.Module):
    """DINOv2 backbone (frozen + LoRA) with either a linear or an MGL head."""

    def __init__(self, num_classes: int = 7, use_mgl: bool = True, pretrained: bool = True,
                 lora_r: int = 8, lora_alpha: int = 16, lora_dropout: float = 0.1,
                 n_last: int = N_LAST_BLOCKS, head_dropout: float = 0.3,
                 lora_blocks: str = "all"):
        super().__init__()
        self.timm_name = DINOV2_TIMM
        self.use_mgl = use_mgl
        self.n_last = n_last

        self.backbone = timm.create_model(
            DINOV2_TIMM, pretrained=pretrained, num_classes=0, dynamic_img_size=True
        )
        for p in self.backbone.parameters():
            p.requires_grad = False

        if lora_blocks == "all":
            self.n_lora_layers = inject_lora(
                self.backbone, r=lora_r, alpha=lora_alpha, dropout=lora_dropout
            )
        else:
            raise ValueError(f"unsupported lora_blocks={lora_blocks!r}")

        dim = self.backbone.embed_dim
        self.head = (
            MGLHead(dim, num_classes, n_last=n_last, dropout=head_dropout)
            if use_mgl
            else nn.Linear(dim, num_classes)
        )

    # -- feature extraction -------------------------------------------------- #
    def forward_backbone(self, x: torch.Tensor):
        """Return the LayerNorm-ed outputs of the last ``n_last`` blocks."""
        vit = self.backbone
        t = vit.patch_embed(x)                 # (B, H, W, D)
        t = vit.patch_drop(vit._pos_embed(t))  # (B, 1+N, D)
        t = vit.norm_pre(t)

        n_blocks = len(vit.blocks)
        start = n_blocks - self.n_last
        feats = []
        for i, blk in enumerate(vit.blocks):
            t = blk(t)
            if i >= start:
                feats.append(vit.norm(t))
        return feats

    def forward(self, x: torch.Tensor, return_weights: bool = False):
        feats = self.forward_backbone(x)
        if self.use_mgl:
            logits, w = self.head(feats, return_weights=return_weights)
            return (logits, w) if return_weights else logits
        return self.head(feats[-1][:, 0])

    def forward_embed(self, x: torch.Tensor, return_weights: bool = False):
        """1536-d attention-pooled embedding (stage-4 t-SNE / interpretability)."""
        feats = self.forward_backbone(x)
        if self.use_mgl:
            z, w = self.head.embed(feats, return_weights=return_weights)
            return (z, w) if return_weights else z
        return self.head.fc(feats[-1][:, 0]) if hasattr(self.head, "fc") else feats[-1][:, 0]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def count_params(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def param_groups(model: MGLDINOv2, lora_lr: float, head_lr: float, weight_decay: float):
    """Separate LoRA / head learning rates, as required by the ablation spec."""
    lora_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (lora_params if "lora_" in name else head_params).append(p)
    return [
        {"params": lora_params, "lr": lora_lr, "weight_decay": weight_decay, "name": "lora"},
        {"params": head_params, "lr": head_lr, "weight_decay": weight_decay, "name": "head"},
    ]


class LogitAdjustedCE(nn.Module):
    """CE(logits + tau * log(prior), y) with optional label smoothing.

    The prior term is applied to the *loss only*: ``model.forward`` stays clean,
    so inference uses unadjusted logits exactly as the protocol requires.
    """

    def __init__(self, class_counts, tau: float = 0.5, label_smoothing: float = 0.05,
                 eps: float = 1e-12):
        super().__init__()
        counts = torch.as_tensor(class_counts, dtype=torch.float32)
        prior = counts / counts.sum()
        delta = tau * torch.log(prior + eps)
        self.register_buffer("delta", delta)
        self.tau = tau
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(
            logits + self.delta.to(logits.dtype),
            target,
            label_smoothing=self.label_smoothing,
        )


if __name__ == "__main__":
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for use_mgl in (False, True):
        m = MGLDINOv2(num_classes=7, use_mgl=use_mgl, pretrained=False).to(dev)
        total, trainable = count_params(m)
        x = torch.randn(2, 3, 224, 224, device=dev)
        with torch.amp.autocast("cuda", enabled=dev.type == "cuda"):
            out = m(x)
        print(
            f"use_mgl={use_mgl!s:5s} logits={tuple(out.shape)} "
            f"total={total/1e6:.2f}M trainable={trainable/1e6:.3f}M "
            f"({100*trainable/total:.2f}%)"
        )
        if use_mgl:
            with torch.no_grad():
                _, w = m(x, return_weights=True)
            print(f"  attention weights: {tuple(w.shape)} sum={w.sum(1)[0].item():.4f}")

    crit = LogitAdjustedCE([969, 414, 526, 969, 308, 1071, 1162])
    print("delta =", crit.delta.numpy().round(4))
