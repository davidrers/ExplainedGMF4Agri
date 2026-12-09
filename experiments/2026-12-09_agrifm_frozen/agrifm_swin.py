"""AgriFM's encoder, a Video Swin Transformer at Swin-B widths, vendored for this experiment.

Copied and trimmed from ``AgriFM/models/video_swin_transformer.py`` of https://github.com/flyakon/AgriFM at commit
13f476e2d5b6 (16 June 2026), licensed under the Apache License 2.0 (``LICENSE.AgriFM`` beside this file). That file
derives from the Video Swin Transformer (Liu et al., CVPR 2022), also Apache 2.0. AgriFM: Li, W., Liang, S.,
Chen, K., et al., arXiv 2505.21357.

Changes from the upstream file:

* the mmseg and mmengine registrations and the loader are removed; loading is in ``agrifm_arm.py``;
* ``timm.layers`` replaces the deprecated ``timm.models.layers``; gradient checkpointing, the 2D weight inflation
  and the unused patch embeddings (dynamic, spectral-isolate) are removed;
* the stem takes ``(B, C, T, H, W)``, the layout of the K-shot datamodule, instead of ``(B, T, C, H, W)``, and keeps
  its kernel as ``kernel`` rather than ``patch_size``, so TerraTorch does not try to pad the input by it;
* ``BasicLayer.forward`` returns the stage's output before its patch merging as well as after it, and
  ``AgriFMSwin3D.forward`` returns those four outputs, the last after the final LayerNorm: the standard Swin
  feature pyramid. The upstream forward returns the stem output and the merged outputs of the first three stages
  (``features_list``) and the normalised final output (``encoder_features``).

The attention, the window shifts, the masks, the patch merging with frame averaging and every parameter name are
unchanged, so the released checkpoint loads strictly.
"""

from __future__ import annotations

from functools import lru_cache, reduce
from operator import mul

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from timm.layers import DropPath, trunc_normal_

__all__ = ["AgriFMSwin3D", "PatchEmbed3D", "stage_frames"]


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


def window_partition(x, window_size):
    """``(B, D, H, W, C)`` to ``(B * num_windows, Wd * Wh * Ww, C)``."""
    B, D, H, W, C = x.shape
    x = x.view(B, D // window_size[0], window_size[0], H // window_size[1], window_size[1],
               W // window_size[2], window_size[2], C)
    return x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous().view(-1, reduce(mul, window_size), C)


def window_reverse(windows, window_size, B, D, H, W):
    """The inverse of :func:`window_partition`, back to ``(B, D, H, W, C)``."""
    x = windows.view(B, D // window_size[0], H // window_size[1], W // window_size[2], window_size[0],
                     window_size[1], window_size[2], -1)
    return x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(B, D, H, W, -1)


def get_window_size(x_size, window_size, shift_size=None):
    """A window no larger than the input along each axis, and no shift along an axis it covers whole."""
    use_window_size = list(window_size)
    use_shift_size = list(shift_size) if shift_size is not None else None
    for i in range(len(x_size)):
        if x_size[i] <= window_size[i]:
            use_window_size[i] = x_size[i]
            if shift_size is not None:
                use_shift_size[i] = 0
    if shift_size is None:
        return tuple(use_window_size)
    return tuple(use_window_size), tuple(use_shift_size)


class WindowAttention3D(nn.Module):
    """Window multi-head self-attention with a relative position bias over (time, height, width)."""

    def __init__(self, dim, window_size, num_heads, qkv_bias=False, qk_scale=None, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1) * (2 * window_size[2] - 1), num_heads))
        coords = torch.stack(torch.meshgrid(torch.arange(window_size[0]), torch.arange(window_size[1]),
                                            torch.arange(window_size[2]), indexing="ij"))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = (coords_flatten[:, :, None] - coords_flatten[:, None, :]).permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size[0] - 1
        relative_coords[:, :, 1] += window_size[1] - 1
        relative_coords[:, :, 2] += window_size[2] - 1
        relative_coords[:, :, 0] *= (2 * window_size[1] - 1) * (2 * window_size[2] - 1)
        relative_coords[:, :, 1] *= 2 * window_size[2] - 1
        self.register_buffer("relative_position_index", relative_coords.sum(-1))
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        bias = self.relative_position_bias_table[self.relative_position_index[:N, :N].reshape(-1)].reshape(N, N, -1)
        attn = attn + bias.permute(2, 0, 1).contiguous().unsqueeze(0)
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        attn = self.attn_drop(self.softmax(attn))
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj_drop(self.proj(x))


class SwinTransformerBlock3D(nn.Module):
    def __init__(self, dim, num_heads, window_size=(2, 7, 7), shift_size=(0, 0, 0), mlp_ratio=4.0, qkv_bias=True,
                 qk_scale=None, drop=0.0, attn_drop=0.0, drop_path=0.0, act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim, self.num_heads = dim, num_heads
        self.window_size, self.shift_size = window_size, shift_size
        for s, w in zip(shift_size, window_size):
            assert 0 <= s < w, "shift_size must in 0-window_size"
        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention3D(dim, window_size=window_size, num_heads=num_heads, qkv_bias=qkv_bias,
                                      qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)

    def forward_part1(self, x, mask_matrix):
        B, D, H, W, C = x.shape
        window_size, shift_size = get_window_size((D, H, W), self.window_size, self.shift_size)
        x = self.norm1(x)
        pad_d1 = (window_size[0] - D % window_size[0]) % window_size[0]
        pad_b = (window_size[1] - H % window_size[1]) % window_size[1]
        pad_r = (window_size[2] - W % window_size[2]) % window_size[2]
        x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b, 0, pad_d1))
        _, Dp, Hp, Wp, _ = x.shape
        if any(i > 0 for i in shift_size):
            shifted_x = torch.roll(x, shifts=(-shift_size[0], -shift_size[1], -shift_size[2]), dims=(1, 2, 3))
            attn_mask = mask_matrix
        else:
            shifted_x, attn_mask = x, None
        attn_windows = self.attn(window_partition(shifted_x, window_size), mask=attn_mask)
        attn_windows = attn_windows.view(-1, *(window_size + (C,)))
        shifted_x = window_reverse(attn_windows, window_size, B, Dp, Hp, Wp)
        if any(i > 0 for i in shift_size):
            x = torch.roll(shifted_x, shifts=(shift_size[0], shift_size[1], shift_size[2]), dims=(1, 2, 3))
        else:
            x = shifted_x
        if pad_d1 > 0 or pad_r > 0 or pad_b > 0:
            x = x[:, :D, :H, :W, :].contiguous()
        return x

    def forward(self, x, mask_matrix):
        x = x + self.drop_path(self.forward_part1(x, mask_matrix))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class PatchMerging(nn.Module):
    """2 x 2 spatial merging; with ``mean_frame_down``, frames are averaged in pairs (an odd count is zero-padded)."""

    def __init__(self, dim, norm_layer=nn.LayerNorm, downsample_step=(2, 2, 2), mean_frame_down=False):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)
        self.downsample_step = downsample_step
        self.mean_frame_down = mean_frame_down

    def forward(self, x):
        B, D, H, W, C = x.shape
        if (H % 2 == 1) or (W % 2 == 1):
            x = F.pad(x, (0, 0, 0, W % 2, 0, H % 2))
        D_step, H_step, W_step = self.downsample_step
        if D_step >= 2 and self.mean_frame_down and D % D_step != 0:
            x = F.pad(x, (0, 0, 0, 0, 0, 0, 0, D_step - D % D_step))
        h = 0 if H_step == 1 else 1
        w = 0 if W_step == 1 else 1
        x0 = x[:, ::D_step, 0::H_step, 0::W_step, :]
        x1 = x[:, ::D_step, h::H_step, 0::W_step, :]
        x2 = x[:, ::D_step, 0::H_step, w::W_step, :]
        x3 = x[:, ::D_step, h::H_step, w::W_step, :]
        if D_step >= 2 and self.mean_frame_down:
            for i in range(1, D_step):
                x0 = x0 + x[:, i::D_step, 0::H_step, 0::W_step, :]
                x1 = x1 + x[:, i::D_step, h::H_step, 0::W_step, :]
                x2 = x2 + x[:, i::D_step, 0::H_step, w::W_step, :]
                x3 = x3 + x[:, i::D_step, h::H_step, w::W_step, :]
            x0, x1, x2, x3 = x0 / D_step, x1 / D_step, x2 / D_step, x3 / D_step
        x = torch.cat([x0, x1, x2, x3], -1)
        return self.reduction(self.norm(x))


@lru_cache()
def compute_mask(D, H, W, window_size, shift_size, device):
    img_mask = torch.zeros((1, D, H, W, 1), device=device)
    cnt = 0
    for d in slice(-window_size[0]), slice(-window_size[0], -shift_size[0]), slice(-shift_size[0], None):
        for h in slice(-window_size[1]), slice(-window_size[1], -shift_size[1]), slice(-shift_size[1], None):
            for w in slice(-window_size[2]), slice(-window_size[2], -shift_size[2]), slice(-shift_size[2], None):
                img_mask[:, d, h, w, :] = cnt
                cnt += 1
    mask_windows = window_partition(img_mask, window_size).squeeze(-1)
    attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
    return attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))


class BasicLayer(nn.Module):
    """One Swin stage: its blocks, then its patch merging if it has one."""

    def __init__(self, dim, depth, num_heads, window_size=(1, 7, 7), mlp_ratio=4.0, qkv_bias=False, qk_scale=None,
                 drop=0.0, attn_drop=0.0, drop_path=0.0, norm_layer=nn.LayerNorm, downsample=None,
                 downsample_step=(2, 2, 2), mean_frame_down=False):
        super().__init__()
        self.window_size = window_size
        self.shift_size = tuple(i // 2 for i in window_size)
        self.depth = depth
        self.blocks = nn.ModuleList([
            SwinTransformerBlock3D(dim=dim, num_heads=num_heads, window_size=window_size,
                                   shift_size=(0, 0, 0) if (i % 2 == 0) else self.shift_size, mlp_ratio=mlp_ratio,
                                   qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop, attn_drop=attn_drop,
                                   drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                   norm_layer=norm_layer)
            for i in range(depth)])
        self.downsample = (downsample(dim=dim, norm_layer=norm_layer, downsample_step=downsample_step,
                                      mean_frame_down=mean_frame_down) if downsample is not None else None)

    def forward(self, x):
        """``(B, C, D, H, W)`` to the stage output before merging ``(B, D, H, W, C)`` and the merged ``(B, C', D', H',
        W')`` (the same tensor, channels first, for the last stage)."""
        B, C, D, H, W = x.shape
        window_size, shift_size = get_window_size((D, H, W), self.window_size, self.shift_size)
        x = rearrange(x, "b c d h w -> b d h w c")
        Dp = int(np.ceil(D / window_size[0])) * window_size[0]
        Hp = int(np.ceil(H / window_size[1])) * window_size[1]
        Wp = int(np.ceil(W / window_size[2])) * window_size[2]
        attn_mask = compute_mask(Dp, Hp, Wp, window_size, shift_size, x.device)
        for blk in self.blocks:
            x = blk(x, attn_mask)
        pre = x.view(B, D, H, W, -1)
        post = self.downsample(pre) if self.downsample is not None else pre
        return pre, rearrange(post, "b d h w c -> b c d h w")


class PatchEmbed3D(nn.Module):
    """The stem: a 3D convolution with stride equal to its kernel over (time, height, width)."""

    def __init__(self, kernel=(4, 4, 4), in_chans=10, embed_dim=128):
        super().__init__()
        self.kernel = tuple(kernel)
        self.in_chans, self.embed_dim = in_chans, embed_dim
        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=self.kernel, stride=self.kernel)

    def forward(self, x):
        """``(B, C, T, H, W)``, zero-padded at the end of each axis to a multiple of the kernel, as upstream."""
        _, _, D, H, W = x.shape
        kd, kh, kw = self.kernel
        x = F.pad(x, (0, (kw - W % kw) % kw, 0, (kh - H % kh) % kh, 0, (kd - D % kd) % kd))
        return self.proj(x)


def stage_frames(n_frames: int, kernel_t: int = 4, n_stages: int = 4) -> list[int]:
    """Temporal tokens per stage: the stem divides the frames by its kernel, each merging halves them (rounding
    up, as the zero padding of an odd count does)."""
    t = -(-n_frames // kernel_t)
    out = [t]
    for _ in range(n_stages - 1):
        t = -(-t // 2)
        out.append(t)
    return out


class AgriFMSwin3D(nn.Module):
    """The shared AgriFM backbone (the checkpoint's ``backbone.*``), Swin-B widths and AgriFM's window and merging."""

    def __init__(self, embed_dim=128, depths=(2, 2, 18, 2), num_heads=(4, 8, 16, 32), window_size=(8, 7, 7),
                 mlp_ratio=4.0, qkv_bias=True, qk_scale=None, drop_rate=0.0, attn_drop_rate=0.0,
                 drop_path_rate=0.0, norm_layer=nn.LayerNorm, downsample_steps=((2, 2, 2),) * 4,
                 mean_frame_down=True):
        super().__init__()
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.window_size = window_size
        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.layers = nn.ModuleList()
        for i in range(self.num_layers):
            self.layers.append(BasicLayer(
                dim=int(embed_dim * 2 ** i), depth=depths[i], num_heads=num_heads[i], window_size=window_size,
                mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i]):sum(depths[:i + 1])], norm_layer=norm_layer,
                downsample=PatchMerging if i < self.num_layers - 1 else None, downsample_step=downsample_steps[i],
                mean_frame_down=mean_frame_down))
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.dims = [int(embed_dim * 2 ** i) for i in range(self.num_layers)]
        self.norm = nn.LayerNorm(self.num_features)

    def forward(self, x):
        """Stem output ``(B, C, T, H, W)`` to the four stage outputs before merging, each ``(B, C x T_i, H_i, W_i)``
        with its temporal tokens stacked on channels, as AgriFM's ``feature_fusion='cat'`` does."""
        x = self.pos_drop(x)
        feats = []
        for i, layer in enumerate(self.layers):
            pre, x = layer(x.contiguous())
            if i == self.num_layers - 1:
                pre = self.norm(pre)
            B, D, H, W, C = pre.shape
            feats.append(pre.permute(0, 4, 1, 2, 3).reshape(B, C * D, H, W))
        return feats
