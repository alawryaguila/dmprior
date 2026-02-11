import numpy as np
import torch

from ..utils import persistence
import torch.nn.functional as F
import math
import gc
#----------------------------------------------------------------------------
# Unified routine for initializing weights and biases.

def weight_init(shape, mode, fan_in, fan_out):
    if mode == 'xavier_uniform': return np.sqrt(6 / (fan_in + fan_out)) * (torch.rand(*shape) * 2 - 1)
    if mode == 'xavier_normal':  return np.sqrt(2 / (fan_in + fan_out)) * torch.randn(*shape)
    if mode == 'kaiming_uniform': return np.sqrt(3 / fan_in) * (torch.rand(*shape) * 2 - 1)
    if mode == 'kaiming_normal':  return np.sqrt(1 / fan_in) * torch.randn(*shape)
    raise ValueError(f'Invalid init mode "{mode}"')

#----------------------------------------------------------------------------
# Fully-connected layer.

@persistence.persistent_class
class Linear(torch.nn.Module):
    def __init__(self, in_features, out_features, bias=True, init_mode='kaiming_normal', init_weight=1, init_bias=0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        init_kwargs = dict(mode=init_mode, fan_in=in_features, fan_out=out_features)
        self.weight = torch.nn.Parameter(weight_init([out_features, in_features], **init_kwargs) * init_weight)
        self.bias = torch.nn.Parameter(weight_init([out_features], **init_kwargs) * init_bias) if bias else None

    def forward(self, x):
        x = x @ self.weight.to(x.dtype).t()
        if self.bias is not None:
            x = x.add_(self.bias.to(x.dtype))
        return x

#----------------------------------------------------------------------------
# Convolutional layer with optional up/downsampling.

@persistence.persistent_class
class Convnd(torch.nn.Module):
    def __init__(self,
        dim,  # 2 or 3
        in_channels, out_channels, kernel, bias=True, up=False, down=False,
        resample_filter=[1, 1], fused_resample=False, init_mode='kaiming_normal', init_weight=1, init_bias=0,
    ):
        assert dim in [2, 3], "Only 2D or 3D convolutions are supported"
        assert not (up and down)
        super().__init__()
        self.dim = dim
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.up = up
        self.down = down
        self.fused_resample = fused_resample

        init_kwargs = dict(mode=init_mode,
                           fan_in=in_channels * kernel**dim,
                           fan_out=out_channels * kernel**dim)

        shape = [out_channels, in_channels] + [kernel] * dim
        self.weight = torch.nn.Parameter(weight_init(shape, **init_kwargs) * init_weight) if kernel else None
        self.bias = torch.nn.Parameter(weight_init([out_channels], **init_kwargs) * init_bias) if kernel and bias else None

        #f = torch.as_tensor(resample_filter, dtype=torch.float32)
        f = torch.as_tensor(resample_filter, dtype=self.weight.dtype)
        # If filter length matches expected dimension, skip expansion
        expected_len = len(resample_filter) ** dim
        if len(f) != expected_len:
            #base_f = torch.as_tensor(resample_filter, dtype=torch.float32).view(-1)
            base_f = torch.as_tensor(resample_filter, dtype=self.weight.dtype).view(-1)
            for _ in range(dim - 1):
                f = torch.ger(f.view(-1), base_f).flatten()

        numel = f.numel()
        side = round(numel ** (1 / dim))

        if side ** dim != numel:
            raise ValueError(f"Cannot reshape resample filter of length {numel} into {dim}D kernel")

        f = f.view([1, 1] + [side] * dim)
        f /= f.sum()
        self.register_buffer('resample_filter', f if up or down else None)

    def forward(self, x):
        conv = getattr(torch.nn.functional, f'conv{self.dim}d')
        conv_transpose = getattr(torch.nn.functional, f'conv_transpose{self.dim}d')

        w = self.weight.to(x.dtype) if self.weight is not None else None
        b = self.bias.to(x.dtype) if self.bias is not None else None
        f = self.resample_filter.to(x.dtype) if self.resample_filter is not None else None

        w_pad = w.shape[-1] // 2 if w is not None else 0
        f_pad = (f.shape[-1] - 1) // 2 if f is not None else 0

        if self.fused_resample and self.up and w is not None:
            x = conv_transpose(x, f.mul(2 ** self.dim).tile([self.in_channels, 1] + [1] * self.dim),
                               groups=self.in_channels, stride=2, padding=max(f_pad - w_pad, 0))
            x = conv(x, w, padding=max(w_pad - f_pad, 0))
        elif self.fused_resample and self.down and w is not None:
            x = conv(x, w, padding=w_pad + f_pad)
            x = conv(x, f.tile([self.out_channels, 1] + [1] * self.dim),
                     groups=self.out_channels, stride=2)
        else:
            if self.up:
                x = conv_transpose(x, f.mul(2 ** self.dim).tile([self.in_channels, 1] + [1] * self.dim),
                                   groups=self.in_channels, stride=2, padding=f_pad)
            if self.down:
                x = conv(x, f.tile([self.in_channels, 1] + [1] * self.dim),
                         groups=self.in_channels, stride=2, padding=f_pad)
            if w is not None:
                x = conv(x, w, padding=w_pad)
        if b is not None:
            shape = [1, -1] + [1] * self.dim
            x = x.add_(b.view(*shape))
        return x

#----------------------------------------------------------------------------
# Group normalization.

@persistence.persistent_class
class GroupNorm(torch.nn.Module):
    def __init__(self, num_channels, num_groups=32, min_channels_per_group=4, eps=1e-5):
        super().__init__()
        self.num_groups = min(num_groups, num_channels // min_channels_per_group)
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(num_channels))
        self.bias = torch.nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        x = torch.nn.functional.group_norm(x, num_groups=self.num_groups, weight=self.weight.to(x.dtype), bias=self.bias.to(x.dtype), eps=self.eps)
        return x


#----------------------------------------------------------------------------
# Unified U-Net block with optional up/downsampling and self-attention.
# Represents the union of all features employed by the DDPM++, NCSN++, and
# ADM architectures.

@persistence.persistent_class
class UNetBlock(torch.nn.Module):
    def __init__(self,
        in_channels, out_channels, emb_channels, up=False, down=False, attention=False,
        num_heads=None, channels_per_head=64, dropout=0, skip_scale=1, eps=1e-5,
        resample_filter=[1,1], resample_proj=False, adaptive_scale=True, dim=2,
        init=dict(), init_zero=dict(init_weight=0), init_attn=None,
    ):
        super().__init__()
        assert dim in [2, 3], f"Unsupported dim: {dim}"
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.emb_channels = emb_channels
        self.num_heads = 0 if not attention else num_heads if num_heads is not None else out_channels // channels_per_head
        self.dropout = dropout
        self.skip_scale = skip_scale
        self.adaptive_scale = adaptive_scale
        self.dim = dim

        # Safe GroupNorm: pick min(32, num_channels) to avoid errors
        def group_norm(c, eps): return torch.nn.GroupNorm(num_groups=min(32, c), num_channels=c, eps=eps)

        self.norm0 = group_norm(in_channels, eps)
        self.conv0 = Convnd(dim, in_channels, out_channels, kernel=3, up=up, down=down,
                            resample_filter=resample_filter, **init)
        self.affine = Linear(emb_channels, out_channels * (2 if adaptive_scale else 1), **init)
        self.norm1 = group_norm(out_channels, eps)
        self.conv1 = Convnd(dim, out_channels, out_channels, kernel=3, **init_zero)

        self.skip = None
        if out_channels != in_channels or up or down:
            kernel = 1 if resample_proj or out_channels != in_channels else 0
            self.skip = Convnd(dim, in_channels, out_channels, kernel=kernel, up=up, down=down,
                               resample_filter=resample_filter, **init)

        if self.num_heads:
            self.norm2 = group_norm(out_channels, eps)
            self.qkv = Convnd(dim, out_channels, out_channels * 3, kernel=1,
                              **(init_attn if init_attn is not None else init))
            self.proj = Convnd(dim, out_channels, out_channels, kernel=1, **init_zero)

    def forward(self, x, emb):
        orig = x

        if torch.isnan(x).any():
            raise RuntimeError("[UNetBlock] NaN at input")

        if not torch.isfinite(x).all():
            print("[DEBUG] NaN in input to conv0")
            print(f"min={x.min().item()}, max={x.max().item()}, mean={x.mean().item()}")

        x = self.conv0(F.silu(self.norm0(x)))
        if not torch.isfinite(x).all():
            print("[DEBUG] NaN in output of conv0")
            print(f"conv0.weight: min={self.conv0.weight.data.min().item()}, max={self.conv0.weight.data.max().item()}")
            print(f"conv0.bias: min={self.conv0.bias.data.min().item()}, max={self.conv0.bias.data.max().item()}")
            raise RuntimeError("[UNetBlock] NaN after conv0")
        if torch.isnan(x).any():
            raise RuntimeError("[UNetBlock] NaN after conv0")

        emb_shape = [x.shape[0], -1] + [1] * self.dim
        params = self.affine(emb).reshape(*emb_shape).to(x.dtype)
        if torch.isnan(params).any():
            raise RuntimeError("[UNetBlock] NaN in affine(emb)")
        
        if self.adaptive_scale:
            scale, shift = params.chunk(2, dim=1)
            if torch.isnan(scale).any() or torch.isnan(shift).any():
                raise RuntimeError("[UNetBlock] NaN in scale/shift")
            x = F.silu(torch.addcmul(shift, self.norm1(x), scale + 1))
        else:
            x = F.silu(self.norm1(x.add_(params)))

        if torch.isnan(x).any():
            raise RuntimeError("[UNetBlock] NaN before conv1")

        x = self.conv1(F.dropout(x, p=self.dropout, training=self.training))
        if torch.isnan(x).any():
            raise RuntimeError("[UNetBlock] NaN after conv1")

        skip_out = self.skip(orig) if self.skip is not None else orig
        if torch.isnan(skip_out).any():
            raise RuntimeError("[UNetBlock] NaN in skip connection")
        x = x.add_(skip_out)

        if torch.isnan(x).any():
            raise RuntimeError("[UNetBlock] NaN after skip")

        x = x * self.skip_scale

        if self.num_heads:
            B, C, *spatial = x.shape
            H = self.num_heads
            normed = self.norm2(x)
            qkv = self.qkv(normed)

            if torch.isnan(qkv).any():
                raise RuntimeError("[UNetBlock] NaN in qkv")

            qkv = qkv.reshape(B, 3, H, C // H, *spatial)
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

            q = q.flatten(start_dim=3).transpose(2, 3)
            k = k.flatten(start_dim=3).transpose(2, 3)
            v = v.flatten(start_dim=3).transpose(2, 3)

            try:
                a = F.scaled_dot_product_attention(q, k, v)
            except RuntimeError:
                attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.size(-1)), dim=-1)
                a = torch.matmul(attn, v)

            a = a.transpose(2, 3).reshape(B, H * (C // H), *spatial)
            proj = self.proj(a)

            if torch.isnan(proj).any():
                raise RuntimeError("[UNetBlock] NaN in attention proj")

            x = proj.add_(x)
            if torch.isnan(x).any():
                raise RuntimeError("[UNetBlock] NaN after attention add")

            x = x * self.skip_scale

        if torch.isnan(x).any():
            raise RuntimeError("[UNetBlock] NaN at UNetBlock output")

        return x



#----------------------------------------------------------------------------
# Timestep embedding used in the DDPM++ and ADM architectures.

@persistence.persistent_class
class PositionalEmbedding(torch.nn.Module):
    def __init__(self, num_channels, max_positions=10000, endpoint=False):
        super().__init__()
        self.num_channels = num_channels
        self.max_positions = max_positions
        self.endpoint = endpoint

    def forward(self, x):
        freqs = torch.arange(start=0, end=self.num_channels//2, dtype=torch.float32, device=x.device)
       # freqs = torch.arange(start=0, end=self.num_channels//2, dtype=x.dtype, device=x.device)
        freqs = freqs / (self.num_channels // 2 - (1 if self.endpoint else 0))
        freqs = (1 / self.max_positions) ** freqs
        x = x.ger(freqs.to(x.dtype))
        x = torch.cat([x.cos(), x.sin()], dim=1)
        return x

#----------------------------------------------------------------------------
# Timestep embedding used in the NCSN++ architecture.

@persistence.persistent_class
class FourierEmbedding(torch.nn.Module):
    def __init__(self, num_channels, scale=16):
        super().__init__()
        self.register_buffer('freqs', torch.randn(num_channels // 2) * scale)

    def forward(self, x):
        x = x.ger((2 * np.pi * self.freqs).to(x.dtype))
        x = torch.cat([x.cos(), x.sin()], dim=1)
        return x