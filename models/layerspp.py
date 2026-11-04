from models import layers
import torch.nn as nn
import torch
import torch.nn.functional as F
import numpy as np

conv1x1 = layers.ddpm_conv1x1
conv3x3 = layers.ddpm_conv3x3
default_init = layers.default_init


def _safe_num_groups(channels: int, max_groups: int = 32) -> int:
  """
  Prevent GroupNorm from getting num_groups=0 when channels < 4.
  Heuristic: groups = min(channels//4, 32), but at least 1 and <= channels.
  """
  g = min(max(channels // 4, 1), max_groups)
  g = min(g, channels)
  return g


def naive_upsample_3d(x, factor=2):
  """
  Nearest-neighbor upsample for tensors shaped (B, C, D, H, W).
  This is a safe, explicit version (avoid axis-order bugs).
  """
  if factor == 1:
    return x
  B, C, D, H, W = x.shape
  x = x.reshape(B, C, D, 1, H, 1, W, 1)
  x = x.repeat(1, 1, 1, factor, 1, factor, 1, factor)
  return x.reshape(B, C, D * factor, H * factor, W * factor)


def naive_downsample_3d(x, factor=2):
  """
  Average downsample for tensors shaped (B, C, D, H, W).
  """
  if factor == 1:
    return x
  B, C, D, H, W = x.shape
  assert D % factor == 0 and H % factor == 0 and W % factor == 0, "Dims must be divisible by factor"
  x = x.reshape(B, C, D // factor, factor, H // factor, factor, W // factor, factor)
  return x.mean(dim=(3, 5, 7))


# -------------------------------------------------------------------
# Modules
# -------------------------------------------------------------------
class GaussianFourierProjection(nn.Module):
  """Gaussian Fourier embeddings for noise levels."""

  def __init__(self, embedding_size=256, scale=1.0):
    super().__init__()
    self.W = nn.Parameter(torch.randn(embedding_size) * scale, requires_grad=False)

  def forward(self, x):
    x_proj = x[:, None] * self.W[None, :] * 2 * np.pi
    return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)


class Combine(nn.Module):
  """Combine information from skip connections."""

  def __init__(self, dim1, dim2, method='cat'):
    super().__init__()
    self.Conv_0 = conv1x1(dim1, dim2)
    self.method = method

  def forward(self, x, y):
    h = self.Conv_0(x)
    if self.method == 'cat':
      return torch.cat([h, y], dim=1)
    elif self.method == 'sum':
      return h + y
    else:
      raise ValueError(f'Method {self.method} not recognized.')


class ResnetBlockBigGANpp(nn.Module):
  def __init__(self, act, in_ch, out_ch=None, temb_dim=None, up=False, down=False,
               dropout=0.1, fir=False, fir_kernel=(1, 3, 3, 1),
               skip_rescale=True, init_scale=0.):
    super().__init__()

    out_ch = out_ch if out_ch else in_ch

    # Safe GroupNorm
    self.GroupNorm_0 = nn.GroupNorm(
      num_groups=_safe_num_groups(in_ch),
      num_channels=in_ch,
      eps=1e-6
    )

    self.up = up
    self.down = down
    self.fir = fir
    self.fir_kernel = fir_kernel

    # Convs: conv3x3 now uses circular padding via layers.ddpm_conv3x3
    self.Conv_0 = conv3x3(in_ch, out_ch)

    if temb_dim is not None:
      self.Dense_0 = nn.Linear(temb_dim, out_ch)
      self.Dense_0.weight.data = default_init()(self.Dense_0.weight.shape)
      nn.init.zeros_(self.Dense_0.bias)

    self.GroupNorm_1 = nn.GroupNorm(
      num_groups=_safe_num_groups(out_ch),
      num_channels=out_ch,
      eps=1e-6
    )

    self.Dropout_0 = nn.Dropout(dropout)
    self.Conv_1 = conv3x3(out_ch, out_ch, init_scale=init_scale)

    if in_ch != out_ch or up or down:
      self.Conv_2 = conv1x1(in_ch, out_ch)

    self.skip_rescale = skip_rescale
    self.act = act
    self.in_ch = in_ch
    self.out_ch = out_ch

  def forward(self, x, temb=None):
    h = self.act(self.GroupNorm_0(x))

    if self.up:
      h = naive_upsample_3d(h, factor=2)
      x = naive_upsample_3d(x, factor=2)
    elif self.down:
      h = naive_downsample_3d(h, factor=2)
      x = naive_downsample_3d(x, factor=2)

    h = self.Conv_0(h)

    # Time embedding bias
    if temb is not None:
      h += self.Dense_0(self.act(temb))[:, :, None, None, None]

    h = self.act(self.GroupNorm_1(h))
    h = self.Dropout_0(h)
    h = self.Conv_1(h)

    if self.in_ch != self.out_ch or self.up or self.down:
      x = self.Conv_2(x)

    if not self.skip_rescale:
      return x + h
    else:
      return (x + h) / np.sqrt(2.)


class AttnBlock(nn.Module):
  """Self-attention layer for 3D inputs (B,C,D,H,W)."""
  def __init__(self, channels):
    super().__init__()
    self.GroupNorm_0 = nn.GroupNorm(
      num_groups=_safe_num_groups(channels),
      num_channels=channels,
      eps=1e-6
    )
    self.Conv_q = conv1x1(channels, channels)
    self.Conv_k = conv1x1(channels, channels)
    self.Conv_v = conv1x1(channels, channels)
    self.Conv_out = conv1x1(channels, channels, init_scale=0.)
    self.channels = channels

  def forward(self, x):
    h = self.GroupNorm_0(x)
    q = self.Conv_q(h)
    k = self.Conv_k(h)
    v = self.Conv_v(h)

    B, C, D, H, W = q.shape
    q = q.reshape(B, C, D * H * W)
    k = k.reshape(B, C, D * H * W)
    v = v.reshape(B, C, D * H * W)

    w_attn = torch.einsum('bci,bcj->bij', q, k) * (C ** (-0.5))
    w_attn = F.softmax(w_attn, dim=-1)

    h = torch.einsum('bij,bcj->bci', w_attn, v)
    h = h.reshape(B, C, D, H, W)
    h = self.Conv_out(h)

    return x + h
