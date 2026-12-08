"""Shared residual U-block decoders."""
import math
import torch
from torch import nn
from torch.nn import functional as F

def resize(x,size):
    return F.interpolate(x,size=(size,size) if isinstance(size,int) else size,mode='bilinear',align_corners=False)

class ConvGN(nn.Sequential):
    def __init__(self, incoming, outgoing, dilation=1):
        super().__init__(nn.Conv2d(incoming, outgoing, 3, padding=dilation,
                                  dilation=dilation, bias=False),
                         nn.GroupNorm(math.gcd(8, outgoing), outgoing),
                         nn.SiLU(inplace=False))


class RSU(nn.Module):
    def __init__(self, incoming, mid, outgoing, depth=4, flat=False):
        super().__init__()
        self.flat = flat
        self.stem = ConvGN(incoming, outgoing)
        count = 3 if flat else depth - 1
        self.encoder = nn.ModuleList(
            ConvGN(outgoing if i == 0 else mid, mid, 2 ** i if flat else 1)
            for i in range(count))
        self.bottom = ConvGN(mid, mid, 8 if flat else 2)
        self.decoder = nn.ModuleList(
            ConvGN(2 * mid, outgoing if i == 0 else mid, 2 ** i if flat else 1)
            for i in reversed(range(count)))

    def forward(self, x):
        stem = self.stem(x)
        value, skips = stem, []
        for i, layer in enumerate(self.encoder):
            if i and not self.flat:
                value = F.max_pool2d(value, 2, 2, ceil_mode=True)
            value = layer(value)
            skips.append(value)
        value = self.bottom(value)
        for layer, skip in zip(self.decoder, reversed(skips)):
            value = layer(torch.cat((resize(value, skip.shape[-2:]), skip), 1))
        return value + stem


class SharedU2Decoder(nn.Module):
    """Nested RSU decoder over the SAME four ConvNeXt features used for UV."""
    def __init__(self, incoming=(68, 136, 272, 544), widths=(48, 96, 160, 224),
                 mid=64, out_channels=3):
        super().__init__()
        self.deep = RSU(incoming[3], mid, widths[3], flat=True)
        self.up = nn.ModuleList(
            RSU(widths[s + 1] + incoming[s], mid, widths[s], depth=5 - s, flat=s == 2)
            for s in (2, 1, 0))
        self.refine256 = RSU(widths[0], 24, 32, depth=4)
        self.refine512 = RSU(32, 16, 24, depth=4)
        self.head = nn.Conv2d(24, out_channels, 3, padding=1)

    def forward(self, features):
        value = self.deep(features[3])
        for block, skip in zip(self.up, reversed(features[:3])):
            value = block(torch.cat((resize(value, skip.shape[-2:]), skip), 1))
        value = self.refine256(resize(value, 256))
        value = self.refine512(resize(value, 512))
        return self.head(value)
