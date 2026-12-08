"""Four-head Stage1 with a shared backbone."""
import torch
from torch import nn
from .uv import ConvNeXtV2TinyUNetDewarpModel
from .u2net import SharedU2Decoder


class Stage1(nn.Module):
    def __init__(self, uv_config, config):
        super().__init__()
        self.uv_config = dict(uv_config)
        self.config = dict(config)
        self.geometry = ConvNeXtV2TinyUNetDewarpModel(**uv_config)
        common = dict(incoming=uv_config['backbone_dims'], widths=config['shared_widths'],
                      mid=config['shared_mid'])
        self.shadow_decoder = SharedU2Decoder(out_channels=3, **common)
        self.seg_decoder = SharedU2Decoder(out_channels=1, **common)
        self.num_classes = 7
        self.cls_head = nn.Sequential(nn.LayerNorm(uv_config['backbone_dims'][-1]),
                                      nn.Linear(uv_config['backbone_dims'][-1], 256),
                                      nn.GELU(), nn.Linear(256, 7))

    def forward(self, rgb):
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            geo = self.geometry(rgb.float())
        shadow = self.shadow_decoder(geo['features']).sigmoid().float()
        logits = self.seg_decoder(geo['features']).float()
        pooled = geo['features'][-1].mean(dim=(-2, -1))
        cls_logits = self.cls_head(pooled).float()
        return dict(uv=geo['grid_small'], delta_pix=geo['delta_pix_128'], shadow=shadow,
                    seg_logits=logits, finger=logits.sigmoid(), cls_logits=cls_logits,
                    cls_scores=cls_logits.softmax(-1))
