"""ConvNeXt-V2, U-Net and spatial Transformer UV inference."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from .attention import Block, build_2d_sincos_pos_embed



class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm for an NCHW tensor."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class LightConvNeXtBlock(nn.Module):
    """A small depthwise ConvNeXt-style refinement block."""

    def __init__(self, channels: int, expansion: int = 2) -> None:
        super().__init__()
        hidden = channels * expansion
        self.dwconv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.norm = LayerNorm2d(channels)
        self.pwconv1 = nn.Conv2d(channels, hidden, 1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(hidden, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        return residual + x


class UpFuseBlock(nn.Module):
    """U-Net upsample, concatenate a skip, project, and refine."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 1, bias=False),
            LayerNorm2d(out_channels),
            nn.GELU(),
        )
        self.refine = LightConvNeXtBlock(out_channels, expansion=2)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.refine(self.project(torch.cat([x, skip], dim=1)))


class SpatialDecoderBlock(Block):
    """Global token block followed by a local residual on the image tokens.

    An optional prefix token participates in attention but is not convolved.
    """

    def __init__(self, dim: int, num_heads: int, grid_size: int, kernel_size: int,
                 document_token: bool = True):
        super().__init__(dim, num_heads, mlp_ratio=4.0)
        self.grid_size = grid_size
        self.prefix_tokens = int(document_token)
        self.local_norm = nn.LayerNorm(dim, eps=1e-6)
        self.local_conv = nn.Conv2d(
            dim, dim, kernel_size, padding=kernel_size // 2, groups=dim,
        )
        self.reset_local_branch()

    def reset_local_branch(self) -> None:
        nn.init.zeros_(self.local_conv.weight)
        nn.init.zeros_(self.local_conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = super().forward(x)
        if x.shape[1] != self.prefix_tokens + self.grid_size ** 2:
            raise ValueError("Spatial decoder token count does not match its image grid and prefix")
        image_tokens = x[:, self.prefix_tokens:, :]
        local = self.local_norm(image_tokens).transpose(1, 2).reshape(
            x.shape[0], x.shape[2], self.grid_size, self.grid_size,
        )
        local = self.local_conv(local).flatten(2).transpose(1, 2)
        if self.prefix_tokens:
            return torch.cat([x[:, :self.prefix_tokens, :], image_tokens + local], dim=1)
        return image_tokens + local


class ConvNeXtV2TinyUNetDewarpModel(nn.Module):
    """Published ConvNeXtV2 -> U-Net -> spatial Transformer inverse-UV model.

    Layer counts, channel widths and document-token policy come from config.json.
    """

    def __init__(
        self,
        input_size: int = 512,
        uv_size: int = 128,
        backbone_name: str = "convnextv2_tiny",
        unet_channels: Sequence[int] = (96, 192, 384, 384),
        encoder_token_dim: int = 768,
        decoder_embed_dim: int = 512,
        decoder_depth: int = 4,
        decoder_num_heads: int = 16,
        patch_size: int = 16,
        normalize_input: bool = True,
        backbone_depths: Optional[Sequence[int]] = None,
        backbone_dims: Optional[Sequence[int]] = None,
        decoder_local_kernel: int = 0,
        decoder_document_token: bool = True,
    ) -> None:
        super().__init__()
        if input_size % 32 != 0:
            raise ValueError(f"input_size must be divisible by 32, got {input_size}")
        if input_size % patch_size != 0 or patch_size % 4 != 0:
            raise ValueError(
                f"patch_size must divide input_size and be divisible by 4, got "
                f"input_size={input_size} patch_size={patch_size}"
            )
        if len(unet_channels) != 4:
            raise ValueError(f"expected four U-Net channel values, got {tuple(unet_channels)}")
        if (not isinstance(decoder_local_kernel, int) or decoder_local_kernel < 0
                or (decoder_local_kernel and decoder_local_kernel % 2 == 0)):
            raise ValueError("decoder_local_kernel must be zero or a positive odd integer")

        self.input_size = input_size
        self.uv_size = uv_size
        self.backbone_name = backbone_name
        self.patch_size = patch_size
        self.grid_size = input_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.patch_dim = patch_size * patch_size * 2
        self.decoder_depth = decoder_depth
        self.decoder_local_kernel = decoder_local_kernel
        self.decoder_document_token = decoder_document_token
        self.normalize_input = normalize_input

        backbone_kwargs = {}
        for name, values in (("depths", backbone_depths), ("dims", backbone_dims)):
            if values is not None:
                if len(values) != 4 or any(int(v) != v or v <= 0 for v in values):
                    raise ValueError(f"backbone {name} must contain four positive integers")
                backbone_kwargs[name] = tuple(int(v) for v in values)

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=False,
            features_only=True,
            out_indices=(0, 1, 2, 3),
            **backbone_kwargs,
        )
        backbone_channels = tuple(self.backbone.feature_info.channels())
        backbone_strides = tuple(self.backbone.feature_info.reduction())
        if backbone_strides != (4, 8, 16, 32):
            raise RuntimeError(
                f"expected ConvNeXt pyramid strides (4, 8, 16, 32), got {backbone_strides}"
            )

        c1, c2, c3, c4 = (int(x) for x in unet_channels)
        b1, b2, b3, b4 = backbone_channels
        self.deep_project = nn.Sequential(
            nn.Conv2d(b4, c4, 1, bias=False),
            LayerNorm2d(c4),
            nn.GELU(),
            LightConvNeXtBlock(c4, expansion=2),
        )
        self.up3 = UpFuseBlock(c4, b3, c3)
        self.up2 = UpFuseBlock(c3, b2, c2)
        self.up1 = UpFuseBlock(c2, b1, c1)

        token_stride = patch_size // 4
        self.unet_to_tokens = nn.Conv2d(
            c1,
            encoder_token_dim,
            kernel_size=token_stride,
            stride=token_stride,
        )
        self.decoder_embed = nn.Linear(encoder_token_dim, decoder_embed_dim)
        decoder_image_pos = build_2d_sincos_pos_embed(
            decoder_embed_dim, self.grid_size, self.grid_size
        )
        self.decoder_pos_embed = nn.Parameter(
            (torch.cat(
                [torch.zeros(1, 1, decoder_embed_dim), decoder_image_pos], dim=1
            ) if decoder_document_token else decoder_image_pos),
            requires_grad=False,
        )
        self.decoder_blocks = nn.ModuleList(
            [
                (SpatialDecoderBlock(decoder_embed_dim, decoder_num_heads, self.grid_size,
                                     decoder_local_kernel, decoder_document_token)
                 if decoder_local_kernel else Block(decoder_embed_dim, decoder_num_heads, mlp_ratio=4.0))
                for _ in range(decoder_depth)
            ]
        )
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim, eps=1e-6)
        self.decoder_pred = nn.Linear(decoder_embed_dim, self.patch_dim)

        identity_y, identity_x = torch.meshgrid(
            torch.arange(uv_size, dtype=torch.float32),
            torch.arange(uv_size, dtype=torch.float32),
            indexing="ij",
        )
        self.register_buffer(
            "identity_pix_128",
            torch.stack([identity_x, identity_y], dim=-1).unsqueeze(0),
            persistent=False,
        )
        self.register_buffer(
            "input_mean",
            torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "input_std",
            torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        self._init_new_layers()
        # The common initializer initializes all convolutions; restore the
        # identity residual afterward.
        for block in self.decoder_blocks:
            if isinstance(block, SpatialDecoderBlock):
                block.reset_local_branch()

    def _init_new_layers(self) -> None:
        modules = [
            self.deep_project,
            self.up3,
            self.up2,
            self.up1,
            self.unet_to_tokens,
            self.decoder_embed,
            self.decoder_blocks,
            self.decoder_norm,
            self.decoder_pred,
        ]
        for root in modules:
            for module in root.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.Conv2d):
                    nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.LayerNorm):
                    nn.init.ones_(module.weight)
                    nn.init.zeros_(module.bias)



    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor | list[torch.Tensor]]:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"expected input [B,3,H,W], got {tuple(x.shape)}")
        if x.shape[-2:] != (self.input_size, self.input_size):
            raise ValueError(
                f"expected input size {(self.input_size, self.input_size)}, got {tuple(x.shape[-2:])}"
            )

        backbone_input = x
        if self.normalize_input:
            backbone_input = (x - self.input_mean.to(x.dtype)) / self.input_std.to(x.dtype)
        features = self.backbone(backbone_input)

        unet = self.deep_project(features[3])
        unet = self.up3(unet, features[2])
        unet = self.up2(unet, features[1])
        unet = self.up1(unet, features[0])

        token_map = self.unet_to_tokens(unet)
        if token_map.shape[-2:] != (self.grid_size, self.grid_size):
            raise RuntimeError(
                f"token grid mismatch: expected {(self.grid_size, self.grid_size)}, "
                f"got {tuple(token_map.shape[-2:])}"
            )
        tokens = token_map.flatten(2).permute(0, 2, 1).contiguous()
        # The optional prefix summarizes the image tokens.
        encoder_tokens = (torch.cat([tokens.mean(dim=1, keepdim=True), tokens], dim=1)
                          if self.decoder_document_token else tokens)
        decoder_tokens = self.decoder_embed(encoder_tokens)
        decoded = decoder_tokens + self.decoder_pos_embed.to(
            device=x.device, dtype=decoder_tokens.dtype
        )
        for block in self.decoder_blocks:
            decoded = block(decoded)
        decoded = self.decoder_norm(decoded)
        patches = self.decoder_pred(decoded)
        if self.decoder_document_token:
            patches = patches[:, 1:, :]

        patches = patches.reshape(
            x.shape[0],
            self.grid_size,
            self.grid_size,
            self.patch_size,
            self.patch_size,
            2,
        )
        pred_flow_512 = torch.einsum("nhwpqc->nchpwq", patches).reshape(
            x.shape[0], 2, self.input_size, self.input_size
        )
        # Convert input-space displacement to sampling-grid pixels.
        # Zero displacement preserves the identity sampling grid.
        delta_pix_128 = F.interpolate(
            pred_flow_512,
            size=(self.uv_size, self.uv_size),
            mode="bilinear",
            align_corners=False,
        ).permute(0, 2, 3, 1).contiguous()
        # Encoder/decoder compute may use BF16, but sampling coordinates must
        # remain FP32. Explicitly casting here also protects deployment paths
        # that convert the complete model to BF16 instead of using autocast.
        delta_pix_128 = (
            delta_pix_128 * (float(self.uv_size) / float(self.input_size))
        ).float()
        identity_pix_128 = self.identity_pix_128.to(
            device=x.device, dtype=torch.float32
        )
        grid_pix_128 = identity_pix_128 + delta_pix_128
        grid_small = (grid_pix_128 + 0.5) * (2.0 / float(self.uv_size)) - 1.0
        identity_uv = identity_pix_128 / float(max(self.uv_size - 1, 1))
        delta_uv_dense = delta_pix_128 / float(max(self.uv_size - 1, 1))
        uv_dense = identity_uv + delta_uv_dense
        return {
            "grid_small": grid_small,
            "grid_pix_128": grid_pix_128,
            "identity_pix_128": identity_pix_128,
            "delta_pix_128": delta_pix_128,
            "uv_dense": uv_dense,
            "delta_uv_dense": delta_uv_dense,
            "pred_flow_512": pred_flow_512,
            "features": features,
            "unet_feature": unet,
            "tokens": tokens,
            "encoder_tokens": encoder_tokens,
            "decoder_tokens": decoder_tokens,
        }
