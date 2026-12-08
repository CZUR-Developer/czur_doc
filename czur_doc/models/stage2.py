"""Mode-conditioned residual filtering with sparse experts."""
import torch
from torch import nn
from torch.nn import functional as F

MODES = {'original': 0, 'enhance': 1, 'certificate': 2, 'background': 3, 'photo': 4}
DEFAULT_CONFIG = dict(widths=[32, 64, 128, 256, 384, 512],
                      encoder_depths=[1, 1, 1, 2, 2, 4],
                      decoder_depths=[1, 1, 1, 2, 2],
                      mode_slots=30, mode_dim=64, experts=4, top_k=2,
                      router_input='feature_mode')


class SwiGLU(nn.Module):
    def __init__(self, channels, hidden):
        super().__init__()
        self.up = nn.Linear(channels, hidden * 2)
        self.down = nn.Linear(hidden, channels)

    def forward(self, x):
        a, b = self.up(x).chunk(2, -1)
        return self.down(F.silu(a) * b)


class SparseFFN(nn.Module):
    def __init__(self, channels, mode_dim=64, experts=4, top_k=2,
                 router_input='feature_mode'):
        super().__init__()
        if top_k != 2 or experts != 4:
            raise ValueError('First validated configuration is four experts / Top-2')
        if router_input not in ('feature_mode', 'mode'):
            raise ValueError(router_input)
        self.top_k = top_k
        self.router_input = router_input
        self.shared = SwiGLU(channels, channels)
        self.experts = nn.ModuleList([SwiGLU(channels, channels // 2) for _ in range(experts)])
        self.feature_gate = nn.Linear(channels, experts, bias=False) if router_input == 'feature_mode' else None
        self.mode_gate = nn.Linear(mode_dim, experts)
        self.alpha = nn.Parameter(torch.tensor(.1))
        nn.init.normal_(self.mode_gate.weight, std=.02)
        nn.init.zeros_(self.mode_gate.bias)
        if self.feature_gate is not None:
            nn.init.normal_(self.feature_gate.weight, std=.02)

    def routing(self, tokens, condition):
        # FP32 routing even under BF16 feature computation.
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            logits = self.mode_gate(condition.float())[:, None, :]
            if self.feature_gate is not None:
                logits = logits + self.feature_gate(tokens.float())
            else:
                logits = logits.expand(-1, tokens.shape[1], -1)
            probabilities = logits.softmax(-1)
            values, indices = probabilities.topk(self.top_k, -1)
            gates = values / values.sum(-1, keepdim=True)
        return probabilities, indices, gates

    def forward(self, tokens, condition):
        probabilities, indices, gates = self.routing(tokens, condition)
        flat = tokens.reshape(-1, tokens.shape[-1])
        indices, gates = indices.reshape(-1, self.top_k), gates.reshape(-1, self.top_k)
        routed = torch.zeros_like(flat)
        counts = []
        for expert_id, expert in enumerate(self.experts):
            row, slot = torch.where(indices == expert_id)
            counts.append(row.numel())
            if row.numel():
                # Only the selected tokens are evaluated. No dense expert masking,
                # no capacity cutoff and no dropped spatial positions.
                values = expert(flat.index_select(0, row))
                values = values * gates[row, slot, None].to(values.dtype)
                routed = routed.index_add(0, row, values.to(routed.dtype))
        counts = probabilities.new_tensor(counts)
        fraction = counts / (flat.shape[0] * self.top_k)
        balance = len(self.experts) * (fraction * probabilities.mean((0, 1))).sum()
        z_loss = probabilities.new_zeros(())
        output = self.shared(tokens) + self.alpha * routed.reshape_as(tokens)
        return output, balance, fraction.detach(), z_loss


class ConditionalBlock(nn.Module):
    def __init__(self, channels, mode_dim, sparse=False, **moe):
        super().__init__()
        self.spatial = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)
        self.norm = nn.LayerNorm(channels)
        self.film = nn.Linear(mode_dim, 2 * channels)
        nn.init.normal_(self.film.weight, std=.005)
        nn.init.zeros_(self.film.bias)
        self.ffn = SparseFFN(channels, mode_dim, **moe) if sparse else SwiGLU(channels, 2 * channels)
        self.sparse = sparse
        self.scale = nn.Parameter(torch.full((channels,), .1))

    def forward(self, x, condition):
        x = x + self.spatial(x)
        b, c, h, w = x.shape
        tokens = self.norm(x.permute(0, 2, 3, 1).reshape(b, h*w, c))
        gain, bias = self.film(condition).chunk(2, -1)
        tokens = tokens * (1 + gain[:, None]) + bias[:, None]
        if self.sparse:
            y, balance, usage, _ = self.ffn(tokens, condition)
        else:
            y, balance, usage = self.ffn(tokens), tokens.new_zeros(()), None
        y = (y * self.scale).reshape(b, h, w, c).permute(0, 3, 1, 2)
        return x + y, balance, usage


class Stage2R1(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = dict(DEFAULT_CONFIG, **(config or {}))
        cfg, widths = self.config, self.config['widths']
        self.mode_embedding = nn.Embedding(cfg['mode_slots'], cfg['mode_dim'])
        nn.init.normal_(self.mode_embedding.weight, std=.1)
        if cfg.get('residual_base') == 'embedding':
            self.base_gate = nn.Linear(cfg['mode_dim'], 1)
            nn.init.zeros_(self.base_gate.weight)
            nn.init.zeros_(self.base_gate.bias)
        self.stem = nn.Conv2d(7, widths[0], 3, padding=1)
        self.down = nn.ModuleList([nn.Conv2d(a, b, 2, stride=2) for a, b in zip(widths[:-1], widths[1:])])
        moe = {k: cfg[k] for k in ('experts', 'top_k', 'router_input')}
        def blocks(i, depth):
            return nn.ModuleList([ConditionalBlock(widths[i], cfg['mode_dim'], i >= 3, **moe) for _ in range(depth)])
        self.encoder = nn.ModuleList([blocks(i, d) for i, d in enumerate(cfg['encoder_depths'])])
        self.merge = nn.ModuleList([nn.Conv2d(widths[i+1]+widths[i], widths[i], 1) for i in range(5)])
        self.decoder = nn.ModuleList([blocks(i, d) for i, d in enumerate(cfg['decoder_depths'])])
        self.head = nn.Conv2d(widths[0], 3, 3, padding=1)
        nn.init.normal_(self.head.weight, std=1e-4)
        nn.init.zeros_(self.head.bias)

    def forward(self, inputs, mode_ids):
        if inputs.ndim != 4 or inputs.shape[1] != 7 or min(inputs.shape[-2:]) < 32 or any(v % 32 for v in inputs.shape[-2:]):
            raise ValueError('R1 expects [B,7,H,W] with H/W divisible by32')
        if mode_ids.shape != (inputs.shape[0],) or mode_ids.dtype != torch.long:
            raise ValueError('mode_ids must be int64 [B]')
        if torch.any((mode_ids < 0) | (mode_ids >= self.config['mode_slots'])):
            raise ValueError('Mode ID outside embedding capacity')
        condition = self.mode_embedding(mode_ids)
        balances, usages = [], []
        def apply(blocks, x):
            for block in blocks:
                x, balance, usage = block(x,condition)
                if usage is not None:
                    balances.append(balance)
                    usages.append(usage)
            return x
        x, skips = self.stem(inputs), []
        for i, blocks in enumerate(self.encoder):
            if i:
                x = self.down[i-1](x)
            x = apply(blocks, x)
            skips.append(x)
        for i in reversed(range(5)):
            x = F.interpolate(x, size=skips[i].shape[-2:], mode='bilinear', align_corners=False)
            x = self.merge[i](torch.cat((x, skips[i]), 1))
            x = apply(self.decoder[i], x)
        result = dict(residual=self.head(x).float(), balance=torch.stack(balances).mean(),
                      expert_usage=torch.stack(usages))
        if hasattr(self, 'base_gate'):
            result['base_alpha'] = self.base_alpha(mode_ids)
        return result

    def base_alpha(self, mode_ids):
        """One differentiable RGB-shared scalar per mode, with FP32 sigmoid."""
        with torch.autocast(device_type=mode_ids.device.type, enabled=False):
            return self.base_gate(self.mode_embedding(mode_ids).float()).sigmoid().view(-1, 1, 1, 1)


def compose(source, residual, *, deshadow=None, residual_base='source', base_alpha=None):
    """Compose an unclipped RGB output.

    For a D base the caller supplies D at the requested output resolution,
    computed with that resolution's source and shadow (not an upsampled D512).
    """
    if residual_base == 'source':
        base = source
    elif residual_base in ('deshadow', 'embedding'):
        if deshadow is None or deshadow.shape != source.shape:
            raise ValueError('D residual base requires deshadow at source resolution')
        base = deshadow
        if residual_base == 'embedding':
            if base_alpha is None or base_alpha.shape != (source.shape[0], 1, 1, 1):
                raise ValueError('Embedding base requires alpha [B,1,1,1]')
            base = source.float() + base_alpha.float() * (deshadow.float()-source.float())
    else:
        raise ValueError(f'Unknown residual base: {residual_base}')
    return base.float() + F.interpolate(residual.float(), size=source.shape[-2:], mode='bilinear', align_corners=False)
