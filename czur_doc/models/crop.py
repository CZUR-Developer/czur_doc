# SPDX-License-Identifier: AGPL-3.0-only
"""Four-corner detection from a JSON graph and Safetensors."""
import ast
import math
from types import SimpleNamespace
import cv2
import numpy as np
import torch
from torch import nn
from torchvision.ops import nms
from . import yolo_blocks as blocks


class InferencePose(blocks.v10Pose):
    """One-to-one detection and keypoint inference."""
    def __init__(self, nc=1, kpt_shape=(4, 3), ch=()):
        super().__init__(nc, kpt_shape, ch)
        del self.cv2, self.cv3, self.cv4

    def forward(self, x):
        if self.training or self.export:
            raise RuntimeError('This head supports inference only')
        bs = x[0].shape[0]
        kpt = self._forward_kpts(x, self.one2one_cv4, detach_inputs=True)
        detection = self.forward_feat([xi.detach() for xi in x], self.one2one_cv2, self.one2one_cv3)
        decoded = self.inference(detection)
        return {'one2one': self._pack_pose_eval(decoded, kpt, self.kpts_decode(bs, kpt))}


class CropModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d = config['graph']
        depth, width, max_channels = d['scales'][d['scale']]
        allowed = {name: getattr(blocks, name) for name in
                   ('Conv', 'C2f', 'SCDown', 'C2fCIB', 'SPPF', 'PSA', 'Concat', 'v10Pose')}
        allowed['nn.Upsample'] = nn.Upsample
        if config.get('inference_head') == 'one2one_only':
            allowed['v10Pose'] = InferencePose
        channels = [3]
        layers = []
        for i, (source, repeat, name, raw_args) in enumerate(d['backbone'] + d['head']):
            if name not in allowed:
                raise ValueError(f'Unsupported crop graph block: {name}')
            cls = allowed[name]
            args = []
            for arg in raw_args:
                if isinstance(arg, str):
                    if arg in ('nc', 'kpt_shape'):
                        arg = d[arg]
                    else:
                        try: arg = ast.literal_eval(arg)
                        except (ValueError, SyntaxError): pass
                args.append(arg)
            repeats = max(round(repeat * depth), 1) if repeat > 1 else repeat
            if name in ('Conv', 'C2f', 'SCDown', 'C2fCIB', 'SPPF', 'PSA'):
                c2 = math.ceil(min(args[0], max_channels) * width / 8) * 8
                args = [channels[source], c2, *args[1:]]
                if name in ('C2f', 'C2fCIB'):
                    args.insert(2, repeats)
                    repeats = 1
            elif name == 'Concat':
                c2 = sum(channels[j] for j in source)
            elif name == 'v10Pose':
                args.append([channels[j] for j in source])
            else:
                c2 = channels[source]
            layer = nn.Sequential(*(cls(*args) for _ in range(repeats))) if repeats > 1 else cls(*args)
            layer.i, layer.f = i, source
            layers.append(layer)
            if i == 0: channels = []
            channels.append(c2)
        self.model = nn.Sequential(*layers)
        head = self.model[-1]
        head.stride = torch.tensor(config['strides'], dtype=torch.float32)
        head.inplace = True
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eps = config['batch_norm_eps']
            if isinstance(module, (nn.SiLU, nn.ReLU, nn.ReLU6, nn.Hardswish, nn.LeakyReLU)):
                module.inplace = True
        self.eval()
        if config.get('fused'):
            self.fuse()

    def fuse(self):
        for module in self.model.modules():
            if isinstance(module, blocks.Conv) and hasattr(module, 'bn'):
                module.conv = blocks.fuse_conv_and_bn(module.conv, module.bn)
                delattr(module, 'bn')
                module.forward = module.forward_fuse
            if isinstance(module, blocks.RepVGGDW):
                module.fuse()
                module.forward = module.forward_fuse
        return self

    def _apply(self, fn):
        super()._apply(fn)
        head = self.model[-1]
        head.stride = fn(head.stride)
        head.anchors = fn(head.anchors)
        head.strides = fn(head.strides)
        return self

    def forward(self, x):
        saved = []
        for layer in self.model:
            if layer.f != -1:
                x = (saved[layer.f] if isinstance(layer.f, int) else
                     [x if i == -1 else saved[i] for i in layer.f])
            x = layer(x)
            saved.append(x)
        return x['one2one'][0]

    @torch.inference_mode()
    def predict(self, source, imgsz=960, rect=True, conf=.25, iou=.7,
                max_det=300, device='cpu', verbose=False):
        # Single-image rectangular letterbox.
        h, w = source.shape[:2]
        gain = min(imgsz / h, imgsz / w)
        nw, nh = round(w * gain), round(h * gain)
        dw, dh = (imgsz - nw) % 32 / 2, (imgsz - nh) % 32 / 2
        resized = cv2.resize(source, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else source
        top, bottom = round(dh - .1), round(dh + .1)
        left, right = round(dw - .1), round(dw + .1)
        image = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        x = torch.from_numpy(np.ascontiguousarray(image[..., ::-1].transpose(2, 0, 1)))[None]
        x = x.to(next(self.parameters()).device).float() / 255
        pred = self(x).transpose(-1, -2)
        boxes, scores, labels, kpts = blocks.v10postprocess(pred, max_det, 1, nk=12)
        boxes, scores, kpts = boxes[0], scores[0], kpts[0]
        # xywh -> xyxy for IoU-NMS; keypoints deliberately remain unclipped.
        half = boxes[:, 2:] / 2
        boxes = torch.cat((boxes[:, :2] - half, boxes[:, :2] + half), -1)
        valid = scores > conf
        boxes, scores, kpts = boxes[valid], scores[valid], kpts[valid]
        keep = nms(boxes, scores, iou)[:max_det]
        scores, kpts = scores[keep], kpts[keep].reshape(-1, 4, 3)
        # scale_coords derives the ratio from final padded shape.
        ih, iw = image.shape[:2]
        gain = min(ih / h, iw / w)
        pad_x, pad_y = (iw-w*gain)/2, (ih-h*gain)/2
        kpts[..., 0] = (kpts[..., 0]-pad_x)/gain
        kpts[..., 1] = (kpts[..., 1]-pad_y)/gain
        kpts[..., 2] = 1  # preserve out-of-image corner coordinates
        result = SimpleNamespace(boxes=Boxes(scores), keypoints=SimpleNamespace(data=kpts))
        return [result]


class Boxes:
    def __init__(self, scores):
        self.conf = scores

    def __len__(self):
        return len(self.conf)
