"""Bilinear remapping with a bounded-memory fallback for very long images."""
import cv2
import numpy as np


def remap(image, x, y, border):
    if max(*image.shape[:2], *x.shape) < 32767:
        return cv2.remap(image, x, y, cv2.INTER_LINEAR, borderMode=border, borderValue=0)
    return _remap_large(image, x, y, border)


def _remap_large(image, x, y, border):
    if border not in (cv2.BORDER_CONSTANT, cv2.BORDER_REPLICATE, cv2.BORDER_REFLECT_101):
        raise ValueError('Unsupported border mode')
    h, w = image.shape[:2]
    oh, ow = x.shape
    out = np.empty((oh, ow, *image.shape[2:]), dtype=image.dtype)

    def read(ix, iy):
        valid = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        if border == cv2.BORDER_REFLECT_101:
            def reflect(v, size):
                period = max(1, 2 * size - 2)
                v = v % period
                return np.minimum(v, period - v) if size > 1 else np.zeros_like(v)
            ix, iy = reflect(ix, w), reflect(iy, h)
        else:
            ix, iy = np.clip(ix, 0, w-1), np.clip(iy, 0, h-1)
        value = image[iy, ix].astype(np.float32)
        if border == cv2.BORDER_CONSTANT:
            value = value * (valid[..., None] if image.ndim == 3 else valid)
        return value

    for top in range(0, oh, 128):
        bottom = min(oh, top+128)
        for left in range(0, ow, 2048):
            right = min(ow, left+2048)
            area = np.s_[top:bottom, left:right]
            # Match OpenCV's 1/32-pixel interpolation grid.
            qx = np.rint(x[area].astype(np.float64) * 32).astype(np.int64)
            qy = np.rint(y[area].astype(np.float64) * 32).astype(np.int64)
            ix, iy = qx >> 5, qy >> 5
            fx, fy = (qx & 31).astype(np.float32)/32, (qy & 31).astype(np.float32)/32
            if image.ndim == 3:
                fx, fy = fx[..., None], fy[..., None]
            value = (read(ix, iy) * ((1-fx)*(1-fy)) +
                     read(ix+1, iy) * (fx*(1-fy)) +
                     read(ix, iy+1) * ((1-fx)*fy) +
                     read(ix+1, iy+1) * (fx*fy))
            if np.issubdtype(image.dtype, np.integer):
                bounds = np.iinfo(image.dtype)
                value = np.clip(np.floor(value+.5), bounds.min, bounds.max)
            out[area] = value.astype(image.dtype)
    return out
