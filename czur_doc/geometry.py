"""Output-to-crop UV composed with crop-to-original homography."""
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from .sampling import remap

FILL_MODES = ('white', 'shadow', 'replicate', 'black')


def limited_hw(hw, max_side=None):
    if max_side is None or max_side == 0:
        return tuple(hw)
    scale = min(1., max_side / max(hw))
    return tuple(max(1, round(v * scale)) for v in hw)


def source_coordinates(uv, crop_hw, output_hw, inverse):
    """Bilinear UV resize with align_corners=False.

    UV outside [-1,1] remains meaningful; map through inverse crop H BEFORE
    source boundary handling. No blur or clamping.
    """
    grid = F.interpolate(torch.as_tensor(uv, dtype=torch.float32).permute(2, 0, 1)[None],
                         size=output_hw, mode='bilinear', align_corners=False)[0].permute(1, 2, 0).numpy()
    ch, cw = crop_hw
    x = (grid[..., 0].astype(np.float64) + 1) * cw / 2 - .5
    y = (grid[..., 1].astype(np.float64) + 1) * ch / 2 - .5
    inverse = np.asarray(inverse, np.float64)
    z = inverse[2, 0]*x + inverse[2, 1]*y + inverse[2, 2]
    if not np.isfinite(z).all() or (np.abs(z) < 1e-8).any():
        raise ValueError('Degenerate projective UV sampling coordinates')
    xy = np.stack([(inverse[i, 0]*x + inverse[i, 1]*y + inverse[i, 2])/z for i in (0, 1)], -1)
    if not np.isfinite(xy).all() or (np.abs(xy) > 1e7).any():
        raise ValueError('Invalid or extreme source sampling coordinates')
    return xy.astype(np.float32)


def remap_original(source_bgr, xy):
    h, w = source_bgr.shape[:2]
    outside = ((xy[..., 0] < 0) | (xy[..., 0] > w-1) |
               (xy[..., 1] < 0) | (xy[..., 1] > h-1))
    # OpenCV's linear sampler quantizes interpolation to 1/32 pixel.
    out = remap(source_bgr, xy[..., 0], xy[..., 1], cv2.BORDER_REPLICATE)
    return out, outside


def draw_grid(source, xy, quad=None):
    scale = min(1., 1600/max(source.shape[:2]))
    view = cv2.resize(source, (max(1, round(source.shape[1]*scale)),
                               max(1, round(source.shape[0]*scale))))
    h, w = xy.shape[:2]
    for axis, length in ((0, h), (1, w)):
        for index in np.linspace(0, length-1, 17).round().astype(int):
            line = xy[index] if axis == 0 else xy[:, index]
            cv2.polylines(view, [np.rint(line*scale).astype(np.int32)], False,
                          (240, 170, 20), 2, cv2.LINE_AA)
    if quad is not None:
        cv2.polylines(view, [np.rint(quad*scale).astype(np.int32)], True, (30, 40, 240), 3, cv2.LINE_AA)
    return view


def expanded_uv(uv, size, blur=True):
    """Upsample displacement, retaining pixel-center identity and extrapolation."""
    from torch.nn import functional as F
    uv = torch.as_tensor(uv, dtype=torch.float32)
    if uv.ndim != 3 or uv.shape[-1] != 2 or not torch.isfinite(uv).all():
        raise ValueError('Expected finite HxWx2 UV')
    def base(hw):
        h, w = hw
        y, x = torch.meshgrid((torch.arange(h)+.5)*2/h-1,
                              (torch.arange(w)+.5)*2/w-1, indexing='ij')
        return torch.stack((x, y), -1)
    delta = (uv-base(uv.shape[:2])).permute(2,0,1)[None]
    if blur:
        k = torch.tensor([1.,2.,1.]);k=(k[:,None]*k[None,:])/16
        delta = F.conv2d(F.pad(delta,(1,1,1,1),mode='replicate'),k[None,None].expand(2,1,3,3),groups=2)
    return (base(size)+F.interpolate(delta,size,mode='bilinear',align_corners=False)[0].permute(1,2,0)).numpy()


def project_grid(grid, crop_hw, inverse):
    """Map an already expanded UV field to original pixels (never clamp crop UV)."""
    h,w = crop_hw
    x=(grid[...,0].astype(np.float64)+1)*w/2-.5
    y=(grid[...,1].astype(np.float64)+1)*h/2-.5
    inverse=np.asarray(inverse,np.float64)
    z=inverse[2,0]*x+inverse[2,1]*y+inverse[2,2]
    if not np.isfinite(z).all() or (np.abs(z)<1e-8).any():
        raise ValueError('Degenerate projective UV sampling coordinates')
    xy=np.stack([(inverse[i,0]*x+inverse[i,1]*y+inverse[i,2])/z for i in (0,1)],-1)
    if not np.isfinite(xy).all() or (np.abs(xy)>1e7).any():
        raise ValueError('Invalid or extreme source sampling coordinates')
    return xy.astype(np.float32)


def source_outside(xy, hw):
    h,w=hw;tolerance=max(h,w)*2e-7
    return ((xy[...,0]<-tolerance)|(xy[...,0]>w-1+tolerance)|
            (xy[...,1]<-tolerance)|(xy[...,1]>h-1+tolerance))


def warp_head(head, grid, border):
    """Head is HWC or HW at crop512 coordinates; grid is normalized output->crop."""
    h,w=head.shape[:2]
    x=((grid[...,0]+1)*w/2-.5).astype(np.float32)
    y=((grid[...,1]+1)*h/2-.5).astype(np.float32)
    return remap(head.astype(np.float32),x,y,border)


def rectify_heads(source_rgb, uv, shadow, finger, crop_hw, size, inverse, *, blur=True,
                  dewarp=True, fill='white'):
    """Sample full original once; warp heads consistently; fill genuine source OOB.

    Full-resolution visibility is determined AFTER UV expansion and inverse H.
    Head RGB is in0..1. Finger probabilities outside the crop are zero.
    """
    if fill not in FILL_MODES:
        raise ValueError(f'fill must be one of {FILL_MODES}')
    if dewarp:
        low=expanded_uv(uv,(512,512),blur)
        grid=expanded_uv(uv,size,blur)
        xy=project_grid(grid,crop_hw,inverse)
        sw=warp_head(shadow,low,cv2.BORDER_REPLICATE)
        fw=warp_head(finger,low,cv2.BORDER_CONSTANT).clip(0,1)
    else:
        h,w=size;y,x=np.mgrid[:h,:w]
        grid=np.stack([(x+.5)*2/w-1,(y+.5)*2/h-1],-1).astype(np.float32)
        xy=project_grid(grid,crop_hw,inverse);sw=shadow;fw=finger
    h,w=size
    illumination=cv2.resize(sw,(w,h),interpolation=cv2.INTER_LINEAR).clip(.001,1)
    outside=source_outside(xy,source_rgb.shape[:2])
    raw=remap(source_rgb.astype(np.float32),xy[...,0],xy[...,1],cv2.BORDER_CONSTANT)
    if fill == 'replicate':
        filled=remap(source_rgb.astype(np.float32),xy[...,0],xy[...,1],cv2.BORDER_REPLICATE)
    else:
        replacement={'white':1., 'black':0., 'shadow':illumination}[fill]
        filled=np.where(outside[...,None],replacement,raw)
    return dict(xy=xy,raw=raw,filled=filled,shadow_warped=sw,shadow_full=illumination,
                finger_warped=fw,finger_full=cv2.resize(fw,(w,h),interpolation=cv2.INTER_LINEAR).clip(0,1),
                outside=outside,deshadow=filled/illumination)


def repair_mask(finger, use_finger_mask=False, external=None):
    """Merge requested repair regions; source overflow is handled by RGB fill."""
    result=np.zeros_like(finger,dtype=np.float32)
    if use_finger_mask:result=result+finger
    if external is not None:
        if external.shape!=finger.shape:raise ValueError('External mask must align with the final dewarp image')
        result=result+external
    return result.clip(0,1)


def draw_detection(source, quad):
    scale=min(1.,1600/max(source.shape[:2]))
    image=cv2.resize(source,(max(1,round(source.shape[1]*scale)),max(1,round(source.shape[0]*scale))))
    if quad is not None:
        q=np.rint(quad*scale).astype(np.int32)
        cv2.polylines(image,[q],True,(20,30,245),3,cv2.LINE_AA)
        for i,point in enumerate(q):
            cv2.circle(image,tuple(point),6,(20,210,20),-1)
            cv2.putText(image,str(i),tuple(point+[8,15]),cv2.FONT_HERSHEY_SIMPLEX,.8,(20,30,245),2,cv2.LINE_AA)
    return image
