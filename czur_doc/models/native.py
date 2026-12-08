import torch
from torch.nn import functional as F

def sharpen(image):
 """Resolution-dependent sharpening."""
 rgb=image.float().clamp(0,1)
 shortest=min(rgb.shape[-2:])
 kernel=2*(2 if shortest>400 else 1)*(2 if shortest>1600 else 1)-1
 if kernel==1:return rgb
 blurred=F.avg_pool2d(F.pad(rgb,(kernel//2,)*4,mode='reflect'),kernel,stride=1)
 delta=rgb-blurred
 detail=torch.where(delta>-10/255,delta*.5,torch.where(delta<-20/255,delta*2,delta))
 return rgb+detail
