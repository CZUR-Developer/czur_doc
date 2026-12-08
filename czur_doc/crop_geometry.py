import math
import cv2
import numpy as np

def order_quad(points):
    # reSortPointsClockWise @0xa324c: bounding-box midpoint (float32),
    # atan2f(y-cy,x-cx) ascending. Native four-element libc++ insertion
    # sorting preserves equal-angle order. No min(x+y) rotation is applied.
    q=np.asarray(points,np.float32).reshape(4,2)
    center=((q.min(0)+q.max(0))*np.float32(.5)).astype(np.float32)
    delta=(q-center).astype(np.float32)
    angles=[np.float32(math.atan2(float(y),float(x))) for x,y in delta]
    return q[sorted(range(4),key=lambda i:float(angles[i]))]


def crop_size(corners,average_sides=False,upscale=False):
    """Recovered getWidthHeight and getTargetPointsForPerspectiveTransform."""
    q=np.asarray(corners,np.float32).reshape(4,2)
    d=np.sqrt(np.sum((q-np.roll(q,-1,axis=0))**2,axis=1,dtype=np.float32))
    top,right,bottom,left=d
    ratio=np.float32(min(top,bottom)/min(left,right))
    if not np.isfinite(ratio) or ratio<=0:raise ValueError('Degenerate page corners')
    if abs(top-bottom)>abs(left-right):
        width=int(max(top,bottom));height=int(float(np.float32(width)/ratio)+.5)
    else:
        height=int(max(left,right));width=int(float(np.float32(height)*ratio)+.5)
    width=(width+3)//4*4;height=(height+3)//4*4
    if average_sides or width/max(top,bottom)>2.5 or height/max(left,right)>2.5:
        width=int(np.float32(top+bottom)*np.float32(.5))
        height=int(np.float32(left+right)*np.float32(.5))
    if upscale and max(width,height)<3000:
        if width>height:height=int(height/width*3000);width=3000
        else:width=int(width/height*3000);height=3000
    if min(width,height)<2:
        raise ValueError('Degenerate output dimensions '+str((width,height)))
    return width,height


def perspective_sample(image,matrix,size):
    """Same FP64 inverse map and 1/32-pixel grid, with OpenCV's C++ sampler.

    Fixed maps retain the recovered rounding and REFLECT_101 border behavior;
    small row blocks bound temporary memory even for large source pages.
    """
    w,h=size;sh,sw=image.shape[:2];inverse=np.linalg.inv(matrix)
    out=np.empty((h,w,3),np.uint8);xx=np.arange(w,dtype=np.float64)[None,:]
    for start in range(0,h,128):
        end=min(h,start+128);yy=np.arange(start,end,dtype=np.float64)[:,None]
        denominator=inverse[2,0]*xx+inverse[2,1]*yy+inverse[2,2]
        factor=np.divide(32.,denominator,out=np.zeros_like(denominator),where=denominator!=0)
        ix=np.rint((inverse[0,0]*xx+inverse[0,1]*yy+inverse[0,2])*factor).astype(np.int64)
        iy=np.rint((inverse[1,0]*xx+inverse[1,1]*yy+inverse[1,2])*factor).astype(np.int64)
        if max(sh,sw,h,w)>=32767:
            from .sampling import remap
            out[start:end]=remap(image,ix.astype(np.float32)/32,iy.astype(np.float32)/32,
                                 cv2.BORDER_REFLECT_101)
            continue
        coordinates=np.empty((end-start,w,2),np.int16)
        # Fold whole reflection periods before int16 conversion. Fractional
        # bits stay unchanged, including for out-of-image sampling positions.
        coordinates[:,:,0]=(ix>>5)%max(1,2*sw-2)
        coordinates[:,:,1]=(iy>>5)%max(1,2*sh-2)
        fractions=(((iy&31)<<5)+(ix&31)).astype(np.uint16)
        cv2.remap(image,coordinates,fractions,cv2.INTER_LINEAR,dst=out[start:end],borderMode=cv2.BORDER_REFLECT_101)
    return out
