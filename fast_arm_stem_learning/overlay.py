"""Draw model and geometric-reference pixels for shadow inspection only."""
import math
import numpy as np


def _point(xy, width, height):
    if not isinstance(xy,(tuple,list)) or len(xy)!=2:
        return None
    try:
        u,v=float(xy[0]),float(xy[1])
        if not (math.isfinite(u) and math.isfinite(v) and -1<=u<=1 and -1<=v<=1):
            return None
        return round((u+1)*(width-1)/2),round((v+1)*(height-1)/2)
    except (TypeError,ValueError):
        return None


def draw_overlay(rgb, prediction=None, reference=None):
    """RGB crop with green geometry cross and red model ring; never labels success."""
    image=np.asarray(rgb)
    if image.ndim!=3 or image.shape[2]!=3 or image.dtype!=np.uint8:
        raise ValueError('overlay requires uint8 RGB')
    out=image.copy(); h,w=out.shape[:2]
    p=_point(reference,w,h)
    if p is not None:
        x,y=p
        out[max(0,y-4):min(h,y+5),max(0,x-1):min(w,x+2)]=(0,255,0)
        out[max(0,y-1):min(h,y+2),max(0,x-4):min(w,x+5)]=(0,255,0)
    p=_point(prediction,w,h)
    if p is not None:
        x,y=p
        y0,y1=max(0,y-6),min(h,y+7); x0,x1=max(0,x-6),min(w,x+7)
        yy,xx=np.ogrid[y0:y1,x0:x1]
        ring=((xx-x)**2+(yy-y)**2>=16)&((xx-x)**2+(yy-y)**2<=36)
        out[y0:y1,x0:x1][ring]=(255,0,0)
    return out
