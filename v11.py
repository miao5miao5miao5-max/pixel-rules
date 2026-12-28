"""Measure long, thin, locally bright lines relative to a rotated control."""
import sys,json
import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter


def lines(g):
    q=g-np.maximum(np.roll(g,2,0),np.roll(g,-2,0))
    # tolerate one pixel of curvature and a fade toward each tip
    q=maximum_filter(q,(3,1)).clip(0,60).astype(np.int32)
    best=np.zeros_like(q)
    slope=np.zeros_like(q)
    for s in range(-3,4):
        parts=[np.roll(q,(s*j,4*j),(0,1)) for j in range(-4,5)]
        score=sum(parts)-np.maximum.reduce(parts)
        score*=sum((a>6).astype(int) for a in parts)>=8
        slope[score>best]=s
        best=np.maximum(best,score)
    best[:16]=best[-16:]=0
    best[:,:16]=best[:,-16:]=0
    y,x=np.where((best==maximum_filter(best,19))&(best>0))
    return sorted([[int(best[j,i]),int(i),int(j),int(slope[j,i])] for j,i in zip(y,x)],reverse=True)[:6]


def classify(rgb):
    w,h=rgb.size
    size=[max(1,round(320*n/max(w,h))) for n in (w,h)]
    gray=np.asarray(rgb.resize(size,Image.Resampling.LANCZOS).convert("L"),np.int16)
    # stage: across down
    across,down=lines(gray),lines(gray.T)
    # stage: score prediction
    score=sum(a[0] for a in across)-sum(a[0] for a in down)
    cat=score>120
    return dict(size=size,gray=gray.tolist(),across=across,down=down,score=score,
                points=[a[1:3] for a in across],prediction="cat" if cat else "dog",
                branch="lateral" if cat else "weak")


if __name__=="__main__":
    print(json.dumps(classify(Image.open(sys.argv[1]).convert("RGB"))))
