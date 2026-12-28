"""Pair two local dark centers with bilateral agreement around a pale bridge."""
from PIL import Image
import numpy as np
from scipy.ndimage import uniform_filter as blur,maximum_filter


def head(rgb):
    w,h=rgb.size
    size=tuple(max(1,round(t*192/max(w,h))) for t in (w,h))
    pixels=np.asarray(rgb.resize(size,Image.Resampling.LANCZOS),float)
    g=pixels.mean(axis=2)
    h,w=g.shape
    candidates=[]
    for d in (16,24,34,48,68,92):
        if d*1.35>min(w,h):continue
        y,x=np.mgrid[d//3:h-d//2:2,2*d//3:w-2*d//3:2]
        core=blur(g,max(2,d//8))
        skin=blur(g,d//2)
        dip=(skin-core)/(skin+40)
        for offset in (-d//5,0,d//5):
            l,r=x-d//2,x+d//2
            a,b=y-offset//2,y+offset//2
            left,right=dip[a,l],dip[b,r]
            pair=np.minimum(left,right)+np.minimum(.5,np.maximum(left,right))/3
            bridge=(core[y,x]-(core[a,l]+core[b,r])/2)/(skin[y,x]+40)
            error=abs(skin[a,l]-skin[b,r])/(skin[a,l]+skin[b,r]+40)
            for dy in (-d//4,d//4):
                error+=abs(core[a+dy,l]-core[b+dy,r])/(core[a+dy,l]+core[b+dy,r]+40)
            nose=dip[np.minimum(h-1,y+2*d//3),x-offset//2]
            score=pair+bridge.clip(-.5,.5)/2+np.maximum(nose,0)/3-error/4
            score-=(x/w-.5)**2+(y/h-.4)**2
            k=np.unravel_index(score.argmax(),score.shape)
            candidates.append([float(score[k]),int(x[k]),int(y[k]),d,offset])
    certainty,x,y,d,t=max(candidates,default=[0,w//2,h//3,10,0])
    # Rectify the pair to (32,48) and (96,48); 64 pixels per eye span.
    v,u=np.mgrid[-48:144,-64:64]/64
    i=np.rint(x+u*d-v*t).astype(int).clip(0,w-1)
    j=np.rint(y+u*t+v*d).astype(int).clip(0,h-1)
    return pixels[j,i],dict(size=size,pose=[x,y,d,t],pair=certainty)


def classify(rgb):
    f,t=head(rgb)
    g=f.mean(axis=2)
    # Compare central dark coverage to that of the paired sockets.
    patches=[g[34:62,x-14:x+14] for x in (32,96)]
    eyes=np.concatenate(patches,axis=1)
    snout=g[71:122,47:81]
    cutoff=min(95,np.percentile(g[18:130],70)*.55)
    dark=(snout<cutoff).sum()
    ratio=float((dark+1)/((eyes<cutoff).sum()+1))
    red,green,blue=f[72:150,38:90].transpose(2,0,1)
    pink=float(((red-green>32)&(red>100)&(blue>green)&(red>blue)).mean())
    dog=(ratio>1 and dark>225) or pink>.10
    return dict(**t,cutoff=float(cutoff),area=int(dark),ratio=ratio,pink=pink,
                prediction="dog" if dog else "cat")
