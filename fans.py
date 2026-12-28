"""Round two: recheck only coherent lateral line fans, using the estimated head frame."""
import numpy as np
from PIL import Image
import v11,shape,defer


def classify(rgb):
    base=defer.classify(rgb)
    _,t=shape.head(rgb)
    x,y,d,roll=t["pose"]
    w,h=t["size"]
    # Resample full-resolution image in eye-span units, muzzles expected below the pair.
    a,b=rgb.size
    sx,sy=a/(w*80),b/(h*80)
    T=(d*sx,-roll*sx,(80*x-160*d-48*roll)*sx,
       roll*sy,d*sy,(80*y-160*roll+48*d)*sy)
    chip=rgb.transform((320,144),Image.Transform.AFFINE,T,resample=Image.Resampling.BILINEAR)
    g=np.asarray(chip.convert("L"),np.int16)
    picks=[]
    for score,u,v,s in v11.lines(g):
        # Extend a segment toward the midline; check for a plausible whisker origin.
        root=v+(160-u)*s/4
        if 22<abs(u-160)<137 and -40<root<65:
            picks.append([score,u,v,s])
    bilateral=len({u<160 for score,u,v,s in picks})==2
    fan=bilateral and sum(a[0] for a in picks)>680
    return dict(**t,score=base["score"],fan=fan,picks=picks,
                branch="fan" if fan else "base",prediction="cat" if fan else base["prediction"])
