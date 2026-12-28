"""Rescue compact, light muzzles and veto broad dark noses with warm tongues."""
import numpy as np
from scipy.ndimage import uniform_filter as blur
import shape,fans,v3

def classify(rgb):
    t=fans.classify(rgb)
    face,_=shape.head(rgb)
    g=face.mean(axis=2)
    skin=np.percentile(g[16:125],75)
    eye=np.mean([np.min(blur(g[36:61,x-12:x+12],9)) for x in [32,96]])
    nose=blur(g,14)[72:120,48:81]
    large=float(np.mean(nose < (skin+eye)*.5))
    r,y,b=face[100:165,36:92].transpose(2,0,1)
    flesh=(r>125)&(r-y>36)&(b>=y-12)&(r>b)
    tongue=float(blur(flesh.astype(float),17).max())
    if tongue>.75 and large>.25:
        t.update(prediction='dog',branch='tongue')
    elif large<.10 and eye<.6*skin and v3.classify(rgb)['prediction']=='cat':
        t.update(prediction='cat',branch='small_nose')
    return dict(**t,skin=float(skin),eye=float(eye),large=large,tongue=tongue)
