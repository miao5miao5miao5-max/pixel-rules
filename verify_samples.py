"""Replay the two open photos and the three Bowie rotation diagnostics."""
import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
from predict import load,v3,v11,snout

def verify(directory,name,result):
    expected=json.loads((directory/(name+'.json')).read_text())
    actual=json.loads(json.dumps(result,allow_nan=False))
    if actual!=expected:raise ValueError(f"Trace mismatch: {directory.name}/{name}")
    print(directory.name,name,actual["prediction"],actual.get("score",actual.get("center_mass")),actual["branch"])

def turn(im):
    return im.rotate(10,resample=Image.Resampling.BILINEAR)

for name in ['lights','bowie']:
    folder=Path(__file__).resolve().parent/'examples'/name
    path=folder/'input.png'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=json.loads((folder/'credit.json').read_text())['input_sha256']:
        raise ValueError("Photo hash mismatch")
    rgb=load(path)
    for module in (v3,v11,snout):
        verify(folder,module.__name__,module.classify(rgb))
    if name=='bowie':
        verify(folder,'tilt',v11.classify(turn(rgb)))
        w,h=rgb.size
        p=int(max(w,h)*.14)+2
        reflected=Image.fromarray(np.pad(np.asarray(rgb),((p,p),(p,p),(0,0)),mode='reflect'))
        verify(folder,'reflect',v11.classify(turn(reflected).crop((p,p,p+w,p+h))))
        a=np.asarray(rgb).copy()
        a[-6:]=a[-7]
        verify(folder,'edge_control',v11.classify(turn(Image.fromarray(a))))
