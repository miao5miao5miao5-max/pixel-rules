"""Run a pixel rule on one full photograph; emit its measurements as JSON."""
import sys,json
from PIL import Image,ImageOps
import v3,v11,snout

def load(path):
    with Image.open(path) as image:
        rgb=ImageOps.exif_transpose(image).convert("RGB")
        rgb.info.clear()
        return rgb

if __name__=="__main__":
    model={"v3":v3,"v11":v11,"snout":snout}[sys.argv[1]]
    print(json.dumps(model.classify(load(sys.argv[2])),allow_nan=False))
