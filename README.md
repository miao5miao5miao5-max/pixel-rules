# Cats and dogs from pixels

Can a hand-written image program recognize cats and dogs without training? On 500 newly reserved, roughly front-facing photographs it got **327 right (65.4%)**. Better cat recall came at a cost in dogs. Both species fell short of the 70% goal.

## Try it locally

Tested with Python 3.9.6 on macOS. From this folder, with Python 3.9:

```sh
python3.9 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B verify_samples.py
.venv/bin/python -B predict.py snout examples/lights/input.png
.venv/bin/python -B predict.py v11 examples/bowie/input.png
.venv/bin/python -B predict.py v3 examples/lights/input.png
```

Use your own photo in place of the last argument: one real cat or dog, near frontal, both eyes visible, no manual crop. The loader applies EXIF orientation, converts to 8-bit RGB and discards metadata. The rules use only the full frame. JSON records measurements and the predicted species; scores are not probabilities. The verifier checks the two file hashes and all nine archived output traces, including three rotation diagnostics. The example photos are open development cases, not test cases. This package reproduces the examples, not the private test run.

## What changed

* **v3** counts dense connected-looking shadow in a central patch and directly below it. It often mistakes dark fur for a nose.
* **v11** compares bright thin lines across the frame with the same response on a transposed image. It predicts cat above 120. Fences, fur and even a photo border can count as lines.
* **snout** falls back to v3 when no horizontal peak survives. It estimates a tilted eye pair from local darkness, a lighter bridge and bilateral similarity. It tests lines extending toward the estimated muzzle. A dark broad patch with a pink region below can override the result to dog; a light muzzle with dark eyes and v3 agreement can override it to cat. False eye pairs and pale dog noses remain problems. No learned weights, sample lookup, supplied landmarks or training data are used at inference.

## Results

Correct out of the indicated class count. Development was reused to design rules. The prior test is historical only, separate from the fresh evaluation.

| Data | Rule | Cats | Dogs | Total |
|---|---|---:|---:|---:|
| Open development | v3 | 67/109 | 65/109 | 132/218 |
| Open development | v11 | 61/109 | 86/109 | 147/218 |
| Open development | snout | 83/109 | 76/109 | 159/218 |
| Prior test | v3 | 291/500 | 321/500 | 612/1,000 |
| Prior test | v11 | 247/500 | 351/500 | 598/1,000 |
| Fresh test | v3 | 155/250 | 155/250 | 310/500 |
| Fresh test | v11 | 128/250 | 178/250 | 306/500 |
| Fresh test | snout | 166/250 | 161/250 | 327/500 |

Fresh test: 84 cats called dogs, 89 dogs called cats. Overall Wilson 95% interval 61.1–69.4%. Against v11, 43 cat errors corrected and 5 introduced, 5 dog errors corrected and 22 introduced. Net +4.2 percentage points (paired approximate 95% interval +0.8 to +7.6). Against v3, 103 corrected and 86 introduced (+3.4 points, −2.0 to +8.8). No general superiority claim.

A single curator saw candidate thumbnails before random reservation. Different author groups, no access to selected inputs during design, one frozen challenger and two fixed controls. Flickr photos came from Open Images; only cats needed supplemental source data. Size, source, pose and curation biases limit transfer. The intervals reflect sampling variation, not those biases.

## Two development examples and photo credits

* [“lights on”](https://www.flickr.com/photos/kopyshev/5672657303) by E.Kopyszew, [original image](https://farm7.staticflickr.com/5150/5672657303_13e5895604_o.jpg), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). v3 predicts dog (63/63 shadow, 35/36 below); v11 predicts cat (2590 − 1736 = 854); snout retains cat.
* [“Bowie Kitty”](https://www.flickr.com/photos/9805072@N03/2077346286) by Trey Muñoz, [original image](https://farm8.staticflickr.com/2097/2077346286_9ed409bfec_o.jpg), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). v3 predicts cat; v11 finds no lines and predicts dog. Snout predicts cat. Rotate 10° counterclockwise on a fixed black canvas and v11 finds a line near the lower border (152). Replacing six bottom rows with the seventh from bottom before rotation removes the peak (0). A correct prediction can have the wrong cause.

Both images are Open Images renditions, oriented and converted to RGB PNG without metadata, no crop. The rotation diagnostics use bilinear interpolation with black or reflected borders; the row replacement is diagnostic only. Per-photo records, attribution URLs and hashes are in each example's credit.json. The photo licenses apply to the photos. No code license is specified.

## Size and reproducibility

Raw UTF-8 source bytes including constants, comments and helpers: v3 2,781; v11 1,572; snout **9,113** (v3.py, v11.py, shape.py, defer.py, fans.py, snout.py in that order, SHA-256 of concatenation `9ff1c13134a2f0962fcf8e5763a347ec4243f78a42bffb6acbdab0e5dadb1a74`). The shared command and image loader adds 456 bytes: **9,569 runnable source bytes**, or **9,611** including requirements.txt. Check with `wc -c v3.py v11.py shape.py defer.py fans.py snout.py predict.py requirements.txt`. No model files. Sizes exclude documentation, sample files, verifier, interpreter and external packages: Pillow 11.3.0, NumPy 2.0.2 and SciPy 1.13.1.
