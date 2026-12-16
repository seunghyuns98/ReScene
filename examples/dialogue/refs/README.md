# Reference images of the example

The example scene expects five images in this folder. They are not part of the repository, so put your own here before you generate.

| File | Content |
| --- | --- |
| `actor_A.png` | Actor A. One person on a white background, or a PNG with an alpha channel. |
| `actor_B.png` | Actor B, same form. |
| `background_0.png` | The set of shot 0 without people (the two-shot, seen from the front). |
| `background_1.png` | The set behind actor A as seen in shot 1. |
| `background_2.png` | The set behind actor B as seen in shot 2. |

Backgrounds are resized to cover 832 x 480. The captions of the example say "a small kitchen at night", so change `location` in the three `scene.json` files of the examples if your set is something else.

The guidance videos can be rendered without these images.

```
python inference.py --scene examples/dialogue --out outputs/dialogue --guidance_only
```
