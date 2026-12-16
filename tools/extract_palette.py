"""Color palette of a clip or an image, in the form a scene file takes as "palette".

  python tools/extract_palette.py --input reference_shot.mp4 --out palette.json --image palette.png

The same extraction runs inside inference.py when a shot says  "palette": {"from": "reference_shot.mp4"} ; use this tool when you want to
look at the palette or edit its colors by hand before generation."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from rescene import io as IO  # noqa: E402
from rescene import palette as PAL  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="extract the 8-color palette of a clip or an image")
    ap.add_argument("--input", required=True, help="a video clip (one shot) or an image")
    ap.add_argument("--out", default=None, help="palette .json (printed when omitted)")
    ap.add_argument("--image", default=None, help="also write the palette image the model sees (.png)")
    ap.add_argument("--colors", type=int, default=PAL.N_COLORS, help="number of colors (the model was trained with 8)")
    a = ap.parse_args()

    pal = PAL.extract(IO.read_frames(a.input), a.colors)
    rgb = PAL.lab_to_srgb_u8(pal["lab"])
    out = {"lab": [[round(float(x), 2) for x in c] for c in pal["lab"]], "w": [round(float(x), 4) for x in pal["w"]],
           "rgb_preview": [[int(x) for x in c] for c in rgb]}
    text = "{\n" + ",\n".join(f' "{k}": {json.dumps(v)}' for k, v in out.items()) + "\n}"  # one line per entry
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"palette of {len(out['w'])} colors -> {a.out}")
    else:
        print(text)
    if a.image:
        IO.write_image(a.image, PAL.render_full(pal["lab"], pal["w"]))
        print(f"palette image -> {a.image}")


if __name__ == "__main__":
    main()
