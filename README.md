<h1 align="center">ReScene: Editable Cinematic Transfer from a Reference Scene</h1>

<p align="center">
  <a href="https://www.seunghyunshin.com/index.html">Seunghyun Shin</a><sup>1</sup>&nbsp;&nbsp;
  Sangeyl Lee<sup>2</sup>&nbsp;&nbsp;
  <a href="https://shoxedqbbb.github.io/">Seungho Park</a><sup>2</sup>&nbsp;&nbsp;
  <a href="https://vvsjeon.github.io/">Wooseok Jeon</a><sup>2</sup>&nbsp;&nbsp;
  <a href="https://sites.google.com/site/hgjeoncv/">Hae-Gon Jeon</a><sup>2,†</sup>
</p>

<p align="center"><sup>1</sup>GIST&nbsp;&nbsp;&nbsp;<sup>2</sup>Yonsei University&nbsp;&nbsp;&nbsp;<sup>†</sup>Corresponding author</p>

<p align="center">
  <a href="https://seunghyuns98.github.io/ReScene/"><b>Project page and videos</b></a>
  &nbsp;|&nbsp;
  <a href="https://arxiv.org/abs/2612.23980"><b>arXiv</b></a>
</p>

ReScene transfers the directing of a reference scene to new actors and backgrounds. The directing is kept as three separate factors, actor blocking, camera movement and color palette, so each one can be edited while the others stay fixed. All shots of a scene are generated jointly.

This repository holds the inference code. You describe a scene in one JSON file, and the code renders the guidance video the model is conditioned on and generates the shots.

<p align="center"><img src="docs/blocking_to_video.gif" width="100%" alt="Blocking guidance video on the left and the scene generated from it on the right, three shots played in sync"></p>
<p align="center"><sub>The blocking guidance the model is conditioned on (left) and the scene it generates (right), played in sync over three shots. Every actor is an oriented head and body volume, drawn against a world-fixed grid so that actor motion and camera motion read differently. The clip is one of the results on the <a href="https://seunghyuns98.github.io/ReScene/">project page</a>.</sub></p>

## Status

| Part | State |
| --- | --- |
| Inference code, scene format, examples | Released here |
| ReScene weights | Coming soon |
| Extraction of the directing factors from a reference video | Not included yet, see [Limitations](#limitations) |

This is a cleaned-up packaging of our research code. The guidance renderer and the whole code path are covered by `tools/selftest.py`, which runs a tiny random model on the CPU. A full run with the 14B weights has not been repeated from this packaged version yet, so please open an issue if something does not work.

## Installation

ReScene is built on [Wan2.1-VACE-14B](https://huggingface.co/Wan-AI/Wan2.1-VACE-14B) and uses the official Wan2.1 code as a library.

```bash
git clone https://github.com/seunghyuns98/ReScene.git
cd ReScene

# the Wan2.1 code and its requirements
git clone https://github.com/Wan-Video/Wan2.1.git third_party/Wan2.1
pip install -r third_party/Wan2.1/requirements.txt
pip install -r requirements.txt

# the base model
huggingface-cli download Wan-AI/Wan2.1-VACE-14B --local-dir checkpoints/Wan2.1-VACE-14B
```

- We used Python 3.11 and PyTorch 2.8.
- `flash_attn` from the Wan2.1 requirements is optional. ReScene routes attention through PyTorch's scaled dot-product attention.
- Put the ReScene weights at `checkpoints/rescene_14b.safetensors` once they are released.

Check the installation with the self-test. It needs no weights and no GPU and takes about a minute.

```bash
python tools/selftest.py --wan_repo third_party/Wan2.1
```

## Quick start

**1. Render the guidance of the example.** This needs no weights and no reference images.

```bash
python inference.py --scene examples/dialogue --out outputs/dialogue --guidance_only
```

**2. Add reference images.** The example ships without images. Put your own into `examples/dialogue/refs/` as listed in [its README](examples/dialogue/refs/README.md), one image per actor and one background per shot.

**3. Generate.**

```bash
python inference.py --scene examples/dialogue --out outputs/dialogue \
    --wan_repo third_party/Wan2.1 \
    --base checkpoints/Wan2.1-VACE-14B \
    --ckpt checkpoints/rescene_14b.safetensors
```

| Output | Content |
| --- | --- |
| `scene.mp4` | The generated scene, all shots in order |
| `shot_<i>.mp4` | Each generated shot |
| `guidance_shot_<i>.mp4` | The blocking guidance video of each shot |
| `palette_shot_<i>.png` | The color reference image of each shot |
| `run.json` | Captions, settings and the routing summary of the run |

The defaults are the settings behind our results, 25 steps, guidance scale 5.0, flow shift 16.0 and seed 42, at 832 x 480 and 16 fps with 81 frames per scene. They can be changed with `--steps`, `--guide`, `--shift` and `--seed`.

## Describing a scene

A scene is a folder with a `scene.json` and its reference images. The file lists the actors and, for each shot, the caption parts, the camera path, where each actor stands and faces, and the color palette.

```json
{
  "actors": {"A": {"ref": "refs/actor_A.png"}, "B": {"ref": "refs/actor_B.png"}},
  "shots": [
    {
      "frames": 33,
      "location": "a small kitchen at night",
      "actions": {"A": "leans on the counter and listens", "B": "steps closer and speaks"},
      "background": "refs/background_0.png",
      "camera": {"fov_x_deg": 45, "keys": [
        {"t": 0,  "pos": [0.0, -1.4, 0.0], "look_at": [0.0, -1.2, 3.0]},
        {"t": 32, "pos": [0.0, -1.4, 0.6], "look_at": [0.0, -1.2, 3.0]}]},
      "people": {
        "A": {"height": 1.70, "keys": [{"t": 0, "pos": [-0.6, 0.0, 3.0], "yaw": 90}]},
        "B": {"height": 1.75, "keys": [{"t": 0, "pos": [0.9, 0.0, 3.0], "yaw": -90},
                                       {"t": 24, "pos": [0.6, 0.0, 3.0], "yaw": -90}]}},
      "palette": {"from": "reference_shot.mp4"}
    }
  ]
}
```

| Input | Role |
| --- | --- |
| Actor references | Who appears. One image per actor, kept across all shots. |
| Background references | Where the scene takes place. One image per shot. |
| Actor blocking | Position, height and facing direction of each actor over time, rendered as oriented head and body volumes. |
| Camera movement | The camera path of each shot, rendered with the volumes against the grid and also given to the model as poses. |
| Color palette | Eight colors with weights per shot, given to the model as a color reference image. |
| Captions | Composed from the location and one action phrase per actor. |

Camera paths and actor volumes can also be passed as per-frame arrays, which is the form an estimator delivers. The full reference with the coordinate conventions is in [docs/SCENE_FORMAT.md](docs/SCENE_FORMAT.md).

## Editing

An edit is a second scene file that changes one factor and names the original scene as its `base`. The grid stays locked to the original, so a changed camera is seen against the unchanged grid and a moved volume is seen as a moved actor.

<p align="center"><img src="docs/edit_camera.gif" width="698" alt="Camera edit. Guidance on top and generated scene below, original on the left and edited on the right"></p>
<p align="center"><sub>Camera edit. In the third shot the camera now pulls back. The top row is the guidance before and after the edit, the bottom row the scene generated from each.</sub></p>

<p align="center"><img src="docs/edit_blocking.gif" width="698" alt="Blocking edit. Guidance on top and generated scene below, original on the left and edited on the right"></p>
<p align="center"><sub>Blocking edit. In the third shot the actor now turns around and ends with their back to the camera, which the guidance shows as a turning volume. Both edits are results from the <a href="https://seunghyuns98.github.io/ReScene/">project page</a>.</sub></p>

The bundled example comes with a camera edit and a blocking edit of its own. Their guidance is rendered with

```bash
python inference.py --scene examples/dialogue_camera_edit   --out outputs/camera_edit   --guidance_only
python inference.py --scene examples/dialogue_blocking_edit --out outputs/blocking_edit --guidance_only
```

| Edit | What to change in the scene file |
| --- | --- |
| Camera movement | The `camera` of a shot |
| Actor blocking | `pos`, `yaw`, `height` or `frames` of a person, and the matching action phrase |
| Color palette | The `palette` of a shot |
| Actors and backgrounds | The `ref` of an actor or the `background` of a shot |

## Tools

| Tool | Use |
| --- | --- |
| `tools/selftest.py` | Runs the whole inference path with a tiny random model on the CPU |
| `tools/extract_palette.py` | Extracts the palette of a clip or an image as JSON and as the color reference image |
| `tools/export_weights.py` | Turns a training checkpoint into a weight file for `inference.py` |

## Repository layout

```
inference.py            scene folder -> guidance videos -> generated shots
rescene/scene.py        scene file, camera and actor keys, shot frames, model inputs
rescene/guidance.py     renderer of the blocking guidance video
rescene/palette.py      palette extraction and the color reference image
rescene/routing.py      which reference each region of each shot may attend to
rescene/model.py        the control module on top of Wan2.1-VACE
rescene/wan_patch.py    joint multi-shot forward pass through the Wan2.1 code
rescene/sampler.py      weights, text encoder, VAE, sampling loop
docs/SCENE_FORMAT.md    scene file reference
examples/               one scene and two edits of it
tools/                  self-test, palette extraction, weight export
```

## Limitations

- **Reference video to scene file.** In the paper the directing factors come from a reference scene through off-the-shelf estimators. That extraction is not part of this release. The scene file is the interface, and estimator outputs can be passed as per-frame arrays.
- **Memory.** We ran the 14B model on a single GPU with 96 GB of memory. The code keeps the whole model on one GPU and has no offloading option.
- **Range.** The model was trained on scenes of 81 frames with one to three shots. Other lengths run but are outside what it has seen.
- **Reference images.** The examples ship without actor and background images.

## Citation

```bibtex
@article{shin2026rescene,
  title   = {ReScene: Editable Cinematic Transfer from a Reference Scene},
  author  = {Shin, Seunghyun and Lee, Sangeyl and Park, Seungho and Jeon, Wooseok and Jeon, Hae-Gon},
  journal = {arXiv preprint arXiv:2612.23980},
  year    = {2026}
}
```

## Acknowledgements

ReScene builds on [Wan2.1](https://github.com/Wan-Video/Wan2.1) and [VACE](https://github.com/ali-vilab/VACE). The base model and its code are released by their authors under their own licenses.
