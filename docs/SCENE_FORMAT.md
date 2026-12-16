# Scene format

A scene is a folder with a `scene.json` and the reference images it points to. `inference.py --scene <folder>` reads it, renders the blocking guidance, and generates one video per shot. Paths inside the file are relative to the folder of the `scene.json`.

```
my_scene/
  scene.json
  refs/actor_A.png          one image per actor
  refs/actor_B.png
  refs/background_0.png     one image per shot
  refs/background_1.png
```

The fastest way in is to copy [`examples/dialogue/scene.json`](../examples/dialogue/scene.json) and change it. `python inference.py --scene my_scene --out outputs/check --guidance_only` renders the guidance videos without any weights, so you can check the blocking and the camera before you generate.

## Top level

```json
{
  "name": "dialogue",
  "actors": {
    "A": {"ref": "refs/actor_A.png"},
    "B": {"ref": "refs/actor_B.png"}
  },
  "shots": [ ... ]
}
```

| Key | Meaning |
| --- | --- |
| `name` | Optional. Defaults to the folder name. |
| `actors` | The cast of the scene. Keys are the actor letters used everywhere else (`A`, `B`, ...). `ref` is the appearance reference of that actor. |
| `shots` | The shots in order. The model generates them jointly, as one scene. |
| `base` | Optional. Path to the scene this one is an edit of, see [Editing a scene](#editing-a-scene). |

**Length.** The model was trained on scenes of 81 frames in total at 16 fps and 832 x 480, split into one to three shots. Other totals run, but they are outside what the model has seen and `inference.py` prints a note. A shot can have any number of frames. Each shot is padded to 4n + 1 frames inside the model and cut back after decoding.

## Reference images

- **Actor reference.** One person on a white background, or a PNG with an alpha channel (it is composited on white). Any size, the image is fitted into the frame. The actor keeps this appearance in every shot they are in.
- **Background reference.** One image per shot that shows the set without people, from roughly the viewpoint of that shot. It is resized to cover 832 x 480. In the paper these are frames of the reference scene with the people removed by inpainting.

## Coordinates

Everything in a scene file lives in one scene frame with OpenCV axes.

| Axis | Direction |
| --- | --- |
| `+x` | right |
| `+y` | **down**. People stand upright along `-y`, so a camera 1.5 above the floor is at `y = -1.5`. |
| `+z` | forward |

- Units are free as long as they are consistent. Meters are the natural choice.
- The floor does not have to be at `y = 0`. The floor patch of the guidance is drawn at the height of the actors' soles.
- **`yaw`** turns a person about the vertical axis, in degrees. `0` faces `+z`, `90` faces `+x`, `-90` faces `-x`, `180` faces `-z`. For a camera that looks along `+z`, a person with yaw `180` looks into the camera, yaw `0` shows their back, yaw `90` looks to screen right.
- **Camera angles** are `pan_deg` (positive turns to the right, `0` looks along `+z`), `tilt_deg` (positive looks up) and `roll_deg` (positive is clockwise).

## Shots

```json
{
  "frames": 33,
  "location": "a small kitchen at night",
  "actions": {"A": "leans on the counter and listens", "B": "steps closer and speaks"},
  "background": "refs/background_0.png",
  "depth_median": 4.0,
  "camera": { ... },
  "people": { ... },
  "palette": { ... }
}
```

| Key | Meaning |
| --- | --- |
| `frames` | Number of frames of the shot. |
| `location`, `actions` | The caption parts, see [Captions](#captions). |
| `caption` | Optional. A full caption that replaces `location` and `actions`. |
| `background` | Background reference of the shot. |
| `camera` | Camera path, see [Camera](#camera). |
| `people` | Blocking of the actors that are in the shot, see [People](#people). Actors that are not listed are not in the shot. |
| `palette` | Optional color palette, see [Palette](#palette). |
| `depth_median` | Optional but recommended. Median scene depth of the first frame of the shot, in scene units, in other words how far away the bulk of the picture is. Camera translations are divided by this number before they reach the model. Without it the distance from the camera to the actors is used. A shot without people must have it. |
| `camera_condition` | Optional, default `true`. `false` withholds the camera path from the model for this shot, which then falls back to what the guidance video and the caption imply. |

### Captions

The model was trained with captions of one fixed layout, so the caption of a shot is composed for you.

```
Actor A. Actor B. Now: a small kitchen at night. Actor A leans on the counter and listens. Actor B steps closer and speaks.
```

It lists the actors of the shot, then `Now:` with the `location`, then one sentence per entry of `actions`. Write an action as a verb phrase without the subject. If you pass `caption` yourself, keep this layout and the `Actor A` names.

### Camera

A camera is a list of keys. Values are interpolated between keys and held before the first and after the last one.

```json
"camera": {
  "fov_x_deg": 45,
  "ease": "linear",
  "keys": [
    {"t": 0,  "pos": [0.0, -1.4, 0.0], "look_at": [0.0, -1.2, 3.0]},
    {"t": 32, "pos": [0.0, -1.4, 0.6], "look_at": [0.0, -1.2, 3.0]}
  ]
}
```

| Key | Meaning |
| --- | --- |
| `t` | Frame index inside the shot, starting at 0. |
| `pos` | Camera position. |
| `look_at` | The point the camera looks at. When every key has one, the target point itself is interpolated, so the camera keeps looking at it while it moves. |
| `pan_deg`, `tilt_deg` | Use these instead of `look_at` to give the direction as angles. |
| `roll_deg` | Optional roll, default 0. |
| `fov_x_deg` | Horizontal field of view. Set it for the whole camera or per key (a zoom). Default 45. |
| `ease` | `"linear"` (default) or `"smooth"` for ease-in and ease-out between keys. |

For a camera path that comes from an estimator, give the poses directly.

```json
"camera": {"file": "camera_0.npz"}
```

The file holds `c2w` with shape `[T, 4, 4]` (camera-to-scene matrices, OpenCV camera axes) and optionally `K` with shape `[T, 3, 3]` or `[1, 3, 3]` (intrinsics in pixels of an 832 x 480 frame). Without `K` the field of view comes from `fov_x_deg`. The same arrays can be written inline as `"c2w"` and `"K"`.

### People

Each person of a shot is drawn as two boxes, body and head, built from where they stand, how tall they are and where they face.

```json
"people": {
  "A": {"height": 1.70, "keys": [{"t": 0, "pos": [-0.6, 0.0, 3.0], "yaw": 90}]},
  "B": {"height": 1.75, "keys": [{"t": 0,  "pos": [0.9, 0.0, 3.0], "yaw": -90},
                                 {"t": 24, "pos": [0.6, 0.0, 3.0], "yaw": -90}]}
}
```

| Key | Meaning |
| --- | --- |
| `height` | Full height of the person. For someone sitting or crouching, give the height they take up. It can also be set per key. |
| `keys[].t` | Frame index inside the shot. |
| `keys[].pos` | The point on the floor under the person. |
| `keys[].yaw` | Facing direction in degrees, see [Coordinates](#coordinates). `null` leaves the orientation open and the box is drawn without a facing direction. |
| `ease` | `"linear"` (default) or `"smooth"`. |
| `frames` | Optional `[first, last]`. The person is in the picture only during these frames (an entrance or an exit). |
| `neck`, `width`, `depth`, `head_width`, `head_depth` | Optional body proportions as fractions of the height. Defaults 0.79, 0.42, 0.26, 0.13, 0.15. |

The box colors encode the body side, the height and front against back, so the guidance video shows which way each person faces. The colors are fixed by the renderer and are not something to set.

Boxes from an estimator can be passed per frame with `{"file": "person_A_0.npz"}`. The file holds `body_center`, `body_extents`, `head_center`, `head_extents` with shape `[T, 3]` (extents are full sizes in the order height, width, depth), `yaw` with shape `[T]` (NaN where the orientation is unknown) and optionally a boolean `present` with shape `[T]`.

### Palette

The palette steers the color tone of a shot. It is a set of 8 colors with weights. Give it for every shot or for none.

```json
"palette": {"rgb": [[24, 20, 19], [58, 42, 34], [98, 68, 48], [146, 104, 70],
                    [194, 156, 112], [228, 206, 168], [66, 80, 88], [34, 46, 56]],
            "w": [0.22, 0.20, 0.16, 0.12, 0.10, 0.06, 0.08, 0.06]}
```

| Form | Meaning |
| --- | --- |
| `{"rgb": [...], "w": [...]}` | sRGB colors from 0 to 255 and their shares of the picture. The weights are normalized, and equal when `w` is left out. |
| `{"lab": [...], "w": [...]}` | The same in CIELAB. |
| `{"from": "reference_shot.mp4"}` | The palette is extracted from a clip or an image. |

`python tools/extract_palette.py --input reference_shot.mp4 --out palette.json --image palette.png` writes the palette of a clip in the `lab` form, so that you can look at it or change single colors by hand.

## Editing a scene

An edit is a second scene file that changes something and names the original as its `base`.

```json
{
  "name": "dialogue_camera_edit",
  "base": "../dialogue/scene.json",
  "actors": { ... },
  "shots": [ ... ]
}
```

Copy the original file, add `base`, and change what you want to edit.

| Edit | Change |
| --- | --- |
| Camera | The `camera` of a shot. |
| Blocking | `pos`, `yaw`, `height` or `frames` of a person. Adjust the matching `actions` text when the action changes with it. |
| Color | The `palette`. |
| Cast or set | The `ref` of an actor or the `background` of a shot. |

`base` matters for camera and blocking edits. The reference grid of each shot is placed from the camera and the people of the unedited shot. With `base`, the grid, the depth shading of the boxes and `depth_median` stay locked to the original, so a moved camera is seen against the unchanged grid and a moved box is seen as a moved person. Without `base` the edited scene is treated as a new scene and the grid is placed again from scratch. The edited scene needs the same number of shots as its base.

[`examples/dialogue_camera_edit`](../examples/dialogue_camera_edit/scene.json) and [`examples/dialogue_blocking_edit`](../examples/dialogue_blocking_edit/scene.json) are two edits of the `dialogue` example.

## What the model has seen

Results are most reliable inside the range of the training scenes.

- 81 frames in total at 16 fps, split into one to three shots.
- Cameras that start roughly level. A shot whose first frame has a strong tilt or roll is outside that range.
- People drawn as upright boxes on one floor level. Lying figures and large height differences between people have no box form here.
