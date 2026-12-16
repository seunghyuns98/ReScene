"""Scene description (scene.json, docs/SCENE_FORMAT.md) -> guidance videos -> the record the model consumes.

A scene file is written in one SCENE FRAME (OpenCV axes: +x right, +y DOWN, +z forward; people stand upright along -y).  For each shot the
blocking is moved into the model's SHOT FRAME: origin at the position of the shot's reference camera at its first frame, panned like that
camera, level.  The reference camera of a shot is its own camera, or, when the scene is an edit of another scene ("base"), the camera of
the same shot of the base scene, so that an edited camera or box is seen against the unchanged grid of the original set-up."""
import json
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import guidance as G
from . import io as IO
from . import palette as PAL
from . import routing

DEFAULT_FOV_X = 45.0


# ------------------------------------------------------------------------------------------------------------------------------ file
def load_scene(path):
    path = os.path.join(path, "scene.json") if os.path.isdir(path) else path
    with open(path, encoding="utf-8") as f:
        scene = json.load(f)
    scene["_root"] = os.path.dirname(os.path.abspath(path))
    scene.setdefault("name", os.path.basename(scene["_root"]))
    actors = scene.get("actors") or {}
    if not scene.get("shots"):
        raise ValueError("scene: 'shots' is empty")
    for si, sh in enumerate(scene["shots"]):
        if int(sh.get("frames", 0)) < 1:
            raise ValueError(f"shot {si}: 'frames' must be >= 1")
        for key in ("camera", "background"):
            if key not in sh:
                raise ValueError(f"shot {si}: '{key}' is missing")
        for a in sh.get("people") or {}:
            if a not in actors:
                raise ValueError(f"shot {si}: person '{a}' is not listed in 'actors'")
    with_pal = [("palette" in sh and sh["palette"] is not None) for sh in scene["shots"]]
    if any(with_pal) and not all(with_pal):
        raise ValueError("scene: give a palette for every shot or for none (the palette condition is dropped for the whole scene)")
    return scene


def _path(scene, p):
    return p if os.path.isabs(p) else os.path.join(scene["_root"], p)


def captions(scene):
    """one caption per shot: 'caption', or composed from 'location' and 'actions' in the layout of the training captions"""
    out = []
    for si, sh in enumerate(scene["shots"]):
        if sh.get("caption"):
            out.append(sh["caption"].strip())
            continue
        if "location" not in sh:
            raise ValueError(f"shot {si}: give 'caption', or 'location' with 'actions'")
        letters = sorted(sh.get("people") or {})
        acts = sh.get("actions") or {}
        parts = [f"Actor {a}." for a in letters] + [f"Now: {sh['location'].strip().rstrip('.')}."]
        parts += [f"Actor {a} {acts[a].strip().rstrip('.')}." for a in letters if acts.get(a)]
        out.append(" ".join(parts))
    return out


# ------------------------------------------------------------------------------------------------------------------- key interpolation
def _interp(ts, vals, T, ease="linear"):
    """keys at frames ts with values vals [n, ...] -> [T, ...]; constant before the first and after the last key"""
    ts = np.asarray(ts, np.float64)
    vals = np.asarray(vals, np.float64).reshape(len(ts), -1)
    order = np.argsort(ts, kind="stable")
    ts, vals = ts[order], vals[order]
    t = np.arange(T, dtype=np.float64)
    if len(ts) == 1:
        return np.repeat(vals, T, 0)
    i = np.clip(np.searchsorted(ts, t, side="right") - 1, 0, len(ts) - 2)
    u = np.clip((t - ts[i]) / np.maximum(ts[i + 1] - ts[i], 1e-9), 0, 1)
    if ease == "smooth":
        u = u * u * (3 - 2 * u)
    return vals[i] * (1 - u[:, None]) + vals[i + 1] * u[:, None]


def _unwrap_deg(a):
    return np.degrees(np.unwrap(np.radians(np.asarray(a, np.float64))))


# ---------------------------------------------------------------------------------------------------------------------------- camera
def _rot(pan, tilt, roll):
    """camera-to-scene rotation, columns = (right, down, forward); pan to the right, tilt up, roll clockwise, degrees"""
    a, e, r = np.radians(pan), np.radians(tilt), np.radians(roll)
    f = np.array([np.sin(a) * np.cos(e), -np.sin(e), np.cos(a) * np.cos(e)])
    right = np.array([np.cos(a), 0.0, -np.sin(a)])
    down = np.cross(f, right)
    return np.stack([np.cos(r) * right + np.sin(r) * down, -np.sin(r) * right + np.cos(r) * down, f], 1)


def _pan_tilt(f):
    f = np.asarray(f, np.float64)
    f = f / max(np.linalg.norm(f), 1e-12)
    pan = float(np.degrees(np.arctan2(f[0], f[2]))) if abs(f[0]) + abs(f[2]) > 1e-9 else 0.0
    return pan, float(np.degrees(np.arcsin(np.clip(-f[1], -1, 1))))


def _K(fov_x, T):
    fov = np.broadcast_to(np.asarray(fov_x, np.float64), (T,))
    fx = (G.W / 2) / np.tan(np.radians(fov) / 2)
    K = np.tile(np.eye(3), (T, 1, 1))
    K[:, 0, 0] = K[:, 1, 1] = fx
    K[:, 0, 2], K[:, 1, 2] = G.W / 2, G.H / 2
    return K


def camera_arrays(spec, T, scene):
    """-> K [T, 3, 3] (pixels at 832 x 480), c2w [T, 4, 4] in the scene frame"""
    if "file" in spec or "c2w" in spec:
        src = np.load(_path(scene, spec["file"])) if "file" in spec else spec
        c2w = np.asarray(src["c2w"], np.float64).reshape(-1, 4, 4)
        if len(c2w) < T:
            raise ValueError(f"camera: {len(c2w)} poses for {T} frames")
        if "K" in src:
            K = np.asarray(src["K"], np.float64).reshape(-1, 3, 3)
            K = np.repeat(K, T, 0) if len(K) == 1 else K
        else:
            K = _K(spec.get("fov_x_deg", DEFAULT_FOV_X), T)
        return K[:T].copy(), c2w[:T].copy()
    keys = spec.get("keys")
    if not keys:
        raise ValueError("camera: give 'keys', or 'c2w' / 'file'")
    ease = spec.get("ease", "linear")
    ts = [k.get("t", 0) for k in keys]
    pos = _interp(ts, [k["pos"] for k in keys], T, ease)
    fov = _interp(ts, [k.get("fov_x_deg", spec.get("fov_x_deg", DEFAULT_FOV_X)) for k in keys], T, ease)[:, 0]
    roll = _interp(ts, [k.get("roll_deg", 0.0) for k in keys], T, ease)[:, 0]
    if all("look_at" in k for k in keys):  # the target point is interpolated, so the camera keeps looking at it while it moves
        tgt = _interp(ts, [k["look_at"] for k in keys], T, ease)
        pt = np.array([_pan_tilt(tgt[t] - pos[t]) for t in range(T)])
        pan, tilt = _unwrap_deg(pt[:, 0]), pt[:, 1]
    else:
        pk = [_pan_tilt(np.asarray(k["look_at"], np.float64) - np.asarray(k["pos"], np.float64)) if "look_at" in k
              else (float(k.get("pan_deg", 0.0)), float(k.get("tilt_deg", 0.0))) for k in keys]
        order = np.argsort(np.asarray(ts, np.float64), kind="stable")
        pans = np.empty(len(keys))
        pans[order] = _unwrap_deg([pk[i][0] for i in order]) if any("look_at" in k for k in keys) else [pk[i][0] for i in order]
        pan = _interp(ts, pans, T, ease)[:, 0]
        tilt = _interp(ts, [p[1] for p in pk], T, ease)[:, 0]
    c2w = np.tile(np.eye(4), (T, 1, 1))
    for t in range(T):
        c2w[t, :3, :3] = _rot(pan[t], tilt[t], roll[t])
        c2w[t, :3, 3] = pos[t]
    return _K(fov, T), c2w


# ---------------------------------------------------------------------------------------------------------------------------- people
def track_arrays(spec, T, scene):
    """one person of one shot -> {"present", "yaw", "unknown", "body_c", "body_e", "head_c", "head_e"} over T frames, scene frame"""
    if "file" in spec:
        z = np.load(_path(scene, spec["file"]))
        yaw = np.asarray(z["yaw"], np.float64)[:T].copy()
        unknown = np.isnan(yaw)
        yaw[unknown] = 180.0
        tr = {"present": np.asarray(z["present"], bool)[:T] if "present" in z else np.ones(T, bool), "yaw": yaw, "unknown": unknown,
              "body_c": np.asarray(z["body_center"], np.float64)[:T], "body_e": np.asarray(z["body_extents"], np.float64)[:T],
              "head_c": np.asarray(z["head_center"], np.float64)[:T], "head_e": np.asarray(z["head_extents"], np.float64)[:T]}
        for k, v in tr.items():
            if len(v) != T:
                raise ValueError(f"people file {spec['file']}: '{k}' has {len(v)} frames, the shot has {T}")
        return tr
    keys = spec.get("keys")
    if not keys:
        raise ValueError("person: give 'keys' (each with 'pos' = the point under the soles), or 'file'")
    ease = spec.get("ease", "linear")
    ts = np.asarray([k.get("t", 0) for k in keys], np.float64)
    pos = _interp(ts, [k["pos"] for k in keys], T, ease)
    if any("height" not in k for k in keys) and "height" not in spec:
        raise ValueError("person: 'height' is missing")
    height = _interp(ts, [k.get("height", spec.get("height")) for k in keys], T, ease)[:, 0]
    known = [i for i, k in enumerate(keys) if k.get("yaw") is not None]
    if known:
        order = sorted(known, key=lambda i: ts[i])
        yaw = _interp(ts[order], _unwrap_deg([keys[i]["yaw"] for i in order]), T, ease)[:, 0]
    else:
        yaw = np.full(T, 180.0)
    near = np.abs(np.arange(T)[:, None] - ts[None]).argmin(1)  # orientation 'not specified' follows the nearest key
    yaw = np.where([keys[i].get("yaw") is None for i in near], np.nan, yaw)
    tr = G.person_boxes(pos, yaw, height, **{k: spec.get(k) for k in G.PERSON})
    present = np.ones(T, bool)
    if spec.get("frames"):
        t0, t1 = spec["frames"]
        present = (np.arange(T) >= t0) & (np.arange(T) <= t1)
    return dict(tr, present=present)


# ------------------------------------------------------------------------------------------------------------------------ shot frame
def view_of(c2w0):
    """shot frame of a reference camera pose: its position, its pan, level.  -> (V 4x4 shot-frame-to-scene, pan degrees)"""
    pan, _ = _pan_tilt(c2w0[:3, 2])
    V = np.eye(4)
    V[:3, :3] = _rot(pan, 0.0, 0.0)
    V[:3, 3] = c2w0[:3, 3]
    return V, pan


def _to_shot(tr, V, pan):
    Rv, p0 = V[:3, :3], V[:3, 3]
    out = dict(tr)
    out["body_c"] = (tr["body_c"] - p0) @ Rv
    out["head_c"] = (tr["head_c"] - p0) @ Rv
    out["yaw"] = tr["yaw"] - pan
    return out


def prepare(scene, lock=None):
    """geometry of every shot in its shot frame.  lock = per shot {"V", "pan", "depth_median"} of the base scene (edits)"""
    index = {a: i for i, a in enumerate(sorted(scene.get("actors") or {}))}
    shots = []
    for si, sh in enumerate(scene["shots"]):
        T = int(sh["frames"])
        K, c2w_scene = camera_arrays(sh["camera"], T, scene)
        V, pan = (lock[si]["V"], lock[si]["pan"]) if lock else view_of(c2w_scene[0])
        c2w = np.linalg.inv(V)[None] @ c2w_scene
        letters = sorted(sh.get("people") or {})
        tracks = [dict(_to_shot(track_arrays(sh["people"][a], T, scene), V, pan), aid=index[a], actor=a) for a in letters]
        if lock:
            depth = lock[si]["depth_median"]
        elif sh.get("depth_median"):
            depth = float(sh["depth_median"])
        else:  # fallback: the distance from the camera to the actors (the training value is the median depth of the whole first frame)
            depth = G.grid_params(tracks, None)["dist"]
        shots.append({"frames": T, "K": K, "c2w": c2w, "tracks": tracks, "present": set(letters), "depth_median": float(depth), "V": V, "pan": pan,
                      "camera_condition": bool(sh.get("camera_condition", True))})
    return shots


def render_guidance(scene, log=None):
    """-> (shots, renders): prepare() of the scene and per shot the output of guidance.render_shot"""
    lock = None
    if scene.get("base"):
        base = load_scene(_path(scene, scene["base"]))
        if len(base["shots"]) != len(scene["shots"]):
            raise ValueError("'base' must have the same number of shots as the edited scene")
        bshots = prepare(base)
        lock = []
        for si, b in enumerate(bshots):
            if log:
                log(f"base scene, shot {si}: grid placement and shading range")
            meta = G.render_shot(b["tracks"], b["K"], b["c2w"], bg_depth=b["depth_median"], with_grid=False)["meta"]
            lock.append({"V": b["V"], "pan": b["pan"], "depth_median": b["depth_median"], "zrange": meta["zrange"] if meta["box_share"] > 0 else None,
                         "grid": G.grid_params(b["tracks"], b["depth_median"])})
    shots = prepare(scene, lock)
    renders = []
    for si, s in enumerate(shots):
        if log:
            log(f"shot {si}: guidance, {s['frames']} frames, {len(s['tracks'])} people")
        renders.append(G.render_shot(s["tracks"], s["K"], s["c2w"], grid=lock[si]["grid"] if lock else None,
                                     zrange=lock[si]["zrange"] if lock else None, bg_depth=s["depth_median"]))
    return shots, renders


# ---------------------------------------------------------------------------------------------------------------------------- record
def pad41(x):
    """[T, ...] -> 4n + 1 frames by repeating the last one; -> (array, number of added frames)"""
    T = x.shape[0]
    Tp = 1 + 4 * int(np.ceil((T - 1) / 4))
    if Tp == T:
        return x, 0
    return np.concatenate([x, np.repeat(x[-1:], Tp - T, 0)], 0), Tp - T


def to_vid(fr):
    """uint8 [T, H, W, 3] -> float [3, T, H, W] in -1..1"""
    return torch.from_numpy(np.ascontiguousarray(fr)).float().div(127.5).sub(1).permute(3, 0, 1, 2)


def pad_ref(img_u8, hw):
    """actor image -> [3, 1, H, W] in -1..1, fitted inside a white canvas"""
    H, W = hw
    t = torch.from_numpy(np.ascontiguousarray(img_u8)).float().div(255).permute(2, 0, 1).sub_(0.5).div_(0.5).unsqueeze(1)
    h, w = t.shape[-2:]
    if (h, w) == (H, W):
        return t
    scale = min(H / h, W / w)
    nh, nw = int(h * scale), int(w * scale)
    r = F.interpolate(t.squeeze(1).unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False).squeeze(0).unsqueeze(1)
    canvas = torch.ones(3, 1, H, W)
    top, left = (H - nh) // 2, (W - nw) // 2
    canvas[:, :, top:top + nh, left:left + nw] = r
    return canvas


def shot_palette(scene, spec):
    if "lab" in spec:
        pal = {"lab": spec["lab"], "w": spec.get("w") or [1.0] * len(spec["lab"])}
    elif "rgb" in spec:
        pal = {"lab": PAL.srgb_u8_to_lab(spec["rgb"]), "w": spec.get("w") or [1.0] * len(spec["rgb"])}
    elif "from" in spec:
        return PAL.extract(IO.read_frames(_path(scene, spec["from"])))
    else:
        raise ValueError("palette: give 'lab' (+ 'w'), 'rgb' (+ 'w') or 'from' (an image or a clip)")
    return PAL.normalise(pal)


def palettes(scene):
    """per shot {"lab", "w"}, or None when the scene has no palette"""
    if not all(sh.get("palette") for sh in scene["shots"]):
        return None
    return [shot_palette(scene, sh["palette"]) for sh in scene["shots"]]


def build_record(scene, shots, renders, vae, text, dev, frame_hw=(480, 832)):
    """scene + its guidance (render_guidance) + caption embeddings text = {"shots": [...], "neg": ...} -> the record of model.forward_ctp.
    vae: wan.modules.vae.WanVAE (encode: list of [3, T, H, W] in -1..1 -> list of [16, 1 + (T - 1) / 4, H / 8, W / 8])"""
    H, W = frame_hw
    sy, sx = H / G.H, W / G.W
    native = (H, W) == (G.H, G.W)
    letters = sorted(scene.get("actors") or {})
    refs, z_ref = [], []
    with torch.no_grad():
        for a in letters:
            p = _path(scene, scene["actors"][a]["ref"])
            refs.append({"kind": "actor", "actor": a, "slot_actor": a, "shot": None, "path": p})
            z_ref.append(vae.encode([pad_ref(IO.read_image(p), (H, W)).to(dev)])[0].float().cpu())
        for si, sh in enumerate(scene["shots"]):
            p = _path(scene, sh["background"])
            refs.append({"kind": "background", "actor": None, "slot_actor": None, "shot": si, "path": p})
            z_ref.append(vae.encode([to_vid(IO.cover_resize(IO.read_image(p), (H, W))[None]).to(dev)])[0].float().cpu())
        z_ctrl, cams, aids, seg, pad, lens = [], [], [], [], [], []
        for s, r in zip(shots, renders):
            guide, aid = r["guide"], r["aid"]
            if not native:  # other frame sizes are only meant for the self-test
                guide = np.stack([cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA) for g in guide])
                aid = np.stack([cv2.resize(a, (W, H), interpolation=cv2.INTER_NEAREST) for a in aid])
            gp, n_pad = pad41(guide)
            z_ctrl.append(vae.encode([to_vid(gp).to(dev)])[0].float().cpu())
            aids.append(aid)
            seg.append(int(s["frames"]))
            pad.append(int(n_pad))
            lens.append(1 + (len(gp) - 1) // 4)
            K = s["K"].copy()
            K[:, 0] *= sx
            K[:, 1] *= sy
            c2w = s["c2w"].copy()
            c2w[:, :3, 3] /= s["depth_median"]  # translations in units of the median first-frame depth
            Kp, c2wp = pad41(K)[0], pad41(c2w)[0]
            cams.append({"K": torch.from_numpy(Kp).float(), "c2w": torch.from_numpy(c2wp).float(), "scale": 1.0 / s["depth_median"],
                         "shot_valid": bool(s["camera_condition"])})
        z_inactive = vae.encode([torch.zeros(3, max([81] + [sg + pd for sg, pd in zip(seg, pad)]), H, W, device=dev)])[0].float().cpu()
        pals = palettes(scene)
        z_pal = None if pals is None else [PAL.to_latent(vae, PAL.render_full(p["lab"], p["w"], (H, W)), dev) for p in pals]
    hw_tok = (H // 16, W // 16)
    route = routing.build(refs, lens, aids, [s["present"] for s in shots], {a: i for i, a in enumerate(letters)}, hw_tok, dilate=1)
    return {"name": scene["name"], "shots": list(range(len(shots))), "seg_frames": seg, "pad_frames": pad, "latent_lens": lens, "refs": refs,
            "z_ref": z_ref, "z_ctrl": z_ctrl, "z_inactive": z_inactive, "cam": cams, "palette": pals, "z_pal": z_pal, "text": text,
            "route_override": route}
