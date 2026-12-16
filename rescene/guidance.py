"""Blocking guidance video of one shot: color-coded person boxes over the reference grid, rendered with the shot's camera.

All geometry is in the SHOT FRAME (scene.py moves a scene into it): OpenCV axes (+x right, +y down, +z forward), origin at the position of
the shot's reference camera at its first frame.  People stand upright along -y; yaw turns them about y (0 = facing +z, i.e. away from a
camera that looks along +z; 180 = facing that camera).

Person = two boxes, body and head.  The color of a box surface point encodes where it lies on the person:
  R  across the part box, 0 = the person's right side .. 1 = left side
  G  height on the whole person, 0 = soles .. 1 = top of the head (the body box takes [0, neck], the head box [neck, 1])
  B  through the part box, 0 = back .. 1 = front
so the picture of a box tells which way the person faces.  A person whose orientation is not specified gets R = B = 0.5 (G is kept).
Boxes are shaded by depth over the whole shot (nearest box point = full brightness, farthest = 40 %).

Background = the reference grid, which separates camera motion from actor motion:
  a sphere of latitude / longitude lines (2.5 / 5 / 15 degrees) centred at the shot-frame origin with radius 2 x (distance to the actors),
  seen from the moving camera, so camera rotation AND translation move the lines;
  a floor patch (cell = half a person height) under the actors, at the height of their soles."""
import numpy as np

W, H = 832, 480
Z_NEAR = 1e-3
SHADE = 0.6  # brightness drop from the nearest to the farthest box point of the shot
PERSON = {"neck": 0.79, "width": 0.42, "depth": 0.26, "head_width": 0.13, "head_depth": 0.15}  # fractions of the full height

CELL_H, R_FACTOR, BASE = 0.5, 2.0, 22.0
LEVELS = ((2.5, 20.0, 0.5), (5.0, 45.0, 0.5), (15.0, 110.0, 0.8))  # (period deg, gain over BASE, half width px)
FLOOR_FILL, FLOOR_LINE, FLOOR_HP = 60.0, 130.0, 0.8

FACES = [[(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
         [(0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)], [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)],
         [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)], [(0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)]]


# ----------------------------------------------------------------------------------------------------------------------------- boxes
def box_axes(yaw_deg):
    up = np.array([0.0, -1.0, 0.0])
    f = np.array([np.sin(np.radians(yaw_deg)), 0.0, np.cos(np.radians(yaw_deg))])
    return np.cross(up, f), up, f  # the person's left, up, front


def local_to_world(abc, centre, yaw, ext):
    """abc in [0, 1]^3 = (right -> left, bottom -> top, back -> front); ext = (height, width, depth)"""
    h, w, d = ext
    L, U, Fr = box_axes(yaw)
    abc = np.asarray(abc, float)
    return np.asarray(centre) + (abc[..., 0:1] - 0.5) * w * L + (abc[..., 1:2] - 0.5) * h * U + (abc[..., 2:3] - 0.5) * d * Fr


def world_to_cam(pts, w2c):
    return pts @ w2c[:3, :3].T + w2c[:3, 3]


def clip_near(P, A):
    out_p, out_a = [], []
    n = len(P)
    for i in range(n):
        p0, p1, a0, a1 = P[i], P[(i + 1) % n], A[i], A[(i + 1) % n]
        in0, in1 = p0[2] >= Z_NEAR, p1[2] >= Z_NEAR
        if in0:
            out_p.append(p0)
            out_a.append(a0)
        if in0 != in1:
            s = (Z_NEAR - p0[2]) / (p1[2] - p0[2])
            out_p.append(p0 + s * (p1 - p0))
            out_a.append(a0 + s * (a1 - a0))
    return np.array(out_p), np.array(out_a)


def raster_tri(P, A, K, zbuf, rgb, msk, aid_map, aid):
    """perspective-correct z-buffered triangle; P [3, 3] camera coordinates, A [3, 3] color attributes"""
    z = P[:, 2]
    u = K[0, 0] * P[:, 0] / z + K[0, 2]
    v = K[1, 1] * P[:, 1] / z + K[1, 2]
    x0, x1 = int(max(0, np.floor(u.min()))), int(min(W - 1, np.ceil(u.max())))
    y0, y1 = int(max(0, np.floor(v.min()))), int(min(H - 1, np.ceil(v.max())))
    if x1 < x0 or y1 < y0:
        return
    xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
    den = (v[1] - v[2]) * (u[0] - u[2]) + (u[2] - u[1]) * (v[0] - v[2])
    if abs(den) < 1e-12:
        return
    l0 = ((v[1] - v[2]) * (xs - u[2]) + (u[2] - u[1]) * (ys - v[2])) / den
    l1 = ((v[2] - v[0]) * (xs - u[2]) + (u[0] - u[2]) * (ys - v[2])) / den
    l2 = 1 - l0 - l1
    inside = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
    if not inside.any():
        return
    w0, w1, w2 = l0 / z[0], l1 / z[1], l2 / z[2]
    zz = 1.0 / (w0 + w1 + w2)
    sub = zbuf[y0:y1 + 1, x0:x1 + 1]
    upd = inside & (zz < sub)
    if not upd.any():
        return
    attr = (w0[..., None] * A[0] + w1[..., None] * A[1] + w2[..., None] * A[2]) * zz[..., None]
    sub[upd] = zz[upd]
    rgb[y0:y1 + 1, x0:x1 + 1][upd] = np.clip(attr[upd], 0, 1)
    msk[y0:y1 + 1, x0:x1 + 1][upd] = 1
    aid_map[y0:y1 + 1, x0:x1 + 1][upd] = aid


def render_frame(boxes, K, w2c):
    """boxes: list of (centre, yaw, extents (h, w, d), (g0, g1), actor index, orientation unknown)
    -> color code float [H, W, 3], depth [H, W] (0 = no box), mask uint8, actor index int16 (-1 = no box)"""
    zbuf = np.full((H, W), np.inf, np.float32)
    rgb = np.zeros((H, W, 3), np.float32)
    msk = np.zeros((H, W), np.uint8)
    aid_map = np.full((H, W), -1, np.int16)
    for centre, yaw, ext, (g0, g1), aid, unknown in boxes:
        for quad in FACES:
            A = np.array(quad, float)
            Pc = world_to_cam(local_to_world(A, centre, yaw, ext), w2c)
            Ag = A.copy()
            Ag[:, 1] = g0 + A[:, 1] * (g1 - g0)
            if unknown:
                Ag[:, 0] = 0.5
                Ag[:, 2] = 0.5
            Pc, Ac = clip_near(Pc, Ag)
            if len(Pc) < 3:
                continue
            for k in range(1, len(Pc) - 1):
                raster_tri(Pc[[0, k, k + 1]], Ac[[0, k, k + 1]], K, zbuf, rgb, msk, aid_map, aid)
    return rgb, np.where(msk > 0, zbuf, 0).astype(np.float32), msk, aid_map


def person_boxes(pos, yaw, height, T=None, **prop):
    """a standing person from the point under the soles: pos [T, 3] (or [3]), yaw [T] degrees (NaN = orientation not specified),
    height = full height.  prop overrides PERSON (fractions of the height).  -> the box arrays of a track"""
    pos = np.asarray(pos, np.float64)
    if pos.ndim == 1:
        pos = np.tile(pos, (int(T), 1))
    T = len(pos)
    p = dict(PERSON, **{k: v for k, v in prop.items() if v is not None})
    h = np.broadcast_to(np.asarray(height, np.float64), (T,))
    hb, hh = p["neck"] * h, (1 - p["neck"]) * h
    body_c, head_c = pos.copy(), pos.copy()
    body_c[:, 1] = pos[:, 1] - hb / 2
    head_c[:, 1] = pos[:, 1] - hb - hh / 2
    yaw = np.broadcast_to(np.asarray(yaw, np.float64), (T,)).copy()
    unknown = np.isnan(yaw)
    yaw[unknown] = 180.0
    return {"yaw": yaw, "unknown": unknown, "body_c": body_c, "body_e": np.stack([hb, p["width"] * h, p["depth"] * h], 1),
            "head_c": head_c, "head_e": np.stack([hh, p["head_width"] * h, p["head_depth"] * h], 1)}


# ------------------------------------------------------------------------------------------------------------------------------ grid
def rays(K, c2w):
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) @ c2w[:3, :3].T
    return c2w[:3, 3], d / np.linalg.norm(d, axis=-1, keepdims=True)


def _fw(c, wrap=None):
    """footprint of one pixel in the coordinate c (how much c changes over a pixel)"""
    def d(a, ax):
        x = np.diff(a, axis=ax)
        if wrap:
            x = (x + wrap / 2) % wrap - wrap / 2
        pad = [(0, 0), (0, 0)]
        pad[ax] = (0, 1)
        return np.pad(x, pad, mode="edge")
    return np.sqrt(d(c, 0) ** 2 + d(c, 1) ** 2) + 1e-9


def _lines2(c, fw, half_px):
    """anti-aliased lines at the integers of c, faded out where they would get denser than the pixels"""
    a = np.clip(half_px + 0.5 - np.abs(c - np.round(c)) / fw, 0, 1)
    fade = np.clip((0.45 - fw) / 0.25, 0, 1)
    return a * fade, fade


def sphere_dir(o, d, c0, R):
    """unit direction from the sphere centre c0 to the point where the ray o + t d leaves the sphere of radius R"""
    oc = o - c0
    b = d @ oc
    disc = b * b - (float(oc @ oc) - R * R)
    ok = disc >= 0
    t = -b + np.sqrt(np.where(ok, disc, 0.0))
    ok &= t > 0
    u = d + (oc + (t - R)[..., None] * d) / R
    return np.where(ok[..., None], u, d), ok


def sky_grid(u, levels=LEVELS):
    az = np.degrees(np.arctan2(u[..., 0], u[..., 2]))
    el = np.degrees(np.arcsin(np.clip(-u[..., 1], -1, 1)))
    fa, fe = _fw(az, 360.0), _fw(el)
    img = np.full(u.shape[:2], BASE)
    for per, gain, hp in levels:
        a = np.maximum(_lines2(az / per, fa / per, hp)[0], _lines2(el / per, fe / per, hp)[0])
        img = np.maximum(img, BASE + gain * a)
    return img


def floor_local(o, d, P, axz, sky):
    """floor patch around the actors blended over the sphere grid; axz = actor (x, z) of this frame"""
    if P.get("floor_y") is None or len(axz) == 0:
        return sky, 0.0
    h, cell = P["h"], CELL_H * P["h"]
    fy = max(P["floor_y"], o[1] + 0.1 * h)  # the floor stays below the camera
    dy = d[..., 1]
    hit = dy > 1e-4
    t = np.where(hit, (fy - o[1]) / np.where(hit, dy, 1.0), 0.0)
    px, pz = o[0] + t * d[..., 0], o[2] + t * d[..., 2]
    dist = np.full(px.shape, np.inf)
    for ax, az in axz:
        dist = np.minimum(dist, np.hypot(px - ax, pz - az))
    w = np.clip(2.0 - dist / h, 0, 1) * hit
    if not w.any():
        return sky, 0.0
    cx, cz = (px - P["pivot"][0]) / cell, (pz - P["pivot"][1]) / cell
    ax, fx = _lines2(cx, _fw(cx), FLOOR_HP)
    az, fz = _lines2(cz, _fw(cz), FLOOR_HP)
    w = w * np.minimum(fx, fz)
    return sky + w * (FLOOR_FILL + FLOOR_LINE * np.maximum(ax, az) - sky), float((w > 0).mean())


def grid_params(tracks, bg_depth=None):
    """placement of the grid for a shot: sphere centre c0 and radius R, floor height, cell size (from h) and pivot of the floor lines.
    Computed from the UNEDITED shot and kept when its camera or boxes are edited."""
    c0 = np.zeros(3)
    first, soles, hs, cs = [], [], [], []
    for tr in tracks:
        idx = np.where(tr["present"])[0]
        if not len(idx):
            continue
        bc, be, he = tr["body_c"][idx], tr["body_e"][idx], tr["head_e"][idx]
        first.append(bc[0])
        soles.append(np.median(bc[:, 1] + be[:, 0] / 2))
        hs.append(np.median(be[:, 0] + he[:, 0]))
        cs.append(np.median(bc, 0))
    if first:
        dist = float(np.linalg.norm(np.mean(np.array(first, np.float64), 0) - c0))
        c = np.mean(cs, 0)
        return {"c0": c0.tolist(), "R": R_FACTOR * dist, "dist": dist, "n_actors": len(first), "floor_y": float(np.median(soles)),
                "h": float(np.median(hs)), "pivot": [float(c[0]), float(c[2])]}
    if bg_depth is None or not bg_depth > 0:
        raise ValueError("a shot without people needs 'depth_median' (median scene depth of its first frame) to place the grid")
    return {"c0": c0.tolist(), "R": R_FACTOR * float(bg_depth), "dist": float(bg_depth), "n_actors": 0, "floor_y": None, "h": None, "pivot": None}


def actors_xz(tracks, T):
    """[n, T, 2]: body-box centre (x, z) per frame; a frame without a box takes the nearest frame that has one"""
    out = []
    for tr in tracks:
        idx = np.where(tr["present"][:T])[0]
        if len(idx):
            out.append(tr["body_c"][idx][:, [0, 2]][np.abs(np.arange(T)[:, None] - idx[None]).argmin(1)])
    return np.array(out) if out else np.zeros((0, T, 2))


def frame_bg(K, c2w, P, axz):
    o, d = rays(K, c2w)
    u, _ = sphere_dir(o, d, np.asarray(P["c0"], np.float64), float(P["R"]))
    return floor_local(o, d, P, axz, sky_grid(u))


# ------------------------------------------------------------------------------------------------------------------------------ shot
def render_shot(tracks, K, c2w, grid=None, zrange=None, bg_depth=None, with_grid=True):
    """tracks  list of {"aid": actor index, "present" bool [T], "yaw" [T], "unknown" bool [T], "body_c" / "body_e" / "head_c" / "head_e" [T, 3]}
               (extents = (height, width, depth))
    K, c2w     [T, 3, 3] pixels at 832 x 480, [T, 4, 4] camera-to-shot-frame
    grid       grid placement of the unedited shot (grid_params); None -> computed from these tracks
    zrange     (zmin, zmax) depth-shading range of the unedited shot; None -> from this render
    -> {"guide": uint8 [T, H, W, 3], "aid": int16 [T, H, W], "meta": {"grid", "zrange", "floor_share", "box_share"}}"""
    T = len(K)
    K, c2w = np.asarray(K, np.float64), np.asarray(c2w, np.float64)
    w2c = np.linalg.inv(c2w)
    code = np.zeros((T, H, W, 3), np.uint8)
    dep = np.zeros((T, H, W), np.float32)
    msk = np.zeros((T, H, W), np.uint8)
    aid = np.full((T, H, W), -1, np.int16)
    for t in range(T):
        boxes = []
        for tr in tracks:
            if not tr["present"][t]:
                continue
            hb, hh = float(tr["body_e"][t, 0]), float(tr["head_e"][t, 0])
            neck = hb / max(hb + hh, 1e-9)
            boxes.append((tr["body_c"][t], float(tr["yaw"][t]), tr["body_e"][t], (0.0, neck), int(tr["aid"]), bool(tr["unknown"][t])))
            boxes.append((tr["head_c"][t], float(tr["yaw"][t]), tr["head_e"][t], (neck, 1.0), int(tr["aid"]), bool(tr["unknown"][t])))
        rgb, d, m, a = render_frame(boxes, K[t], w2c[t])
        code[t], dep[t], msk[t], aid[t] = np.round(rgb * 255).astype(np.uint8), d, m, a
    fg = dep[msk > 0]
    if zrange is None:
        zrange = (float(fg.min()), float(fg.max())) if fg.size else (0.0, 1.0)
    zmin, zmax = float(zrange[0]), float(zrange[1])
    rel = np.clip((dep - zmin) / max(zmax - zmin, 1e-9), 0, 1)
    guide = np.round(code.astype(np.float32) * np.where(msk > 0, 1 - SHADE * rel, 0)[..., None]).astype(np.uint8)
    floor = []
    if with_grid:
        P = grid if grid is not None else grid_params(tracks, bg_depth)
        A = actors_xz(tracks, T)
        for t in range(T):
            g, f = frame_bg(K[t], c2w[t], P, [tuple(a) for a in A[:, t]])
            guide[t] = np.where((msk[t] > 0)[..., None], guide[t], np.clip(g, 0, 255).astype(np.uint8)[..., None])
            floor.append(f)
    else:
        P = grid
    return {"guide": guide, "aid": aid,
            "meta": {"grid": P, "zrange": [zmin, zmax], "floor_share": float(np.mean(floor)) if floor else 0.0, "box_share": float((msk > 0).mean())}}
