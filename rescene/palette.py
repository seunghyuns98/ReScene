"""Color palette condition: 8 CIELAB colors with weights per shot -> a palette image on the full canvas -> one VAE latent per shot.

Palette  {"lab": [k, 3] (OpenCV float CIELAB: L 0..100, a / b about -127..127), "w": [k] (sums to 1)}, k = 8 in training.
Image    4 x 7 cells, the cells shared out in proportion to the weights (every color with w > 0 gets at least one cell), colors in a
         canonical order (by lightness, then hue, then chroma) filled column by column, enlarged to the frame size with nearest
         neighbour.  A palette therefore has exactly one image, whatever the order in which its colors are listed."""
import math

import cv2
import numpy as np
import torch

ROWS, COLS, CELL = 4, 7, 16
N_COLORS = 8
NS, SW, SH = 8, 104, 60  # extraction: frames sampled per clip, working size


# --------------------------------------------------------------------------------------------------------------------------------- image
def canonical_order(lab, w):
    lab = np.asarray(lab, np.float64).reshape(-1, 3)
    w = np.asarray(w, np.float64).reshape(-1)
    keys = []
    for i in range(len(lab)):
        L, a, b = lab[i]
        hue = math.degrees(math.atan2(b, a)) % 360.0
        keys.append((round(float(L), 1), hue, math.hypot(a, b), float(w[i]), float(L), float(a), float(b)))
    return sorted(range(len(lab)), key=lambda i: keys[i])


def allocate(w_sorted, n_cells=ROWS * COLS):
    """cells per color: largest remainder, then every color with w > 0 gets at least one cell"""
    w = np.asarray(w_sorted, np.float64)
    assert (w >= 0).all() and w.sum() > 0, "palette weights must be >= 0 and not all zero"
    pos = w > 0
    assert pos.sum() <= n_cells
    q = n_cells * w / w.sum()
    n = np.floor(q).astype(int)
    rem = q - n
    left = n_cells - int(n.sum())
    for i in sorted(range(len(w)), key=lambda i: (-rem[i], i))[:left]:
        n[i] += 1
    for i in sorted(np.where(pos & (n == 0))[0], key=lambda i: (w[i], i)):
        donors = [j for j in range(len(w)) if n[j] > 1]
        j = max(donors, key=lambda j: (n[j] - q[j], n[j], -j))
        n[j] -= 1
        n[i] += 1
    assert int(n.sum()) == n_cells and (n[pos] >= 1).all() and (n[~pos] == 0).all()
    return n


def lab_to_srgb_u8(lab):
    lab = np.asarray(lab, np.float32).reshape(-1, 1, 3)
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).reshape(-1, 3)
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def srgb_u8_to_lab(rgb):
    rgb = np.asarray(rgb, np.float32).reshape(-1, 1, 3) / 255.0
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3)


def layout(lab, w):
    order = canonical_order(lab, w)
    w = np.asarray(w, np.float64).reshape(-1)
    n = allocate(w[order])
    seq = [order[k] for k in range(len(order)) for _ in range(int(n[k]))]
    grid = np.zeros((ROWS, COLS), int)
    for c, i in enumerate(seq):
        grid[c % ROWS, c // ROWS] = i  # column-major
    return grid, order, n


def render(lab, w):
    """-> uint8 RGB [64, 112, 3]"""
    grid, _, _ = layout(lab, w)
    img = lab_to_srgb_u8(lab)[grid]
    return np.ascontiguousarray(np.repeat(np.repeat(img, CELL, 0), CELL, 1))


def render_full(lab, w, hw=(480, 832)):
    """the palette image on the full canvas, uint8 RGB [H, W, 3]"""
    return cv2.resize(render(np.asarray(lab, np.float32), np.asarray(w, np.float64)), (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST)


def to_latent(vae, img, dev):
    """palette image uint8 [H, W, 3] -> VAE latent [16, 1, H/8, W/8] (fp32, CPU)"""
    x = torch.from_numpy(np.ascontiguousarray(img)).float().div(127.5).sub(1).permute(2, 0, 1).unsqueeze(1)
    with torch.no_grad():
        return vae.encode([x.to(dev)])[0].float().cpu()


def normalise(pal):
    """{"lab", "w"} with the rounding of the training data (lab 2 decimals, w 4 decimals, re-normalized)"""
    lab = np.round(np.asarray(pal["lab"], np.float64).reshape(-1, 3), 2).astype(np.float32)
    w = np.round(np.asarray(pal["w"], np.float64).reshape(-1), 4)
    assert len(lab) == len(w) and len(w) >= 1, "palette: 'lab' and 'w' must have the same length"
    assert (w >= 0).all() and w.sum() > 0, "palette: weights must be >= 0 and not all zero"
    return {"lab": lab, "w": (w / w.sum()).astype(np.float32)}


# ---------------------------------------------------------------------------------------------------------------------------- extraction
def sample_idx(n, ns=NS):
    return np.linspace(0, n - 1, ns).round().astype(int)


def valid_region(frames):
    """picture area used for the palette: without the top 3 % and the bottom 12 % of the frame (logos, subtitles) and without black bars"""
    idx = sample_idx(len(frames))
    fr = frames[idx]
    h, w = fr.shape[1:3]
    r0, r1 = int(0.03 * h), int(0.88 * h)
    luma = fr[:, r0:r1].mean(3)
    rm, rs = luma.mean(axis=(0, 2)), luma.std(axis=(0, 2))
    cm, cs = luma.mean(axis=(0, 1)), luma.std(axis=(0, 1))

    def bar(m_, s_):
        return m_ < 4 and s_ < 1.5

    top = 0
    while top < len(rm) - 10 and bar(rm[top], rs[top]):
        top += 1
    bot = len(rm)
    while bot > top + 10 and bar(rm[bot - 1], rs[bot - 1]):
        bot -= 1
    left = 0
    while left < w - 10 and bar(cm[left], cs[left]):
        left += 1
    right = w
    while right > left + 10 and bar(cm[right - 1], cs[right - 1]):
        right -= 1
    return {"rows": [r0 + top, r0 + bot], "cols": [left, right], "sample_frames": idx}


def kmeans_lab(lab, k, iters=20):
    """deterministic k-means in CIELAB: seeds at evenly spaced lightness percentiles; -> centres, ratios (largest first)"""
    seeds = []
    for p in np.linspace(2, 98, k):
        Lq = np.percentile(lab[:, 0], p)
        seeds.append(lab[np.argmin(np.abs(lab[:, 0] - Lq))])
    c = np.array(seeds, np.float32)
    for _ in range(iters):
        a = ((lab[:, None, :] - c[None]) ** 2).sum(-1).argmin(1)
        for j in range(k):
            if (a == j).any():
                c[j] = lab[a == j].mean(0)
    a = ((lab[:, None, :] - c[None]) ** 2).sum(-1).argmin(1)
    ratio = np.array([(a == j).mean() for j in range(k)])
    order = np.argsort(-ratio)
    return c[order], ratio[order]


def extract(frames, k=N_COLORS):
    """frames uint8 RGB [T, H, W, 3] (a clip, or one image as [1, H, W, 3]) -> palette {"lab" [k, 3], "w" [k]}"""
    frames = np.asarray(frames)
    reg = valid_region(frames)
    fr = frames[reg["sample_frames"]][:, reg["rows"][0]:reg["rows"][1], reg["cols"][0]:reg["cols"][1]]
    small = np.stack([cv2.resize(f, (SW, SH), interpolation=cv2.INTER_AREA) for f in fr])
    lab = cv2.cvtColor(small.reshape(-1, SW, 3).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB).reshape(-1, 3)
    c, r = kmeans_lab(lab, k)
    keep = r > 0  # a flat image gives fewer than k clusters
    return normalise({"lab": c[keep], "w": r[keep]})
