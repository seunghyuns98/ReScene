"""image / video reading (OpenCV) and H.264 writing (the ffmpeg binary that ships with imageio-ffmpeg)"""
import subprocess

import cv2
import numpy as np

VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v")


def read_image(path):
    """-> uint8 RGB [H, W, 3]; an alpha channel is composited on white (actor cut-outs)"""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"cannot read image {path}")
    if img.dtype != np.uint8:
        img = (img.astype(np.float32) / float(np.iinfo(img.dtype).max) * 255.0).round().astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.shape[2] == 4:
        a = img[..., 3:4].astype(np.float32) / 255.0
        rgb = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2RGB).astype(np.float32)
        return (rgb * a + 255.0 * (1 - a)).round().astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_image(path, rgb):
    if not cv2.imwrite(str(path), cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)):
        raise OSError(f"cannot write image {path}")


def read_video(path, max_frames=None):
    """-> uint8 RGB [T, H, W, 3]"""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot read video {path}")
    out = []
    while max_frames is None or len(out) < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not out:
        raise ValueError(f"no frames in {path}")
    return np.stack(out)


def read_frames(path, max_frames=None):
    """an image -> [1, H, W, 3], a video -> [T, H, W, 3]"""
    if str(path).lower().endswith(VIDEO_EXT):
        return read_video(path, max_frames)
    return read_image(path)[None]


def cover_resize(img, hw):
    """resize so the image covers hw = (H, W), then centre-crop"""
    H, W = hw
    h, w = img.shape[:2]
    if (h, w) == (H, W):
        return img
    s = max(H / h, W / w)
    nh, nw = max(H, int(round(h * s))), max(W, int(round(w * s)))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    top, left = (nh - H) // 2, (nw - W) // 2
    return np.ascontiguousarray(r[top:top + H, left:left + W])


def write_mp4(path, frames, fps=16, crf=14):
    """frames uint8 RGB [T, H, W, 3] (even H and W) -> H.264 yuv420p"""
    import imageio_ffmpeg
    frames = np.ascontiguousarray(frames, dtype=np.uint8)
    T, H, W, C = frames.shape
    assert C == 3 and H % 2 == 0 and W % 2 == 0, frames.shape
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
           "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "medium", str(path)]
    p = subprocess.run(cmd, input=frames.tobytes(), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {path}: {p.stderr.decode(errors='replace')[-600:]}")
