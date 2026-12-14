"""CPU (NumPy) port of metal/Finish.metal, for previews on machines without Metal.
   python3 tools/finish_cpu.py EXR_DIR OUT_PNG_DIR [scale]"""
import sys, os, glob, json, numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from exr_to_raw import load

G = json.load(open(os.path.join(os.path.dirname(__file__), "..", "data", "grade.json")))
LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)

def bilinear(img, x, y):
    H, W = img.shape[:2]
    x = np.clip(x - 0.5, 0, W - 1); y = np.clip(y - 0.5, 0, H - 1)
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int)
    x1 = np.minimum(x0 + 1, W - 1); y1 = np.minimum(y0 + 1, H - 1)
    fx = (x - x0)[..., None]; fy = (y - y0)[..., None]
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x1] * fx * (1 - fy)
            + img[y1, x0] * (1 - fx) * fy + img[y1, x1] * fx * fy)

def finish(rgba, depth, mv, frame):
    H, W = depth.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32) + 0.5
    beauty = rgba[..., :3]
    prev = np.stack([mv[..., 0], -mv[..., 1]], -1); nxt = np.stack([mv[..., 2], -mv[..., 3]], -1)
    acc = np.zeros_like(beauty); n = int(G["blur_taps"])
    for i in range(n):
        t = ((i + 0.5) / n - 0.5) * G["shutter"]
        o = (-t) * prev if t < 0 else t * nxt
        acc += bilinear(beauty, xx + o[..., 0], yy + o[..., 1])
    c = acc / n
    amount = np.where(depth > 1e5, G["haze_sky"], 1 - np.exp(-np.minimum(depth, G["haze_max_depth"]) * G["haze_density"]))[..., None]
    hz = np.array(G["haze_color"], np.float32)
    c = c * (1 - amount) + (hz * (c @ LUM)[..., None] * 0.6 + hz * 0.25) * amount
    c = c * 2 ** G["exposure"] * np.array(G["white_balance"], np.float32)
    c = np.clip((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), 0, 1)
    l = (c @ LUM)[..., None]
    c = l + (c - l) * G["saturation"]
    k = np.clip((l - 0.1) / 0.7, 0, 1); k = k * k * (3 - 2 * k)
    c *= np.array(G["shadow_tint"]) * (1 - k) + np.array(G["highlight_tint"]) * k
    u = xx / W - 0.5; v = yy / H - 0.5
    c *= (1 - G["vignette"] * (u * u + v * v) * 2)[..., None]
    c = np.clip(c, 0, 1)
    c = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)
    rng = np.random.default_rng(frame)
    c += (rng.random((H, W, 1), np.float32) - 0.5) * G["grain"]
    return np.clip(c, 0, 1)

if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    for p in sorted(glob.glob(os.path.join(src, "f_*.exr"))):
        fr = int(os.path.basename(p)[2:6])
        out = finish(*load(p), fr)
        Image.fromarray((out * 255 + 0.5).astype(np.uint8)).save(os.path.join(dst, f"f_{fr:04d}.png"))
