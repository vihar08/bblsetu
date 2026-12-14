"""Split Cycles multilayer EXRs into raw float32 planes for metal/finish.swift.
   python3 tools/exr_to_raw.py EXR_DIR RAW_DIR"""
import sys, os, glob, numpy as np, OpenEXR

def load(path):
    f = OpenEXR.File(path)
    ch = {k: v.pixels for p in f.parts for k, v in p.channels.items()}
    rgba = ch["ViewLayer.Combined"].astype(np.float32)
    depth = ch["ViewLayer.Depth.Z"].astype(np.float32)
    mv = np.stack([ch[f"ViewLayer.Vector.{c}"] for c in "XYZW"], -1).astype(np.float32)
    return rgba, depth, mv

if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    for p in sorted(glob.glob(os.path.join(src, "f_*.exr"))):
        b = os.path.join(dst, os.path.basename(p)[:-4])
        rgba, d, mv = load(p)
        rgba.tofile(b + ".beauty"); d.tofile(b + ".depth"); mv.tofile(b + ".motion")
