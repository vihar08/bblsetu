"""Render frames of the built scene.  python3 blender/render_frames.py scene.blend START END STEP [--still out_dir]"""
import bpy, sys, os
a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a[0]))
s = bpy.context.scene
start, end, step = int(a[1]), int(a[2]), int(a[3])
for f in range(start, end + 1, step):
    s.frame_set(f)          # markers switch the active camera per shot
    base = s.render.filepath.replace("####", f"{f:04d}")
    s.render.filepath = base
    bpy.ops.render.render(write_still=True)
    s.render.filepath = base[:-4] + "####"
    print(f"[render] frame {f}", flush=True)
