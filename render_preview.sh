#!/usr/bin/env bash
# Low-res preview on any Linux/macOS box: Cycles CPU at 12% (460x259), NumPy port of the Metal finish.
set -euo pipefail
cd "$(dirname "$0")"
pip install -q bpy OpenEXR numpy pillow
python3 blender/build_scene.py --preview --save render/scene_preview.blend
python3 blender/render_frames.py render/scene_preview.blend 1 720 1
python3 tools/finish_cpu.py render/preview_exr render/preview_png
python3 audio/score.py render/score.wav
ffmpeg -y -framerate 24 -i render/preview_png/f_%04d.png -i render/score.wav \
  -vf "scale=960:-2:flags=lanczos" -c:v libx264 -crf 18 -pix_fmt yuv420p -c:a aac -b:a 192k -shortest render/preview.mp4
