#!/usr/bin/env bash
# Final 4K / 24 fps film. Run on a Mac with an Apple-silicon GPU, Blender 4.5+ on PATH, ffmpeg and Xcode CLT.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p render
blender -b -P blender/build_scene.py -- --save render/scene_4k.blend            # 3840x2160, 512 spp, GPU (Metal)
blender -b -P blender/render_frames.py -- render/scene_4k.blend 1 720 1          # -> render/exr/f_####.exr
python3 tools/exr_to_raw.py render/exr render/raw
swiftc -O metal/finish.swift -o render/finish
python3 audio/score.py render/score.wav
render/finish render/raw 3840 2160 1 720 |
  ffmpeg -y -f rawvideo -pix_fmt rgb48le -s 3840x2160 -r 24 -i - -i render/score.wav \
    -c:v prores_ks -profile:v 3 -pix_fmt yuv422p10le -c:a pcm_s24le -shortest render/brihadeeswara_4k24.mov
echo "-> render/brihadeeswara_4k24.mov"
