# Brihadeeswara Temple, Thanjavur — 30 s film pipeline

| Stage | File | Runs where |
|---|---|---|
| Court model in metres, granite materials, afternoon sky, 8 cameras | `blender/build_scene.py` | Blender 4.5+/5.x (or `pip install bpy`) |
| Dimensions (edit these to match the measured plans) | `data/dimensions.json` | — |
| Frame rendering (Cycles, multilayer EXR: beauty + depth + motion vectors) | `blender/render_frames.py` | Blender |
| Finishing: shutter blur, atmosphere, colour grade | `metal/Finish.metal`, `metal/finish.swift` | macOS, Apple GPU |
| Same finish on CPU, for previews | `tools/finish_cpu.py` | anywhere |
| Score: bells, strings, air, birds | `audio/score.py` | anywhere |
| Grade parameters shared by both finishers | `data/grade.json` | — |

`./render_preview.sh` makes a 460×259 preview (CPU Cycles, 12 spp). `./render_final.sh` makes the 3840×2160, 24 fps ProRes 422 HQ master on a Mac.

## Important caveats
* **Dimensions are estimates**, not survey data. Overall figures (61 m to the finial, 13 tiers, ~30 m square base) follow the brief; tier heights, mandapa lengths, Nandi pavilion position and court extents are approximations. Replace `data/dimensions.json` with values from the measured plans.
* **Sculpture is stand-in geometry.** Put photographs in `assets/photos/` as `niche_*.jpg` and `pavilion_*.jpg`; they are multiplied over the carved granite. For real close-ups, use photogrammetry or displacement from those photos.
* The Metal host (`finish.swift`) is written to match the NumPy port but has **not been compiled or run** yet: it was written on Linux.
* The score is synthesised, so the strings will not sound like recorded players. Swap in recorded stems if you have them.

## Shots (90 frames each, 30 s total)
1 reveal past the Nandi pavilion · 2 low track along the south wall · 3 sculpted niche · 4 rise up the stairs to the tower · 5 carved pavilion close-up · 6 tilt to the summit · 7 aerial pullback over the town · 8 slow rise on the south-west face
