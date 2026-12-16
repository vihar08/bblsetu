"""Build the Brihadeeswara temple court in Blender, in metres, and set up the
eight-shot, 30 s / 24 fps film.

Run headless:
    blender -b -P blender/build_scene.py -- [--preview] [--save out.blend]
or with the bpy wheel:
    python3 blender/build_scene.py [--preview] [--save out.blend]

Dimensions come from data/dimensions.json (estimates until replaced with the
measured plans). Photographs for close-up sculpture go in assets/photos/
(niche_*.jpg / pavilion_*.jpg); without them a carved-granite stand-in is used.
"""
import bpy, bmesh, json, math, os, random, sys
from mathutils import Vector, Matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = json.load(open(os.path.join(ROOT, "data", "dimensions.json")))
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
PREVIEW = "--preview" in argv
SAVE = argv[argv.index("--save") + 1] if "--save" in argv else None
FPS, SECONDS = 24, 30
FRAMES = FPS * SECONDS
SHOT_LEN = FRAMES // 8

# --------------------------------------------------------------------- reset
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"
scene.unit_settings.scale_length = 1.0


# ------------------------------------------------------------ mesh batching
class Batch:
    """Collects primitives per material and emits one object per material."""
    def __init__(self):
        self.groups = {}

    def _g(self, mat):
        return self.groups.setdefault(mat, ([], []))

    def poly(self, mat, verts, faces):
        V, F = self._g(mat)
        o = len(V)
        V.extend(verts)
        F.extend([tuple(i + o for i in f) for f in faces])

    def box(self, mat, cx, cy, z0, sx, sy, h):
        x0, x1, y0, y1, z1 = cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2, z0 + h
        v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
             (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        self.poly(mat, v, f)

    def frustum(self, mat, cx, cy, z0, s0x, s0y, s1x, s1y, h):
        v = []
        for (sx, sy, z) in ((s0x, s0y, z0), (s1x, s1y, z0 + h)):
            v += [(cx - sx / 2, cy - sy / 2, z), (cx + sx / 2, cy - sy / 2, z),
                  (cx + sx / 2, cy + sy / 2, z), (cx - sx / 2, cy + sy / 2, z)]
        f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        self.poly(mat, v, f)

    def revolve(self, mat, cx, cy, z0, profile, seg=8, rot=math.pi / 8, sx=1.0, sy=1.0):
        """profile: list of (radius, height) bottom->top; closed with caps."""
        v, f = [], []
        n = len(profile)
        for (r, h) in profile:
            for k in range(seg):
                a = rot + 2 * math.pi * k / seg
                v.append((cx + r * sx * math.cos(a), cy + r * sy * math.sin(a), z0 + h))
        for i in range(n - 1):
            for k in range(seg):
                a, b = i * seg + k, i * seg + (k + 1) % seg
                f.append((a, b, b + seg, a + seg))
        f.append(tuple(range(seg))[::-1])
        f.append(tuple(range((n - 1) * seg, n * seg)))
        self.poly(mat, v, f)

    def ellipsoid(self, mat, c, r, seg=16, rings=10):
        prof = [(math.sin(math.pi * i / rings), -math.cos(math.pi * i / rings)) for i in range(rings + 1)]
        prof[0] = (0.001, prof[0][1]); prof[-1] = (0.001, prof[-1][1])
        v0 = len(self._g(mat)[0])
        self.revolve(mat, 0, 0, 0, prof, seg=seg, rot=0)
        V = self._g(mat)[0]
        for i in range(v0, len(V)):
            x, y, z = V[i]
            V[i] = (c[0] + x * r[0], c[1] + y * r[1], c[2] + z * r[2])

    def build(self, name, materials, smooth=()):
        objs = []
        for mat, (V, F) in self.groups.items():
            me = bpy.data.meshes.new(f"{name}_{mat}")
            me.from_pydata(V, [], F)
            me.validate()
            if mat in smooth:
                me.shade_smooth()
            me.materials.append(materials[mat])
            ob = bpy.data.objects.new(f"{name}_{mat}", me)
            scene.collection.objects.link(ob)
            objs.append(ob)
        return objs


# ----------------------------------------------------------------- materials
def granite(name, base, dark, scale=1.0, rough=0.78, bump=0.35, photo=None, weather=1.0, joints=None):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    bsdf = N["Principled BSDF"]
    tc = N.new("ShaderNodeTexCoord")
    noise = N.new("ShaderNodeTexNoise"); noise.inputs["Scale"].default_value = 1.6 / scale
    noise.inputs["Detail"].default_value = 9.0; noise.inputs["Roughness"].default_value = 0.62
    vor = N.new("ShaderNodeTexVoronoi"); vor.inputs["Scale"].default_value = 38.0 / scale
    grain = N.new("ShaderNodeTexNoise"); grain.inputs["Scale"].default_value = 140.0 / scale
    L.new(tc.outputs["Object"], noise.inputs["Vector"])
    L.new(tc.outputs["Object"], vor.inputs["Vector"])
    L.new(tc.outputs["Object"], grain.inputs["Vector"])
    mix = N.new("ShaderNodeMix"); mix.data_type = "FLOAT"
    mix.inputs["Factor"].default_value = 0.35
    L.new(noise.outputs["Fac"], mix.inputs["A"]); L.new(vor.outputs["Distance"], mix.inputs["B"])
    ramp = N.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25; ramp.color_ramp.elements[0].color = (*dark, 1)
    ramp.color_ramp.elements[1].position = 0.75; ramp.color_ramp.elements[1].color = (*base, 1)
    L.new(mix.outputs["Result"], ramp.inputs["Fac"])
    col = ramp.outputs["Color"]
    if photo:  # real photograph for close-up sculpture, multiplied over the stone
        img = N.new("ShaderNodeTexImage"); img.image = bpy.data.images.load(photo)
        L.new(tc.outputs["UV"], img.inputs["Vector"])
        mul = N.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"
        mul.inputs["Factor"].default_value = 0.85
        L.new(col, mul.inputs["A"]); L.new(img.outputs["Color"], mul.inputs["B"])
        col = mul.outputs["Result"]
    if joints:  # laid slabs / ashlar courses: mortar lines in world space
        br = N.new("ShaderNodeTexBrick")
        br.inputs["Scale"].default_value = 1.0
        br.inputs["Brick Width"].default_value = joints[0]; br.inputs["Row Height"].default_value = joints[1]
        br.inputs["Mortar Size"].default_value = 0.012
        br.inputs["Color1"].default_value = (1, 1, 1, 1); br.inputs["Color2"].default_value = (0.8, 0.8, 0.8, 1)
        br.inputs["Mortar"].default_value = (0.35, 0.33, 0.3, 1)
        L.new(tc.outputs["Object"], br.inputs["Vector"])
        jm = N.new("ShaderNodeMix"); jm.data_type = "RGBA"; jm.blend_type = "MULTIPLY"
        jm.inputs["Factor"].default_value = 1.0
        L.new(col, jm.inputs["A"]); L.new(br.outputs["Color"], jm.inputs["B"]); col = jm.outputs["Result"]
    if weather > 0:
        col = weathering(N, L, tc, col, weather)
    L.new(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rough
    bmp = N.new("ShaderNodeBump"); bmp.inputs["Strength"].default_value = bump
    bmp.inputs["Distance"].default_value = 0.02
    hmix = N.new("ShaderNodeMath"); hmix.operation = "ADD"
    L.new(mix.outputs["Result"], hmix.inputs[0]); L.new(grain.outputs["Fac"], hmix.inputs[1])
    L.new(hmix.outputs["Value"], bmp.inputs["Height"])
    bev = N.new("ShaderNodeBevel"); bev.samples = 4; bev.inputs["Radius"].default_value = 0.035
    L.new(bev.outputs["Normal"], bmp.inputs["Normal"])  # softened arrises instead of CG-sharp edges
    L.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def weathering(N, L, tc, col, amount):
    """Thousand years of monsoon on granite: soot in crevices, vertical rain streaks,
    splash-back grime at the base and blackened lichen patches."""
    def mul(c, fac_socket, lo):
        r = N.new("ShaderNodeMapRange"); r.inputs["To Min"].default_value = 1.0 - (1.0 - lo) * amount
        r.inputs["To Max"].default_value = 1.0
        L.new(fac_socket, r.inputs["Value"])
        m = N.new("ShaderNodeMix"); m.data_type = "RGBA"; m.blend_type = "MULTIPLY"
        m.inputs["Factor"].default_value = 1.0
        L.new(c, m.inputs["A"]); L.new(r.outputs["Result"], m.inputs["B"])
        return m.outputs["Result"]
    ao = N.new("ShaderNodeAmbientOcclusion"); ao.samples = 8; ao.inputs["Distance"].default_value = 0.8
    col = mul(col, ao.outputs["AO"], 0.35)
    mp = N.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (2.2, 2.2, 0.3)
    L.new(tc.outputs["Object"], mp.inputs["Vector"])
    st = N.new("ShaderNodeTexNoise"); st.inputs["Scale"].default_value = 1.3; st.inputs["Detail"].default_value = 6
    st.inputs["Distortion"].default_value = 0.8
    L.new(mp.outputs["Vector"], st.inputs["Vector"])
    sr = N.new("ShaderNodeMapRange"); sr.inputs["From Min"].default_value = 0.3; sr.inputs["From Max"].default_value = 0.6
    L.new(st.outputs["Fac"], sr.inputs["Value"])
    col = mul(col, sr.outputs["Result"], 0.78)
    sep = N.new("ShaderNodeSeparateXYZ"); L.new(tc.outputs["Object"], sep.inputs["Vector"])
    gr = N.new("ShaderNodeMapRange"); gr.inputs["From Min"].default_value = 0.0; gr.inputs["From Max"].default_value = 1.6
    L.new(sep.outputs["Z"], gr.inputs["Value"])
    col = mul(col, gr.outputs["Result"], 0.6)
    li = N.new("ShaderNodeTexNoise"); li.inputs["Scale"].default_value = 0.35; li.inputs["Detail"].default_value = 6
    L.new(tc.outputs["Object"], li.inputs["Vector"])
    lr = N.new("ShaderNodeMapRange"); lr.inputs["From Min"].default_value = 0.62; lr.inputs["From Max"].default_value = 0.52
    L.new(li.outputs["Fac"], lr.inputs["Value"])
    return mul(col, lr.outputs["Result"], 0.45)


def find_photo(prefix):
    d = os.path.join(ROOT, "assets", "photos")
    hits = sorted(f for f in os.listdir(d) if f.startswith(prefix) and f.lower().endswith((".jpg", ".png")))
    return os.path.join(d, hits[0]) if hits else None


MAT = {
    "stone":   granite("granite_warm", (0.36, 0.30, 0.24), (0.14, 0.12, 0.10), joints=(1.6, 0.55)),
    "upper":   granite("granite_tower", (0.40, 0.33, 0.26), (0.16, 0.13, 0.11), scale=2.0),
    "carved":  granite("granite_carved", (0.31, 0.26, 0.21), (0.08, 0.07, 0.06), scale=0.25, bump=0.9,
                       photo=find_photo("niche_")),
    "pavilion": granite("granite_pavilion", (0.33, 0.28, 0.22), (0.10, 0.08, 0.07), scale=0.3, bump=0.8,
                        photo=find_photo("pavilion_")),
    "paving":  granite("paving", (0.34, 0.30, 0.25), (0.15, 0.13, 0.11), scale=3.0, rough=0.9, bump=0.2, joints=(1.2, 0.6)),
    "town":    granite("town_plaster", (0.55, 0.50, 0.44), (0.45, 0.38, 0.32), scale=4.0, rough=0.9, bump=0.1),
    "roof":    granite("town_roof", (0.50, 0.27, 0.18), (0.30, 0.15, 0.10), scale=4.0, rough=0.85, bump=0.1),
    "gold":    None,
}
g = bpy.data.materials.new("kalasha_gilt")
b = g.node_tree.nodes["Principled BSDF"]
b.inputs["Base Color"].default_value = (0.85, 0.62, 0.30, 1); b.inputs["Metallic"].default_value = 1.0
b.inputs["Roughness"].default_value = 0.3
MAT["gold"] = g
veg = bpy.data.materials.new("trees")
veg.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.08, 0.16, 0.05, 1)
MAT["trees"] = veg


def plain(name, rgb, rough=0.8, sss=0.0, var=0.25, scale=3.0, bump=0.0):
    m = bpy.data.materials.new(name); N, L = m.node_tree.nodes, m.node_tree.links
    b = N["Principled BSDF"]; b.inputs["Roughness"].default_value = rough
    nz = N.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = scale; nz.inputs["Detail"].default_value = 6
    rp = N.new("ShaderNodeValToRGB")
    rp.color_ramp.elements[0].color = (*[c * (1 - var) for c in rgb], 1)
    rp.color_ramp.elements[1].color = (*[min(1, c * (1 + var)) for c in rgb], 1)
    L.new(nz.outputs["Fac"], rp.inputs["Fac"]); L.new(rp.outputs["Color"], b.inputs["Base Color"])
    if sss:
        b.inputs["Subsurface Weight"].default_value = sss
    if bump:
        bp = N.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = bump
        L.new(nz.outputs["Fac"], bp.inputs["Height"]); L.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


MAT["trees"] = plain("neem_foliage", (0.07, 0.13, 0.04), rough=0.9, var=0.5, scale=8, bump=1.0)
MAT["grass"] = plain("lawn", (0.075, 0.095, 0.035), rough=0.95, var=0.6, scale=0.8, bump=0.6)
MAT["frond"] = plain("palm_frond", (0.12, 0.17, 0.05), rough=0.7, sss=0.1, var=0.35, scale=2)
MAT["bark"] = plain("palm_bark", (0.22, 0.19, 0.15), rough=0.95, var=0.4, scale=12, bump=0.8)
MAT["skin"] = plain("skin", (0.33, 0.20, 0.13), rough=0.55, sss=0.2, var=0.15)
CLOTH = ["white_dhoti", "saffron", "maroon_sari", "green_sari", "blue_shirt", "red_sari", "cream_shirt"]
for n_, rgb in zip(CLOTH, [(0.75, 0.74, 0.70), (0.80, 0.38, 0.06), (0.35, 0.04, 0.06), (0.06, 0.30, 0.12),
                           (0.10, 0.18, 0.45), (0.62, 0.06, 0.08), (0.68, 0.60, 0.45)]):
    MAT[n_] = plain(n_, rgb, rough=0.85, var=0.15, scale=20)

B = Batch()

# -------------------------------------------------------------------- ground
C = D["court"]
B.box("paving", (C["x_min"] + C["x_max"]) / 2, 0, -0.3, C["x_max"] - C["x_min"], 2 * C["y_half"], 0.3)
land = bpy.data.meshes.new("land")
land.from_pydata([(-900, -900, -0.35), (900, -900, -0.35), (900, 900, -0.35), (-900, 900, -0.35)], [], [(0, 1, 2, 3)])
lob = bpy.data.objects.new("land", land); scene.collection.objects.link(lob)
lm = granite("earth", (0.30, 0.24, 0.17), (0.14, 0.12, 0.08), scale=8.0, rough=0.95, bump=0.1)
land.materials.append(lm)

# cloister (enclosure) with pillared inner face
cd, ch = C["cloister_depth"], C["cloister_height"]
L_ = C["x_max"] - C["x_min"]; mx = (C["x_min"] + C["x_max"]) / 2
for sy in (-1, 1):
    B.box("stone", mx, sy * (C["y_half"] - cd / 2), 0, L_, cd, 1.0)
    B.box("stone", mx, sy * (C["y_half"] - 0.6), 0, L_, 1.2, ch)
    B.box("stone", mx, sy * (C["y_half"] - cd / 2), ch - 0.8, L_, cd + 0.6, 0.8)
    x = C["x_min"] + 3
    while x < C["x_max"] - 3:
        B.box("stone", x, sy * (C["y_half"] - cd + 0.4), 1.0, 0.55, 0.55, ch - 1.8)
        x += 3.2
for sx in (C["x_min"], C["x_max"]):
    for sy in (-1, 1):
        B.box("stone", sx, sy * (C["y_half"] / 2 + 8), 0, 1.4, C["y_half"] - 16, ch)

# east gopuram (tiered gateway)
G = D["gopuram"]
B.box("stone", G["x"], 0, 0, G["base_d"], G["base_w"], G["base_h"])
B.box("carved", G["x"], 0, 0, G["base_d"] + 0.2, 6, G["base_h"] * 0.8)  # passage frame
z, w, d = G["base_h"], G["base_w"], G["base_d"]
for t in range(G["tiers"]):
    B.frustum("upper", G["x"], 0, z, d, w, d * 0.9, w * 0.88, G["tier_h"])
    z += G["tier_h"]; w *= 0.88; d *= 0.9
B.revolve("upper", G["x"], 0, z, [(0.5, 0), (0.5, 0.3)], seg=4, sx=d, sy=w)
B.revolve("upper", G["x"], 0, z + 0.3, [(0.5, 0), (0.55, 1.0), (0.3, 2.2), (0.01, 2.6)], seg=12, sx=d, sy=w)

# ------------------------------------------------------------------- vimana
V = D["vimana"]; N_ = D["niches"]
B.box("stone", 0, 0, 0, V["plinth_side"], V["plinth_side"], V["plinth_h"])
B.box("carved", 0, 0, V["plinth_h"] - 0.7, V["plinth_side"] + 0.3, V["plinth_side"] + 0.3, 0.5)  # moulding
base, core = V["base_side"], V["base_side"] - 1.4
z0 = V["plinth_h"]
B.box("stone", 0, 0, z0, core, core, V["wall_h"])
storey_h = V["wall_h"] / N_["storeys"]


def face_frame(i):
    """orthonormal (u along wall, n outward) for faces S,E,N,W"""
    return [((1, 0), (0, -1)), ((0, 1), (1, 0)), ((-1, 0), (0, 1)), ((0, -1), (-1, 0))][i]


for f in range(4):
    (ux, uy), (nx, ny) = face_frame(f)
    half = base / 2
    for s in range(N_["storeys"]):
        zs = z0 + s * storey_h
        # cornice band between storeys
        B.box("upper", nx * (half - 0.1), ny * (half - 0.1), zs + storey_h - 0.6,
              abs(ux) * base + abs(nx) * 1.2, abs(uy) * base + abs(ny) * 1.2, 0.6)
        n = N_["per_face_per_storey"]
        slots = 2 * n + 1
        for k in range(slots):
            t = -half + (k + 0.5) * base / slots
            px, py = ux * t + nx * (half - 0.35), uy * t + ny * (half - 0.35)
            if k % 2 == 0:  # pilastered wall bay, projecting
                bw = base / slots
                B.box("stone", px, py, zs, abs(ux) * bw + abs(nx) * 0.7, abs(uy) * bw + abs(ny) * 0.7, storey_h - 0.6)
                for e in (-0.42, 0.42):  # paired pilasters
                    qx, qy = px + ux * e * bw + nx * 0.4, py + uy * e * bw + ny * 0.4
                    B.box("upper", qx, qy, zs + 0.3, abs(ux) * 0.35 + abs(nx) * 0.2, abs(uy) * 0.35 + abs(ny) * 0.2, storey_h - 1.3)
            else:  # devakoshta niche: frame + recessed sculpture
                nw, nh = N_["w"], N_["h"]
                zc = zs + (storey_h - 0.6 - nh) / 2
                fx, fy = ux * t + nx * (half - 0.05), uy * t + ny * (half - 0.05)
                for e in (-1, 1):
                    B.box("stone", fx + ux * e * (nw / 2 + 0.2), fy + uy * e * (nw / 2 + 0.2), zc - 0.2,
                          abs(ux) * 0.4 + abs(nx) * 0.5, abs(uy) * 0.4 + abs(ny) * 0.5, nh + 0.4)
                B.box("stone", fx, fy, zc + nh, abs(ux) * (nw + 0.8) + abs(nx) * 0.6, abs(uy) * (nw + 0.8) + abs(ny) * 0.6, 0.35)
                # torana arch over the niche
                B.revolve("upper", fx, fy, zc + nh + 0.35, [(0.5, 0), (0.45, 0.4), (0.15, 0.8), (0.01, 0.95)],
                          seg=4, rot=math.pi / 4, sx=abs(ux) * (nw + 0.6) * 1.41 + abs(nx) * 0.5,
                          sy=abs(uy) * (nw + 0.6) * 1.41 + abs(ny) * 0.5)
                # sculpted figure in the recess (stand-in: torso, head, crown, raised arm)
                sx_, sy_ = fx - nx * N_["depth"], fy - ny * N_["depth"]
                B.box("carved", sx_ - nx * 0.15, sy_ - ny * 0.15, zc, abs(ux) * nw + abs(nx) * 0.1, abs(uy) * nw + abs(ny) * 0.1, nh)
                B.ellipsoid("carved", (sx_ + nx * 0.1, sy_ + ny * 0.1, zc + nh * 0.42), (abs(ux) * 0.38 + abs(nx) * 0.22 + 0.02,
                            abs(uy) * 0.38 + abs(ny) * 0.22 + 0.02, nh * 0.34), seg=10, rings=8)
                B.ellipsoid("carved", (sx_ + nx * 0.12, sy_ + ny * 0.12, zc + nh * 0.82), (0.2, 0.2, 0.25), seg=10, rings=8)
                B.revolve("carved", sx_ + nx * 0.12, sy_ + ny * 0.12, zc + nh * 0.88, [(0.16, 0), (0.12, 0.25), (0.02, 0.4)], seg=8)
                for e in (-1, 1):
                    B.box("carved", sx_ + ux * e * 0.45 + nx * 0.1, sy_ + uy * e * 0.45 + ny * 0.1, zc + nh * (0.3 if e < 0 else 0.45),
                          0.16, 0.16, nh * 0.32)

# 13 receding tiers, each ringed with miniature shrines (kutas at corners, salas between)
zt = z0 + V["wall_h"]
s0, s1, T = core, V["top_side"], V["tiers"]
for t in range(T):
    a = s0 + (s1 - s0) * t / T
    bnext = s0 + (s1 - s0) * (t + 1) / T
    h = V["tier_h"]
    B.frustum("upper", 0, 0, zt, a, a, bnext + 0.6, bnext + 0.6, h * 0.55)
    B.box("stone", 0, 0, zt + h * 0.55, bnext + 0.2, bnext + 0.2, h * 0.45)
    edge = a / 2 - 0.55
    unit = max(1.0, a / 9)
    for f in range(4):
        (ux, uy), (nx, ny) = face_frame(f)
        count = max(3, int(a / (unit * 1.6)) | 1)
        for k in range(count):
            tt = -edge + 2 * edge * k / (count - 1)
            px, py = ux * tt + nx * edge, uy * tt + ny * edge
            zb = zt + h * 0.55 - 0.05
            if k == 0:  # corner kuta: square cell + octagonal-ish cupola
                B.box("upper", px, py, zb, unit, unit, unit * 0.8)
                B.revolve("upper", px, py, zb + unit * 0.8, [(unit * 0.6, 0), (unit * 0.55, unit * 0.25),
                          (unit * 0.3, unit * 0.6), (0.02, unit * 0.75)], seg=8)
            elif k % 2 == 0 and k != count - 1:  # sala: barrel-vaulted wagon roof along the edge
                L2 = unit * 1.2
                B.box("upper", px, py, zb, abs(ux) * L2 + abs(nx) * unit * 0.8, abs(uy) * L2 + abs(ny) * unit * 0.8, unit * 0.7)
                B.revolve("upper", px, py, zb + unit * 0.7, [(0.5, 0), (0.48, 0.25), (0.25, 0.55), (0.02, 0.6)], seg=4,
                          rot=math.pi / 4, sx=(abs(ux) * L2 + abs(nx) * unit * 0.8) * 1.41,
                          sy=(abs(uy) * L2 + abs(ny) * unit * 0.8) * 1.41)
            elif k % 2 == 1:  # panjara / connecting cloister
                B.box("stone", px, py, zb, unit * 0.6, unit * 0.6, unit * 0.45)
    zt += h

# griva, octagonal dome (shikhara) and gilt kalasha to 61 m
B.box("stone", 0, 0, zt, s1, s1, 0.6)
for (cx, cy) in ((1, 1), (1, -1), (-1, 1), (-1, -1)):  # corner Nandis at the top tier
    B.ellipsoid("carved", (cx * (s1 / 2 - 0.9), cy * (s1 / 2 - 0.9), zt + 1.2), (0.8, 0.5, 0.6), seg=10, rings=6)
B.revolve("stone", 0, 0, zt + 0.6, [(3.0, 0), (3.0, V["griva_h"])], seg=8)
zd = zt + 0.6 + V["griva_h"]
dw = V["dome_w"] / 2
dome_h = V["total_h"] - V["finial_h"] - zd
B.revolve("upper", 0, 0, zd, [(dw * 0.95, 0), (dw, dome_h * 0.25), (dw * 0.92, dome_h * 0.55),
                               (dw * 0.6, dome_h * 0.85), (dw * 0.25, dome_h)], seg=8)
for f in range(4):  # kirtimukha gable faces on the dome
    (ux, uy), (nx, ny) = face_frame(f)
    B.box("carved", nx * dw, ny * dw, zd + 0.2, abs(ux) * 2.2 + abs(nx) * 0.5, abs(uy) * 2.2 + abs(ny) * 0.5, dome_h * 0.55)
zf = V["total_h"] - V["finial_h"]
B.revolve("gold", 0, 0, zf, [(0.55, 0), (0.75, 0.6), (0.85, 1.1), (0.5, 1.6), (0.35, 2.2),
                             (0.45, 2.6), (0.2, 3.3), (0.03, V["finial_h"])], seg=16)

# ---------------------------------------------------------------- mandapas
for m in D["mandapas"]:
    cx, ln = (m["x0"] + m["x1"]) / 2, m["x1"] - m["x0"]
    B.box("stone", cx, 0, 0, ln, m["w"] + 2, V["plinth_h"])
    B.box("carved", cx, 0, V["plinth_h"] - 0.7, ln, m["w"] + 2.3, 0.5)
    B.box("stone", cx, 0, V["plinth_h"], ln, m["w"], m["h"] - V["plinth_h"])
    B.box("upper", cx, 0, m["h"] - 0.7, ln + 0.6, m["w"] + 1.4, 0.75)  # overhanging cornice
    # pilasters + small niches along both long sides
    x = m["x0"] + 1.5
    while x < m["x1"] - 1:
        for sy in (-1, 1):
            B.box("upper", x, sy * (m["w"] / 2 + 0.15), V["plinth_h"], 0.5, 0.35, m["h"] - V["plinth_h"] - 0.9)
        x += 2.4
    # parapet of salas
    x = m["x0"] + 1.5
    while x < m["x1"] - 1:
        for sy in (-1, 1):
            B.box("upper", x, sy * (m["w"] / 2 - 0.3), m["h"], 1.6, 0.9, 0.7)
            B.revolve("upper", x, sy * (m["w"] / 2 - 0.3), m["h"] + 0.7, [(0.5, 0), (0.3, 0.5), (0.02, 0.6)],
                      seg=4, rot=math.pi / 4, sx=2.2, sy=1.2)
        x += 3.2

# east stairs, flanked by balustrades, climbing to the mukha mandapa
S = D["stairs"]
for i in range(S["steps"]):
    step_d = S["run"] / S["steps"]
    B.box("stone", S["x0"] + S["run"] - (i + 0.5) * step_d, 0, 0, step_d, S["w"], (i + 1) * S["rise"] / S["steps"])
for sy in (-1, 1):
    B.frustum("carved", S["x0"] + S["run"] / 2, sy * (S["w"] / 2 + 0.4), 0, S["run"], 0.8, 0.6, 0.6, S["rise"] + 0.9)

# --------------------------------------------------------- Nandi pavilion
Nd = D["nandi"]; cx = Nd["cx"]; sd = Nd["side"]
B.box("stone", cx, 0, 0, sd + 1.5, sd + 1.5, 0.4)
B.box("pavilion", cx, 0, 0.4, sd, sd, Nd["plinth_h"] - 0.4)
for i in range(6):
    st = (i + 0.5) * 0.25
    B.box("stone", cx + sd / 2 + 1.5 - st, 0, 0, 0.25 * 2, 4, (i + 1) * Nd["plinth_h"] / 6)
zp = Nd["plinth_h"]
for i in range(4):
    for j in range(4):
        px, py = cx - sd / 2 + 0.7 + i * (sd - 1.4) / 3, -sd / 2 + 0.7 + j * (sd - 1.4) / 3
        pw = Nd["pillar_w"]
        B.box("pavilion", px, py, zp, pw * 1.3, pw * 1.3, 0.6)  # base
        B.box("pavilion", px, py, zp + 0.6, pw, pw, Nd["pillar_h"] - 1.4)
        for b_ in (0.35, 0.65):  # carved bands
            B.box("pavilion", px, py, zp + 0.6 + (Nd["pillar_h"] - 1.4) * b_, pw * 1.15, pw * 1.15, 0.35)
        B.frustum("pavilion", px, py, zp + Nd["pillar_h"] - 0.8, pw, pw, pw * 2.2, pw * 2.2, 0.5)  # corbel
        B.box("pavilion", px, py, zp + Nd["pillar_h"] - 0.3, pw * 2.2, pw * 2.2, 0.3)
zr = zp + Nd["pillar_h"]
B.box("stone", cx, 0, zr, sd + 1.6, sd + 1.6, 0.5)
B.frustum("pavilion", cx, 0, zr + 0.5, sd + 1.6, sd + 1.6, sd + 0.6, sd + 0.6, 0.6)
for (qx, qy) in [(-1, -1), (-1, 1), (1, -1), (1, 1), (0, -1), (0, 1), (-1, 0), (1, 0)]:
    B.box("pavilion", cx + qx * sd / 2.4, qy * sd / 2.4, zr + 1.1, 1.2, 1.2, 0.8)
    B.revolve("pavilion", cx + qx * sd / 2.4, qy * sd / 2.4, zr + 1.9, [(0.7, 0), (0.6, 0.3), (0.3, 0.7), (0.02, 0.9)], seg=8)
# the monolithic bull (stylised volumes, facing west toward the sanctum)
bl, bh = Nd["bull_len"], Nd["bull_h"]
zb = zp + 0.6
B.box("carved", cx, 0, zp, bl * 0.95, 2.6, 0.6)
B.ellipsoid("carved", (cx + 0.3, 0, zb + 1.1), (bl * 0.42, 1.15, 1.1))
B.ellipsoid("carved", (cx - bl * 0.18, 0, zb + 2.15), (0.7, 0.75, 0.85))          # hump
B.ellipsoid("carved", (cx - bl * 0.42, 0, zb + 2.3), (0.75, 0.55, 0.75))          # head
B.ellipsoid("carved", (cx - bl * 0.55, 0, zb + 1.85), (0.35, 0.4, 0.4))           # muzzle
for e in (-1, 1):
    B.revolve("carved", cx - bl * 0.36, e * 0.45, zb + 2.8, [(0.12, 0), (0.08, 0.4), (0.01, 0.6)], seg=6)  # horns
    B.ellipsoid("carved", (cx - bl * 0.4, e * 0.7, zb + 2.45), (0.15, 0.35, 0.12))  # ears

# small shrines in the court (Chandikeswara, Amman, Murugan) - massing only
for (sx, sy, s, h) in [(-25, 30, 8, 9), (55, 38, 14, 12), (-35, -32, 10, 14), (130, 35, 9, 8)]:
    B.box("stone", sx, sy, 0, s, s, h)
    B.frustum("upper", sx, sy, h, s, s, s * 0.5, s * 0.5, h * 0.4)
    B.revolve("upper", sx, sy, h * 1.4, [(s * 0.25, 0), (s * 0.27, 0.6), (s * 0.12, 1.6), (0.02, 2.0)], seg=8)

# ------------------------------------------------------------------- town
T_ = D["town"]; rnd = random.Random(T_["seed"])
placed = 0
while placed < T_["count"]:
    r = rnd.uniform(110, T_["radius"]); a = rnd.uniform(0, 2 * math.pi)
    x, y = 45 + r * math.cos(a), r * math.sin(a) * 0.8
    if C["x_min"] - 40 < x < C["x_max"] + 50 and abs(y) < C["y_half"] + 35:
        continue
    if -30 < y < 30 and x > 200 and rnd.random() < 0.7:  # leave the processional street to the east
        continue
    if rnd.random() < 0.18:
        B.ellipsoid("trees", (x, y, 5), (rnd.uniform(3, 5), rnd.uniform(3, 5), rnd.uniform(3, 5)), seg=8, rings=5)
    else:
        w, d_, h = rnd.uniform(6, 14), rnd.uniform(6, 14), rnd.choice([3.5, 4, 7, 7.5, 10.5])
        B.box("town", x, y, 0, w, d_, h)
        if rnd.random() < 0.4:
            B.frustum("roof", x, y, h, w + 0.6, d_ + 0.6, w * 0.3, d_ + 0.6, 1.8)
    placed += 1

# lawns either side of the temple, inside the cloister (paved walks left around them)
for sy in (-1, 1):
    for (x0, x1) in ((-66, -22), (-16, 92), (118, 156)):
        B.box("grass", (x0 + x1) / 2, sy * 38.5, 0, x1 - x0, 25, 0.04)


def palm(x, y, h, lean, rnd):
    """coconut palm: tapered, leaning trunk and a crown of drooping fronds"""
    a = rnd.uniform(0, 2 * math.pi); segs = 8
    pts = [(x + math.cos(a) * lean * (k / segs) ** 1.6 * h, y + math.sin(a) * lean * (k / segs) ** 1.6 * h,
            h * k / segs) for k in range(segs + 1)]
    for k in range(segs):
        (ax, ay, az_), (bx, by, bz) = pts[k], pts[k + 1]
        r0, r1 = 0.22 - 0.012 * k, 0.22 - 0.012 * (k + 1)
        B.frustum("bark", (ax + bx) / 2, (ay + by) / 2, az_, 2 * r0, 2 * r0, 2 * r1, 2 * r1, bz - az_)
    tx, ty, tz = pts[-1]
    nf = rnd.randint(11, 15)
    for i in range(nf):
        b_ = 2 * math.pi * i / nf + rnd.uniform(-0.2, 0.2); L2 = rnd.uniform(3.5, 4.8)
        up = rnd.uniform(0.2, 0.9); verts = []
        for k in range(7):
            u = k / 6; r = L2 * u; z = tz + up * L2 * u - 1.6 * L2 * u * u * 0.6
            w = 0.65 * math.sin(math.pi * min(1, u * 1.15))
            cx_, cy_ = tx + r * math.cos(b_), ty + r * math.sin(b_)
            px, py = -math.sin(b_) * w, math.cos(b_) * w
            verts += [(cx_ - px, cy_ - py, z - 0.12 * w), (cx_ + px, cy_ + py, z - 0.12 * w)]
        faces = [(2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2) for k in range(6)]
        faces += [(2 * k, 2 * k + 2, 2 * k + 3, 2 * k + 1) for k in range(6)]  # double-sided
        B.poly("frond", verts, faces)
    B.ellipsoid("bark", (tx, ty, tz - 0.2), (0.45, 0.45, 0.4), seg=8, rings=5)


def neem(x, y, rnd):
    h = rnd.uniform(4, 7)
    B.frustum("bark", x, y, 0, 0.6, 0.6, 0.35, 0.35, h)
    for _ in range(rnd.randint(4, 7)):
        B.ellipsoid("trees", (x + rnd.uniform(-2.5, 2.5), y + rnd.uniform(-2.5, 2.5), h + rnd.uniform(0, 3)),
                    (rnd.uniform(2, 3.5), rnd.uniform(2, 3.5), rnd.uniform(1.6, 2.6)), seg=10, rings=6)


tr = random.Random(23)
for _ in range(260):   # palms and neems through the town and along the moat
    r = tr.uniform(95, D["town"]["radius"]); a = tr.uniform(0, 2 * math.pi)
    x, y = 45 + r * math.cos(a), r * math.sin(a) * 0.8
    if C["x_min"] - 25 < x < C["x_max"] + 30 and abs(y) < C["y_half"] + 22:
        continue
    (palm(x, y, tr.uniform(9, 16), tr.uniform(0.05, 0.18), tr) if tr.random() < 0.6 else neem(x, y, tr))
for (x, y) in [(-50, 45), (-20, -46), (140, -44), (130, 47), (-62, -40)]:   # a few trees inside the court
    neem(x, y, tr)

# pilgrims: kept clear of every low camera path so no figure walks through a lens
CAM_PATHS = []


def person(x, y, rnd):
    h = rnd.uniform(1.5, 1.78); ang = rnd.uniform(0, 2 * math.pi)
    cl = rnd.choice(CLOTH); top = rnd.choice(CLOTH + ["skin"])
    w = h * 0.2
    B.frustum(cl, x, y, 0, w * 1.15, w * 0.85, w, w * 0.6, h * 0.52)             # dhoti / sari
    B.frustum(top, x, y, h * 0.52, w, w * 0.6, w * 1.1, w * 0.65, h * 0.3)       # torso
    B.ellipsoid("skin", (x, y, h * 0.91), (w * 0.38, w * 0.38, h * 0.065), seg=8, rings=6)
    for e in (-1, 1):  # arms
        B.box("skin", x + e * math.cos(ang) * w * 0.62, y + e * math.sin(ang) * w * 0.62, h * 0.47, 0.09, 0.09, h * 0.33)


def crowd(n, zone, rnd):
    placed = 0
    while placed < n:
        x, y = zone(rnd)
        if any((x - cx) ** 2 + (y - cy) ** 2 < 3.0 ** 2 for (cx, cy) in CAM_PATHS):
            continue
        group = rnd.choice([1, 1, 2, 3, 4])
        for g_ in range(group):
            person(x + rnd.uniform(-0.8, 0.8) * (g_ > 0), y + rnd.uniform(-0.8, 0.8) * (g_ > 0), rnd)
        placed += group


PILGRIMS = True


# ----------------------------------------------------------- sky & sun
sun = D["sun"]
el, az = math.radians(sun["elevation_deg"]), math.radians(sun["azimuth_deg"])
world = bpy.data.worlds.new("afternoon"); scene.world = world
wn = world.node_tree.nodes
sky = wn.new("ShaderNodeTexSky"); sky.sky_type = "MULTIPLE_SCATTERING"
sky.sun_elevation = el
sky.sun_rotation = math.pi / 2 - az  # Blender sky: 0 = +X, CCW; compass az is CW from +Y
sky.altitude = 80.0
sky.air_density = 1.0; sky.aerosol_density = 1.6
sky.sun_disc = True
bg = wn["Background"]; bg.inputs["Strength"].default_value = 0.08
WL = world.node_tree.links
# fair-weather cumulus: noise projected onto a cloud deck, thinning toward the zenith and horizon
wtc = wn.new("ShaderNodeTexCoord"); wsep = wn.new("ShaderNodeSeparateXYZ")
WL.new(wtc.outputs["Generated"], wsep.inputs["Vector"])
zc = wn.new("ShaderNodeMath"); zc.operation = "MAXIMUM"; zc.inputs[1].default_value = 0.03
WL.new(wsep.outputs["Z"], zc.inputs[0])
proj = wn.new("ShaderNodeCombineXYZ")
for ax in ("X", "Y"):
    dv = wn.new("ShaderNodeMath"); dv.operation = "DIVIDE"
    WL.new(wsep.outputs[ax], dv.inputs[0]); WL.new(zc.outputs["Value"], dv.inputs[1])
    WL.new(dv.outputs["Value"], proj.inputs[ax])
cn = wn.new("ShaderNodeTexNoise"); cn.inputs["Scale"].default_value = 0.9
cn.inputs["Detail"].default_value = 10; cn.inputs["Roughness"].default_value = 0.6
WL.new(proj.outputs["Vector"], cn.inputs["Vector"])
cov = wn.new("ShaderNodeMapRange"); cov.inputs["From Min"].default_value = 0.56; cov.inputs["From Max"].default_value = 0.72
WL.new(cn.outputs["Fac"], cov.inputs["Value"])
hz = wn.new("ShaderNodeMapRange"); hz.inputs["From Min"].default_value = 0.03; hz.inputs["From Max"].default_value = 0.2
WL.new(wsep.outputs["Z"], hz.inputs["Value"])
cm = wn.new("ShaderNodeMath"); cm.operation = "MULTIPLY"
WL.new(cov.outputs["Result"], cm.inputs[0]); WL.new(hz.outputs["Result"], cm.inputs[1])
bw = wn.new("ShaderNodeRGBToBW"); WL.new(sky.outputs["Color"], bw.inputs["Color"])
lit = wn.new("ShaderNodeMath"); lit.operation = "MULTIPLY"; lit.inputs[1].default_value = 2.2
WL.new(bw.outputs["Val"], lit.inputs[0])
cc = wn.new("ShaderNodeCombineColor")
for ch, k in zip(("Red", "Green", "Blue"), (1.0, 0.97, 0.92)):
    mm = wn.new("ShaderNodeMath"); mm.operation = "MULTIPLY"; mm.inputs[1].default_value = k
    WL.new(lit.outputs["Value"], mm.inputs[0]); WL.new(mm.outputs["Value"], cc.inputs[ch])
cmix = wn.new("ShaderNodeMix"); cmix.data_type = "RGBA"
WL.new(cm.outputs["Value"], cmix.inputs["Factor"])
WL.new(sky.outputs["Color"], cmix.inputs["A"]); WL.new(cc.outputs["Color"], cmix.inputs["B"])
WL.new(cmix.outputs["Result"], bg.inputs["Color"])
sd_ = bpy.data.lights.new("sun", "SUN"); sd_.energy = 3.4; sd_.angle = math.radians(0.53)
sd_.color = (1.0, 0.93, 0.82)
so = bpy.data.objects.new("sun", sd_); scene.collection.objects.link(so)
sun_dir = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)))  # toward sun
so.rotation_euler = (-sun_dir).to_track_quat("-Z", "Y").to_euler()

# ------------------------------------------------------------------ cameras
# Each shot: (name, lens mm, [(t, location, look-at)]) with t in 0..1 of the shot.
# Positions are in metres in the court frame; the vimana centre is (0,0,0).
SHOTS = [
    ("01_reveal_past_nandi", 24, [(0, (124, -9, 3.2), (104, -2, 4)), (1, (98, -16, 5.5), (0, 0, 32))]),
    ("02_south_wall_track", 28, [(0, (70, -21.5, 1.1), (40, -13, 5)), (1, (14, -24.5, 1.4), (-8, -15, 7))]),
    ("03_niche", 40, [(0, (0.8, -25.0, 5.4), (0.0, -15, 5.6)), (1, (0.2, -19.8, 5.5), (0.0, -15, 5.6))]),
    ("04_stairs_rise", 24, [(0, (97, -1.5, 1.2), (78, 0, 3)), (1, (84, -1.0, 13.5), (0, 0, 42))]),
    ("05_pavilion_closeup", 40, [(0, (112.8, -8.8, 2.6), (109.6, -4.4, 4.0)), (1, (108.0, -10.0, 3.3), (105.2, -4.4, 4.2))]),
    ("06_tilt_to_summit", 20, [(0, (-6, -42, 1.7), (-2, -15, 8)), (1, (-6, -42, 1.7), (0, 0, 60))]),
    ("07_aerial_pullback", 30, [(0, (25, -45, 70), (0, 0, 35)), (1, (240, -300, 290), (20, 0, 10))]),
    ("08_southwest_rise", 45, [(0, (-62, -62, 6), (0, 0, 20)), (1, (-58, -58, 44), (0, 0, 52))]),
]


def ease(t):  # smoothstep for cinematic ease-in/out
    return t * t * (3 - 2 * t)


if PILGRIMS:
    for (_, _, ((_, p0, _), (_, p1, _))) in SHOTS:
        for k in range(21):
            q = Vector(p0).lerp(Vector(p1), k / 20)
            if q.z < 8:
                CAM_PATHS.append((q.x, q.y))
    pr = random.Random(5)
    crowd(70, lambda r: (r.uniform(-25, 95), r.choice([-1, 1]) * r.uniform(18, 25)), pr)      # circumambulation walk
    crowd(45, lambda r: (r.uniform(88, 160), r.uniform(-7, 7)), pr)                          # processional axis
    crowd(25, lambda r: (r.uniform(-24, -18), r.uniform(-20, 20)), pr)                       # behind the vimana
    crowd(30, lambda r: (r.uniform(-60, 150), r.choice([-1, 1]) * r.uniform(48, 52)), pr)     # in the cloister
objs = B.build("temple", MAT, smooth=("gold", "trees", "skin", "frond"))

scene.timeline_markers.clear()
cams = []
for si, (name, lens, keys) in enumerate(SHOTS):
    cd_ = bpy.data.cameras.new(name); cd_.lens = lens; cd_.sensor_width = 36
    cd_.clip_start = 0.1; cd_.clip_end = 3000
    cam = bpy.data.objects.new(name, cd_); scene.collection.objects.link(cam)
    f0 = 1 + si * SHOT_LEN
    (_, p0, a0), (_, p1, a1) = keys
    # handles: one extra frame each side, so per-pixel motion vectors exist at the cuts
    for f in range(f0 - 1, f0 + SHOT_LEN + 1):
        t = ease(min(1.0, max(0.0, (f - f0) / (SHOT_LEN - 1))))
        loc = Vector(p0).lerp(Vector(p1), t)
        tgt = Vector(a0).lerp(Vector(a1), t)
        cam.location = loc
        cam.rotation_euler = (tgt - loc).to_track_quat("-Z", "Y").to_euler()
        cam.keyframe_insert("location", frame=f); cam.keyframe_insert("rotation_euler", frame=f)
    mk = scene.timeline_markers.new(name, frame=f0); mk.camera = cam
    cams.append(cam)
scene.camera = cams[0]

# depth of field focused on whatever the lens centre sees, plus a faint handheld/gimbal drift
dg = bpy.context.evaluated_depsgraph_get()
for si, cam in enumerate(cams):
    close = si in (2, 4)  # niche and pavilion close-ups: shallower focus
    cam.data.dof.use_dof = True
    cam.data.dof.aperture_fstop = 2.8 if close else 8.0
    ph = [random.Random(si * 7 + k).uniform(0, 6.3) for k in range(6)]
    amp = 0.0 if si == 6 else (0.012 if close else 0.02)
    f0 = 1 + si * SHOT_LEN
    for f in range(f0 - 1, f0 + SHOT_LEN + 1):
        scene.frame_set(f)
        loc = cam.matrix_world.translation.copy()
        fwd = cam.matrix_world.to_quaternion() @ Vector((0, 0, -1))
        hit, pos, *_ = scene.ray_cast(dg, loc, fwd)
        cam.data.dof.focus_distance = (pos - loc).length if hit else 500.0
        cam.data.dof.keyframe_insert("focus_distance", frame=f)
        if amp:
            tt = f / FPS
            cam.location += Vector((math.sin(1.3 * tt + ph[0]) + 0.5 * math.sin(3.1 * tt + ph[1]),
                                    math.sin(1.1 * tt + ph[2]) + 0.5 * math.sin(2.7 * tt + ph[3]),
                                    math.sin(0.9 * tt + ph[4]) + 0.4 * math.sin(3.7 * tt + ph[5]))) * amp
            cam.rotation_euler.rotate_axis("X", math.radians(0.06) * math.sin(1.7 * tt + ph[1]))
            cam.rotation_euler.rotate_axis("Y", math.radians(0.05) * math.sin(1.4 * tt + ph[3]))
            cam.keyframe_insert("location", frame=f); cam.keyframe_insert("rotation_euler", frame=f)
scene.frame_set(1)

# -------------------------------------------------------------- render setup
R = scene.render
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU" if PREVIEW else "GPU"
scene.frame_start, scene.frame_end = 1, FRAMES
R.fps = FPS
R.resolution_x, R.resolution_y = (3840, 2160)
R.resolution_percentage = 100
R.use_motion_blur = False          # shutter blur is done in the Metal finishing pass
scene.cycles.samples = 512
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 6
scene.view_settings.view_transform = "Standard"   # linear-ish; grading happens in Metal
scene.view_settings.look = "None"
vl = scene.view_layers[0]
vl.use_pass_z = True
vl.use_pass_vector = True
R.image_settings.media_type = "MULTI_LAYER_IMAGE"
R.image_settings.file_format = "OPEN_EXR_MULTILAYER"
R.image_settings.color_depth = "16"
R.image_settings.exr_codec = "DWAA"
R.filepath = os.path.join(ROOT, "render", "exr", "f_####")

if PREVIEW:
    R.resolution_percentage = 12            # 460x260
    scene.cycles.samples = 12
    scene.cycles.max_bounces = 3
    R.image_settings.exr_codec = "ZIP"
    R.filepath = os.path.join(ROOT, "render", "preview_exr", "f_####")

tri = sum(len(o.data.polygons) for o in objs)
print(f"[build] {len(objs)} meshes, {tri} faces, {len(cams)} shots x {SHOT_LEN} frames, preview={PREVIEW}")
if SAVE:
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(SAVE))
    print("[build] saved", SAVE)
