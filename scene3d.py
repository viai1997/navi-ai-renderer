"""Blender (Cycles) background for 3D explainer chapters.

blender -b --factory-startup -P scene3d.py -- timeline.json out_dir [first_frame last_frame]

timeline.json comes from flyrender.py (dump3d pass): per-frame 2D camera (cx, cy, zoom) and per-object scale.
The 2D world plane (x right, y down, units = stage pixels) is placed at Blender Y = 0 with X = x, Z = -y.
A perspective camera looks along +Y; its distance is chosen so that points on the plane land on exactly the
pixels the 2D overlay (labels, arrows, captions) expects. Objects are real 3D bodies, so lighting, depth and the
receding ground/stars give the parallax, while the overlay stays aligned.
"""
import bpy, json, math, os, random, sys

argv = sys.argv[sys.argv.index("--") + 1:]
T = json.load(open(argv[0]))
OUT = argv[1]
F0 = int(argv[2]) if len(argv) > 2 else 0
F1 = int(argv[3]) if len(argv) > 3 else len(T["frames"]) - 1
SAMPLES = int(os.environ.get("NAVI_3D_SAMPLES", "8"))
RES = float(os.environ.get("NAVI_3D_RES", "0.667"))      # render scale (overlay pass resizes to full HD)
os.makedirs(OUT, exist_ok=True)

VW, VH, SW, SH = T["vw"], T["vh"], T["sw"], T["sh"]
ENV = T.get("env", "space")
LENS, SENSOR = 35.0, 36.0
FPX = LENS / SENSOR * VW                                  # focal length in pixels
SHIFT_X = (SW / 2 - VW / 2) / VW
SHIFT_Y = -(SH / 2 - VH / 2) / VW                         # stage centre sits above the caption panel
GROUND_Z = -1150.0

sc = bpy.context.scene
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)

# ------------------------------------------------------------------ render settings
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = SAMPLES
sc.cycles.use_adaptive_sampling = True
sc.cycles.adaptive_threshold = float(os.environ.get("NAVI_3D_NOISE", "0.1"))
sc.cycles.use_denoising = True
try:
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
except Exception:
    pass
B = int(os.environ.get("NAVI_3D_BOUNCES", "3"))
sc.cycles.max_bounces = B
sc.cycles.transmission_bounces = B
sc.cycles.transparent_max_bounces = 8
sc.cycles.glossy_bounces = min(B, 2)
sc.cycles.diffuse_bounces = min(B, 1)
sc.cycles.caustics_reflective = False
sc.cycles.caustics_refractive = False
sc.cycles.blur_glossy = 1.0
sc.cycles.adaptive_min_samples = 4
try:
    sc.cycles.denoising_use_gpu = False
    sc.cycles.denoising_prefilter = "FAST"
except Exception:
    pass
sc.render.use_persistent_data = True
sc.render.resolution_x, sc.render.resolution_y = VW, VH
sc.render.resolution_percentage = int(RES * 100)
sc.render.fps = T.get("fps", 24)
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.quality = 92
sc.render.filepath = os.path.join(OUT, "#####")
sc.frame_start, sc.frame_end = F0, F1
try:
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
except Exception:
    sc.view_settings.view_transform = "Filmic"


def mat(name, color=(0.8, 0.8, 0.8), rough=0.5, metal=0.0, emit=None, strength=0.0, alpha=1.0, trans=0.0, ior=1.45):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["IOR"].default_value = ior
    for k in ("Transmission Weight", "Transmission"):
        if k in b.inputs:
            b.inputs[k].default_value = trans
            break
    if emit is not None:
        for k in ("Emission Color", "Emission"):
            if k in b.inputs:
                b.inputs[k].default_value = (*emit, 1)
                break
        b.inputs["Emission Strength"].default_value = strength
    b.inputs["Alpha"].default_value = alpha
    return m, b


def noise_color(m, b, c1, c2, scale=3.0, bump=0.3):
    nt = m.node_tree
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = scale
    nz.inputs["Detail"].default_value = 8
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*c1, 1)
    ramp.color_ramp.elements[1].color = (*c2, 1)
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    if bump:
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = bump
        nt.links.new(nz.outputs["Fac"], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])


def sphere(name, loc, r, m, seg=48):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=seg, ring_count=seg // 2, radius=r, location=loc)
    o = bpy.context.object
    o.name = name
    bpy.ops.object.shade_smooth()
    o.data.materials.append(m)
    return o


def W(x, y, depth=0.0):
    return (x, depth, -y)


# ------------------------------------------------------------------ world / environment
world = bpy.data.worlds.new("W")
sc.world = world
world.use_nodes = True
wn = world.node_tree
bg = wn.nodes["Background"]
DAY = ENV in ("rain", "sunny", "forest", "garden", "snow", "desert", "ocean")


def world_stars(dark=(0.004, 0.005, 0.018), nebula=(0.05, 0.02, 0.09)):
    tc = wn.nodes.new("ShaderNodeTexCoord")
    vor = wn.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 260
    vor.inputs["Randomness"].default_value = 1.0
    mr = wn.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 0.06
    mr.inputs["To Min"].default_value = 14.0
    mr.inputs["To Max"].default_value = 0.0
    mr.clamp = True
    nz = wn.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 2.2
    nz.inputs["Detail"].default_value = 6
    ramp = wn.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.45
    ramp.color_ramp.elements[0].color = (*dark, 1)
    ramp.color_ramp.elements[1].color = (*nebula, 1)
    add = wn.nodes.new("ShaderNodeMath"); add.operation = "ADD"
    mix = wn.nodes.new("ShaderNodeMixRGB"); mix.blend_type = "ADD"; mix.inputs["Fac"].default_value = 1.0
    wn.links.new(tc.outputs["Generated"], vor.inputs["Vector"])
    wn.links.new(vor.outputs["Distance"], mr.inputs["Value"])
    wn.links.new(tc.outputs["Generated"], nz.inputs["Vector"])
    wn.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    wn.links.new(ramp.outputs["Color"], mix.inputs[1])
    wn.links.new(mr.outputs["Result"], mix.inputs[2])
    wn.links.new(mix.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.0


if DAY:
    sky = wn.nodes.new("ShaderNodeTexSky")
    try:
        sky.sky_type = "NISHITA"
        sky.sun_elevation = math.radians(28 if ENV != "rain" else 18)
        sky.sun_rotation = math.radians(200)
        sky.air_density = 1.4 if ENV != "rain" else 3.0
        sky.dust_density = 1.0 if ENV != "rain" else 6.0
    except Exception:
        pass
    wn.links.new(sky.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.35 if ENV != "rain" else 0.18
elif ENV in ("space", "night"):
    world_stars()
elif ENV == "underwater":
    bg.inputs["Color"].default_value = (0.004, 0.05, 0.09, 1)
    bg.inputs["Strength"].default_value = 1.0
elif ENV == "body":
    bg.inputs["Color"].default_value = (0.09, 0.005, 0.01, 1)
    bg.inputs["Strength"].default_value = 1.0
else:   # indoor
    bg.inputs["Color"].default_value = (0.25, 0.2, 0.16, 1)
    bg.inputs["Strength"].default_value = 0.8

# key light
if DAY or ENV == "indoor":
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(55), math.radians(-25), math.radians(20)))
    bpy.context.object.data.energy = 3.2 if ENV != "rain" else 1.6
    bpy.context.object.data.angle = math.radians(2)
else:
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(70), math.radians(-40), math.radians(30)))
    bpy.context.object.data.energy = 0.6
    bpy.context.object.data.color = (0.75, 0.82, 1.0)

# ground
if ENV in ("rain", "sunny", "forest", "garden", "snow", "desert", "ocean", "indoor", "night"):
    gcol = {"snow": ((0.85, 0.88, 0.95), (0.7, 0.75, 0.85)), "desert": ((0.75, 0.55, 0.32), (0.6, 0.42, 0.24)),
            "ocean": ((0.02, 0.12, 0.2), (0.03, 0.2, 0.3)), "indoor": ((0.45, 0.3, 0.18), (0.35, 0.22, 0.12)),
            "night": ((0.03, 0.06, 0.05), (0.05, 0.09, 0.07))}.get(ENV, ((0.16, 0.38, 0.1), (0.25, 0.5, 0.14)))
    gm, gb = mat("ground", rough=0.15 if ENV == "ocean" else 0.85)
    noise_color(gm, gb, gcol[0], gcol[1], scale=0.004, bump=0.15)
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 30000, GROUND_Z))
    g = bpy.context.object
    g.scale = (120000, 64000, 1)
    g.data.materials.append(gm)
    if ENV not in ("ocean", "indoor"):   # distant hills for depth
        rnd = random.Random(5)
        hm, hb = mat("hills", rough=0.9)
        noise_color(hm, hb, tuple(c * 0.7 for c in gcol[0]), gcol[1], scale=0.0008, bump=0.0)
        for i in range(9):
            r = rnd.uniform(3500, 7000)
            sphere(f"hill{i}", (rnd.uniform(-12000, 16000), rnd.uniform(16000, 40000), GROUND_Z - r * 0.72), r, hm, 32)
elif ENV in ("underwater", "body"):
    rnd = random.Random(7)
    if ENV == "body":
        cm, cb = mat("cells", color=(0.55, 0.03, 0.04), rough=0.35)
        try:
            cb.inputs["Subsurface Weight"].default_value = 0.4
        except Exception:
            pass
    else:
        cm, cb = mat("motes", color=(0.6, 0.8, 0.9), rough=0.2, emit=(0.4, 0.8, 1.0), strength=0.4)
    for i in range(60):
        o = sphere(f"bg{i}", (rnd.uniform(-3000, 5000), rnd.uniform(2500, 14000), rnd.uniform(-3500, 2500)),
                   rnd.uniform(60, 260) if ENV == "body" else rnd.uniform(4, 14), cm, 24)
        if ENV == "body":
            o.scale = (1, 1, 0.38)
            o.rotation_euler = (rnd.random() * 3, rnd.random() * 3, rnd.random() * 3)

# ------------------------------------------------------------------ objects
objs = []
suns = [o for o in T["objects"] if o["type"] == "sun" or (o.get("name") or "") == "sun"]


def disk_mat(name, inner, outer, strength, r_in, r_out):
    """Emissive accretion-disk material: hot white-yellow at the inner edge to deep orange, fading out."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    out = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"][0]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    ln = nt.nodes.new("ShaderNodeVectorMath"); ln.operation = "LENGTH"
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = r_in; mr.inputs["From Max"].default_value = r_out
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*inner, 1)
    ramp.color_ramp.elements[1].position = 0.55
    ramp.color_ramp.elements[1].color = (*outer, 1)
    e3 = ramp.color_ramp.elements.new(1.0); e3.color = (0, 0, 0, 1)
    nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 6.0 / max(r_out, 1)
    nz.inputs["Detail"].default_value = 6
    mul = nt.nodes.new("ShaderNodeMixRGB"); mul.blend_type = "MULTIPLY"; mul.inputs["Fac"].default_value = 0.55
    em = nt.nodes.new("ShaderNodeEmission"); em.inputs["Strength"].default_value = strength
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    bw = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(tc.outputs["Object"], ln.inputs[0])
    nt.links.new(ln.outputs["Value"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    nt.links.new(ramp.outputs["Color"], mul.inputs[1])
    nt.links.new(nz.outputs["Color"], mul.inputs[2])
    nt.links.new(mul.outputs["Color"], em.inputs["Color"])
    nt.links.new(ramp.outputs["Color"], bw.inputs["Color"])
    nt.links.new(bw.outputs["Val"], mix.inputs["Fac"])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return m


def bh(o, x, y, r):
    """Black hole: shadow, near edge-on accretion disk, lensed image of the far disk wrapping over and under
    the shadow (the 'Interstellar' look), and a thin photon ring."""
    root = bpy.data.objects.new("bh_" + o["oid"], None)
    bpy.context.collection.objects.link(root)
    root.location = W(x, y)
    rs = r * 0.36
    m = bpy.data.materials.new("bh_shadow"); m.use_nodes = True
    nt = m.node_tree; nt.nodes.remove(nt.nodes["Principled BSDF"])
    blk = nt.nodes.new("ShaderNodeEmission"); blk.inputs["Strength"].default_value = 0.0
    nt.links.new(blk.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    sphere("bhs", (0, 0, 0), rs, m).parent = root      # pure black: no light escapes
    hot, warm = (1.0, 0.93, 0.78), (1.0, 0.42, 0.08)
    # front disk: a thin annulus, tilted 12 degrees from edge-on
    N = 160
    vs = [(rr * math.cos(2 * math.pi * k / N), rr * math.sin(2 * math.pi * k / N), 0)
          for rr in (rs * 1.25, r * 1.25) for k in range(N)]
    fs = [(k, (k + 1) % N, N + (k + 1) % N, N + k) for k in range(N)]
    me = bpy.data.meshes.new("diskmesh"); me.from_pydata(vs, [], fs); me.update()
    d = bpy.data.objects.new("disk_" + o["oid"], me)
    bpy.context.collection.objects.link(d)
    d.data.materials.append(disk_mat("disk", hot, warm, 7.0, rs * 1.25, r * 1.25))
    d.rotation_euler = (math.radians(12), 0, math.radians(-6))
    d.parent = root
    # lensed far side of the disk: a ring facing the camera hugging the shadow
    bpy.ops.mesh.primitive_torus_add(major_radius=rs * 1.22, minor_radius=rs * 0.13, major_segments=128, minor_segments=16)
    h = bpy.context.object
    h.rotation_euler = (math.radians(90), 0, 0)
    h.scale = (1.0, 1.0, 0.35)
    h.data.materials.append(disk_mat("halo", hot, warm, 4.0, rs * 1.05, rs * 1.45))
    bpy.ops.object.shade_smooth()
    h.parent = root
    rm, _ = mat("ring", emit=(1.0, 0.9, 0.7), strength=12.0, color=(0, 0, 0))
    bpy.ops.mesh.primitive_torus_add(major_radius=rs * 1.04, minor_radius=rs * 0.018, major_segments=128, minor_segments=8)
    ring = bpy.context.object
    ring.rotation_euler = (math.radians(90), 0, 0)
    ring.data.materials.append(rm)
    ring.parent = root
    root["spin"] = d.name
    return root


def billboard(o, x, y, size):
    img = bpy.data.images.load(o["png"])
    m = bpy.data.materials.new("bb_" + o["oid"])
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    t = nt.nodes.new("ShaderNodeTexImage"); t.image = img
    nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
    nt.links.new(t.outputs["Alpha"], b.inputs["Alpha"])
    for k in ("Emission Color", "Emission"):
        if k in b.inputs:
            nt.links.new(t.outputs["Color"], b.inputs[k]); break
    b.inputs["Emission Strength"].default_value = 0.35
    b.inputs["Roughness"].default_value = 0.6
    try:
        m.blend_method = "HASHED"
    except Exception:
        pass
    bpy.ops.mesh.primitive_plane_add(size=size, location=W(x, y), rotation=(math.radians(90), 0, 0))
    p = bpy.context.object
    p.data.materials.append(m)
    return p


def cloud(x, y, s, dark):
    m, b = mat("cloud", color=(0.35, 0.37, 0.42) if dark else (0.95, 0.96, 1.0), rough=0.9)
    try:
        b.inputs["Subsurface Weight"].default_value = 0.6
        b.inputs["Subsurface Radius"].default_value = (60, 60, 60)
    except Exception:
        pass
    root = bpy.data.objects.new("cloud", None)
    bpy.context.collection.objects.link(root)
    root.location = W(x, y)
    for dx, dy, r in ((-110, 10, 80), (-30, -40, 105), (70, -20, 95), (140, 20, 70), (20, 30, 90), (-90, 40, 70)):
        sp = sphere("puff", (dx * s, 0, -dy * s), r * s, m, 32)
        sp.parent = root
    return root


for o in T["objects"]:
    typ, name = o["type"], (o.get("name") or "").lower()
    x, y = o["x"], o["y"]
    size = o.get("size") or (2 * (o.get("r") or 75))
    r = o.get("r") or size / 2
    ob = None
    if name == "hole" and any("black" in (q.get("name") or "") for q in T["objects"]):
        ob = None   # the black hole body already shows its horizon
    elif typ == "planet" or name in ("earth globe asia-australia", "earth globe americas", "earth globe europe-africa",
                                    "full moon", "new moon", "ringed planet", "globe showing asia-australia"):
        if "moon" in name:
            c1, c2 = (0.45, 0.45, 0.47), (0.75, 0.74, 0.72)
        elif "earth" in name or "globe" in name:
            c1, c2 = (0.02, 0.12, 0.45), (0.12, 0.42, 0.12)
        else:
            col = o.get("col") or [80, 150, 230]
            c1 = tuple(v / 255 * 0.55 for v in col); c2 = tuple(min(1, v / 255 * 1.1) for v in col)
        m, b = mat("planet_" + o["oid"], rough=0.7)
        noise_color(m, b, c1, c2, scale=2.5, bump=0.25)
        ob = sphere(o["oid"], W(x, y), r, m, 64)
        if "ringed" in name:
            rm, _ = mat("rings", color=(0.8, 0.7, 0.5), rough=0.6)
            bpy.ops.mesh.primitive_torus_add(major_radius=r * 1.6, minor_radius=r * 0.3, major_segments=96)
            rg = bpy.context.object; rg.scale = (1, 1, 0.02); rg.rotation_euler = (math.radians(72), 0, math.radians(-14))
            rg.data.materials.append(rm); rg.parent = ob; rg.location = (0, 0, 0)
    elif typ == "sun" or name in ("sun", "sun with face", "star", "glowing star"):
        hot = (1.0, 0.85, 0.55) if typ == "sun" or "sun" in name else (0.85, 0.9, 1.0)
        m, _ = mat("star_" + o["oid"], color=(0, 0, 0), emit=hot, strength=14.0)
        ob = sphere(o["oid"], W(x, y), r * (0.8 if typ == "sun" or "sun" in name else 0.35), m, 48)
        bpy.ops.object.light_add(type="POINT", location=W(x, y))
        L = bpy.context.object
        L.data.energy = 4e3 * r * r
        L.data.color = hot
        L.data.shadow_soft_size = r * 0.5
        L.parent = ob; L.location = (0, 0, 0)
    elif "black" in name or name == "hole" or "black hole" in name:
        ob = bh(o, x, y, r)
    elif typ == "droplet" or name in ("droplet", "sweat droplets", "bubbles"):
        m, _ = mat("water", color=(0.85, 0.95, 1.0), rough=0.02, trans=1.0, ior=1.33)
        ob = sphere(o["oid"], W(x, y), max(r, 3), m, 48)
    elif name in ("atom symbol",):
        root = bpy.data.objects.new("atom", None); bpy.context.collection.objects.link(root); root.location = W(x, y)
        nm, _ = mat("nucleus", color=(0.9, 0.25, 0.2), rough=0.3)
        em, _ = mat("electron", color=(0, 0, 0), emit=(0.4, 0.8, 1.0), strength=8)
        sphere("nuc", (0, 0, 0), r * 0.22, nm).parent = root
        for k in range(3):
            bpy.ops.mesh.primitive_torus_add(major_radius=r * 0.8, minor_radius=r * 0.012)
            t = bpy.context.object; t.rotation_euler = (math.radians(90), math.radians(60 * k), 0)
            t.data.materials.append(em); t.parent = root
        ob = root
    elif typ == "cloud":
        ob = cloud(x, y, o.get("s") or 0.5, o.get("dark"))
    elif typ == "icon" and o.get("png"):
        ob = billboard(o, x, y, size)
    if ob is not None:
        ob["full"] = list(ob.scale)
        objs.append(ob)
    else:
        objs.append(None)

# ------------------------------------------------------------------ camera + animation
cd = bpy.data.cameras.new("cam")
cd.lens, cd.sensor_width, cd.sensor_fit = LENS, SENSOR, "HORIZONTAL"
cd.shift_x, cd.shift_y = SHIFT_X, SHIFT_Y
cd.clip_end = 2e6
cam = bpy.data.objects.new("cam", cd)
bpy.context.collection.objects.link(cam)
sc.camera = cam
cam.rotation_euler = (math.radians(90), 0, 0)

last = [None] * len(objs)
for f in range(F0, F1 + 1):
    cx, cy, z, scl = T["frames"][f]
    dist = FPX / max(z, 1e-4)
    cam.location = (cx, -dist, -cy)
    cd.clip_start = max(0.001, dist * 0.002)
    cam.keyframe_insert("location", frame=f)
    cd.keyframe_insert("clip_start", frame=f)
    for i, ob in enumerate(objs):
        if ob is None:
            continue
        v = max(scl[i], 0.0001)
        if last[i] is None or abs(v - last[i]) > 1e-3 or f in (F0, F1):
            ob.scale = tuple(c * v for c in ob["full"])
            ob.keyframe_insert("scale", frame=f)
            ob.hide_render = scl[i] <= 0.0005
            ob.keyframe_insert("hide_render", frame=f)
            for ch in ob.children_recursive:
                ch.hide_render = ob.hide_render
                ch.keyframe_insert("hide_render", frame=f)
            last[i] = v
# slow spin for planets / disks (reads well in 3D)
for ob in objs:
    if ob is None:
        continue
    tgt = bpy.data.objects.get(ob.get("spin", "")) if ob.get("spin") else (ob if ob.type == "MESH" and len(ob.data.vertices) > 500 else None)
    if tgt is not None:
        tgt.keyframe_insert("rotation_euler", frame=F0)
        tgt.rotation_euler[2] += (F1 - F0) / sc.render.fps * 0.12
        tgt.keyframe_insert("rotation_euler", frame=F1)
for a in bpy.data.actions:
    for fc in a.fcurves:
        for k in fc.keyframe_points:
            k.interpolation = "LINEAR" if fc.data_path != "hide_render" else "CONSTANT"

# ------------------------------------------------------------------ bloom (compositor)
GLARE = os.environ.get("NAVI_3D_GLARE", "1") == "1"
sc.use_nodes = GLARE
ct = sc.node_tree if GLARE else None
if GLARE:
    pass
    rl = ct.nodes["Render Layers"]
    comp = ct.nodes["Composite"]
    gl = ct.nodes.new("CompositorNodeGlare")
    gl.glare_type = "FOG_GLOW"
    gl.quality = "LOW"
    gl.threshold = 1.0
    gl.size = 7
    ct.links.new(rl.outputs["Image"], gl.inputs["Image"])
    ct.links.new(gl.outputs["Image"], comp.inputs["Image"])

print(f"scene3d: env={ENV} objects={sum(o is not None for o in objs)} frames {F0}-{F1}", flush=True)
bpy.ops.render.render(animation=True)
