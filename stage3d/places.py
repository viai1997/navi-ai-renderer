"""Real places for animals. The far view of each place is drawn once, all round, from full 3D trees and plants (tools_draw_places.py) and kept as a picture of light; the ground and plants close to the animal are real 3D in every frame.
Daylight from a real sky, photo-scanned ground, bark, ferns and rocks (Poly Haven and ambientCG, CC0), trees out to the horizon, a real lens."""
import math, os, random
import numpy as np
try: import bpy; from mathutils import Matrix, Vector
except ImportError: bpy = None                    # planning needs no Blender
import shapes as S
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "places")
# length of the animal in metres: the world is built to its scale
LENGTH = {"woodpecker": .23, "woodpecker skull": .045, "hummingbird": .09, "parrot": .85, "cockatoo": .45, "bee": .015, "butterfly": .06, "bat": .12, "penguin": .45, "gecko": .25, "snake": 1.4, "fox": 1.05, "dog": 1.1, "pig": 1.4, "jaguar": 1.7, "tiger": 2.2, "bear": 1.9, "giraffe": 3.6, "rhino": 3.6, "elephant": 5.0, "crocodile": 3.5,
          "shark": 4.0, "dolphin": 2.4, "turtle": 1.0, "whale": 13.0, "clownfish": .10, "jellyfish": .4, "manta": 4.0, "owl": .6, "shiba": .8,
          "cat": .6, "wolf": 1.3, "rabbit": .4, "mouse": .09, "cow": 2.3, "horse": 2.4, "lion": 2.1, "sheep": 1.3, "bird": .2, "fish": .3}
NAMES = ("forest", "meadow", "savanna", "sea", "snow")
ALIKE = {"woods": "forest", "wood": "forest", "jungle": "forest", "rainforest": "forest", "garden": "meadow", "field": "meadow", "farm": "meadow", "grass": "meadow", "grassland": "savanna", "plain": "savanna", "plains": "savanna", "desert": "savanna", "ocean": "sea", "underwater": "sea", "reef": "sea", "river": "sea", "ice": "snow", "arctic": "snow", "antarctica": "snow", "mountain": "snow"}
HOME = {**dict.fromkeys(("elephant", "giraffe", "rhino", "lion", "crocodile"), "savanna"), **dict.fromkeys(("dog", "shiba", "pig", "bee", "butterfly", "hummingbird", "cat", "rabbit", "cow", "horse", "sheep", "mouse"), "meadow"), **dict.fromkeys(("shark", "dolphin", "turtle", "whale", "clownfish", "jellyfish", "manta"), "sea"), "penguin": "snow"}
PERCH = {"woodpecker": 2.4, "woodpecker skull": 2.4, "hummingbird": 1.6, "parrot": 3.0, "cockatoo": 3.0, "bee": .9, "butterfly": .8, "bat": 3.0, "owl": 3.0, "shark": 5.0, "dolphin": 4.0, "turtle": 2.0, "whale": 16.0, "clownfish": .6, "jellyfish": 3.0, "manta": 5.0}          # metres above the ground


def _tex(nt, path, uv, colour=True, near=False):
    t = nt.nodes.new("ShaderNodeTexImage"); t.image = bpy.data.images.load(path, check_existing=True); t.interpolation = "Cubic" if near else "Linear"
    if not colour: t.image.colorspace_settings.name = "Non-Color"
    nt.links.new(uv, t.inputs[0]); return t.outputs[0]


class Place:
    def __init__(self, st, name, k, ground, seed=4, far=False):
        """k = scene units in one metre; ground = height of the ground in scene units; far = build the whole place, to draw its far view."""
        name = ALIKE.get(name, name); name = name if hasattr(Place, name) and name in NAMES else "forest"; self.far = far; high = -ground / k > 1.2 or name == "sea" and -ground / k > .3; self.near = 1e9 if far else 0 if high else 9.0; self.view = os.path.join(HERE, f"{name}_{'high' if high else 'low'}.exr"); self.view = self.view if os.path.exists(self.view) else next(iter(sorted(__import__("glob").glob(os.path.join(HERE, name + "_*.exr")))), self.view)
        self.st, self.name, self.k, self.z, self.sc = st, name, k, ground, st.sc; self.R = random.Random(seed); self.kits = {}; self.haze = (150, (.66, .74, .38)); c = st.sc.cycles; c.transparent_max_bounces = 48; c.diffuse_bounces = 3; c.max_bounces = 6
        self.wet = name == 'sea'; self.sky(turn=float(st.m.plan.get("sun", -2.35))); getattr(self, name)()

    def add(self, data, M, shadow=True):
        o = bpy.data.objects.new("place", data); self.sc.collection.objects.link(o); o.matrix_world = M; o.visible_shadow = shadow; return o

    def kit(self, path):
        """The separate plants or rocks of one file, each standing on its own origin."""
        if path not in self.kits:
            old = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=os.path.join(HERE, path)); new = [o for o in bpy.data.objects if o not in old]; bpy.context.view_layer.update(); out = []
            for o in new:
                if o.type == "MESH" and len(o.data.polygons) > 5:
                    M = np.array(o.matrix_world); v = np.empty(len(o.data.vertices) * 3, "f4"); o.data.vertices.foreach_get("co", v); v = v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]; lo, hi = v.min(0), v.max(0); v -= ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]); o.data.vertices.foreach_set("co", v.ravel()); o.data.update(); out.append(o.data)
                    for m in o.data.materials: self.leafy(m)
            for o in new: bpy.data.objects.remove(o)
            self.kits[path] = out
        return self.kits[path]

    def leafy(self, m):
        """Leaves let the sun shine through."""
        if not m or m.get("done"): return
        m["done"] = 1; m.cycles.emission_sampling = "NONE"; nt = m.node_tree; P = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not P: return
        if not P.inputs["Alpha"].is_linked: self.hazy(nt); return
        N, L = nt.nodes, nt.links; out = next(n for n in N if n.type == "OUTPUT_MATERIAL"); a = P.inputs["Alpha"].links[0].from_socket; L.remove(P.inputs["Alpha"].links[0]); P.inputs["Alpha"].default_value = 1; P.inputs["Roughness"].default_value = .55; c = P.inputs["Base Color"].links[0].from_socket if P.inputs["Base Color"].is_linked else None
        hs = N.new("ShaderNodeHueSaturation"); hs.inputs["Saturation"].default_value = 1.15; hs.inputs["Value"].default_value = 2.1; tl = N.new("ShaderNodeBsdfTranslucent"); mx = N.new("ShaderNodeMixShader"); mx.inputs[0].default_value = .45; tr = N.new("ShaderNodeBsdfTransparent"); m2 = N.new("ShaderNodeMixShader"); th = N.new("ShaderNodeMath"); th.operation = "GREATER_THAN"; th.inputs[1].default_value = .35
        if c: L.new(c, hs.inputs["Color"])
        L.new(hs.outputs[0], tl.inputs[0]); L.new(P.outputs[0], mx.inputs[1]); L.new(tl.outputs[0], mx.inputs[2]); L.new(a, th.inputs[0]); L.new(th.outputs[0], m2.inputs[0]); L.new(tr.outputs[0], m2.inputs[1]); L.new(mx.outputs[0], m2.inputs[2]); L.new(m2.outputs[0], out.inputs["Surface"]); self.hazy(nt, (tr, a, th))

    def hazy(self, nt, holes=None):
        """Sunlit air: what is further away turns lighter and softer."""
        N, L = nt.nodes, nt.links; out = next(n for n in N if n.type == "OUTPUT_MATERIAL"); src = out.inputs["Surface"].links[0].from_socket; cd = N.new("ShaderNodeCameraData"); lp = N.new("ShaderNodeLightPath"); d = N.new("ShaderNodeMath"); d.operation = "MULTIPLY"; d.inputs[1].default_value = -1 / (self.haze[0] * self.k); L.new(cd.outputs["View Distance"], d.inputs[0])
        e = N.new("ShaderNodeMath"); e.operation = "EXPONENT"; L.new(d.outputs[0], e.inputs[0]); f = N.new("ShaderNodeMath"); f.operation = "SUBTRACT"; f.inputs[0].default_value = 1; L.new(e.outputs[0], f.inputs[1]); g = N.new("ShaderNodeMath"); g.operation = "MULTIPLY"; L.new(f.outputs[0], g.inputs[0]); L.new(lp.outputs["Is Camera Ray"], g.inputs[1]); fac = g.outputs[0]
        if holes: h = N.new("ShaderNodeMath"); h.operation = "MULTIPLY"; L.new(fac, h.inputs[0]); L.new(holes[2].outputs[0], h.inputs[1]); fac = h.outputs[0]
        em = N.new("ShaderNodeEmission"); em.inputs[0].default_value = (*self.haze[1], 1); mx = N.new("ShaderNodeMixShader"); L.new(fac, mx.inputs[0]); L.new(src, mx.inputs[1]); L.new(em.outputs[0], mx.inputs[2]); L.new(mx.outputs[0], out.inputs["Surface"])

    def height(self, x, y):
        """Gentle ground, in metres, flat around the stage."""
        r = np.hypot(x, y); return (.55 * S.noise(np.c_[np.ravel(x) * .06, np.ravel(y) * .06, 0 * np.ravel(x)], 3, 7).reshape(np.shape(x)) + .10 * S.noise(np.c_[np.ravel(x) * .5, np.ravel(y) * .5, 0 * np.ravel(x)], 3, 8).reshape(np.shape(x))) * np.clip((r - 1.2) / 5, 0, 1) + .012 * np.clip(r - 12, 0, 99)

    def at(self, x, y, size=1.0, turn=None, sink=0.0, lean=0.0):
        k = self.k; z = float(self.height(np.array([x]), np.array([y]))[0]) - sink; return Matrix.Translation((x * k, y * k, self.z + z * k)) @ Matrix.Rotation(self.R.uniform(0, 6.28) if turn is None else turn, 4, "Z") @ Matrix.Rotation(self.R.uniform(-lean, lean), 4, "X") @ Matrix.Scale(size * k, 4)

    def scatter(self, n, near, far, gap=0.0, front=.25, bias=1.0):
        """Spots round the stage, denser close by; few in front, where the camera stands."""
        out = []
        for _ in range(n * 30):
            if len(out) >= n: break
            r = near + (far - near) * self.R.random() ** bias; a = self.R.uniform(-math.pi, math.pi); x, y = r * math.sin(a), r * math.cos(a)
            if not self.far and abs(a) > 1.95 and self.R.random() > front: continue
            if r > self.near: continue
            if gap and any((x - p) ** 2 + (y - q) ** 2 < gap ** 2 for p, q in out): continue
            out.append((x, y))
        return out

    def sky(self, high=.62, turn=-2.35, strength=.30, sun=6.0, haze=1.0):
        w = bpy.data.worlds.new("sky"); self.sc.world = w; w.use_nodes = True; N, L = w.node_tree.nodes, w.node_tree.links; s = N.new("ShaderNodeTexSky"); s.sun_disc = False; s.sun_elevation = high; s.sun_rotation = math.pi / 2 - turn
        L.new(s.outputs[0], N["Background"].inputs[0]); N["Background"].inputs[1].default_value = strength
        if self.far and self.wet:                     # looking up through water: bright above, deep blue around
            g = N.new("ShaderNodeValToRGB"); q = N.new("ShaderNodeSeparateXYZ"); L.new(N.new("ShaderNodeTexCoord").outputs["Generated"], q.inputs[0]); mr = N.new("ShaderNodeMapRange"); mr.inputs["From Min"].default_value = -1; L.new(q.outputs[2], mr.inputs[0]); L.new(mr.outputs[0], g.inputs[0]); e = g.color_ramp.elements
            for (pos, c), k in zip(((.0, (.004, .03, .05)), (1, (.75, 1.0, 1.0))), e): k.position = pos; k.color = (*c, 1)
            for pos, c in ((.48, (.010, .13, .22)), (.62, (.02, .24, .36)), (.86, (.10, .52, .66))): k = e.new(pos); k.color = (*c, 1)
            L.new(g.outputs[0], N["Background"].inputs[0]); N["Background"].inputs[1].default_value = 1.2
        if not self.far: e = N.new("ShaderNodeTexEnvironment"); e.image = bpy.data.images.load(self.view, check_existing=True); mp = N.new("ShaderNodeMapping"); mp.inputs["Rotation"].default_value[2] = math.radians(float(self.st.m.plan.get("view", 225) or 0)); L.new(N.new("ShaderNodeTexCoord").outputs["Generated"], mp.inputs["Vector"]); L.new(mp.outputs[0], e.inputs["Vector"]); L.new(e.outputs[0], N["Background"].inputs[0]); N["Background"].inputs[1].default_value = {"forest": 1.9, "sea": 1.25, "savanna": .85, "snow": .8}.get(self.name, 1.0)
        l = bpy.data.lights.new("sun", "SUN"); l.energy = sun; l.color = (1, .93, .80); l.angle = .012; d = Vector((math.cos(turn) * math.cos(high), math.sin(turn) * math.cos(high), math.sin(high))); o = bpy.data.objects.new("sun", l); o.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); self.sc.collection.objects.link(o); self.sun = d

    def ground(self, tex, tile, tint=(1, 1, 1), size=420):
        if not self.near: return
        size = size if self.far else 60
        n = 260; u = np.linspace(-1, 1, n); c = np.sign(u) * np.abs(u) ** 3.0 * size / 2; X, Y = np.meshgrid(c, c, indexing="ij"); Z = self.height(X, Y); v = np.stack([X * self.k, Y * self.k, self.z + Z * self.k], 2).reshape(-1, 3); f = S.grid_faces(n, n); me = self.st._mesh({"v": v, "f": [f], "s": np.zeros(len(v)), "cuv": (np.stack([X, Y], 2).reshape(-1, 2) / tile)[f.ravel()]}, "ground")
        m = bpy.data.materials.new("ground"); m.use_nodes = True; nt = m.node_tree; P = nt.nodes["Principled BSDF"]; uv = nt.nodes.new("ShaderNodeUVMap").outputs[0]; c = _tex(nt, os.path.join(HERE, tex + "_diff_1k.jpg"), uv, near=True); mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.blend_type = "MULTIPLY"; mx.inputs[0].default_value = 1; nt.links.new(c, mx.inputs[6]); mx.inputs[7].default_value = (*tint, 1); 
        tc = nt.nodes.new("ShaderNodeTexCoord").outputs["Object"]; no = nt.nodes.new("ShaderNodeTexNoise"); no.inputs["Scale"].default_value = .35 / self.k; no.inputs["Detail"].default_value = 6; nt.links.new(tc, no.inputs["Vector"]); rp = nt.nodes.new("ShaderNodeValToRGB"); e = rp.color_ramp.elements; e[0].position, e[1].position = .40, .62; e[0].color, e[1].color = (1.15, .95, .72, 1), (.52, .82, .30, 1); nt.links.new(no.outputs[0], rp.inputs[0]); m2 = nt.nodes.new("ShaderNodeMix"); m2.data_type = "RGBA"; m2.blend_type = "MULTIPLY"; m2.inputs[0].default_value = 1; nt.links.new(mx.outputs[2], m2.inputs[6]); nt.links.new(rp.outputs[0], m2.inputs[7]); nt.links.new(m2.outputs[2], P.inputs["Base Color"])
        if self.name in ("snow", "sea"):              # fresh snow, or rippled sand under a net of sunlight
            c = nt.nodes.new("ShaderNodeRGB"); c.outputs[0].default_value = (.86, .90, .96, 1) if self.name == "snow" else (.55, .47, .33, 1); nt.links.new(c.outputs[0], P.inputs["Base Color"]); w = nt.nodes.new("ShaderNodeTexWave"); w.inputs["Scale"].default_value = (.5 if self.name == "snow" else 2.2) / self.k; w.inputs["Distortion"].default_value = 6; w.inputs["Detail"].default_value = 3; nt.links.new(tc, w.inputs["Vector"]); bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = .5; bp.inputs["Distance"].default_value = .05 * self.k; nt.links.new(w.outputs[1], bp.inputs["Height"]); nt.links.new(bp.outputs[0], P.inputs["Normal"]); self.hazy(nt); me.materials.append(m); self.add(me, Matrix.Identity(4)); return
        nm = nt.nodes.new("ShaderNodeNormalMap"); nt.links.new(_tex(nt, os.path.join(HERE, tex + "_nor_gl_1k.jpg"), uv, False), nm.inputs["Color"]); nt.links.new(nm.outputs[0], P.inputs["Normal"]); P.inputs["Roughness"].default_value = .9; P.inputs["Specular IOR Level"].default_value = .2; self.hazy(nt); me.materials.append(m); self.add(me, Matrix.Identity(4))

    def clear_of_sun(self, x, y, h):
        """False when a tree here would put the stage in the shade."""
        d = self.sun; a = math.hypot(d.x, d.y); s = (x * d.x + y * d.y) / a; side = abs(x * d.y - y * d.x) / a; return not (s > 0 and side < 4.5 and s * d.z / a < h + 2)

    def forest(self):
        self.ground("forest_leaves_02", 1.6, (.80, .86, .62)); 
        if not self.near: return
        if self.far: self.trees()
        self.plants()

    def trees(self):
        big = self.kit("broadleaf-mature-a.glb")[0]; fir = self.kit("fir-mature-a.glb")[0]; young = self.kit("fir-young-a.glb")[0]
        for x, y in self.scatter(80, 5, 34, 2.6, .12, .8) + self.scatter(1000, 30, 150, 2.0, .1, .7):
            t = self.R.random(); r = math.hypot(x, y); d, h = (fir, 19) if t < .34 else (big, 26) if t < .66 else (young, 9)
            if self.clear_of_sun(x, y, h): self.add(d, self.at(x, y, self.R.uniform(.75, 1.2), sink=.15, lean=.03), shadow=self.R.random() < .28)

    def plants(self):
        fern, rock, grass, stump = self.kit("fern_02/fern_02.gltf"), self.kit("rock_moss_set_01/rock_moss_set_01.gltf"), self.kit("grass_medium_02/grass_medium_02.gltf"), self.kit("tree_stump_01/tree_stump_01.gltf")
        for x, y in self.scatter(700 if self.far else 60, 1.7, 45 if self.far else 9, .5, .5, 1.3): self.add(self.R.choice(fern), self.at(x, y, self.R.uniform(.9, 1.9), lean=.15))
        for x, y in self.scatter(1500 if self.far else 260, 1.0, 40 if self.far else 9, .2, .6, 1.3): self.add(self.R.choice(grass), self.at(x, y, self.R.uniform(.6, 1.3), lean=.1))
        for x, y in self.scatter(26 if self.far else 5, 3.0, 40, 1.5, .3): self.add(self.R.choice(rock), self.at(x, y, self.R.uniform(.25, .8), sink=.12))
        for x, y in self.scatter(4, 4, 18, 3, 0): self.add(stump[0], self.at(x, y, self.R.uniform(.8, 1.3), sink=.05))

    def spread(self, kit, n, reach, near, gap, sizes, sink=0.0, lean=0.0, start=1.2, tint=None):
        """Many copies of small things: n in the far view, `near` close to the animal."""
        for x, y in self.scatter(n if self.far else near, start, reach if self.far else 9, gap, .5, 1.3): self.add(self.R.choice(kit), self.at(x, y, self.R.uniform(*sizes), sink=sink, lean=lean))

    def tinted(self, path, colour):
        """The same plant in another season."""
        k = self.kit(path)
        for m in {m for d in k for m in d.materials if m}:
            P = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None); l = P and P.inputs["Base Color"].links
            if not l or m.get("tinted"): continue
            m["tinted"] = 1; a = l[0].from_socket; N, L = m.node_tree.nodes, m.node_tree.links; bw = N.new("ShaderNodeRGBToBW"); L.new(a, bw.inputs[0]); mr = N.new("ShaderNodeMapRange"); mr.inputs["From Max"].default_value = .22; L.new(bw.outputs[0], mr.inputs[0]); mx = N.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.inputs[6].default_value = (*[c * .25 for c in colour], 1); mx.inputs[7].default_value = (*colour, 1); L.new(mr.outputs[0], mx.inputs[0]); L.new(mx.outputs[2], P.inputs["Base Color"])
        return k

    def meadow(self):
        self.haze = (260, (.62, .74, .80)); self.ground("forest_leaves_02", 1.3, (.55, .95, .30)); big = self.kit("broadleaf-mature-a.glb")[0] if self.far else None; fir = self.kit("fir-mature-a.glb")[0] if self.far else None
        for x, y in self.scatter(260, 45, 150, 3, .5, .8) if self.far else (): self.add(self.R.choice((big, big, fir)), self.at(x, y, self.R.uniform(.6, 1.1), sink=.2))
        self.spread(self.kit("grass_medium_02/grass_medium_02.gltf"), 9000, 60, 900, 0, (.7, 1.5), lean=.12, start=.5); self.spread(self.kit("fern_02/fern_02.gltf"), 60, 40, 3, 1, (.6, 1.0), start=5); self.spread(self.kit("rock_moss_set_01/rock_moss_set_01.gltf"), 14, 45, 2, 2, (.2, .7), .1, start=4)

    def savanna(self):
        self.haze = (420, (.86, .76, .58)); self.ground("forest_leaves_02", 2.2, (1.5, 1.05, .62)); big = self.kit("broadleaf-mature-a.glb")[0] if self.far else None
        for x, y in self.scatter(46, 30, 190, 14, .5, .8) if self.far else (): self.add(big, self.at(x, y, self.R.uniform(.35, .62), sink=.2))
        self.spread(self.tinted("grass_medium_02/grass_medium_02.gltf", (.62, .44, .17)), 9000, 80, 1500, 0, (.9, 2.4), lean=.15, start=.8); self.spread(self.kit("rock_moss_set_01/rock_moss_set_01.gltf"), 20, 70, 2, 3, (.3, 1.1), .15, start=5)

    def snow(self):
        self.haze = (300, (.74, .83, .95)); self.ground("forest_leaves_02", 3, (0, 0, 0)); fir = self.kit("fir-mature-a.glb")[0] if self.far else None
        for x, y in self.scatter(110, 60, 190, 5, .5, .8) if self.far else (): self.add(fir, self.at(x, y, self.R.uniform(.5, 1), sink=.2))
        self.spread(self.kit("rock_moss_set_01/rock_moss_set_01.gltf"), 40, 80, 3, 2, (.4, 1.6), .3, start=4)

    def sea(self):
        self.haze = (13, (.012, .16, .26)); self.ground("forest_leaves_02", 3, (0, 0, 0)); self.spread(self.kit("rock_moss_set_01/rock_moss_set_01.gltf"), 420, 45, 14, .5, (.3, 1.5), .2, start=5); self.spread(self.tinted("fern_02/fern_02.gltf", (.20, .30, .10)), 500, 40, 30, .3, (.8, 2.4), start=2)

    def lens(self, focus, blur=.045):
        """blur = size of a far point of light, in scene units on the stage."""
        c = self.st.cam.data; c.clip_end = 400 * self.k; c.dof.use_dof = True; c.dof.focus_distance = focus; c.dof.aperture_fstop = c.lens / 1000 / blur; c.dof.aperture_blades = 7


def opened(plan):
    """Blocks of land that the story cuts open must stay; others give way to the real ground."""
    t = {str(q).split(".")[0] for b in plan.get("beats") or [] if isinstance(b, dict) for a in b.get("do") or [] if isinstance(a, dict) and a.get("type") in ("open", "explode", "fill") for q in (a["id"] if isinstance(a.get("id"), list) else [a.get("id")])}
    return {str(o.get("id")) for o in plan.get("objects") or [] if isinstance(o, dict) and str(o.get("kind")).lower() == "block" and (o.get("cut") or str(o.get("id")) in t)}


def wanted(plan, g):
    """(name, units per metre, ground height) for a plan, or None."""
    import real
    p = str(plan.get("place") or "").lower().strip()
    if g["name"] != "nature" and not p or p in ("studio", "none"): return None
    best = None; top = " ".join(str(o.get("top")) for o in plan.get("objects") or [] if isinstance(o, dict)); p = p or ("snow" if "snow" in top else "sea" if "seabed" in top else ""); cut = bool(opened(plan))
    for o in plan.get("objects") or []:
        k = isinstance(o, dict) and (real.has(o.get("species") or o.get("kind")) or str(o.get("kind")).lower())
        if k in LENGTH: s = o.get("scale", 1); s = float(s if isinstance(s, (int, float)) else 1); best = (k, 2 * s / LENGTH[k], o); break
    if best is None: return (p or "forest", 6.0, -18.0)                                      # plants and small things: at eye height, the place behind them
    k, u, o = best; at = o.get("at") or [0, 0, 0]; return (p or HOME.get(k, "forest"), u, float(at[2]) - (6 if cut else PERCH.get(k, 0)) * u)
