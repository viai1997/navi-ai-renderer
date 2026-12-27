"""Draws a story plan with Blender (Cycles, CPU).  python blend.py plan.json words.json out_dir first last [step] [scale] [samples]"""
import json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bpy, addon_utils
from mathutils import Matrix
import shapes as S
from model import Model
import genres, fur
from plan import FOV, CY, look

W, H, FPS = 720, 1280, 24
FAR = Matrix.Translation((0, 900, 0)) @ Matrix.Scale(1e-4, 4)        # parked out of sight (hide_render alone is missed by persistent data)


class Stage:
    def __init__(self, model, scale=1.0, samples=16):
        bpy.ops.wm.read_factory_settings(use_empty=True); addon_utils.enable("cycles")
        import looks; self.place = None; self.looks = looks; self.m = model; g = self.g = model.g; looks.use(g); sc = self.sc = bpy.context.scene; sc.render.engine = "CYCLES"; c = sc.cycles
        c.device = "CPU"; c.samples = samples; c.use_adaptive_sampling = True; c.adaptive_threshold = .04; c.adaptive_min_samples = min(8, samples); c.use_denoising = True; c.denoiser = "OPENIMAGEDENOISE"; c.denoising_prefilter = "ACCURATE" if g["sharpen"] else "FAST"; c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        c.max_bounces = 5; c.diffuse_bounces = 2; c.glossy_bounces = 3; c.transmission_bounces = 3; c.transparent_max_bounces = 10; c.caustics_reflective = c.caustics_refractive = False; c.blur_glossy = g["blur_glossy"]; c.pixel_filter_type = "BLACKMAN_HARRIS"; c.filter_width = g["filter"]; c.sample_clamp_indirect = 3; c.sample_clamp_direct = 12; c.seed = 3
        r = sc.render; r.resolution_x, r.resolution_y, r.resolution_percentage = *g["size"], int(100 * scale * W / g["size"][0]) if scale < 1 else 100; r.film_transparent = True; r.use_persistent_data = True; r.image_settings.file_format = "PNG"; r.image_settings.color_mode = "RGBA"; r.image_settings.compression = 15
        sc.view_settings.view_transform = "Khronos PBR Neutral"; sc.view_settings.exposure = g["exposure"]
        self._light(); self._camera(); self.objs, self.fx, self.dyn, self.coats = [], [], [], {}
        img = bpy.data.images.load(os.path.join(HERE, "assets", "earth.png"))
        for o in model.objs.values():
            for p in o.parts:
                me = self._mesh(p.mesh, f"{o.id}.{p.name}"); me.materials.append(looks.material(p.material, p.color, p.fill is not None, img if p.material == "earth" else None, p.tex) if p.material != "air" else self._air())
                b = self._obj(me); self.objs.append((o, p, b)); b.visible_shadow = not (self.g.get("far_shadows") is False and p.name in ("earth", "globe", "moon", "sun", "clouds", "air", "body", "ball")); q = fur.for_part(o, p, self.g)
                if q: self.coats[b.name] = self._strands(q)
        for f in model.fx: self._fx(f)
        import places; w = model.place
        if w: self._outdoors(places, w)

    def _outdoors(self, places, w):
        for o in list(self.sc.objects):
            if o.type == "LIGHT" and o.name.startswith("l"): bpy.data.objects.remove(o)
        self.place = places.Place(self, *w); self.g["outdoors"] = True; r = self.sc.render; r.film_transparent = False; self.sc.view_settings.view_transform = "AgX"; self.sc.view_settings.look = "AgX - Medium High Contrast"; self.sc.view_settings.exposure = 0

    # -------- setting
    def _light(self):
        w = bpy.data.worlds.new("w"); self.sc.world = w; w.use_nodes = True; nt = w.node_tree; N, L = nt.nodes, nt.links; bg = N["Background"]; co = N.new("ShaderNodeTexCoord"); sp = N.new("ShaderNodeSeparateXYZ"); L.new(co.outputs["Generated"], sp.inputs[0]); rp = N.new("ShaderNodeValToRGB"); e = rp.color_ramp.elements
        q = self.g["world"]; e[0].position, e[0].color = 0, (*q[0], 1); e[1].position, e[1].color = 1, (*q[2], 1); k = e.new(.55); k.color = (*q[1], 1); mp = N.new("ShaderNodeMapRange"); mp.inputs["From Min"].default_value = -1; L.new(sp.outputs[2], mp.inputs[0]); L.new(mp.outputs[0], rp.inputs[0]); L.new(rp.outputs[0], bg.inputs[0]); bg.inputs[1].default_value = q[3]
        for q in self.g["lights"]:
            strip = q[0] == "strip"; pos, size, power, col = q[1:] if strip else q
            l = bpy.data.lights.new("l", "AREA"); l.energy, l.color = power, col; l.shape = "RECTANGLE" if strip else "SQUARE"; l.size = size[0] if strip else size; l.size_y = size[1] if strip else l.size; o = bpy.data.objects.new("l", l); o.location = pos; o.rotation_euler = (Matrix.Identity(3) @ __import__("mathutils").Vector([-q for q in pos]).to_track_quat("-Z", "Y").to_matrix()).to_euler(); self.sc.collection.objects.link(o)

    def _camera(self):
        c = bpy.data.cameras.new("c"); c.sensor_fit = "VERTICAL"; c.angle = FOV; c.clip_start, c.clip_end = .02, 300; c.shift_y = (CY - .5); self.cam = bpy.data.objects.new("c", c); self.sc.collection.objects.link(self.cam); self.sc.camera = self.cam

    def _air(self):
        m = bpy.data.materials.new("air"); m.use_nodes = True; N, L = m.node_tree.nodes, m.node_tree.links; lw = N.new("ShaderNodeLayerWeight"); lw.inputs[0].default_value = .22; pw = N.new("ShaderNodeMath"); pw.operation = "POWER"; pw.inputs[1].default_value = 2.2; L.new(lw.outputs["Facing"], pw.inputs[0]); tr = N.new("ShaderNodeBsdfTransparent"); em = N.new("ShaderNodeEmission"); em.inputs[0].default_value = (.12, .42, 1, 1); em.inputs[1].default_value = 1.1; mx = N.new("ShaderNodeMixShader"); L.new(pw.outputs[0], mx.inputs[0]); L.new(tr.outputs[0], mx.inputs[1]); L.new(em.outputs[0], mx.inputs[2]); L.new(mx.outputs[0], N["Material Output"].inputs[0]); m.cycles.emission_sampling = "NONE"; return m

    # -------- numpy -> Blender
    def _mesh(self, m, name="m"):
        me = bpy.data.meshes.new(name); v = m["v"]; me.vertices.add(len(v)); me.vertices.foreach_set("co", v.astype("f4").ravel()); idx = np.concatenate([f.reshape(-1) for f in m["f"]]); sz = np.concatenate([np.full(len(f), f.shape[1]) for f in m["f"]]); me.loops.add(len(idx)); me.loops.foreach_set("vertex_index", idx.astype("i4")); me.polygons.add(len(sz)); me.polygons.foreach_set("loop_start", np.r_[0, np.cumsum(sz)[:-1]].astype("i4")); me.update(calc_edges=True); (m.get("cuv") is None and me.validate())
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
        if m.get("sharp"): me.set_sharp_from_angle(angle=math.radians(m["sharp"]))
        a = me.attributes.new("s", "FLOAT", "POINT"); a.data.foreach_set("value", np.clip(m["s"], 0, 1).astype("f4"))
        if m.get("col") is not None: a = me.attributes.new("Col", "FLOAT_COLOR", "POINT"); a.data.foreach_set("color", np.c_[m["col"], np.ones(len(v))].astype("f4").ravel())
        if m.get("cuv") is not None: me.uv_layers.new(name="UVMap").data.foreach_set("uv", m["cuv"].astype("f4").ravel())
        if m.get("uv") is not None:
            u = m["uv"][np.array([l.vertex_index for l in me.loops])].copy()
            for p in me.polygons:
                q = u[p.loop_start:p.loop_start + p.loop_total]
                if np.ptp(q[:, 0]) > .5: q[q[:, 0] < .5, 0] += 1
            me.uv_layers.new(name="UVMap").data.foreach_set("uv", u.astype("f4").ravel())
        me.update(); return me

    def _strands(self, q):
        P, r, c = q; n = len(P) // fur.K; h = bpy.data.hair_curves.new("coat"); h.add_curves([fur.K] * n); h.position_data.foreach_set("vector", P.astype("f4").ravel())
        a = h.attributes.get("radius") or h.attributes.new("radius", "FLOAT", "POINT"); a.data.foreach_set("value", r.astype("f4")); a = h.attributes.new("Col", "FLOAT_COLOR", "POINT"); a.data.foreach_set("color", np.c_[c, np.ones(len(c))].astype("f4").ravel()); h.materials.append(self.looks.strand()); return self._obj(h)

    def _obj(self, data):
        o = bpy.data.objects.new(data.name, data); self.sc.collection.objects.link(o); o.color = (0, 0, 0, 0)
        for k, v in (("tintf", 0.0), ("fill", 1.1), ("time", 0.0), ("plates", 0.0)): o[k] = v
        o["tint"] = (0.5, 0.5, 0.5); return o

    def _fx(self, f):
        if f.kind == "points":
            os_ = []
            for lk in (("lava0", "lava1", "lava2") if f.look == "lava" else (f.look,)):
                pc = bpy.data.pointclouds.new("p"); pc.resize(f.n); pc.attributes.get("radius") or pc.attributes.new("radius", "FLOAT", "POINT"); pc.materials.append(self.looks.points(lk, f.color)); os_.append(self._obj(pc))
            li = None
            if getattr(f, "lit", False): l = bpy.data.lights.new("pl", "POINT"); l.color, l.shadow_soft_size = (1, .36, .08), .35; li = bpy.data.objects.new("pl", l); self.sc.collection.objects.link(li)
            self.fx.append((f, os_, li))
        elif f.kind == "lumps":
            if not hasattr(self, "lumps"): self.lumps = [S.lumpy(i, .20, 1.25) for i in range(4)]
            mat = self.looks.material("smoke", _srgb(f.color)); ms = [self._mesh(q) for q in self.lumps]; [q.materials.append(mat) for q in ms]; self.fx.append((f, [self._obj(ms[f.m[i]]) for i in range(f.n)], None))
        else:
            me = self._mesh(f.mesh); me.materials.append(self.looks.material("glow", _srgb(f.color), True)); self.fx.append((f, [self._obj(me) for _ in range(f.n if f.kind == "rings" else 1)], None))

    def _walked(self, o, p, t):
        """How far the animal has travelled, in its own lengths: the legs keep step with the ground."""
        c = self.__dict__.setdefault("way", {})
        if o.id not in c:
            Q = np.array([self.m.part_mat(o, p, i / FPS) for i in range(int(self.m.total * FPS) + 2)]); s = np.linalg.norm(Q[:, :3, 0], axis=1); d = np.linalg.norm(np.diff(Q[:, :3, 3], axis=0), axis=1); d[(d > .5) | (s[1:] < 1e-6) | (s[:-1] < 1e-6)] = 0; c[o.id] = np.r_[0, np.cumsum(d / np.maximum(s[1:], 1e-6))]
        return float(np.interp(t * FPS, np.arange(len(c[o.id])), c[o.id]))

    # -------- one moment
    def pose(self, t):
        m = self.m; ch = m.ch
        for o, p, b in self.objs:
            M = m.part_mat(o, p, t); hid = bool(abs(np.linalg.det(M[:3, :3])) < 1e-9); b.hide_render = hid
            ct = self.coats.get(b.name)
            if ct: ct.hide_render = hid; ct.matrix_world = FAR if hid else Matrix(M.tolist()); ct.update_tag()
            if hid: b.matrix_world = FAR; b.update_tag(); continue
            b.matrix_world = Matrix(M.tolist()); n = f"{o.id}.{p.name}"; g = ch.get(n, "glow", ch.get(o.id, "glow", np.zeros(4), t), t); b.color = [float(x) for x in g]; k = n if ch.has(n, "tintf") else o.id
            b["tintf"] = float(ch.get(k, "tintf", 0.0, t)); b["tint"] = [float(x) for x in ch.get(k, "tint", np.array([.5, .5, .5]), t)]; b["time"] = float(t); b["plates"] = float(g[3]) if p.material == "earth" else 0.0
            if p.material == "earth": b.color = (0, 0, 0, 0)
            if p.fill is not None: b["fill"] = float(ch.get(n, "fill", ch.get(o.id, "fill", p.fill, t), t)) * 1.02
            if p.dynamic and (ch.has(o.id, p.dynamic[0]) or len(p.dynamic) > 2):
                s = float(ch.get(o.id, p.dynamic[0], p.dynamic[2] if len(p.dynamic) > 2 else 0.0, t)); s = (t, s) if len(p.dynamic) > 2 else (round(s, 4),)
                if self.__dict__.setdefault("last", {}).get(n) != s: self.last[n] = s; q = p.dynamic[1](*s); b.data.vertices.foreach_set("co", q["v"].astype("f4").ravel()); b.data.attributes["Col"].data.foreach_set("color", np.c_[q["col"], np.ones(len(q["v"]))].astype("f4").ravel()); b.data.update()
            if p.gait:
                mode, secs, stride, at = p.gait; w = t / secs if mode == "always" else self._walked(o, p, t) / stride
                if self.__dict__.setdefault("last", {}).get(n) != round(w, 4): self.last[n] = round(w, 4); b.data.vertices.foreach_set("co", at(w).astype("f4").ravel()); b.data.update()
            b.update_tag()
        for f, os_, li in self.fx:
            on = f.on(t)
            for o in os_:
                o.hide_render = not bool(on)
                if not on: o.matrix_world = FAR; o.update_tag()
            if li: L = f.light(t) if on else None; li.hide_render = L is None; li.data.energy = L[1] if L else 0; li.location = L[0] if L else (0, 0, 0)
            if not on: continue
            if f.kind == "points":
                P, r, h = f.points(t); r = r * f.fade(t); P = P.astype("f4").ravel()
                for i, o in enumerate(os_):
                    o.matrix_world = Matrix.Identity(4); d = o.data; q = r if len(os_) == 1 else r * (np.digitize(h, (.42, .78)) == i); d.attributes["position"].data.foreach_set("vector", P); d.attributes["radius"].data.foreach_set("value", np.maximum(q, 1e-6).astype("f4")); d.update_tag(); o.update_tag()
            elif f.kind == "lumps":
                g = f.fade(t)
                for o, M in zip(os_, f.mats(t)):
                    if M is not None and g < 1: M = M.copy(); M[:3, :3] *= max(g, 1e-3)
                    o.hide_render = M is None
                    o.matrix_world = Matrix(M.tolist()) if M is not None else FAR; o.update_tag()
            elif f.kind == "rings":
                for o, q in zip(os_, f.mats(t)):
                    o.hide_render = q is None
                    o.matrix_world = FAR
                    if q: o.matrix_world = Matrix(q[0].tolist()); o["fill"] = 1.1; o.update_tag()
            else: M, fl, lf = f.state(t); os_[0].hide_render = bool(lf < .02); os_[0].matrix_world = Matrix(M.tolist()); os_[0]["fill"] = fl * (lf if lf < 1 and t > f.t1 else 1); os_[0].update_tag()
        c, d, az, el = m.cam.at(t); fw, r, u = look(az, el); p = c + fw * d; self.place and self.place.lens(d); self.cam.matrix_world = Matrix(np.r_[np.c_[r, u, fw, p], [[0, 0, 0, 1]]].tolist())

    def shoot(self, t, path):
        self.pose(t); self.sc.render.filepath = os.path.abspath(path); bpy.ops.render.render(write_still=True)


def _srgb(c): return [x * 12.92 if x <= .0031308 else 1.055 * x ** (1 / 2.4) - .055 for x in c]


_back = {}


def backdrop(kind, w, h):
    """What stands far behind the scene: stars, out-of-focus lights or a fine floor grid (linear add, made once)."""
    from PIL import Image, ImageDraw, ImageFilter
    if (kind, w, h) in _back: return _back[kind, w, h]
    R = np.random.default_rng(5); k = w / 720; out = np.zeros((h, w, 3), "f4")
    if kind == "stars":
        for n, r, v in ((900, .55, .30), (170, .9, .65), (26, 1.5, 1.0)):
            im = Image.new("L", (w, h), 0); d = ImageDraw.Draw(im)
            for x, y, b in zip(R.uniform(0, w, n), R.uniform(0, h, n), R.uniform(.35, 1, n)): d.ellipse((x - r * k, y - r * k, x + r * k, y + r * k), fill=int(255 * v * b))
            out += np.asarray(im.filter(ImageFilter.GaussianBlur(.45 * k))).astype("f4")[..., None] / 255 * np.array((.92, .95, 1.0))
    elif kind.startswith("bokeh"):
        for i in range(26):
            im = Image.new("L", (w, h), 0); r = R.uniform(16, 62) * k; x, y = R.uniform(0, w), h * (.05 + .9 * R.uniform(0, 1)); ImageDraw.Draw(im).ellipse((x - r, y - r, x + r, y + r), fill=255); out += np.asarray(im.filter(ImageFilter.GaussianBlur(r * .10))).astype("f4")[..., None] / 255 * np.array(((.95, .80, .28) if i % 3 else (.45, .85, .35)) if kind == "bokeh" else ((.55, .80, 1) if i % 3 else (.95, .92, .80))) * R.uniform(.03, .10)
    elif kind == "grid":
        im = Image.new("L", (w, h), 0); d = ImageDraw.Draw(im); hz = .60 * h
        for i in range(-16, 17): d.line((w / 2 + i * w * .055, hz, w / 2 + i * w * .34, h), fill=255, width=max(1, round(1.1 * k)))
        for i in range(1, 15): y = hz + (h - hz) * (i / 14) ** 2.0; d.line((0, y, w, y), fill=255, width=max(1, round(1.1 * k)))
        fade = np.clip((np.arange(h) / h - .60) / .4, 0, 1)[:, None] ** .8; out += (np.asarray(im).astype("f4") / 255 * fade * .11)[..., None] * np.array((.62, .60, 1.0))
    _back[kind, w, h] = out; return out


def finish(png, jpg, g=None):
    """Studio background of the genre, a soft glow round bright parts, crisp edges, light vignette."""
    from PIL import Image, ImageFilter
    g = g or genres.pick({"genre": "environment"}); a = np.asarray(Image.open(png).convert("RGBA")).astype("f4") / 255; h, w = a.shape[:2]; al = a[..., 3:]; rgb = a[..., :3]; b0, b1, (cx, cy) = g["bg"]
    if g["sharpen"]:
        q = Image.fromarray((rgb * al * 255 + .5).astype("u1")); s = np.asarray(q.filter(ImageFilter.GaussianBlur(.9 * w / 1080))).astype("f4") / 255; rgb = np.clip(rgb + g["sharpen"] * (rgb * al - s) * (al > .98), 0, 1)
    Y, X = np.mgrid[0:h, 0:w]; x, y = X / w, Y / h; f = np.exp(-(((x - cx) / .55) ** 2 + ((y - cy) / .36) ** 2))[..., None]; bg = np.array(b0) + f * np.array(b1); bg = bg + (backdrop(g["back"], w, h) if g["back"] else 0); im = rgb * al + bg * (1 - al)
    lum = im.max(2, keepdims=True); sat = lum - im.min(2, keepdims=True); hot = im * np.clip((lum - .80) / .2, 0, 1) * np.clip(sat * 2.2, .12, 1); sm = Image.fromarray((np.clip(hot, 0, 1) * 255).astype("u1")).resize((w // 4, h // 4), Image.BILINEAR); k = w / 720
    for r, s in g["bloom"]: im = 1 - (1 - np.clip(im, 0, 1)) * (1 - s * np.asarray(sm.filter(ImageFilter.GaussianBlur(r * k)).resize((w, h), Image.BILINEAR)).astype("f4") / 255)
    if g.get("outdoors"): q = float(im[int(.10 * h):int(.29 * h)].mean()); t = np.clip((q - .30) / .4, 0, 1) * np.clip((.46 - y) / .34, 0, 1); t = (t * t * (3 - 2 * t))[..., None]; im *= 1 - t * np.array([.58, .43, .21])          # like a polarising filter: a deeper blue sky, so the captions stand out
    im *= (1 - (.12 if g.get("outdoors") else g["vignette"]) * np.clip(((x - .5) ** 2 * 1.6 + (y - .5) ** 2 * 1.5) * 1.7, 0, 1) ** 1.4)[..., None]; im += np.random.default_rng(1).normal(0, max(g["grain"], .0016), im.shape[:2])[..., None]       # a trace of noise keeps dark gradients free of steps
    Image.fromarray((np.clip(im, 0, 1) * 255 + .5).astype("u1")).save(jpg, quality=95, subsampling=0)


if __name__ == "__main__":
    plan, words, out = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]; os.makedirs(out, exist_ok=True); a = sys.argv[4:]
    first, last, step = int(a[0]), int(a[1]), int(a[2]) if len(a) > 2 else 1; scale = float(a[3]) if len(a) > 3 else 1; spp = int(a[4]) if len(a) > 4 else genres.pick(plan)["spp"]
    t0 = time.time(); m = Model(plan, words["words"], words["total"]); st = Stage(m, scale, spp); print("built", round(time.time() - t0, 1), "s", m.notes, flush=True); fr = range(first, last, step); tmp = os.path.join(out, f"_{first}.png")
    c, budget = st.sc.cycles, 60 * float(os.environ.get("RENDER_MINUTES", 65))
    for k, i in enumerate(fr):
        a = time.time(); st.shoot((i + .5) / FPS, tmp); finish(tmp, os.path.join(out, f"{i:05d}.jpg"), st.g); d = time.time() - a; left = budget - (time.time() - t0)
        if d * (len(fr) - k - 1) > left and c.samples > 6: c.samples = max(6, int(c.samples * .75)); c.adaptive_min_samples = min(6, c.samples); print("heavy picture:", round(d), "s, samples now", c.samples, flush=True)      # rather a touch softer than cut off by the clock
    if os.path.exists(tmp): os.remove(tmp)
    print(len(fr), "frames", round((time.time() - t0) / max(1, len(fr)), 2), "s each", flush=True)
