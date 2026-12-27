"""Materials for the 3D explainer kit (Blender nodes)."""
import bpy

from looks_rgb import rgb


#        colour      metal rough  bump(strength, scale)  extra
LOOKS = {
    "copper": ("#d9763c", 1, .24, None), "metal": ("#9aa5b5", 1, .22, None), "gold": ("#f0b541", 1, .22, None), "steel": ("#c3cad4", 1, .27, None), "iron": ("#5b626d", 1, .42, (.12, 14)),
    "plastic": ("#dfe5ee", 0, .32, None), "ceramic": ("#eef1f5", 0, .14, None), "rubber": ("#1b1f26", 0, .62, None), "dark": ("#161c26", .2, .38, None),
    "screen": ("#0c1724", 0, .08, None), "paper": ("#efe9dc", 0, .85, None), "fabric": ("#5577aa", 0, .95, (.25, 60)),
    "wood": ("#8a5a34", 0, .55, (.2, 9)), "rock": ("#6d6762", 0, .88, (.7, 5)), "soil": ("#5a3a25", 0, .95, (.8, 9)), "sand": ("#d9b27a", 0, .95, (.3, 40)),
    "metalrock": ("#7a6a5c", .3, .6, (.6, 7)), "leaf": ("#4f9d3a", 0, .5, (.15, 14)), "bark": ("#5e4531", 0, .9, (.9, 8)),
    "skin": ("#d99a78", 0, .48, (.05, 45)), "flesh": ("#c9434a", 0, .35, (.18, 9)), "bone": ("#ece2c8", 0, .5, (.1, 20)), "fat": ("#f1cf7a", 0, .42, (.3, 9)),
    "fur": ("#c78442", 0, .95, (.9, 34)), "feather": ("#e8e2d6", 0, .8, (.4, 30)), "scale": ("#4f8fae", .25, .35, (.2, 40)), "food": ("#e0a050", 0, .5, (.3, 12)),
    "snow": ("#eef4ff", 0, .7, (.2, 12)), "cloud": ("#eef2f8", 0, 1, (.2, 3)), "smoke": ("#6d6a6c", 0, 1, None),
    "ice": ("#a9dcf5", 0, .12, (.12, 6)), "glass": ("#bfe4f2", 0, .03, None), "water": ("#2f9fe0", 0, .05, (.12, 3)), "jelly": ("#f08aa0", 0, .15, None), "clear": ("#cfe8f2", 0, .03, None), "hand": ("#c08a63", 0, .5, None),
    "glow": ("#ffd23f", 0, .5, None), "lava": ("#ff6a1a", 0, .7, None), "sun": ("#ffb02e", 0, .7, None), "vcol": ("#808080", 0, .86, (.55, 9)), "scan": ("#808080", 0, .7, None), "earth": ("#2f7de1", 0, .5, None),
    "horn": ("#2c2a2b", 0, .34, (.10, 26)), "tendon": ("#e79a86", 0, .38, (.10, 22)), "vfur": ("#808080", 0, .9, (.35, 60)), "vsoft": ("#808080", 0, .42, None), "sea": ("#808080", 0, .10, None), "lit": ("#808080", 0, .25, None), "holo": ("#37d6ff", 0, .3, None),
}
PAINTED = {"vcol", "vfur", "vsoft", "sea", "lit"}       # colour comes from the model itself
CLEAR = {"glass", "water", "ice", "jelly", "clear"}
SOFT = {"skin", "hand", "flesh", "fat", "jelly", "cloud", "food", "leaf", "snow", "ice"}
_cache = {}
G = {}                                                    # the genre's look (genres.py), set by blend.py before anything is built


def use(g): G.clear(); G.update(g); LOOKS.update(g.get("looks", {})); _cache.clear()


EDGED = {"clear", "glass", "dark", "plastic", "steel", "iron", "ceramic", "rubber", "screen", "copper", "gold", "paper"}


def material(name, color=None, fillable=False, earth=None, tex=None):
    """Every material understands four object properties that the story can animate:
    object colour rgb+a = glow colour and amount, 'tint' (r,g,b) + 'tintf' = change of colour, 'fill' = how much is there."""
    name = name if name in LOOKS else "plastic"
    c = rgb(color) if color is not None else rgb(LOOKS[name][0]); key = (name, tuple(round(x, 4) for x in c), fillable) + ((tex[0],) if tex else ())
    if key in _cache: return _cache[key]
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; N, L = nt.nodes, nt.links
    out, P = N["Material Output"], N["Principled BSDF"]; _, metal, rough, bmp = LOOKS[name]
    new = lambda t, **k: _set(N.new("ShaderNode" + t), k)
    P.inputs["Metallic"].default_value = metal; P.inputs["Roughness"].default_value = rough; P.inputs["Base Color"].default_value = (*c, 1)
    co = new("TexCoord").outputs["Object"]; prop = lambda n: new("Attribute", attribute_type="OBJECT", attribute_name=n)
    bump = None
    if bmp:
        tx = new("TexNoise"); tx.inputs["Scale"].default_value = bmp[1]; tx.inputs["Detail"].default_value = 5; L.new(co, tx.inputs["Vector"])
        bump = new("Bump"); bump.inputs["Strength"].default_value = bmp[0]; bump.inputs["Distance"].default_value = .06 if bmp[1] < 30 else .012; L.new(tx.outputs[0], bump.inputs["Height"]); L.new(bump.outputs[0], P.inputs["Normal"])
        if name not in PAINTED | {"water", "cloud", "snow"}:          # gentle colour variation, so nothing looks like flat plastic
            r = new("ValToRGB"); lo, hi = (.82, 1.10) if G.get("name") in ("body", "nature") and name in SOFT | {"paper", "feather"} else (.62, 1.25); r.color_ramp.elements[0].color = (*[x * lo for x in c], 1); r.color_ramp.elements[1].color = (*[min(1, x * hi) for x in c], 1)
            r.color_ramp.elements[0].position, r.color_ramp.elements[1].position = .32, .68; L.new(tx.outputs[0], r.inputs[0]); L.new(r.outputs[0], P.inputs["Base Color"])
    if name in SOFT and not (name == "jelly" and G.get("name") == "body"):
        P.inputs["Subsurface Weight"].default_value = min(1, (.35 if name != "leaf" else .1) * G.get("subsurface", 1)); P.inputs["Subsurface Radius"].default_value = (.12, .06, .04); P.inputs["Subsurface Scale"].default_value = .5
    if name in ("plastic", "ceramic", "screen", "flesh"): P.inputs["Coat Weight"].default_value = .4; P.inputs["Coat Roughness"].default_value = .12
    sh = P.outputs[0]
    if name in PAINTED:
        a = new("Attribute", attribute_name="Col"); L.new(a.outputs["Color"], P.inputs["Base Color"])
        if name == "lit": L.new(a.outputs["Color"], P.inputs["Emission Color"]); P.inputs["Emission Strength"].default_value = .75        # a picture on a screen shines by itself
    if tex:                                 # a ready-made animal: its painted coat, a trace of soft sheen
        im = bpy.data.images.load(tex[0], check_existing=True); uv = new("UVMap"); tx = new("TexImage"); tx.image = im; tx.interpolation = "Cubic"; L.new(uv.outputs[0], tx.inputs[0]); L.new(tx.outputs[0], P.inputs["Base Color"]); P.inputs["Roughness"].default_value = tex[2]; P.inputs["Specular IOR Level"].default_value = .32; P.inputs["Sheen Weight"].default_value = .10 if tex[2] > .6 else 0
        bw = new("RGBToBW"); L.new(tx.outputs[0], bw.inputs[0]); bump = new("Bump"); bump.inputs["Strength"].default_value = tex[3] if len(tex) > 3 else .28; bump.inputs["Distance"].default_value = .012; L.new(bw.outputs[0], bump.inputs["Height"]); L.new(bump.outputs[0], P.inputs["Normal"])
        if tex[1]: ta = new("TexImage"); ta.image = bpy.data.images.load(tex[1], check_existing=True); ta.image.colorspace_settings.name = "Non-Color"; L.new(uv.outputs[0], ta.inputs[0]); tr = new("BsdfTransparent"); mx = new("MixShader"); L.new(ta.outputs[0], mx.inputs[0]); L.new(tr.outputs[0], mx.inputs[1]); L.new(sh, mx.inputs[2]); sh = mx.outputs[0]
    if G.get("edge") and name in ("clear", "glass"): P.inputs["Base Color"].default_value = (*[x * .02 for x in c], 1); P.inputs["Roughness"].default_value = .02      # only reflections, no milky veil
    if name in CLEAR:                       # thin clear shell: cheap, and what is inside stays easy to see
        tr = new("BsdfTransparent"); tr.inputs[0].default_value = (*[.55 + .45 * x ** .5 for x in c], 1); lw = new("LayerWeight"); lw.inputs["Blend"].default_value = .32
        mp = new("MapRange"); a, b = {"glass": (.05, .75), "clear": (.012, .42), "water": (.42, .95), "ice": (.45, .95), "jelly": (.35, .92)}[name]
        mp.inputs["To Min"].default_value, mp.inputs["To Max"].default_value = a, b; L.new(lw.outputs["Facing"], mp.inputs["Value"])
        mx = new("MixShader"); L.new(mp.outputs[0], mx.inputs[0]); L.new(tr.outputs[0], mx.inputs[1]); L.new(sh, mx.inputs[2]); sh = mx.outputs[0]
    if name == "smoke":                     # dense in the middle, fading at the rim, light passes through a little
        sky = new("NewGeometry"); ad = new("VectorMath", operation="ADD"); ad.inputs[1].default_value = (-.25, -.35, 1.1); L.new(sky.outputs["Normal"], ad.inputs[0]); nm = new("VectorMath", operation="NORMALIZE"); L.new(ad.outputs[0], nm.inputs[0]); L.new(nm.outputs[0], P.inputs["Normal"])     # soft light, as if it went through
        tr = new("BsdfTransparent"); lw = new("LayerWeight"); lw.inputs["Blend"].default_value = .5; mp = new("MapRange"); mp.inputs["From Min"].default_value, mp.inputs["From Max"].default_value = .0, .75; mp.inputs["To Min"].default_value, mp.inputs["To Max"].default_value = (.42, 0) if min(c) > .35 else (.62, 0)
        L.new(lw.outputs["Facing"], mp.inputs["Value"]); mx = new("MixShader"); L.new(mp.outputs[0], mx.inputs[0]); L.new(tr.outputs[0], mx.inputs[1]); L.new(sh, mx.inputs[2]); sh = mx.outputs[0]
    if name in ("glow", "lava", "sun"):
        em = new("Emission"); tm = prop("time")
        if name == "glow": em.inputs["Color"].default_value = (*c, 1); em.inputs["Strength"].default_value = 1.8 * G.get("glow", 1)
        else:                               # slowly churning: dark crust, orange, yellow-white
            tx = new("TexNoise", noise_dimensions="4D"); tx.inputs["Scale"].default_value = 1.9 if name == "lava" else 3; tx.inputs["Detail"].default_value = 6; tx.inputs["Distortion"].default_value = .7
            L.new(co, tx.inputs["Vector"]); ml = new("Math", operation="MULTIPLY"); ml.inputs[1].default_value = .22; L.new(tm.outputs["Fac"], ml.inputs[0]); L.new(ml.outputs[0], tx.inputs["W"])
            r = new("ValToRGB"); e = r.color_ramp.elements; e[0].position, e[0].color = .34, (.05, .004, .002, 1); e[1].position, e[1].color = .72, (1, .50, .05, 1)
            for p, q in ((.44, (.50, .022, .002, 1)), (.56, (1, .13, .006, 1))): k = e.new(p); k.color = q
            L.new(tx.outputs[0], r.inputs[0]); L.new(r.outputs[0], em.inputs["Color"]); em.inputs["Strength"].default_value = 1.5 if name == "lava" else 1.15
        sh = em.outputs[0]
    if name == "holo":                      # a scanned shape: dark glass, fine contour lines, bright rim
        sx = new("SeparateXYZ"); L.new(co, sx.inputs[0]); ml = new("Math", operation="MULTIPLY"); ml.inputs[1].default_value = 15; L.new(sx.outputs[1], ml.inputs[0]); fr = new("Math", operation="PINGPONG"); fr.inputs[1].default_value = .5; L.new(ml.outputs[0], fr.inputs[0])
        ln = new("MapRange"); ln.inputs["From Min"].default_value, ln.inputs["From Max"].default_value = .036, .018; L.new(fr.outputs[0], ln.inputs["Value"]); lw = new("LayerWeight"); lw.inputs["Blend"].default_value = .30; pw = new("Math", operation="POWER"); pw.inputs[1].default_value = 4.5; L.new(lw.outputs["Facing"], pw.inputs[0])
        k = new("Math", operation="MULTIPLY"); k.inputs[1].default_value = 0; L.new(ln.outputs[0], k.inputs[0]); mxm = new("Math", operation="MAXIMUM"); L.new(k.outputs[0], mxm.inputs[0]); L.new(pw.outputs[0], mxm.inputs[1])
        em = new("Emission"); em.inputs["Color"].default_value = (*c, 1); em.inputs["Strength"].default_value = 1.25; P.inputs["Base Color"].default_value = (.020, .034, .052, 1); P.inputs["Roughness"].default_value = .5; P.inputs["Specular IOR Level"].default_value = .45; mx = new("MixShader"); L.new(mxm.outputs[0], mx.inputs[0]); L.new(P.outputs[0], mx.inputs[1]); L.new(em.outputs[0], mx.inputs[2]); fd = new("MapRange"); fd.inputs["From Min"].default_value, fd.inputs["From Max"].default_value = -.85, -2.0; L.new(sx.outputs[1], fd.inputs["Value"]); tr = new("BsdfTransparent"); m2 = new("MixShader"); L.new(fd.outputs[0], m2.inputs[0]); L.new(mx.outputs[0], m2.inputs[1]); L.new(tr.outputs[0], m2.inputs[2]); sh = m2.outputs[0]      # it fades out towards the hand
    if name == "earth": sh = _earth(new, L, P, earth, prop)
    if name == "lit" and G.get("edge"): P.inputs["Roughness"].default_value = .5; P.inputs["Specular IOR Level"].default_value = .12; P.inputs["Emission Strength"].default_value = 1.05
    ed = G.get("edge")
    if ed and name in EDGED:                # every hard edge catches a thin line of light, like polished metal
        bv = new("Bevel"); bv.samples = 4; bv.inputs["Radius"].default_value = ed["r"]; ge = new("NewGeometry"); dt = new("VectorMath", operation="DOT_PRODUCT"); L.new(bv.outputs[0], dt.inputs[0]); L.new(ge.outputs["Normal"], dt.inputs[1])
        mr = new("MapRange"); mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = .995, .90; L.new(dt.outputs["Value"], mr.inputs["Value"])
        ep = new("BsdfPrincipled"); k = ed["color"]; ep.inputs["Base Color"].default_value = (*(k if not metal else [min(1, .35 * a + .75 * b) for a, b in zip(k, c)]), 1); ep.inputs["Metallic"].default_value = ed["metal"]; ep.inputs["Roughness"].default_value = .22; ep.inputs["Emission Color"].default_value = (*k, 1); ep.inputs["Emission Strength"].default_value = ed["emit"]
        mx = new("MixShader"); L.new(mr.outputs[0], mx.inputs[0]); L.new(sh, mx.inputs[1]); L.new(ep.outputs[0], mx.inputs[2]); sh = mx.outputs[0]
    # change of colour (magma cooling, leaves turning)
    tp = new("BsdfPrincipled"); tp.inputs["Roughness"].default_value = max(.45, rough); t, tf = prop("tint"), prop("tintf"); L.new(t.outputs["Color"], tp.inputs["Base Color"])
    if bump is None and name in ("lava", "sun"):
        tx = new("TexNoise"); tx.inputs["Scale"].default_value = 6; tx.inputs["Detail"].default_value = 5; L.new(co, tx.inputs["Vector"]); bump = new("Bump"); bump.inputs["Strength"].default_value = .7; bump.inputs["Distance"].default_value = .06; L.new(tx.outputs[0], bump.inputs["Height"])
    if bump: L.new(bump.outputs[0], tp.inputs["Normal"])
    mx = new("MixShader"); L.new(tf.outputs["Fac"], mx.inputs[0]); L.new(sh, mx.inputs[1]); L.new(tp.outputs[0], mx.inputs[2]); sh = mx.outputs[0]
    # glow on top
    oi = new("ObjectInfo"); em = new("Emission"); em.inputs["Strength"].default_value = 1.6; L.new(oi.outputs["Color"], em.inputs["Color"])
    lw = new("LayerWeight"); lw.inputs[0].default_value = .5; mr = new("MapRange"); mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = (.10, .75) if G.get("edge") and name not in ("glow", "lit", "copper") else (.38, 1.0); L.new(lw.outputs["Facing"], mr.inputs[0]); ml = new("Math", operation="MULTIPLY"); ml.use_clamp = True      # strongest at the edges, so the shape stays readable
    L.new(oi.outputs["Alpha"], ml.inputs[0]); L.new(mr.outputs[0], ml.inputs[1]); al = ml.outputs[0]
    mx = new("MixShader"); L.new(al, mx.inputs[0]); L.new(sh, mx.inputs[1]); L.new(em.outputs[0], mx.inputs[2]); sh = mx.outputs[0]
    if fillable:
        a, fl = new("Attribute", attribute_name="s"), prop("fill"); lt = new("Math", operation="LESS_THAN"); L.new(a.outputs["Fac"], lt.inputs[0]); L.new(fl.outputs["Fac"], lt.inputs[1])
        tr = new("BsdfTransparent"); mx = new("MixShader"); L.new(lt.outputs[0], mx.inputs[0]); L.new(tr.outputs[0], mx.inputs[1]); L.new(sh, mx.inputs[2]); sh = mx.outputs[0]
    L.new(sh, out.inputs["Surface"]); m.cycles.emission_sampling = "NONE" if name not in ("glow", "lava", "sun") else "FRONT"
    _cache[key] = m; return m


def strand():
    """Hair, fur and grass blades, coloured strand by strand."""
    if "strand" in _cache: return _cache["strand"]
    m = bpy.data.materials.new("strand"); m.use_nodes = True; nt = m.node_tree; N, L = nt.nodes, nt.links; P = N["Principled BSDF"]; new = lambda t, **k: _set(N.new("ShaderNode" + t), k)
    a = new("Attribute", attribute_name="Col"); L.new(a.outputs["Color"], P.inputs["Base Color"]); P.inputs["Roughness"].default_value = .48; P.inputs["Specular IOR Level"].default_value = .35; tl = new("BsdfTranslucent"); L.new(a.outputs["Color"], tl.inputs[0]); mx = new("MixShader"); mx.inputs[0].default_value = .30; L.new(P.outputs[0], mx.inputs[1]); L.new(tl.outputs[0], mx.inputs[2]); L.new(mx.outputs[0], N["Material Output"].inputs["Surface"])
    _cache["strand"] = m; return m


def _earth(new, L, P, img, prop):
    uv = new("UVMap"); tx = new("TexImage"); tx.image = img; tx.image.colorspace_settings.name = "Non-Color"; L.new(uv.outputs[0], tx.inputs[0]); sp = new("SeparateColor"); L.new(tx.outputs[0], sp.inputs[0])
    co = new("TexCoord").outputs["Object"]; nz = new("TexNoise"); nz.inputs["Scale"].default_value = 3.1; nz.inputs["Detail"].default_value = 8; L.new(co, nz.inputs["Vector"])
    ld = new("ValToRGB"); e = ld.color_ramp.elements; e[0].position, e[0].color = .38, (.045, .15, .035, 1); e[1].position, e[1].color = .64, (.42, .30, .14, 1); k = e.new(.52); k.color = (.13, .23, .06, 1); L.new(nz.outputs[0], ld.inputs[0])
    sea = new("ValToRGB"); e = sea.color_ramp.elements; e[0].color = (.006, .05, .17, 1); e[1].color = (.015, .13, .34, 1); L.new(nz.outputs[0], sea.inputs[0])
    mx = new("Mix", data_type="RGBA"); L.new(sp.outputs[0], mx.inputs[0]); L.new(sea.outputs[0], mx.inputs[6]); L.new(ld.outputs[0], mx.inputs[7]); L.new(mx.outputs[2], P.inputs["Base Color"])
    rg = new("MapRange"); rg.inputs["To Min"].default_value, rg.inputs["To Max"].default_value = .28, .85; L.new(sp.outputs[0], rg.inputs[0]); L.new(rg.outputs[0], P.inputs["Roughness"])
    bp = new("Bump"); bp.inputs["Strength"].default_value = .8; bp.inputs["Distance"].default_value = .05; ad = new("Math", operation="ADD"); ml = new("Math", operation="MULTIPLY"); L.new(nz.outputs[0], ml.inputs[0]); L.new(sp.outputs[0], ml.inputs[1]); L.new(ml.outputs[0], ad.inputs[0]); L.new(sp.outputs[0], ad.inputs[1]); L.new(ad.outputs[0], bp.inputs["Height"]); L.new(bp.outputs[0], P.inputs["Normal"])
    if G.get("name") == "space":            # seen from orbit: soft sea, white weather
        rg.inputs["To Min"].default_value = .50; P.inputs["Specular IOR Level"].default_value = .28; mp = new("Mapping"); mp.inputs["Scale"].default_value = (1, 1, 2.4); L.new(co, mp.inputs["Vector"]); cl = new("TexNoise"); cl.inputs["Scale"].default_value = 1.7; cl.inputs["Detail"].default_value = 11; cl.inputs["Roughness"].default_value = .62; cl.inputs["Distortion"].default_value = .9; L.new(mp.outputs[0], cl.inputs["Vector"])
        cr = new("MapRange"); cr.inputs["From Min"].default_value, cr.inputs["From Max"].default_value = .52, .68; L.new(cl.outputs[0], cr.inputs["Value"]); cm = new("Mix", data_type="RGBA"); L.new(cr.outputs[0], cm.inputs[0]); L.new(mx.outputs[2], cm.inputs[6]); cm.inputs[7].default_value = (.92, .94, .97, 1); L.new(cm.outputs[2], P.inputs["Base Color"])
    pl = prop("plates"); em = new("Emission"); em.inputs["Color"].default_value = (1, .33, .05, 1); m1 = new("Math", operation="MULTIPLY"); L.new(sp.outputs[1], m1.inputs[0]); L.new(pl.outputs["Fac"], m1.inputs[1])
    s = new("MixShader"); L.new(m1.outputs[0], s.inputs[0]); L.new(P.outputs[0], s.inputs[1]); em.inputs["Strength"].default_value = 2; L.new(em.outputs[0], s.inputs[2])
    e2 = new("Emission"); e2.inputs["Color"].default_value = (1, .25, .04, 1); m2 = new("Math", operation="MULTIPLY"); L.new(sp.outputs[2], m2.inputs[0]); L.new(pl.outputs["Fac"], m2.inputs[1]); L.new(m2.outputs[0], e2.inputs["Strength"]); ads = new("AddShader"); L.new(s.outputs[0], ads.inputs[0]); L.new(e2.outputs[0], ads.inputs[1])
    return ads.outputs[0]


def points(name, color, alpha=1.0):
    """Material for point clouds."""
    key = ("pt", name, tuple(round(x, 4) for x in color))
    if key in _cache: return _cache[key]
    m = bpy.data.materials.new("pt" + name); m.use_nodes = True; nt = m.node_tree; N, L = nt.nodes, nt.links; out, P = N["Material Output"], N["Principled BSDF"]
    new = lambda t, **k: _set(N.new("ShaderNode" + t), k)
    if name.startswith("lava"):             # lava0 = cooling, lava1 = red-orange, lava2 = yellow-hot (point clouds cannot carry a colour per point)
        c, e = ((.12, .012, .004), .8) if name == "lava0" else ((1, .115, .004), .95) if name == "lava1" else ((1, .40, .015), 1.05)
        em = new("Emission"); em.inputs["Strength"].default_value = e; lw = new("LayerWeight"); lw.inputs[0].default_value = .5; r = new("ValToRGB"); q = r.color_ramp.elements
        q[0].position, q[0].color = .15, (*[min(1, x * (1.5 if i else 1)) for i, x in enumerate(c)], 1); q[1].position, q[1].color = .85, (c[0] * .55, c[1] * .18, c[2] * .2, 1)      # hot middle, darker rim: reads as a round drop
        L.new(lw.outputs["Facing"], r.inputs[0]); L.new(r.outputs[0], em.inputs["Color"]); L.new(em.outputs[0], out.inputs[0])
    elif name == "glow":
        em = new("Emission"); em.inputs["Color"].default_value = (*color, 1); em.inputs["Strength"].default_value = 1.9; L.new(em.outputs[0], out.inputs[0])
    elif name in ("bubble", "water"):       # bright rim, see-through middle
        P.inputs["Base Color"].default_value = (*color, 1); P.inputs["Roughness"].default_value = .06; P.inputs["Emission Color"].default_value = (*color, 1); P.inputs["Emission Strength"].default_value = .55 if name == "bubble" else .25
        lw = new("LayerWeight"); lw.inputs[0].default_value = .4; mp = new("MapRange"); mp.inputs["To Min"].default_value, mp.inputs["To Max"].default_value = (.22, 1) if name == "bubble" else (.6, 1); L.new(lw.outputs["Facing"], mp.inputs[0])
        tr = new("BsdfTransparent"); mx = new("MixShader"); L.new(mp.outputs[0], mx.inputs[0]); L.new(tr.outputs[0], mx.inputs[1]); L.new(P.outputs[0], mx.inputs[2]); L.new(mx.outputs[0], out.inputs[0])
    else:
        P.inputs["Base Color"].default_value = (*color, 1); P.inputs["Roughness"].default_value = .4 if name == "ball" else .95
    m.cycles.emission_sampling = "NONE"; _cache[key] = m; return m


def _set(n, k):
    for a, b in k.items(): setattr(n, a, b)
    return n
