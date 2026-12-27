"""Turns downloaded animal models (glTF, with walking or swimming motion) into small files the renderer reads.
python tools_bake_animals.py source_dir k/n [names...]   ->  assets/animals/NAME.npz (points per moment, faces, uv) and NAME_i.jpg (painted coat)
Every animal ends up 2 long, standing on z 0, facing +x. Sources and licences: assets/animals/CREDITS.json"""
import bpy, sys, os, math, numpy as np, addon_utils
from mathutils import Matrix
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "animals"); os.makedirs(OUT, exist_ok=True)
# name: (file, yaw that turns its nose to +x, part of the clip's name, frames kept, "step" = legs move only while it travels / "always", loop seconds)
A = {"bear": ("bear", 90, "", 24, "always", 6.0), "fox": ("fox-red", 90, "", 32, "always", 8.0, (290, 490)), "tiger": ("tiger", 90, "", 32, "always", 10.0, (0, 300)), "elephant": ("elephant", -90, "", 24, "step", 2.0), "giraffe": ("giraffe", 90, "loopWalk", 24, "step", 1.8),
     "dog": ("dog-shepherd", 0, "", 24, "always", 3.6), "shiba": ("dog-shiba", 90, "sit", 24, "always", 3.0), "jaguar": ("jaguar", 90, "", 24, "always", 8.0), "rhino": ("rhino", 90, "", 24, "step", 1.0), "pig": ("pig", 90, "", 24, "always", 4.0, (0, 110)),
     "owl": ("owl-snowy", 90, "", 20, "always", 1.0), "hummingbird": ("hummingbird", 90, "", 16, "always", .5), "parrot": ("macaw", 90, "", 1, "still", 1), "cockatoo": ("cockatoo", 0, "", 1, "still", 1), "penguin": ("penguin-blue", 0, "", 1, "still", 1),
     "bee": ("bee", 90, "hover", 12, "always", .4), "butterfly": ("butterfly-monarch", 90, "", 20, "always", .8), "bat": ("bat", 180, "", 20, "always", .6), "crocodile": ("crocodile", 90, "", 24, "always", 3.0), "snake": ("cobra", 0, "idle", 24, "always", 3.0),
     "shark": ("shark-white", 90, "", 24, "always", 2.2), "dolphin": ("dolphin", 90, "", 24, "always", 1.6), "turtle": ("turtle-green", 90, "", 24, "always", 3.0), "whale": ("whale-humpback", 90, "", 24, "always", 5.0), "clownfish": ("clownfish", -90, "", 20, "always", 1.2),
     "gecko": ("gecko-tokay", -90, "", 24, "step", 1.0), "jellyfish": ("jellyfish", 0, "", 20, "always", 3.0), "manta": ("manta", 90, "", 32, "always", 8.0, (260, 480))}


def save(name, V, F, U, M, imgs, mode, secs, extra=None):
    V = np.asarray(V, "f4"); r = V[0]; lo, hi = r.min(0), r.max(0); k = 2 / max(hi[0] - lo[0], .8 * (hi[2] - lo[2]), .7 * (hi[1] - lo[1])); c = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, V[..., 2].min() if mode == "step" else lo[2]]); V = (V - c) * k
    if name == "bear": F_ok = (V[0][F][:, :, 2] < 1.43).all(1); F, U, M = F[F_ok], U[F_ok], M[F_ok]; V[..., 2] = np.minimum(V[..., 2], 1.6)      # a stray spike in the file
    q = np.abs(V).max() / 32000; np.savez_compressed(os.path.join(OUT, name + ".npz"), v=np.round(V / q).astype("i2"), q=q, f=F.astype("i4"), uv=U.astype("f2"), m=M.astype("i1"), mode=mode, secs=secs, tex=len(imgs), **(extra or {}))
    from PIL import Image
    for i, im in enumerate(imgs):
        if isinstance(im, str): Image.open(im).convert("RGB").save(os.path.join(OUT, f"{name}_{i}.jpg"), quality=90); continue
        w, h = im.size; a = np.empty(w * h * 4, "f4"); im.pixels.foreach_get(a); a = a.reshape(h, w, 4)[::-1]; Image.fromarray((np.clip(a, 0, 1) * 255).astype("u1")[..., :3]).save(os.path.join(OUT, f"{name}_{i}.jpg"), quality=90)
        if a[..., 3].min() < .5: Image.fromarray((a[..., 3] * 255).astype("u1")).save(os.path.join(OUT, f"{name}_{i}a.png"))


def bake(name, src):
    f, yaw, clip, n, mode, secs = A[name][:6]; bpy.ops.wm.read_factory_settings(use_empty=True); addon_utils.enable("io_scene_gltf2"); bpy.ops.import_scene.gltf(filepath=os.path.join(src, f + ".glb")); sc = bpy.context.scene
    acts = [a for a in bpy.data.actions]; pick = [a for a in acts if clip and clip.lower() in a.name.lower()] or acts
    if pick and len(acts) > 1:
        for o in sc.objects:
            if o.animation_data:
                o.animation_data.action = None
                for t in o.animation_data.nla_tracks: t.mute = not any(q.action == pick[0] for q in t.strips); t.is_solo = False
    a, b = A[name][6] if len(A[name]) > 6 else pick[0].frame_range if pick else (1, 1); obs = [o for o in sc.objects if o.type == "MESH" and not o.name.startswith("Icosphere") and len(o.data.polygons) > 3]; R = np.array(Matrix.Rotation(math.radians(yaw), 3, "Z")); V, F, U, M, imgs = [], [], [], [], []
    for k in range(n):
        sc.frame_set(int(round(a + (b - a) * k / max(1, n)))); dg = bpy.context.evaluated_depsgraph_get(); row = []; base = 0
        for o in obs:
            e = o.evaluated_get(dg); me = e.to_mesh(); v = np.empty(len(me.vertices) * 3, "f4"); me.vertices.foreach_get("co", v); W = np.array(e.matrix_world); v = v.reshape(-1, 3) @ W[:3, :3].T + W[:3, 3]
            if k == 0:
                me.calc_loop_triangles(); T = np.empty(len(me.loop_triangles) * 3, "i4"); L = T.copy(); me.loop_triangles.foreach_get("vertices", T); me.loop_triangles.foreach_get("loops", L); uv = np.zeros((len(me.loops), 2), "f4")
                if me.uv_layers: q = np.empty(len(me.loops) * 2, "f4"); me.uv_layers[0].data.foreach_get("uv", q); uv = q.reshape(-1, 2)
                mi = np.empty(len(me.loop_triangles), "i4"); me.loop_triangles.foreach_get("material_index", mi); F.append(T.reshape(-1, 3) + base); U.append(uv[L].reshape(-1, 3, 2)); ids = []
                for ms in o.material_slots or [None]:
                    im = None; col = (.5, .5, .5, 1)
                    if ms and ms.material and ms.material.node_tree:
                        p = next((x for x in ms.material.node_tree.nodes if x.type == "BSDF_PRINCIPLED"), None); s = p and p.inputs["Base Color"]; col = tuple(s.default_value) if s else col; seen = [l.from_node for l in s.links] if s else []
                        while seen:
                            x = seen.pop()
                            if x.type == "TEX_IMAGE" and x.image: im = x.image; break
                            seen += [l.from_node for i in x.inputs for l in i.links]
                    if im is None: im = bpy.data.images.new("flat", 8, 8); im.pixels.foreach_set(np.tile([c ** (1 / 2.2) for c in col[:3]] + [1.0], 64).astype("f4"))
                    if im not in imgs: imgs.append(im)
                    ids.append(imgs.index(im))
                M.append(np.array(ids)[np.minimum(mi, len(ids) - 1)])
            row.append(v @ R.T); base += len(v); e.to_mesh_clear()
        V.append(np.concatenate(row))
    save(name, V, np.concatenate(F), np.concatenate(U), np.concatenate(M), imgs, mode, secs); print("##", name, len(V[0]), "points", len(imgs), "coats", pick[0].name if pick else "-", (a, b), [x.name for x in acts][:9], flush=True)


if __name__ == "__main__":
    src = sys.argv[1]; k, n = map(int, sys.argv[2].split("/"))
    for i, name in enumerate(sys.argv[3:] or A):
        if i % n == k:
            try: bake(name, src)
            except Exception as e: import traceback; traceback.print_exc(); print("##", name, "FAILED", e)
