"""Draws the far view of a place all round, once: python tools_draw_places.py forest high|low [width] [samples]  ->  assets/places/NAME_high.exr"""
import sys, os, math, bpy, places
name, eye = sys.argv[1:3]; W = int(sys.argv[3]) if len(sys.argv) > 3 else 4096; spp = int(sys.argv[4]) if len(sys.argv) > 4 else 64; h = 2.5 if eye == "high" else .8


class Bare:
    """Just enough of a stage for a place."""
    def __init__(self): bpy.ops.wm.read_factory_settings(use_empty=True); self.sc = bpy.context.scene; self.g = {}; self.m = type("M", (), {"plan": {}})()
    def _mesh(self, m, name):
        import blend; return blend.Stage._mesh(self, m, name)


st = Bare(); sc = st.sc; sc.render.engine = "CYCLES"; p = places.Place(st, name, 1.0, -h, far=True); c = bpy.data.cameras.new("c"); c.type = "PANO"; c.panorama_type = "EQUIRECTANGULAR"; c.clip_end = 900; o = bpy.data.objects.new("c", c); sc.collection.objects.link(o); o.rotation_euler = (math.pi / 2, 0, -math.pi / 2); sc.camera = o
r = sc.render; r.resolution_x, r.resolution_y = W, W // 2; r.film_transparent = False; sc.cycles.samples = spp; sc.cycles.use_denoising = True; sc.cycles.use_adaptive_sampling = True; sc.cycles.adaptive_threshold = .03; sc.cycles.sample_clamp_indirect = 4; r.image_settings.file_format = "OPEN_EXR"; r.image_settings.color_depth = "16"; r.image_settings.exr_codec = "DWAA"; r.filepath = os.path.join(places.HERE, f"{name}_{eye}.exr"); bpy.ops.render.render(write_still=True)
r.image_settings.file_format = "JPEG"; sc.view_settings.view_transform = "AgX"; bpy.data.images["Render Result"].save_render("/tmp/place.jpg", scene=sc)
