"""One look per genre: materials, light, colours, edges, motion, picture size and sound. The plan names it ("genre"); if not, the topic decides."""
import re

BASE = dict(size=(720, 1280), spp=12, chunk=100, exposure=.25, world=((.02, .035, .06), (.07, .11, .18), (.55, .68, .9), .55), looks={}, edge=None, flow={}, trail=0, line=1.0, glow=1.0, subsurface=1.0,
            lights=(((-5.5, -7, 7.5), 4.5, 1050, (1, .95, .88)), ((7.5, 3.5, 4.5), 4, 900, (.42, .66, 1)), ((-7.5, 5, 2.5), 3, 420, (.35, .6, 1)), ((5, -8, .5), 6, 170, (.75, .85, 1))),
            bg=((.010, .018, .038), (.062, .125, .205), (.42, .46)), back=None, bloom=((3, .38), (11, .34), (30, .26)), sharpen=0.0, vignette=.30, grain=.0035, filter=1.5, blur_glossy=1.0,
            cam=dict(orbit=1.0, push=1.0), caption=1.0, field=(.15, .6, 1), sound=dict(bed=None, move=("swish", .22), swap={}, gain=1.0, low=1.0))

GENRES = {
    # sharp and precise: near-black bodies, thin bright metal edges, hairlines of light, three colours (navy, copper, teal)
    "technology": dict(size=(1080, 1920), spp=16, chunk=36, exposure=.10, world=((.012, .018, .030), (.050, .075, .115), (.26, .36, .52), .80), edge=dict(r=.012, color=(.62, .72, .86), metal=.9, emit=.20), trail=7, line=.42, glow=1.15,
        looks={"dark": ("#0b111b", .0, .34, None), "plastic": ("#101826", 0, .36, None), "steel": ("#8b97a8", 1, .20, None), "iron": ("#39424f", 1, .30, None), "ceramic": ("#cfd8e4", 0, .16, None), "screen": ("#050a12", 0, .06, None), "copper": ("#d8672a", 1, .20, None), "gold": ("#e3a73a", 1, .18, None), "rubber": ("#0b0e14", 0, .5, None)},
        lights=(("strip", (-4.6, -5.5, 5.6), (.45, 8), 620, (.92, .96, 1)), ("strip", (5.4, -2.2, 4.8), (.35, 8), 520, (.62, .80, 1)), ("strip", (-5.4, 4.6, 2.2), (.4, 7), 560, (.45, .70, 1)), ("strip", (4.6, 5.2, 3.0), (.4, 7), 460, (.55, .78, 1)), ((0, -9, 2.5), 6, 260, (.80, .88, 1)), ((0, 1.0, 9), 3.2, 240, (.9, .95, 1))),
        bg=((.010, .019, .040), (.080, .145, .235), (.36, .45)), bloom=((2, .22), (7, .16), (22, .10)), sharpen=.55, vignette=.34, grain=0.0, filter=1.05, blur_glossy=.2, caption=1.12, field=(.10, .72, 1),
        sound=dict(bed=("hum", .55), move=("servo", .20), swap={"swish": "servo", "shimmer": "glassy", "bubbles": "ticks"}, gain=.95, low=1.0)),
    # the look of the volcano film: soft light, rough rock, smoke, warm against cold
    "environment": dict(),
    # inside the body: wet tissue lit from behind, warm red dark, cyan rim
    "body": dict(size=(1080, 1920), spp=20, chunk=48, exposure=.22, world=((.05, .012, .018), (.12, .035, .045), (.75, .52, .50), .50), subsurface=1.7,
        looks={"flesh": ("#b3222c", 0, .30, (.16, 13)), "skin": ("#d8926c", 0, .38, (.06, 60)), "bone": ("#efe3c6", 0, .36, (.12, 24)), "fat": ("#f3c86a", 0, .26, (.35, 11)), "jelly": ("#ff8fa0", 0, .08, None), "ceramic": ("#f1ece8", 0, .12, None)},
        lights=(((-4.5, -7, 6.5), 3.6, 900, (1, .90, .84)), ((6.5, 5.5, 3.8), 3, 1000, (1, .38, .30)), ((-6.5, 6, 1.8), 2.6, 420, (.30, .75, .95)), ((4, -8, 0), 5, 150, (1, .82, .78))),
        bg=((.022, .006, .012), (.165, .030, .042), (.55, .44)), bloom=((3, .30), (12, .30), (34, .28)), sharpen=.25, vignette=.36, grain=.002, filter=1.25, field=(.2, .85, .95),
        sound=dict(bed=("pulse", .8), move=("whoomp", .25), swap={"swish": "whoomp", "grind": "whoomp"}, gain=1.0, low=1.0)),
    # one hard sun, black shadows, stars; slow and wide
    "space": dict(size=(1080, 1920), spp=20, chunk=48, exposure=.30, world=((.001, .001, .002), (.002, .003, .006), (.006, .009, .016), .6),
        looks={"rock": ("#77706a", 0, .92, (.9, 5)), "metalrock": ("#83715f", .25, .62, (.8, 7)), "steel": ("#c9d0da", 1, .22, None), "gold": ("#f0b03c", 1, .26, (.25, 22)), "plastic": ("#d9dee6", 0, .4, None)},
        lights=(((-9.2, -5.4, 4.2), .9, 3700, (1, .95, .88)), ((8, 5.5, 1.0), 2.5, 300, (.25, .42, 1)), ((3, -9, -1), 6, 40, (.5, .62, 1))),
        bg=((.0016, .0022, .0060), (.022, .016, .052), (.70, .34)), back="stars", bloom=((3, .34), (12, .34), (44, .34)), sharpen=.35, vignette=.22, grain=0.0, filter=1.2, cam=dict(orbit=.6, push=.8), field=(.4, .5, 1),
        sound=dict(bed=("drone", 1.0), move=("whoomp", .20), swap={"swish": "whoomp", "bubbles": "glassy"}, gain=.9, low=1.0)),
    # outdoors at golden hour: warm key, green shade, out-of-focus lights behind
    "nature": dict(size=(1080, 1920), spp=20, chunk=36, exposure=.32, world=((.05, .065, .025), (.16, .19, .09), (.85, .84, .66), .62), subsurface=1.2,
        lights=(((-5.5, -6.5, 6.0), 3.0, 1650, (1, .86, .64)), ((6.5, 5.0, 5.0), 2.6, 1350, (1, .86, .50)), ((-7, 5, 2.5), 4, 380, (.55, .95, .60)), ((5, -8, .5), 6, 200, (.85, 1, .85))),
        bg=((.030, .056, .028), (.400, .430, .150), (.60, .40)), back="bokeh", bloom=((3, .30), (12, .30), (36, .30)), sharpen=.3, vignette=.34, grain=.002, filter=1.2, field=(.95, .85, .3),
        sound=dict(bed=("birds", .42), move=("leaves", .24), swap={"swish": "leaves"}, gain=1.0, low=1.0)),
    # a clean lab: indigo studio, a fine floor grid, satin materials in clear colours
    "science": dict(size=(1080, 1920), spp=20, chunk=48, exposure=.25, world=((.030, .026, .062), (.085, .080, .170), (.70, .72, .98), .55), edge=dict(r=.010, color=(.9, .92, 1), metal=.25, emit=.03), line=.65,
        looks={"plastic": ("#e4e7f2", 0, .24, None), "steel": ("#c6ccda", 1, .18, None), "dark": ("#1a1b2e", .1, .30, None)},
        lights=(((-5.0, -6.5, 7.0), 2.8, 1000, (1, .97, .94)), ("strip", (6.0, 2.0, 4.5), (.6, 8), 700, (.66, .60, 1)), ("strip", (-6.0, 4.5, 2.5), (.6, 7), 560, (.35, .80, 1)), ((4.5, -8, .8), 5, 190, (.88, .88, 1))),
        bg=((.014, .012, .034), (.088, .070, .205), (.50, .42)), back="grid", bloom=((3, .28), (10, .24), (28, .18)), sharpen=.45, vignette=.32, grain=0.0, filter=1.15, blur_glossy=.5, field=(.45, .55, 1),
        sound=dict(bed=("air", .3), move=("swish", .22), swap={}, gain=1.0, low=1.0)),
}
ALIAS = {"tech": "technology", "engineering": "technology", "device": "technology", "earth": "environment", "weather": "environment", "geology": "environment", "ocean": "environment", "human body": "body", "human": "body", "health": "body", "biology": "body", "astronomy": "space",
         "animals": "nature", "animal": "nature", "plants": "nature", "physics": "science", "chemistry": "science", "everyday": "science", "everyday science": "science", "food": "science"}
TOPIC = [("technology", r"phone|screen|wi-?fi|bluetooth|internet|battery|batteries|charg|chip|processor|comput|laptop|robot|\bai\b|camera|gps|speaker|headphone|earbud|microphone|motor|engine|\bev\b|electric car|led|lidar|3d print|drone|usb|cable|router|antenna|radio|television|\btv\b|qr code|sensor|semiconductor|touch|memory card|hard drive|\bssd\b|microwave|fridge|refrigerator|air condition|elevator|lift\b"),
         ("space", r"space|planet|\bmoon|\bsun\b|\bstars?\b|galax|black hole|saturn|jupiter|mars\b|venus|mercury|asteroid|comet|meteor|rocket|astronaut|orbit|satellite|nebula|eclipse|universe|cosmic|milky way"),
         ("body", r"goosebump|hiccup|yawn|sneez|brain|heart|blood|skin|muscle|bone|sleep|dream|stomach|digest|lung|breath|immune|virus|bacteria|\bdna\b|cells?\b|tongue|tooth|teeth|fever|sweat|tears|\bcry|human body|nerve|hormone|vaccine|eyes?\b|\bears?\b|hair|memory"),
         ("nature", r"\bbees?\b|\bants?\b|bird|parrot|owl|penguin|\bcats?\b|\bdogs?\b|elephant|tiger|lion|fish|shark|whale|dolphin|octopus|spider|butterfl|insect|snake|frog|animal|plant|\btrees?\b|leaf|leaves|flower|seed|mushroom|firefl|chameleon|camel|bear\b|wolf|honey"),
         ("environment", r"volcan|earthquake|lava|magma|tectonic|ocean|\bsea\b|wave|tsunami|tide|river|glacier|iceberg|desert|sand|mountain|rain|storm|lightning|thunder|cloud|snow|wind|tornado|hurricane|cyclone|climate|weather|cave|island|soil|forest|\bsky\b|aurora|fog")]


def name_of(plan):
    g = str(plan.get("genre") or "").strip().lower(); g = ALIAS.get(g, g)
    if g in GENRES: return g
    t = str(plan.get("topic", "")).lower(); return next((n for n, rx in TOPIC if re.search(rx, t)), "science")


COLD = dict(bg=((.016, .032, .050), (.130, .225, .300), (.60, .40)), back="bokeh cold", field=(.4, .8, 1), sound=dict(GENRES["nature"]["sound"], bed=("wind", .40)),
            lights=(((-5.5, -6.5, 6.0), 3.0, 1000, (1, .90, .76)), ((6.5, 5.0, 5.0), 2.6, 1150, (.80, .90, 1)), ((-7, 5, 2.5), 4, 420, (.45, .75, 1)), ((5, -8, .5), 6, 190, (.85, .94, 1))), world=((.03, .05, .08), (.10, .15, .22), (.66, .78, .92), .62))


def pick(plan):
    n = name_of(plan); g = {**BASE, **GENRES[n], "name": n}
    if n == "nature" and any(isinstance(o, dict) and (o.get("top") in ("snow", "seabed") or str(o.get("kind")).lower() in ("ocean", "penguin", "fish", "octopus", "polar bear", "iceberg")) for o in plan.get("objects") or []): g.update(COLD)      # snow and sea: cold air instead of a green meadow
    if n == "space": g["far_shadows"] = bool(re.search(r"eclipse|shadow", str(plan.get("topic", "")).lower()))      # a small stage would put every moon in the shadow of its planet
    return g
