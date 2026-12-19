"""Benchmark helper: 3D timeline for one chapter without voice (fixed seconds)."""
import json, os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("NAVI_FORMAT", "wide")
import compiler, flyrender
job = json.load(open(sys.argv[1])); ch = job["chapters"][int(sys.argv[2]) - 1]
plan = json.loads(ch["story"])
spec = compiler.compile_story(plan, voice=None, music=None, seconds=6)
spec["host"] = "none"; d = os.path.abspath("bg3d"); os.makedirs(d, exist_ok=True)
spec["dump3d"] = d
json.dump(spec, open("spec.json", "w"))
flyrender.main("spec.json", "x.mp4")
