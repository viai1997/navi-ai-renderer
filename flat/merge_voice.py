"""merge_voice.py from_dir to_dir voice: copy line WAVs and merge the word-time files"""
import glob, json, os, shutil, sys
a, b, v = sys.argv[1:4]
for f in glob.glob(f"{a}/{v}-l*.wav"):
    shutil.copy(f, b)
n, o = f"{a}/{v}-words.json", f"{b}/{v}-words.json"
d = json.load(open(o)) if os.path.exists(o) else {"words": {}, "stats": {}}
for k, x in json.load(open(n)).items():
    d.setdefault(k, {}).update(x)
json.dump(d, open(o, "w"))
