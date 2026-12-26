"""One render job: story plan + Drive audio  ->  out.mp4

Inputs (env vars or a JSON file given as argv[1]):
  VIDEO_ID, TOPIC, SCRIPT (tagged), STORY (story-plan JSON text, may be empty),
  VOICE_ID, MUSIC_ID (Google Drive file ids, shared 'anyone with link')
Writes out.mp4 and job_result.json in the working directory.
"""
import base64, json, os, re, subprocess, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# Look of every daily video: narrator and pictures only. Set here, not taken from the story plan, so that
# old plans and the fallback plan get it too. The weekly special keeps its own style (render_long.py).
DAILY = {"host": "none", "header": "NAVI AI FACTS", "outro": "New fact tomorrow!",
         "sound": "story"}


def gdrive_download(file_id, dest):
    if not file_id:
        return None
    url = f"https://drive.google.com/uc?export=download&id={file_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "navi-ai-renderer"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    if data[:15].lower().startswith(b"<!doctype html") or data[:5] == b"<html":
        m = re.search(rb'name="uuid" value="([^"]+)"', data)
        c = re.search(rb'confirm=([0-9A-Za-z_-]+)', data)
        u2 = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
        if m:
            u2 += "&uuid=" + m.group(1).decode()
        with urllib.request.urlopen(urllib.request.Request(u2, headers={"User-Agent": "navi-ai-renderer"}), timeout=120) as r:
            data = r.read()
    open(dest, "wb").write(data)
    return dest


def fallback_plan(topic, script):
    """If the storyboard is missing/invalid: one beat per sentence, Jinny presents in a sunny scene."""
    parts = re.split(r"\[(\w+)\]", script)
    beats, tag = [], None
    for i, p in enumerate(parts):
        if i % 2:
            tag = p.lower(); continue
        for s in re.findall(r"[^.!?]+(?:\.\.\.|[.!?])+|[^.!?]+$", p):
            s = s.strip()
            if s:
                beats.append({"text": s, "tag": tag}); tag = None
    return {"topic": topic, "env": "sunny", "objects": [
        {"id": "sun", "kind": "sun", "x": 170, "y": 300, "size": 170},
        {"id": "cloud", "kind": "cloud", "x": 820, "y": 340, "size": 260}], "beats": beats}


NOT_PICTURES = {"watch", "seal", "ring", "cook", "pick", "link", "judge", "fly", "guard", "label", "key", "ram", "leo",
                "mate", "bat", "drum", "om", "plus", "minus", "man", "hook", "wedding", "dizzy", "warning", "package"}


def daily_fallback(topic, script):
    """fallback_plan for a video without a host: one big picture per sentence, matched on the words in it."""
    import askjinny
    names = askjinny._cnames
    def picture(text):
        for w in re.findall(r"[a-z]+", text.lower()):
            for c in (w, w[:-2] if w.endswith("es") else w, w[:-1] if w.endswith("s") else w):
                if len(c) > 2 and c in names and c not in NOT_PICTURES:
                    return c
    plan = fallback_plan(topic, script)
    cur, made = picture(topic) or "light bulb", {}
    for b in plan["beats"]:
        old, cur = cur, picture(b["text"]) or cur
        made.setdefault(cur, {"id": "pic " + cur, "kind": "icon", "icon": cur, "x": 540, "y": 760, "size": 430})
        b.update(show=["pic " + cur], hide=["pic " + old] if old != cur else [])
    plan["objects"] += list(made.values())
    return plan


def plan_text_matches(plan, script):
    words = lambda s: re.findall(r"[a-z']+", re.sub(r"\[\w+\]", " ", s.lower()))
    a, b = words(" ".join(bt.get("text", "") for bt in plan.get("beats", []))), words(script)
    return len(b) > 0 and abs(len(a) - len(b)) <= max(8, len(b) * 0.12)


def main():
    cfg = {}
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        cfg = json.load(open(sys.argv[1]))
    def g(k):
        b = cfg.get(k.lower() + "_b64")
        if b:  # Make sends free text base64-encoded so quotes/newlines survive the JSON payload
            return base64.b64decode(b).decode("utf-8")
        return cfg.get(k.lower()) or os.environ.get(k, "")
    if cfg.get("long_job"):   # weekly JINNY SPECIAL: chapters job file committed to the repo by Make
        job = json.load(open(os.path.join(HERE, cfg["long_job"])))
        job["video_id"] = cfg.get("video_id") or job.get("video_id")
        json.dump(job, open("long_job.json", "w"))
        import render_long
        render_long.main("long_job.json")
        return
    vid, topic, script, story = g("VIDEO_ID") or "video", g("TOPIC"), g("SCRIPT"), g("STORY")
    free = os.path.exists("voice_free.wav")   # made by jinny_voice.py when no ElevenLabs voice was sent
    voice = "voice_free.wav" if free else gdrive_download(g("VOICE_ID"), "voice.mp3")
    music = gdrive_download(g("MUSIC_ID"), "music.mp3")
    plan, used = None, "story"
    try:
        plan = json.loads(re.sub(r"^```(json)?|```$", "", story.strip())) if story.strip() else None
        if plan and script and not plan_text_matches(plan, script):
            print("story text does not match script -> fallback"); plan = None
    except Exception as e:
        print("story invalid:", e); plan = None
    if not plan:
        plan, used = daily_fallback(topic, script), "fallback"
    import compiler, flyrender
    spec = compiler.compile_story(plan, voice=voice, music=music, seconds=50, host=DAILY["host"])
    spec.update(DAILY)
    if free:
        ends = json.load(open("voice_beats.json"))["ends"]
        if len(ends) == len(spec["beats"]): spec["beat_ends"] = ends   # exact sync: one clip per beat
        else: print("voice beats", len(ends), "!= story beats", len(spec["beats"]))
    spec["topic"] = topic or spec.get("topic", "")
    json.dump(spec, open("spec.json", "w"))
    flyrender.main("spec.json", "out.mp4")
    dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", "out.mp4"],
                         capture_output=True, text=True).stdout.strip()
    json.dump({"video_id": vid, "plan": used, "duration": dur}, open("job_result.json", "w"))
    print("rendered", vid, used, dur)


if __name__ == "__main__":
    main()
