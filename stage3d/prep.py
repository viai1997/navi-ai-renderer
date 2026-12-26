"""Job input -> plan.json, words.json, script.txt, voice and music, and the list of frame chunks for the parallel render.
python prep.py job.json   (job: plan/words paths for tests, or script_b64, story_b64, voice_id, music_id as Make sends them)"""
import base64, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
FPS = 24


def audio(event):
    """The last job fetches the recording and the music itself, so neither is kept as a build file."""
    from render_job import gdrive_download
    j = json.load(open(event))["client_payload"]; [gdrive_download(j[k], f) for k, f in (("voice_id", "voice.mp3"), ("music_id", "music.mp3")) if j.get(k)]


def main():
    if sys.argv[1] == "audio": return audio(sys.argv[2])
    j = json.load(open(sys.argv[1])); get = lambda k: base64.b64decode(j[k + "_b64"]).decode() if j.get(k + "_b64") else j.get(k) or ""
    root = os.path.dirname(HERE)
    if j.get("plan"): plan = json.load(open(os.path.join(root, j["plan"])))
    else:
        import check
        plan = check.read(get("story"))
        if isinstance(plan.get("file"), str):       # {"file": "volcano"} = a finished plan kept in stage3d/examples
            plan = json.load(open(os.path.join(HERE, "examples", os.path.basename(plan["file"]) + ".json")))
    script = get("script") or " ".join(b["text"] for b in plan["beats"]); open("script.txt", "w").write(script)
    if j.get("voice_id"):
        from render_job import gdrive_download
        import align
        gdrive_download(j["voice_id"], "voice.mp3"); w, total, how = align.align(script, "voice.mp3"); words = {"words": w, "total": round(total + .9, 3), "how": how}
        if j.get("music_id"): gdrive_download(j["music_id"], "music.mp3")
    elif j.get("words"): words = json.load(open(os.path.join(root, j["words"])))
    else:                                    # silent test: a natural reading speed
        import align
        t, w = .15, []
        for x in script.split():
            for q in align.script_words(x): d = .16 + .042 * len(q); w.append([q, round(t, 3), round(t + d, 3)]); t += d + .03
            t += .34 if x[-1] in ".!?…" else .16 if x[-1] in ",;:" else 0
        words = {"words": w, "total": round(t + 1.0, 3), "how": "silent"}
    if not j.get("plan"):                    # an unattended plan: checked and mended, or refused (then the flat renderer takes over)
        plan, notes = check.prepare(plan, script, words["words"], words["total"]); print("plan usable;", len(notes), "notes"); [print(" -", x) for x in notes]
    json.dump(plan, open("plan.json", "w")); json.dump(words, open("words.json", "w")); n = int(words["total"] * FPS); import genres; g = genres.pick(plan); print("look:", g["name"])
    size = int(os.environ.get("CHUNK_FRAMES") or g["chunk"]); ch = [f"{a} {min(n, a + size)}" for a in range(0, n, size)]; json.dump(ch, open("chunks.json", "w")); print(words.get("how", "given"), n, "frames", len(ch), "chunks")


if __name__ == "__main__": main()
