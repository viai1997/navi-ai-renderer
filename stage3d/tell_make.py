"""Tell Make that the video is ready, in the same words as render.yml does. Address and token come from the event and are never printed."""
import json, os, urllib.request
p = json.load(open(os.environ["GITHUB_EVENT_PATH"]))["client_payload"]
for k in ("callback", "callback_override", "cb_token"):
    if p.get(k): print(f"::add-mask::{p[k]}")
url, dl = p.get("callback_override") or os.environ.get("CALLBACK") or p.get("callback"), os.environ.get("URL", "")
try: dur = json.load(open("work/words.json"))["total"]
except Exception: dur = None
body = {"row": p.get("row"), "video_id": p.get("video_id"), "asset_api": os.environ.get("ASSET", ""), "download_url": dl, "status": "ok" if dl.startswith("https://") else "failed",
        "plan": "3d", "duration": dur, "run": os.environ.get("GITHUB_RUN_ID"), "short1_url": "", "short2_url": "", "token": p.get("cb_token", "")}
if url: print("Make answered", urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=60).status)
