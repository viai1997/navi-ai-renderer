# navi-ai-renderer — ASK JINNY video renderer

Renders the daily ASK JINNY kids' explainer: Jinny, a jet-pack robot genie, flies to where the
science happens (into a raindrop, around the Earth…), with real-process animations,
captions, sound effects, Chutki voice and ElevenLabs music. Output: 1080×1920 MP4, ~50 s.

**Since Dec 26, 2026 the daily videos are NAVI AI FACTS:** narrator and pictures only, no character. `DAILY` in
`render_job.py` sets this for every daily video, whatever the story plan says. `compiler.py` (`host="none"`) keeps a picture
on screen in every scene, and `soundscape.py` makes the effects and shapes the music, all synthesised or cut from the
music track, with no sound files to license. The weekly special and the EXPLAIN tests (`render_long.py`) keep their own style.

## Daily pipeline (Make.com + this repo)

| Step | Where | Does | Sheet columns |
|---|---|---|---|
| 01 Topics | Make, 06:00 | Claude picks 2 kid topics + Simple Wikipedia source | A–E, J=IDEA |
| 02 Producer | Make, 06:15 | Claude writes the tagged script, fact-checks it, then writes the **story plan** | F, N, P, J=SCRIPT_READY |
| 02B Voice | Make, every 15 min | ElevenLabs v4, voice *Chutki* | G |
| 02C Music | Make, every 15 min | ElevenLabs Music v2, 55 s instrumental | O |
| 02D Render dispatch | Make, every 15 min | shares audio, sends the job here | H=RENDERING |
| **render.yml** | GitHub Actions | compiles story → renders MP4 → release asset → calls Make | — |
| 02E Video ready | Make webhook | downloads MP4 → Drive → sheet | H=video link, J=READY_FOR_APPROVAL |
| You | Sheet | watch the video, set J=APPROVED (or REJECTED) | J |
| 03 Publisher | Make | uploads to YouTube (private, made for kids) | K |

## Code
- `renderer/compiler.py` — story plan (written by Claude) → camera/Jinny keyframes + props
- `renderer/world.py` — scene library: environments, sun, clouds, rain, droplets, real droplet optics,
  prism, rainbow, planets (lit, spinning), particles, beams, arrows, orbits, spin, highlight, quiz, labels, jet-pack
- `renderer/flyrender.py` — frame renderer + SFX/voice/music mix
- `renderer/vjinny.py` — Jinny character (vector) · `renderer/sfx.py` — synthesized sound effects
- `renderer/storyboard_prompt.txt` — the Claude prompt used in Make 02
- `renderer/render_job.py` — Actions entry point (falls back to a simple scene if the plan is invalid)

Icons: Microsoft Fluent Emoji (MIT). Font: Nunito (SIL OFL). Both fetched at run time.

## Manual test
Actions → *Render ASK JINNY video* → Run workflow (video_id, topic, Drive file ids).

## 3D explainer (daily videos)
Event `render` from Make starts `.github/workflows/facts3d.yml`: word timing and plan check, Blender on many free runners, then captions, sound, release and the call back to Make. Models are in `stage3d/library.py` and `stage3d/devices.py`. If a 3D film fails, the job goes on to the flat renderer (`render.yml`). To go back to the flat look, see the comment at the top of `facts3d.yml`.
