---
name: baba-shorts
description: Make Hindi 3D-animated shorts about Neem Karoli Baba for "The Baba of Neem Karoli" (stories and lip-synced gyan). Use when asked for today's/next baba videos, a short on a spiritual topic or a Baba story, a new script, or a change to the look, voice, scenes, captions or music of these videos.
---

# Baba shorts

One command makes finished videos: `./run.sh` (next 3 unused scripts), run from the repo root.

## Asked for videos (default)
1. `./run.sh list` to see unused scripts (`·` = unused).
2. If fewer than needed remain, or the user named a topic, write new ones: read `content/WRITING_GUIDE.md`, run `./run.sh places`, read one existing episode of the same type as a model, then add `content/episodes/NN-slug.yaml` (next number). Mix the batch: at least one `gyan` and one `story`. Prefer places with a low "used" count.
3. `./run.sh check NN` validates the script and prints its spoken length (must be 40-120s). Fix and repeat until it passes. It also lists views the audience has already seen in another video: replace them, because the channel owner does not want scenes to repeat.
4. `./run.sh` for the batch or `./run.sh NN` for specific ones. Rendering takes several minutes per video: run it in the background.
5. Look before delivering: `./run.sh review NN` checks for jumps, flashing and loudness and writes `review.jpg` (one frame per shot) next to the video. View it and fix anything it reports. Check that captions are readable and do not cover the mouth, people stand on the ground, Baba's mouth is open while he speaks, and no two shots look alike. The sheet shows the middle of each shot; also look at a frame near the end of the wide ones, where the camera has moved furthest.
6. Send the user each `.mp4` and `cover.jpg`, and paste the text of `post.txt`. Files are in `output/<date>/<episode>/`.

## Asked to change something
- Words, place, camera, cast: edit the episode YAML, then `./run.sh NN`.
- Channel name, end card, hashtags, labels, music volume, voices: `config.yaml`.
- Pace and depth of Baba's voice: `VOICES` in `studio/voice.py`.
- Channel page (YouTube): pictures and every text field are in `channel/`. New words on the banner: `TITLE` and `LINE` in `blender/channel.py`, then `.venv/bin/python blender/channel.py --words` (without `--words` when `.cache/channel` is empty).
- More places: photographic ones are a line in `library/locations.yaml` (panorama + headings), then `.venv/bin/python library/panos.py build ID` (no Blender needed). 3D sets are a function in `blender/sets.py` plus cameras in `library/sets.yaml`; preview with `blender/sets.py --preview DIR ID`, then render without `--preview`. Refresh the catalogue with `python library/catalogue.py`.
- Baba's look: `blender/hero.py` (head, hair, expressions; `REST` is his resting face), `blender/traces.py` (wrinkles, brows, moustache, beard as traced on photos), `blender/skin.py` (skin), `blender/poses.py`, `blender/outfit.py` (clothes and blanket pattern). After any change to the face render the five fixed views with `blender/portrait.py DIR --draft` and compare them with real photographs before touching the takes. Preview takes with `blender/takes.py --preview DIR front sit`, then delete that take's folder in `assets/takes` and render it again (5-10 minutes per take on 4 CPU cores).
- Supporting cast: `WHO` and `CAST` in `blender/people.py`.
- The 3D tools need `./run.sh setup-3d` once.
- Speaking new lines needs about 8 GB of memory and every processor core: about a minute per line (longer for Baba). Never run it next to a 3D render or a video render, which slows it down eightfold.

## Rules
- Keep the on-screen "AI एनिमेशन" label and the disclosure line in `post.txt`, and tell the user to switch on the platform's AI-content label when posting.
- Stories need a real `source`. Never invent miracles or attribute new lines to Baba as historical quotes.
- Baba stays a 3D-animated character. Do not animate, lip-sync or paste real photos of him, and do not clone his real voice.
