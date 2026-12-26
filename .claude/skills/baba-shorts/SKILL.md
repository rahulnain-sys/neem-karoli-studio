---
name: baba-shorts
description: Make Hindi 3D-animated short videos (Reels/Shorts, 40s-2min) of Neem Karoli Baba for "The Baba of Neem Karoli" - stories with narration and lip-synced gyan. Use when asked for new baba videos, shorts, reels, today's videos, a new story or gyan script, or to change a video.
---

# Baba shorts

One command makes finished videos: `./run.sh` (next 3 unused scripts), run from the repo root.

## Asked for videos (default)
1. `./run.sh list` to see unused scripts (`·` = unused).
2. If fewer than needed remain, or the user named a topic, write new ones: read `content/WRITING_GUIDE.md`, read one existing episode of the same type as a model, then add `content/episodes/NN-slug.yaml` (next number). Mix the batch: at least one `gyan` and one `story`.
3. `./run.sh check NN` validates the script and prints its spoken length (must be 40-120s). Fix and repeat until it passes.
4. `./run.sh` for the batch or `./run.sh NN` for specific ones. Voice plus rendering takes roughly 10 minutes per video on 4 CPU cores: run it in the background.
5. Look before delivering: pull 6-8 frames across each video with ffmpeg and view them. Check that captions are readable and do not cover the mouth, sprites stand on the ground and do not overlap Baba's face, and Baba's mouth is open while he speaks.
6. Send the user each `.mp4` and `cover.jpg`, and paste the text of `post.txt`. Files are in `output/<date>/<episode>/`.

## Asked to change something
- Words, scene, camera, extras: edit the episode YAML, then `./run.sh NN`.
- Channel name, end card, hashtags, labels, music volume: `config.yaml`.
- Voice: `voice:` in `config.yaml` picks one of three auditions each for Baba and narrator (samples in `assets/voices`). A shot can carry an acting note in `mood:`. Nothing needs clearing; the cache key includes the settings.
- Baba's look, or a new set/extra: `blender/baba.py`, `blender/render_scenes.py`; preview with `--preview DIR`, then re-render that take (`blender/render_character.py close`) or scene (`blender/render_scenes.py hut`). This is the slow path (hours on CPU for all takes).

## Rules
- Keep the on-screen "AI एनिमेशन" label and the disclosure line in `post.txt`, and tell the user to switch on the platform's AI-content label when posting.
- Stories need a real `source`. Never invent miracles or attribute new lines to Baba as historical quotes.
- In a gyan video only Baba is on screen, speaking, in one location (the validator enforces it). In a story, vary locations and never repeat a water scene.
- The character stays a stylised 3D figure. Do not swap in real photos of him or clone his real voice.
