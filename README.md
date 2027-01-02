# Neem Karoli Studio

Hindi 3D-animated shorts for **The Baba of Neem Karoli** (Facebook + Instagram), made with one command.

```bash
./run.sh
```

This makes the next **3 videos** (stories and lip-synced gyan), each 40 seconds to 2 minutes, 1080×1920, in `output/<date>/<episode>/`:

| File | Use |
|---|---|
| `<episode>.mp4` | upload as a Reel / Short |
| `cover.jpg` | cover image |
| `post.txt` | title, caption, source, AI disclosure and hashtags, ready to paste |

The first run also sets up Python packages and downloads the free Hindi voice model (about 5 GB, once). After that it works offline: no API keys, no per-video cost, no GPU. You need Python 3.10+, about 12 GB of free disk and 8 GB of RAM, on macOS, Linux or Windows (WSL). On a weaker machine set `voice: engine: light` in `config.yaml` for a small but robotic voice.

## Everyday commands

```bash
./run.sh list          # scripts in the library, ✔ = already made
./run.sh places        # every place and camera angle, and how often it was used
./run.sh 04            # make (or re-make) one episode
./run.sh -n 2          # make 2 instead of 3
./run.sh cover 04      # make only the cover again (it picks the best-lit close-up; `cover: 9` in a script names a shot)
./run.sh review 04     # check a finished video: one frame per shot, jumps, flashing, loudness
./run.sh check         # validate scripts and show their length (new scripts are voiced first: a few minutes each)
./run.sh write -n 3    # have Claude write 3 new scripts (needs the `claude` CLI)
```

When the script library runs out, `./run.sh` asks Claude to write new ones. In Claude Code you can also just say *"make today's baba videos"* or *"make a short about patience"*: the skill in `.claude/skills/baba-shorts` handles the script, render and checks.

**Your channel page:** `channel/` holds the profile picture, banner, watermark and every text field for YouTube (`youtube.txt`). `blender/channel.py` makes the pictures.

**Read each new script before posting.** Stories must match a real devotee account, and only you can vouch for that to your followers.

## How it works

```
script (YAML) ─► scene director ─► a different place and angle for every shot, fresh ones first
      │
      └─► natural Hindi voice ─► phoneme alignment ─► lips, nods, eyebrows + word timings
                                                        │
library (pre-rendered, in this repo)                    ▼
  Baba: 17 performances ─► re-lit to match each place ─► compositor ─► mp4 + cover + post text
  places: real landscapes + 3D sets, with depth, water, sky and leaf maps
  cast: 14 people / groups and a steam engine        original tanpura / bansuri score + ambience ─┘
```

- **Baba** is a full 3D model. His head was solved from twelve photographs and archive film: 468 points and the head outline in every picture, one shape for all of them. Wrinkles, brows, moustache and beard follow lines traced on the photos (`blender/traces.py`). He has pore-level skin, about 150,000 individual hairs, a white kurta and dhoti, and the red high-neck and checked wool blanket he wore by the river at Kainchi, draped by cloth simulation. The pictures were only measured; no photo is used as a texture and no photo is animated. He is an animated character, not a deepfake.
- **Performances** (`assets/takes`): face from the front, left, right, below and in profile; blessing, teaching and namaste gestures; seated on his takht or a mat from five sides; standing from four. Each stores its light in five separate layers, so the same performance can be lit by sunrise, moonlight or a kitchen fire.
- **Places** (`assets/plates`, picture: `library/catalogue.jpg`): 90 places with 265 camera angles. Rivers, waterfalls, ponds, lakes, sea, mountains, forests, caves, fields, roads, railway, night skies are cut from real 360° panoramas; there are also 3D sets of the Kainchi temple by day and at dusk, its gate, ashram, bhandara kitchen, village, ghat, train and more. Water flows, clouds drift, leaves stir, flames flicker.
- **No repeats**: a video never shows the same view twice, and `content/usage.json` remembers what earlier videos used.
- **The voices** were designed from a written description. Baba is "a grandfatherly monk, deep, slow, soft-spoken"; every sentence is checked for pitch, pace and steadiness and re-spoken if it sounds hurried. They are nobody's real voice.
- **Lip-sync** comes from the Devanagari text itself, aligned to the voice at 10 ms steps, so ब/म/प close the lips and आ opens them.
- **Music** is synthesised (four ragas), so there are no copyright claims.

## Change things

| What | Where |
|---|---|
| Channel name, end card, labels, hashtags, videos per run, music volume | `config.yaml` |
| Scripts | `content/episodes/*.yaml`, format in `content/WRITING_GUIDE.md` |
| Voice choice | `voice:` in `config.yaml` (listen to `assets/voices`) |
| Places and angles | `library/locations.yaml` (real landscapes), `library/sets.yaml` + `blender/sets.py` (3D sets) |
| Baba's face and skin | `blender/hero.py`, `traces.py`, `skin.py`; check with `blender/portrait.py DIR --draft` (five fixed views) |
| Baba's poses and clothes, cast, props | `blender/poses.py`, `outfit.py`, `takes.py`, `people.py`, `props.py` |

The 3D side needs `./run.sh setup-3d` once (Blender's Python module and about 4 GB of free source material; Python 3.13, 12 GB RAM). `./run.sh build-assets` then renders whatever is missing: 5-10 minutes per performance and 1-2 minutes per set view on 4 CPU cores, far less with a GPU.

## Posting

Turn on the AI-content label when you upload (Instagram and Facebook: *AI info / Add AI label*; YouTube: *Altered or synthetic content*). It matters more now that the picture looks close to real. The videos carry an on-screen "AI एनिमेशन" note and `post.txt` includes a disclosure.

## Licences

| Used for | Source | Licence |
|---|---|---|
| Voice | [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2), [Kokoro-82M](https://github.com/thewh1teagle/kokoro-onnx) | Apache-2.0 |
| Landscapes and surface materials | [Poly Haven](https://polyhaven.com/license) | CC0 |
| Body and face base | [MakeHuman / MPFB2](https://github.com/makehumancommunity/mpfb2) assets | CC0 |
| Depth and scene parsing (library building only) | Depth-Anything-V2-Small, UperNet-Swin-Small | Apache-2.0, MIT |
| Fonts | Mukta, Yatra One | SIL OFL |

Character, clothes, sets, effects and music are generated by the code in this repo.
