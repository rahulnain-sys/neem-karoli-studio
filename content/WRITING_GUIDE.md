# Episode writing guide

An episode is one YAML file in `content/episodes/NN-slug.yaml`. Two types:

- `gyan`: only Baba is on screen, speaking to the viewer with lips in sync, in every shot. No narrator, no extras, no empty scenery. Keep **one location for the whole video** and change the camera angle each shot, like a filmed discourse.
- `story`: a narrator tells a story. Baba's own words are written as `- baba: "..."` in a shot with a speaking take. Change the location almost every shot, and never use the same water scene twice.

## Voice and honesty
- Simple, warm, spoken Hindi. Short sentences (3-10 words). Commas create natural pauses.
- First line is the hook: a question or a surprising moment. Last line is the takeaway.
- Stories: only well-known devotee accounts (Miracle of Love, Be Here Now, Kainchi Dham tradition). Fill `source`. Never invent miracles, dates or people.
- Gyan: build on his documented teachings (love everyone, serve everyone, feed people, remember God, tell the truth, keep no one out of your heart, Ram naam). Never present a new line as a historical quotation.
- No medical, money, political or communal claims. Nothing that puts down any faith, caste or person.
- 420-850 characters of spoken text gives 45-100 seconds.
- **Everything spoken must be Devanagari words**: no digits, no Latin letters (`उन्नीस सौ चौंसठ`, not `1964`).

## Fields
```yaml
title: "..."            # post title
hook: "..."             # 2-4 big words on screen for the first 3 seconds and on the cover
type: story             # story | gyan
raga: yaman             # bhupali (peace) | yaman (love, evening) | bhairav (dawn, gravity) | desh (story)
source: "..."           # where the story / teaching comes from
description: |          # post caption, ends with a question for comments
hashtags: [A, B]
shots:                  # 5-9 shots, 4-13 seconds each
  - scene: ashram       # see list
    take: close         # speaking: close close_r mid wide | silent: side stand back | leave out for no Baba (stories only)
    cam: push           # push pull left right up down still orbit
    eyes: closed        # optional: meditation
    halo: 0.8           # optional 0-1 divine glow
    bell: true          # optional temple bell on the cut
    amb: birds          # optional: river fire night birds train wind
    fx: [dust]          # optional override: dust embers fireflies petals rays rays_right mist steam birds
    mood: "soft, whispering, full of love"   # optional English acting note for this shot (use rarely)
    zoom: 1.0           # optional tighter background, 1.0-1.5
    mirror: true        # optional reverse angle of the set (automatic for the side take)
    pause: 0.3          # optional silence after the shot
    sprites:            # optional extras, x/y = feet position on a 1080x1920 frame, h = height in px
      - {name: couple, x: 540, y: 1690, h: 620, depth: 0.52}
    lines:
      - "..."
      - baba: "..."
```

**Takes:** `close` face, left angle · `close_r` face, right angle · `mid` waist up with teaching finger · `wide` full body on the takhat, blessing · `side` seated three-quarter, silent · `stand` standing wrapped in the blanket · `back` seen from behind, looking into the scene

**Scenes, land:** `veranda` (ashram veranda from the old photos) · `ashram` (warm room, diyas) · `gate` (stone gateway of Kainchi) · `temple` (orange hill shrine) · `himalaya` (sunrise peaks) · `banyan` (golden satsang tree) · `kitchen` (bhandara kadhai) · `village` (mud houses, well) · `hut` (village night) · `railway` · `warfront` (night battlefield)

**Scenes, water** (all with moving water): `kainchi` (stream below the temple) · `river` (valley river) · `rapids` (low, rushing) · `waterfall` · `pond` (lotuses, temple reflection) · `ocean` (sunrise beach, waves) · `ghat` (Ganga at dusk, boats) · `diyas` (lamps on night water). Match the word: समुद्र → `ocean`, तालाब → `pond`, गंगा → `ghat`, नदी → `kainchi`, `river` or `rapids`, झरना → `waterfall`.

In `kainchi`, `river`, `rapids` and `waterfall` the foreground is water, so use only `close`, `close_r` or no people.

**Sprites** (typical `h`): `ticket` 930 · `soldier` 930 · `cook` 900 (x 215 in the kitchen) · `couple` 620 · `villagers` 700 · `foreigner` 700 · `devotees` 480 (backs, y 1990 depth 0.85 with a `wide` take) · `train` 330 (y 1262 depth 0.28; add `to:` to make it move, `ease: false` for constant speed)

**Rhythm:** 6-13 shots. Use close takes for the most important words, a scene without Baba for story action, `halo` only for the emotional peak.
