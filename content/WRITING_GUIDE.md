# Episode writing guide

An episode is one YAML file in `content/episodes/NN-slug.yaml`. Two types:

- `gyan`: Baba speaks to the viewer. Every plain line is spoken by Baba, lips in sync.
- `story`: a narrator tells a story. Baba's own words are written as `- baba: "..."` in a shot with `take: close` or `mid`.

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
    take: close         # close | mid (lip-sync) | side (no lip-sync) | leave out for no Baba
    cam: push           # push pull left right up down still orbit
    eyes: closed        # optional: meditation
    halo: 0.8           # optional 0-1 divine glow
    bell: true          # optional temple bell on the cut
    amb: birds          # optional: river fire night birds train wind
    fx: [dust]          # optional override: dust embers fireflies petals rays rays_right mist steam birds
    speed: 1.0          # optional pace, 0.85-1.1
    zoom: 1.0           # optional tighter background, 1.0-1.5
    mirror: true        # optional reverse angle of the set (automatic for the side take)
    pause: 0.3          # optional silence after the shot
    sprites:            # optional extras, x/y = feet position on a 1080x1920 frame, h = height in px
      - {name: couple, x: 540, y: 1690, h: 620, depth: 0.52}
    lines:
      - "..."
      - baba: "..."
```

**Scenes:** `ashram` (warm room, diyas) · `himalaya` (sunrise peaks) · `temple` (Kainchi-style hill temple) · `railway` (village track) · `kitchen` (bhandara kadhai) · `river` (mountain stream) · `hut` (village night) · `banyan` (golden satsang tree) · `diyas` (lamps on night water)

**Sprites** (typical `h`): `ticket` 830 · `soldier` 830 · `cook` 800 (x 215 in the kitchen) · `couple` 620 · `villagers` 620 · `foreigner` 640 · `devotees` 470 (backs, use y 1985 depth 0.85 with a `mid` take) · `train` 330 (y 1262 depth 0.28; add `to:` to make it move, `ease: false` for constant speed)

Do not put people in `river` or `diyas`: the foreground there is water. Baba works there only as `close` (his seat would float).

**Rhythm:** change scene or take every shot. Use `close` for the most important words, a scene without Baba for story action, `halo` only for the emotional peak.
