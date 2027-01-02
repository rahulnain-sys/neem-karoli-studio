# Episode writing guide

An episode is one YAML file in `content/episodes/NN-slug.yaml`. Two types:

- `gyan`: Baba himself speaks to the viewer, lips in sync, in **every** shot. No narrator, no other people, no empty scenery.
- `story`: a narrator tells a story. Baba's own words are written as `- baba: "..."` in a shot with a speaking take.

## Voice and honesty
- Simple, warm, spoken Hindi. Short sentences (3-10 words). Commas create natural pauses.
- First line is the hook: a question or a surprising moment. Last line is the takeaway.
- Baba speaks slowly, with silence after every sentence: about 7 letters a second. The narrator speaks about 10.
- Stories: only well-known devotee accounts (Miracle of Love, Be Here Now, Kainchi Dham tradition). Fill `source`. Never invent miracles, dates or people.
- Look every name, date and saying up before writing, not after. If a search cannot confirm a saying as Baba's, leave it out.
- Gyan: build on his documented teachings (love everyone, serve everyone, feed people, remember God, tell the truth, keep no one out of your heart, Ram naam). Never present a new line as a historical quotation.
- No medical, money, political or communal claims. Nothing that puts down any faith, caste or person.
- Gyan: 330-620 letters. Story: 450-900 letters. That gives 45-110 seconds.
- The first line must be easy to say: begin it with a plain word such as `बेटा` or `क्या`, and keep years and dates out of it. Put a comma before every number.
- **Everything spoken must be Devanagari words**: no digits, no Latin letters (`उन्नीस सौ चौंसठ`, not `1964`).

## Pictures: one line, one new picture
- 10-17 shots, 3-8 seconds each. One or two short lines per shot.
- **No view may appear twice in a video.** The checker refuses it. Change the place, or at least the camera angle, on every cut.
- Match the word: समुद्र → ocean, तालाब → pond, गंगा → ghat, नदी → river, झरना → waterfall, जंगल → forest.
- Use the story objects (`v_...`) for close-ups: a letter, a ticket, the blanket, a pot of ghee, a lamp, bells.
- Close takes for the most important words, wide places for story action, `halo` only for the emotional peak.

## Fields
```yaml
title: "..."            # post title
hook: "..."             # 2-4 big words on screen for the first 3 seconds and on the cover
type: story             # story | gyan
raga: yaman             # bhupali (peace) | yaman (love, evening) | bhairav (dawn, gravity) | desh (story)
source: "..."           # where the story / teaching comes from
description: |          # post caption, ends with a question for comments
hashtags: [A, B]
cover: 9                # optional: number of the shot to use for the cover; otherwise the best-lit close-up is picked
shots:
  - place: van_dhara.b  # one exact view (place.letter) ...
                        # ... or  place: van_dhara        -> director picks an unused angle of that place
                        # ... or  find: [river, forest]   -> director picks any unused view with those tags (first word must match)
    take: front         # how Baba is filmed; leave out for no Baba (stories only)
    cam: push           # push pull left right up down still orbit
    seat: takht         # for sit takes: takht (wooden bed) | mat (on the ground)
    eyes: closed        # optional: meditation
    halo: 0.6           # optional 0-1 divine glow
    bell: true          # optional temple bell on the cut
    amb: birds          # optional; chosen from the place otherwise: river fire night birds train wind
    look: memory        # optional colour mood: natural warm night memory
    side: 0.35          # optional: metres right (+) or left (-) of centre, for sit and stand takes
    dist: 2.8           # optional: metres from the camera, for sit and stand takes
    x: 430              # optional, face and half-figure takes: move him sideways (0-1080, middle is about 540) so nothing sits right behind his ears
    size: 1.08          # optional: larger or smaller; go above 1.05 when he stands off-centre, or the edge of the blanket shows
    horizon: 0.34       # optional: height of the horizon behind him (0 top, 1 bottom)
    zoom: 1.15          # optional: how much of the place is seen (above 1 = more)
    expose: 1.5         # optional: more light on Baba in a dim place
    cast:               # optional people and props (stories only), each with side and dist in metres
      - {name: couple, side: -0.4, dist: 3.4}
      - {name: sainik, side: 0.8, to: 0.4, time: 2}      # walks from side to `to`
    lines:
      - "..."
      - baba: "..."
```

**Takes that speak.** Face: `front` `left` `right` `low` (from below) `profile`. Half figure: `bless` (open palm) `teach` (raised finger) `namaste`. Whole figure: `sit` `sit_bless` `stand` `stand_bless`. Or let the director rotate angles for you: `talk` (a face angle) or `gesture` (a half-figure one).
**Silent takes:** `sit_left` `sit_right` `sit_back` `stand_side` `stand_back`.

**Cast:** `couple` (old husband and wife) · `dada` · `dadi` · `babu` (ticket collector) · `sainik` (soldier) · `gaonwale` (three villagers) · `rasoiya` (cook) · `videshi` (Western seeker, seated) · `doctor` (Western doctor in a white coat) · `sadhak` (the same man seated in a kurta) · `yatri` (young traveller with a cloth bag, seen only from behind: use him for real people, so nobody's likeness is made) · `balak` (boy) · `bhakt` (devotees seen from behind) · `rail` (steam engine, for the railway views; `to_dist` makes it come closer)
People stand where you put them: they have no walking steps, so only `rail` may move. For a journey, show the empty road, or let `yatri` or `stand_back` look down it, on the path and with his feet above the caption (about 4 m away), and let the camera push in.

**Places:** run `./run.sh places` for the full list with tags and how often each was used. The catalogue picture is `library/catalogue.jpg`.

**Scenes must not repeat.** `./run.sh check NN` lists views already shown in another video; choose fresh ones that fit the line (clouds for anger, a lamp for the heart, the sea when the sea is mentioned).

Whole-figure takes and cast need level ground. The director avoids views of open water or rocks for them.
