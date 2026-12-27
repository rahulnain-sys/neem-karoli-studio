"""Scene director: gives every shot its own place and camera angle.

A script can name a view ("van_dhara.b"), only a place ("van_dhara"), or just what it needs ("find: [river, forest]").
The director picks the best match that this video has not shown yet and that earlier videos used least, so pictures
do not repeat. Choices are remembered in content/usage.json; re-rendering an episode keeps its look.
"""
import os, json, zlib, functools
import numpy as np
from . import library, compose

LEDGER = os.path.join(library.ROOT, "content", "usage.json")
TALK, GESTURE = ("front", "left", "right", "low", "profile"), ("bless", "teach", "namaste")
AMBIENCE = (("ocean", "river"), ("waterfall", "river"), ("river", "river"), ("stream", "river"), ("fire", "fire"), ("kitchen", "fire"), ("night", "night"),
            ("mist", "wind"), ("mountain", "wind"), ("snow", "wind"), ("temple", "birds"), ("forest", "birds"), ("village", "birds"), ("tree", "birds"), ("day", "birds"))


def seen_before(ep_id, plates):
    """[(shot number, view, id of the earlier video)] for every picture the audience already knows."""
    old = {v: k for k, ps in ledger().items() if k != ep_id for v in ps}
    return [(i, v, old[v]) for i, v in enumerate(plates, 1) if v in old]


def ledger():
    if os.path.exists(LEDGER):
        with open(LEDGER, encoding="utf-8") as f:
            return json.load(f)
    return {}


def remember(ep_id, plates):
    L = ledger()
    L[ep_id] = plates
    with open(LEDGER, "w", encoding="utf-8") as f:
        json.dump(L, f, ensure_ascii=False, indent=1)


@functools.lru_cache(None)
def stands(ref):
    """Is there level, dry ground in front of the camera where people can sit or stand?"""
    o = library.info(ref)
    if "stand" in o:
        return bool(o["stand"])
    water, _, _, root = library.load_maps(ref)
    h, w = root.shape
    f, eye, pitch = o["f"]*h/2112, o.get("eye", 1.6), np.radians(o.get("pitch", 0))
    good = []
    for dist in (2.3, 2.8, 3.4):
        a = np.arctan(eye/dist)
        y = int(h/2+f*np.tan(a+pitch))
        for x in (-.8, -.4, 0, .4, .8):
            u = int(w/2+f*x/dist)
            if not (0 <= u < w and y < h):
                continue
            y = min(y, h-1)
            good.append(water[y, u] < .25 and .62 < root[y, u]**2*np.hypot(dist, eye) < 1.5)
    return len(good) >= 6 and np.mean(good) > .75


def candidates(shot):
    """[(score, view)] best first; higher score = closer to what was asked."""
    P = library.places()
    if shot.get("place"):
        k, _, v = shot["place"].partition(".")
        return [(9, f"{k}.{v}")] if v else [(9, f"{k}.{a}") for a in P[k]["views"]]
    want = shot.get("find") or []
    out = []
    for k, p in P.items():
        tags = set(p.get("tags", []))
        s = sum(t in tags for t in want)
        if want and want[0] not in tags:                              # the first word is the subject and must match
            continue
        if "object" in tags and "object" not in want and want[0] not in ("mala", "bell", "diya"):
            continue
        out += [(s, f"{k}.{a}") for a in p["views"]]
    return sorted(out, key=lambda q: -q[0])


def cast(ep, fixed=None):
    """Assign a view to every shot. Returns the list of views."""
    L = ledger()
    fixed = fixed if fixed is not None else L.get(ep["id"])
    use = {}
    for e, ps in L.items():
        if e != ep["id"]:
            for p in ps:
                use[p] = use.get(p, 0)+1
    named = {s["place"] for s in ep["shots"] if "." in str(s.get("place", ""))}
    seen, got = set(), []
    for i, s in enumerate(ep["shots"]):
        C = candidates(s)
        if not C:
            raise SystemExit(f"{ep['id']}: shot {i+1} finds no scene for {s.get('place') or s.get('find')}")
        ok = [q for q in C if q[1] not in seen and (q[1] not in named or q[1] == s.get("place"))]
        if s.get("take") in compose.FULL or s.get("cast"):
            ok = [q for q in ok if stands(q[1])] or ok
        ok = ok or C
        if fixed and i < len(fixed) and any(q[1] == fixed[i] for q in ok):
            pick = fixed[i]
        else:
            last = {p.split(".")[0] for p in got[-2:]}
            key = lambda q: (-q[0], use.get(q[1], 0), (q[1].split(".")[0] in last) if not s.get("place") else 0, zlib.crc32((ep["id"]+q[1]).encode()))
            pick = min(ok, key=key)[1]
        got.append(pick)
        seen.add(pick)
    return got


def takes(ep):
    """Fill in "talk" and "gesture" with a rotation of camera angles, never the same one twice running."""
    r = zlib.crc32(ep["id"].encode())
    n = {"talk": r % len(TALK), "gesture": (r//7) % len(GESTURE)}
    prev, out = None, []
    for s in ep["shots"]:
        t = s.get("take")
        if t in n:
            pool = TALK if t == "talk" else GESTURE
            while pool[n[t] % len(pool)] == prev:
                n[t] += 1
            k = pool[n[t] % len(pool)]
            n[t] += 1
            t = k
        out.append(t)
        prev = t
    return out


def ambience(ref):
    tags = library.info(ref).get("tags", [])
    if "indoor" in tags and not {"fire", "kitchen"} & set(tags):
        return "night" if "night" in tags else None
    return next((a for t, a in AMBIENCE if t in tags), None)


def direct(ep):
    """Script -> fully specified shots."""
    views, tk = cast(ep), takes(ep)
    out = []
    for s, v, t in zip(ep["shots"], views, tk):
        q = dict(s, plate=v, take=t)
        q.setdefault("amb", ambience(v))
        out.append(q)
    return out
