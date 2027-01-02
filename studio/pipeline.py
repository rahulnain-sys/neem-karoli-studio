"""Episode script (YAML) -> finished vertical video + cover + ready-to-paste post text."""
import os, re, subprocess, time, zlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np, soundfile as sf, yaml, cv2
from scipy.signal import resample_poly
from . import voice, music, compose, actor, text, library, director

ROOT = actor.ROOT
FPS, W, H = compose.FPS, compose.W, compose.H
SR = music.SR


def read_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


CFG = read_yaml(os.path.join(ROOT, "config.yaml"))
LEAD, TAIL, XF = 0.45, 3.2, 0.40


# ------------------------------------------------------------------ script
def load(path):
    ep = read_yaml(path)
    ep["id"] = os.path.splitext(os.path.basename(path))[0]
    problems = validate(ep)
    if problems:
        raise SystemExit(f"{path}:\n  - "+"\n  - ".join(problems))
    return ep


def validate(ep):
    e = []
    P, people = library.places(), compose.cast_info()
    tags = {t for p in P.values() for t in p.get("tags", [])}
    for k in ("title", "type", "hook", "description", "shots"):
        if not ep.get(k):
            e.append(f"missing '{k}'")
    if ep.get("type") not in ("story", "gyan"):
        e.append("type must be 'story' or 'gyan'")
    if ep.get("raga", "bhupali") not in music.RAGAS:
        e.append(f"raga must be one of {list(music.RAGAS)}")
    if ep.get("cover") and ep["cover"] not in range(1, len(ep.get("shots") or [])+1):
        e.append("cover must be the number of a shot")
    used, known = [], set(compose.TAKES) | {"talk", "gesture"}
    for i, s in enumerate(ep.get("shots") or [], 1):
        k, _, v = str(s.get("place", "")).partition(".")
        if not s.get("place") and not s.get("find"):
            e.append(f"shot {i}: say where it happens with place: <id> or find: [tags]  (./run.sh places)")
        elif s.get("place") and (k not in P or (v and v not in P[k]["views"])):
            e.append(f"shot {i}: unknown place {s['place']!r}  (./run.sh places)")
        elif s.get("find") and s["find"][0] not in tags:
            e.append(f"shot {i}: nothing is tagged {s['find'][0]!r}; tags: {', '.join(sorted(tags))}")
        if v:
            used.append(s["place"])
        t = s.get("take")
        if t and t not in known:
            e.append(f"shot {i}: unknown take {t!r}; use {sorted(known)}")
        if s.get("cam", "push") not in compose.MOVES:
            e.append(f"shot {i}: unknown cam {s['cam']!r}; use {list(compose.MOVES)}")
        for q in s.get("cast", []):
            if q.get("name") not in people:
                e.append(f"shot {i}: unknown cast {q.get('name')!r}; use {sorted(people)}")
            elif ("to" in q or "to_dist" in q) and not people[q["name"]].get("still"):
                e.append(f"shot {i}: {q['name']} would slide, because people have no walking steps; leave out to / to_dist and let the camera move")
        for q in [s]+list(s.get("cast", [])):
            for w in ("side", "dist", "to", "to_dist", "time", "delay", "size", "zoom", "halo", "gap", "pause", "x", "y"):
                if isinstance(q.get(w), str):
                    e.append(f"shot {i}: {w} must be a number; write -0.5, not -.5")
        if not s.get("lines"):
            e.append(f"shot {i}: no lines")
        for ln in s.get("lines") or []:
            who, tx = split_line(ln, ep)
            if who not in voice.VOICES:
                e.append(f"shot {i}: unknown speaker {who!r}")
            if re.search("[A-Za-z0-9]", tx):
                e.append(f"shot {i}: write everything in Devanagari words (no digits/Latin): {tx!r}")
            if who == "baba" and t not in compose.SPEAKING+("talk", "gesture"):
                e.append(f"shot {i}: Baba must be on screen when he speaks; take must be talk, gesture or one of {list(compose.SPEAKING)}")
            if ep.get("type") == "gyan" and who != "baba":
                e.append(f"shot {i}: in a gyan video only Baba speaks")
        if ep.get("type") == "gyan" and (s.get("cast") or not t):
            e.append(f"shot {i}: a gyan video shows Baba, and only Baba, in every shot")
    for v in sorted({v for v in used if used.count(v) > 1}):
        e.append(f"view {v} is used twice; every shot needs its own picture")
    return e


def split_line(ln, ep):
    if isinstance(ln, dict):
        (who, t), = ln.items()
        return who, str(t).strip()
    return ("baba" if ep.get("type") == "gyan" else ep.get("narrator", "narrator")), str(ln).strip()


def groups(words):
    """Caption groups: whole clauses, long ones split evenly so no word is left alone."""
    n, clauses, cur = len(words), [], []
    for i in range(n):
        cur.append(i)
        if re.search("[।,?!॥;—]$", words[i][0]):
            clauses.append(cur)
            cur = []
    if cur:
        clauses.append(cur)
    size = lambda c: sum(len(words[i][0])+1 for i in c)
    merged = []
    for c in clauses:                                   # "बेटा," or "राम," joins its neighbour
        closed = merged and re.search("[।?!॥]$", words[merged[-1][-1]][0])      # never glue a new sentence to the last one
        if merged and not (closed and len(merged[-1]) > 1) and (len(c) == 1 or len(merged[-1]) == 1) and size(merged[-1])+size(c) <= 24:
            merged[-1] = merged[-1]+c
        else:
            merged.append(c)
    out = []
    for c in merged:
        k = max(1, -(-size(c)//23), -(-len(c)//5))
        while True:
            cuts = [round(q*len(c)/k) for q in range(k+1)]
            parts = [c[a:b] for a, b in zip(cuts, cuts[1:])]
            if k >= len(c) or max(size(q) for q in parts) <= 27:
                break
            k += 1
        out += parts
    return out


# ------------------------------------------------------------------ timeline
def build(ep):
    """Voice everything, align it, and lay shots, captions and lip tracks on a timeline."""
    voice.prepare([ep])
    spoken = voice.clips(ep)
    plan = director.direct(ep)
    t = LEAD
    shots, caps, clips = [], [], []
    for si, s in enumerate(plan):
        sh = dict(s, seed=zlib.crc32(f"{ep['id']}{si}".encode()) % 97, t0=t-(LEAD if si == 0 else XF/2+.05))
        speech = []
        for who, txt, mood in spoken[si]:
            a = voice.speak(txt, who, mood)
            words, ph = voice.align(a, txt)
            clips.append((t, who, a))
            words = [(w, x+t, y+t) for w, x, y in words]
            for g in groups(words):
                caps.append(dict(words=tuple(words[j][0] for j in g), times=[words[j][1:] for j in g]))
            if who == "baba":
                speech.append((t, a, ph))
            t += len(a)/voice.SR+s.get("gap", .50 if who == "baba" else .32)
        t += s.get("pause", .40 if spoken[si][-1][0] == "baba" else .28)
        sh["t1"] = t
        sh["speech"] = speech
        shots.append(sh)
    total = t+TAIL
    shots[-1]["t1"] = total
    shots[0]["opening"] = True
    for i, sh in enumerate(shots):
        end = shots[i+1]["t0"]+XF if i+1 < len(shots) else total
        sh["dur"] = end-sh["t0"]
        n = int(sh["dur"]*FPS)+3
        closed = sh.get("eyes") == "closed"
        sh["blinks"] = actor.blink_track(n, FPS, sh["seed"], closed).tolist()
        sh["brows"], loud = [0.0]*n, np.zeros(n)
        if sh.get("take") in compose.SPEAKING:
            base = [("rest", "smile", .15 if closed else .45)]*n
            for t0, a, ph in sh.pop("speech"):
                hop = voice.SR//FPS
                e = np.sqrt(np.convolve(a**2, np.ones(hop*2)/(hop*2), "same"))[::hop]
                e = np.clip(e/(np.percentile(e, 92)+1e-6), 0, 1.2)
                o = int(round((t0-sh["t0"])*FPS))
                for j, m in enumerate(actor.mouth_track(ph, len(a)/voice.SR, FPS, e)):
                    if 0 <= o+j < n and j < len(e):
                        base[o+j] = m
                        loud[o+j] = e[j]
            sh["mouths"] = base
            g, br = actor.gesture_track(loud, n, FPS, sh["seed"])
            sh["nods"], sh["brows"] = g.tolist(), ([0.0]*n if closed else br.tolist())
        sh.pop("speech", None)
    for a, b in zip(caps, caps[1:]):                       # hold until the next group, but not through long gaps
        a["t0"], a["t1"] = a["times"][0][0]-.04, min(b["times"][0][0]-.04, a["times"][-1][1]+.45)
    caps[-1]["t0"], caps[-1]["t1"] = caps[-1]["times"][0][0]-.04, caps[-1]["times"][-1][1]+.35
    return dict(id=ep["id"], hook=ep["hook"], type=ep["type"], shots=shots, caps=caps, clips=clips, total=total,
                raga=ep.get("raga", "bhupali"), plates=[s["plate"] for s in shots])


def mix(tl, path):
    n = int(tl["total"]*SR)
    v = np.zeros((n, 2))
    for t, who, a in tl["clips"]:
        a = voice.master(a, who)
        a = resample_poly(a, 147, 160)                     # 48k -> 44.1k
        i = int(t*SR)
        m = min(len(a), n-i)
        v[i:i+m] += a[:m, None]
    env = np.sqrt(np.convolve((v[:, 0]**2)[::64], np.ones(120)/120, "same"))
    env = np.convolve(np.clip(env/.08, 0, 1), np.ones(260)/260, "same")
    duck = 1-.66*np.repeat(env, 64)[:n]
    if len(duck) < n:
        duck = np.pad(duck, (0, n-len(duck)), mode="edge")
    bells = [.05]+[s["t0"]+.1 for s in tl["shots"] if s.get("bell")]+[tl["total"]-TAIL+.1]
    m = music.score(tl["total"], tl["raga"], zlib.crc32(tl["id"].encode()) % 1000, bells=bells)
    mixd = v*.86+m*.40*duck[:, None]*CFG.get("music_volume", 1.0)
    for s in tl["shots"]:
        if s.get("amb"):
            a = music.ambience(s["amb"], s["dur"], s["seed"])
            i = int(max(0, s["t0"])*SR)
            k = min(len(a), n-i)
            mixd[i:i+k] += (a[:k]*.15*(.55+.45*duck[i:i+k]))[:, None]
    mixd = np.tanh(mixd*1.05)*.92
    sf.write(path, mixd.astype(np.float32), SR)


# ------------------------------------------------------------------ frames
_TL = None


def _init(tl):
    global _TL
    _TL = tl
    cv2.setNumThreads(1)


def picture(tl, t):
    i = max(j for j, s in enumerate(tl["shots"]) if s["t0"] <= t+1e-6 or j == 0)
    s = tl["shots"][i]
    p = tl["shots"][i-1] if i else None
    clean = p and p.get("take") and s.get("take")          # Baba to Baba is a straight cut; places dissolve into each other
    if clean and t-s["t0"] < XF/2:
        return compose.shot_frame(p, t-p["t0"])
    img = compose.shot_frame(s, t-s["t0"])
    if p and not clean and t-s["t0"] < XF:
        k = compose.ease((t-s["t0"])/XF)
        img = compose.shot_frame(p, t-p["t0"])*(1-k)+img*k
        img = img+.10*np.sin(np.pi*k)*np.array((.35, .65, 1), np.float32)     # warm light leak on the cut
    return img


def frame(i, tl=None):
    tl = tl or _TL
    t = i/FPS
    img = picture(tl, t)
    end = tl["total"]-TAIL+.35
    if t > end:
        k = float(compose.ease((t-end)/.5))
        img = img*(1-.50*k)
        c = text.endcard(CFG["end_line"], CFG["channel"], CFG["end_cta"])
        img = compose.blend_text(img, c, 640+24*(1-k), k)
    else:
        label = CFG["label_gyan"] if tl["type"] == "gyan" else CFG["label_story"]
        img = compose.blend_text(img, text.brand(CFG["channel"], label), 150, .9)
        if t < 3.1:
            a = 1.0 if i == 0 else min(1, .55+t/.25)*float(1-compose.ease((t-2.7)/.4))    # frame 0 doubles as thumbnail
            img = compose.blend_text(img, text.hook(tl["hook"]), 300, a, 1+.05*np.exp(-t*6))
        for c in tl["caps"]:
            if c["t0"] <= t < c["t1"]:
                act = max([j for j, (x, y) in enumerate(c["times"]) if x-.03 <= t], default=0)
                st = text.caption(c["words"], act)
                pop = 1-.07*np.exp(-(t-c["t0"])*16)
                img = compose.blend_text(img, st, 1500-st.shape[0]/2, min(1, .4+(t-c["t0"])/.08), pop)
                break
    if t > tl["total"]-.5:
        img = img*max(0., (tl["total"]-t)/.5)
    r = np.random.default_rng(i)
    g = cv2.resize(r.normal(0, .006, (H//2, W//2)).astype(np.float32), (W, H))
    return (np.clip(img+g[..., None], 0, 1)*255+.5).astype(np.uint8)


def _bytes(i):
    return frame(i).tobytes()


def workers():
    n = int(os.environ.get("BABA_WORKERS", 0)) or CFG.get("workers", 0)
    if n:
        return n
    try:
        gb = os.sysconf("SC_AVPHYS_PAGES")*os.sysconf("SC_PAGE_SIZE")/1e9
    except (ValueError, OSError, AttributeError):
        gb = 8
    return max(1, min(os.cpu_count() or 4, int(gb/1.6)))


def ffmpeg():
    from shutil import which
    if which("ffmpeg"):
        return "ffmpeg"
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def produce(path, outdir, preview=False):
    t0 = time.time()
    ep = load(path)
    out = os.path.join(outdir, ep["id"])
    os.makedirs(out, exist_ok=True)
    print(f"\n▶ {ep['title']}  [{ep['id']}]", flush=True)
    tl = build(ep)
    if not 40 <= tl["total"] <= 120:
        print(f"  ! length {tl['total']:.0f}s is outside 40s-2min; edit the script if you want it in range")
    print(f"  voice + lip-sync ready: {tl['total']:.1f}s, {len(tl['shots'])} shots ({time.time()-t0:.0f}s)", flush=True)
    wav = os.path.join(out, "_mix.wav")
    mix(tl, wav)
    tl.pop("clips")
    n = int(tl["total"]*FPS)
    video = os.path.join(out, f"{ep['id']}.mp4")
    tmp = os.path.join(out, "_tmp.mp4")
    cmd = [ffmpeg(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", wav, "-af", "loudnorm=I=-14:TP=-1.5:LRA=9,aresample=44100", "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-maxrate", "8M", "-bufsize", "16M",
           "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", "-metadata", f"title={ep['title']}",
           "-metadata", "comment=AI-generated animation and voice", tmp]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t1 = time.time()
    # an executor (unlike Pool) raises if the system kills a worker, instead of waiting forever
    with ProcessPoolExecutor(workers(), mp.get_context("spawn"), _init, (tl,)) as pool:
        for i, b in enumerate(pool.map(_bytes, range(n), chunksize=10)):
            ff.stdin.write(b)
            if i % 150 == 0 and i:
                r = (time.time()-t1)/i
                print(f"  frames {i}/{n}  ~{r*(n-i)/60:.1f} min left", flush=True)
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg failed")
    os.replace(tmp, video)
    os.remove(wav)
    cover(tl, os.path.join(out, "cover.jpg"), ep.get("cover"))
    post(ep, os.path.join(out, "post.txt"))
    director.remember(ep["id"], tl["plates"])
    print(f"  ✔ {os.path.relpath(video, ROOT)}  ({(time.time()-t0)/60:.1f} min)", flush=True)
    return video


def calm(s):
    """A good moment for a still picture of a shot: eyes open, lips at rest, away from the cuts."""
    if not s.get("mouths"):
        return s["t0"]+min(1.2, s["dur"]/2)
    n, quiet = int(s["dur"]*FPS), ("rest", "smile")
    talk = lambda m: (1-m[2])*(m[0] not in quiet)+m[2]*(m[1] not in quiet)
    a, b = int(.7*FPS), n-int(.6*FPS)
    ok = [j for j in range(a, max(a+1, b)) if s.get("eyes") == "closed" or not s["blinks"][j]] or [n//2]
    return s["t0"]+min(ok, key=lambda j: 4*talk(s["mouths"][j])+abs(j/n-.45))/FPS


def face_light(img):
    """Average brightness where his face is in a close-up."""
    return float((img[520:1130, 330:750] @ np.array((.114, .587, .299), np.float32)).mean())


def cover_shot(tl):
    """The close-up with the best light on his face and the most colour around him."""
    def score(s):
        f = picture(tl, calm(s))
        place = f[300:1100]
        return min(face_light(f), .46)+.5*float((place.max(-1)-place.min(-1)).mean())
    faces = [s for s in tl["shots"] if s.get("take") in ("front", "left", "right", "low") and s.get("eyes") != "closed"]
    return max(faces, key=score) if faces else next((s for s in tl["shots"] if s.get("take")), tl["shots"][0])


def cover(tl, path, shot=None):
    s = tl["shots"][shot-1] if shot else cover_shot(tl)
    t, s = calm(s)-s["t0"], dict(s, fx=[])             # no petals or sparks across his face
    img = compose.shot_frame(s, t)
    dim = .43/max(face_light(img), .1)
    if dim > 1 and s.get("take") in compose.CLOSE:     # a cover is seen small: more light on him in a dim place
        img = compose.shot_frame(dict(s, expose=s.get("expose", 1.0)*min(2.0, dim**2.2)), t)
    img = compose.blend_text(img, text.brand(CFG["channel"], ""), 190, .95)
    st = text.hook(tl["hook"], 124)
    img = compose.blend_text(img, st, 1610-st.shape[0]/2)
    cv2.imwrite(path, (np.clip(img, 0, 1)*255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 93])


def post(ep, path):
    tags = " ".join(dict.fromkeys("#"+h.lstrip("#") for h in ep.get("hashtags", [])+CFG["hashtags"]))
    src = f"\n\nस्रोत: {ep['source']}" if ep.get("source") else ""
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{ep['title']}\n\n{ep['description'].strip()}{src}\n\n{CFG['disclosure']}\n\n{tags}\n")
