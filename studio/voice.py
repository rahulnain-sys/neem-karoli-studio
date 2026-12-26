"""Hindi speech: a designed, consistent voice for Baba and the narrator, mastering, and forced alignment.

Two engines:
  natural  VoxCPM2 (Apache-2.0). Human-like, expressive, 48 kHz. ~5 GB download, ~6 GB RAM, works on CPU.
  light    Kokoro (Apache-2.0). Small and quick, but plainly synthetic. For weak machines.
Both voices were designed from a text description; they are nobody's real voice.
"""
import os, re, sys, hashlib, json, subprocess, urllib.request
import numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt, fftconvolve, resample_poly
from . import hindi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.environ.get("BABA_MODELS", os.path.join(ROOT, ".cache", "models"))
SR = 48000
REF = os.path.join(ROOT, "assets", "voices")

BABA_REF = "बेटा, इतना परेशान क्यों है? भगवान को पाना कठिन नहीं है। बस, सबसे प्रेम कर। सबकी सेवा कर। और राम का नाम लेता रह।"
NARR_REF = "बात बहुत पुरानी है। एक रात, अचानक बाबा उनके घर आए। और फिर जो हुआ, उस पर किसी को यकीन नहीं हुआ।"
SANT_REF = "बेटा, चिंता मत कर। भगवान सब देख रहे हैं। सबसे प्रेम कर, सबकी सेवा कर, और राम का नाम लेता रह। सब ठीक हो जाएगा।"
REF_TEXT = {"baba": BABA_REF, "narrator": NARR_REF, "baba_sant": SANT_REF, "baba_dada": SANT_REF}

VOICES = {   # role -> mastering + light-engine settings
    "narrator": dict(kokoro="hm_psi", speed=0.93, pitch=1.0, warm=1.5, room=0.030),
    # Baba speaks sentence by sentence, with silence in between; takes that come out hurried, high or excited are redone
    "baba": dict(age=0.97, kokoro="hm_omega", speed=0.84, pitch=0.86, warm=3.0, room=0.075, pause=.62, f0=(78, 118), rate=(4.5, 14.5)),
}
KOKORO = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
VOX = "openbmb/VoxCPM2"
_m = {}


def settings():
    from .pipeline import CFG
    return CFG.get("voice", {})


def engine():
    return os.environ.get("BABA_VOICE") or settings().get("engine", "natural")


def reference(role):
    """(audio path, transcript) of the chosen audition, e.g. baba_c."""
    name = settings().get(role, {"baba": "baba_sant", "narrator": "narrator_a"}[role])
    return os.path.join(REF, name+".flac"), REF_TEXT.get(name, REF_TEXT[role])


# ------------------------------------------------------------------ models
def _get(url, path, size=0):
    if os.path.exists(path) and os.path.getsize(path) >= size:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path+".part"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "neem-karoli-studio"})) as r, open(tmp, "wb") as o:
        while chunk := r.read(1 << 20):
            o.write(chunk)
    os.replace(tmp, path)


def ensure_models():
    if engine() == "light":
        for f, size in (("kokoro-v1.0.onnx", 3e8), ("voices-v1.0.bin", 2e7)):
            _get(KOKORO+f, os.path.join(MODELS, f), size)
        return
    d = os.path.join(MODELS, "voxcpm2")
    done = os.path.join(d, ".complete")
    if os.path.exists(done):
        return
    print("  downloading the natural Hindi voice (about 5 GB, first run only)...", flush=True)
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{VOX}/tree/main?recursive=1") as r:
        files = [f for f in json.load(r) if f["type"] == "file" and not re.search(r"\.(md|png|jpg|gitattributes)$|^assets/", f["path"])]
    for f in files:
        _get(f"https://huggingface.co/{VOX}/resolve/main/{f['path']}", os.path.join(d, f["path"]), f["size"])
        if f["size"] > 1e8:
            print(f"    {f['path']} ok", flush=True)
    open(done, "w").close()


def _vox():
    if "vox" not in _m:
        ensure_models()
        os.environ.setdefault("TQDM_DISABLE", "1")
        import torch, warnings, logging
        warnings.filterwarnings("ignore")
        logging.disable(logging.INFO)
        if not hasattr(torch.jit, "script"):            # removed in the newest torch; VoxCPM only uses it as a decorator
            torch.jit.script = lambda f=None, *a, **k: f if f is not None else (lambda g: g)
        torch.set_num_threads(os.cpu_count() or 4)
        from voxcpm import VoxCPM
        _m["vox"] = VoxCPM.from_pretrained(os.path.join(MODELS, "voxcpm2"), load_denoiser=False, optimize=False)
    return _m["vox"]


def clips(ep):
    """(speaker, text, mood) for every clip an episode needs: neighbouring sentences by one speaker share a clip."""
    from .pipeline import split_line
    out = []
    for s in ep["shots"]:
        runs = []
        for ln in s["lines"]:
            who, txt = split_line(ln, ep)
            if runs and runs[-1][0] == who:
                runs[-1][1] += " "+txt
            else:
                runs.append([who, txt])
        out.append([(w, t, s.get("mood")) for w, t in runs])
    return out


def prepare(eps):
    """Voice everything still missing in a separate process. The speech model needs ~7 GB, which only comes back
    to the picture workers when that process ends."""
    todo = [c for ep in eps for shot in clips(ep) for c in shot if not os.path.exists(_path(*c))]
    if not todo:
        return
    print(f"  speaking {len(todo)} new clips (about {max(1, round(len(todo)*.45))} min on 4 CPU cores)...", flush=True)
    r = subprocess.run([sys.executable, "-m", "studio.voice"], input=json.dumps(todo), text=True, cwd=ROOT,
                       stderr=subprocess.PIPE, env={**os.environ, "BABA_VOICE": engine()})
    if r.returncode or any(not os.path.exists(_path(*c)) for c in todo):
        raise SystemExit("Voice generation failed. The natural voice needs about 8 GB of free memory; "
                         "close other programs, or set `voice: engine: light` in config.yaml.\n"+(r.stderr or "")[-600:])


def pitch(a, sr=SR):
    """Median pitch in Hz and its spread (how lively the melody is)."""
    x = a[::3].astype(np.float64)
    sr //= 3
    n, out, loud = int(.05*sr), [], np.sqrt((a**2).mean())
    for i in range(0, len(x)-n, int(.02*sr)):
        w = x[i:i+n]-x[i:i+n].mean()
        if np.sqrt((w**2).mean()) < .3*loud:
            continue
        c = np.correlate(w, w, "full")[n-1:]
        c = c/(c[0]+1e-9)
        lo, hi = int(sr/260), int(sr/60)
        k = lo+int(c[lo:hi].argmax())
        if c[k] > .45:
            out.append(sr/k)
    return (float(np.median(out)), float(np.percentile(out, 90)-np.percentile(out, 10))) if len(out) > 5 else (0.0, 0.0)


def sentences(text):
    """Split at full stops; tiny ones ("राम, राम।") stay with their neighbour."""
    q = [t.strip() for t in re.findall(r"[^।?!॥]+[।?!॥]?", text) if t.strip()]
    out = []
    for t in q:
        if out and (len(out[-1]) < 15 or len(t) < 11):
            out[-1] += " "+t
        else:
            out.append(t)
    return out


def _natural(text, role, mood):
    v = VOICES[role]
    if v.get("pause") and len(sentences(text)) > 1:
        gap = np.zeros(int(v["pause"]*SR), np.float32)
        parts = []
        for t in sentences(text):
            a = _utter(t, role, mood)
            parts += [a/(np.percentile(_env(a), 95)+1e-6)*.16, gap]
        return np.concatenate(parts[:-1])
    return _utter(text, role, mood)


def _utter(text, role, mood):
    import torch
    v = VOICES[role]
    wav, tr = reference(role)
    n = len(re.sub(r"[^\u0900-\u097f]", "", text))
    best = None
    for seed in (11, 23, 47, 5, 71)[:5 if v.get("f0") else 4]:
        torch.manual_seed(seed+int(hashlib.sha1(text.encode()).hexdigest()[:6], 16) % 1000)
        if mood and not v.get("f0"):
            a = _vox().generate(text=f"({mood}){text}", reference_wav_path=wav, cfg_value=2.0, inference_timesteps=10)
        else:
            a = _vox().generate(text=text, prompt_wav_path=wav, prompt_text=tr, reference_wav_path=wav, cfg_value=2.0, inference_timesteps=10)
        a = trim(np.asarray(a, np.float32))
        rate = n/(voiced(a)+1e-6)                        # characters per voiced second: catches skipped or looping speech
        lo, hi = v.get("rate", (9.0, 22.0))
        miss = max(0, lo-rate, rate-hi)
        if v.get("f0"):                                  # calm means low and level
            f, spread = pitch(a)
            miss += max(0, v["f0"][0]-f, f-v["f0"][1])/8+max(0, spread-62)/30
        if best is None or miss < best[0]:
            best = (miss, a)
        if miss == 0:
            break
    return best[1]


def _light(text, role, mood):
    if "k" not in _m:
        ensure_models()
        import kokoro_onnx
        _m["k"] = kokoro_onnx.Kokoro(os.path.join(MODELS, "kokoro-v1.0.onnx"), os.path.join(MODELS, "voices-v1.0.bin"))
    v = VOICES[role]
    a, _ = _m["k"].create(text, voice=v["kokoro"], speed=float(v["speed"]/v["pitch"]), lang="hi")
    a = resample_poly(np.asarray(a, np.float32), 2, 1)
    if v["pitch"] != 1:
        n = int(len(a)/v["pitch"])
        a = np.interp(np.linspace(0, len(a)-1, n), np.arange(len(a)), a)
    return trim(a.astype(np.float32))


# ------------------------------------------------------------------ audio helpers
def _env(a, w=480):
    return np.sqrt(np.convolve(a.astype(np.float64)**2, np.ones(w)/w, "same"))


def voiced(a):
    e = _env(a, 960)
    return (e > .10*np.percentile(e, 95)).mean()*len(a)/SR


def trim(a, pad=0.04):
    e = _env(a)
    i = np.where(e > max(.004, .035*np.percentile(e, 98)))[0]
    if not len(i):
        return a
    p = int(pad*SR)
    a = a[max(0, i[0]-p):i[-1]+p].copy()
    f = int(.012*SR)
    a[:f] *= np.linspace(0, 1, f)
    a[-f:] *= np.linspace(1, 0, f)
    return a


def _path(who, text, mood=None):
    eng = engine()
    ref = os.path.basename(reference(who)[0]) if eng == "natural" else {k: v for k, v in VOICES[who].items() if k != "age"}
    key = hashlib.sha1(json.dumps([text, who, mood, eng, ref, VOICES[who].get("pause"), 8 if VOICES[who].get("pause") else 7], sort_keys=True).encode()).hexdigest()[:16]
    return os.path.join(ROOT, ".cache", "tts", key+".flac")


def speak(text, who, mood=None):
    """A run of sentences by one speaker -> mono float32 @48k, cached on disk."""
    eng = engine()
    c = _path(who, text, mood)
    if os.path.exists(c):
        return age(sf.read(c, dtype="float32")[0], who)
    say = text.replace("॥", "।").replace("—", ", ").replace("…", ", ")
    a = (_natural if eng == "natural" else _light)(say, who, mood)
    a = a/(np.percentile(_env(a), 95)+1e-6)*.16          # same loudness for every clip
    a = np.clip(a, -.99, .99).astype(np.float32)
    os.makedirs(os.path.dirname(c), exist_ok=True)
    sf.write(c, a, SR, format="FLAC")
    return age(a, who)


def age(a, who):
    """Play Baba back a touch slower and lower: an older, larger voice."""
    k = VOICES[who].get("age", 1.0)
    if k == 1.0 or engine() == "light":
        return a
    n = int(len(a)/k)
    return np.interp(np.linspace(0, len(a)-1, n), np.arange(len(a)), a).astype(np.float32)


def master(a, who):
    """Broadcast-style polish: rumble filter, warmth, gentle levelling, a breath of room."""
    v = VOICES[who]
    a = sosfilt(butter(2, 65, "hp", fs=SR, output="sos"), a)
    a = a+(10**(v["warm"]/20)-1)*sosfilt(butter(1, 220, "lp", fs=SR, output="sos"), a)
    env = _env(a, 2400)+1e-5
    a = a*(np.maximum(env, .03)/.12)**-0.22
    n = int(.8*SR)
    ir = np.random.default_rng(1).normal(size=n)*np.exp(-np.arange(n)/(.16*SR))
    ir = sosfilt(butter(2, [250, 4500], "bp", fs=SR, output="sos"), ir)
    ir /= np.sqrt((ir**2).sum())
    a = a+v["room"]*fftconvolve(a, ir)[:len(a)]
    return (a/(np.percentile(_env(a), 95)+1e-6)*.20).astype(np.float32)


# ------------------------------------------------------------------ alignment
def align(a, text, hop=0.01):
    """Viterbi alignment of the phoneme string to the audio.
    Returns words [(word, t0, t1)] and phones [(viseme, t0, t1)] in seconds."""
    a = resample_poly(a, 1, 2)
    sr = SR//2
    words = [w for w in text.split() if re.search("[\u0900-\u097f]", w)]
    seq, owner = [], []
    for i, w in enumerate(words):
        for p in hindi.phones(w):
            seq.append(p)
            owner.append(i)
    H = int(hop*sr)
    T = max(1, len(a)//H)
    w = np.hanning(512)
    pad = np.pad(a, (256, 768))
    fr = np.stack([pad[t*H:t*H+512]*w for t in range(T)])
    S = np.abs(np.fft.rfft(fr))**2+1e-10
    f = np.fft.rfftfreq(512, 1/sr)
    e = 10*np.log10(S.sum(1))
    e = np.clip((e-np.percentile(e, 4))/(np.percentile(e, 94)-np.percentile(e, 4)+1e-6), 0, 1.1)
    hf = S[:, f > 3200].sum(1)/S.sum(1)
    mid = S[:, (f > 550) & (f < 3000)].sum(1)/S.sum(1)
    cost = {"S": 2.2*e+.3*hf, "F": 1.9*(1-np.clip(hf*2.2, 0, 1))+.4*np.abs(e-.55),
            "N": 1.6*np.abs(e-.66)+1.2*mid+.9*hf, "V": 1.9*(1-np.clip(e, 0, 1))+.5*(1-np.clip(mid*2.2, 0, 1))+1.0*hf}
    sil = 3.2*e+.10
    # states: optional silence before every word, then its phones
    states = []
    for i, p in enumerate(seq):
        if i == 0 or owner[i] != owner[i-1]:
            states.append((None, owner[i], 0))
        states.append((p, owner[i], p[2]))
    states.append((None, len(words)-1, 0))
    N = len(states)
    speech = T*hop*.93
    unit = speech/sum(s[2] for s in states)
    exp = np.array([max(.02, s[2]*unit) if s[0] else .02 for s in states])/hop
    C = np.stack([sil if s[0] is None else cost[s[1-1][1]] for s in states], 1)
    # explicit-duration DP
    INF = 1e9
    D = np.full((N+1, T+1), INF)
    B = np.zeros((N+1, T+1), int)
    D[0, 0] = 0
    cum = np.vstack([np.zeros(N), np.cumsum(C, 0)])
    prog = np.cumsum(exp)/exp.sum()*T
    for n in range(N):
        silent = states[n][0] is None
        lo = 0 if silent else max(1, int(exp[n]*.3))
        hi = int(1.6/hop) if silent else max(lo+2, int(exp[n]*2.6)+2)
        ds = np.arange(lo, hi+1)
        pen = (0.05*ds**.5 if silent else 2.4*np.log(np.maximum(ds, .7)/exp[n])**2)
        c0, c1 = max(0, int(prog[n]-.35*T-60)), min(T, int(prog[n]+.35*T+60))
        for t in range(c0, c1+1):
            q = t-ds
            ok = q >= 0
            if not ok.any():
                continue
            v = D[n, q[ok]]+cum[t, n]-cum[q[ok], n]+pen[ok]
            k = v.argmin()
            if v[k] < D[n+1, t]:
                D[n+1, t], B[n+1, t] = v[k], q[ok][k]
    if D[N, T] >= INF:                      # degenerate audio: fall back to proportional timing
        ends = np.r_[0, np.round(prog)].astype(int)
    else:
        ends = [T]
        for n in range(N, 0, -1):
            ends.append(B[n, ends[-1]])
        ends = ends[::-1]
    W, P = [[w, None, None] for w in words], []
    for n, (p, o, _) in enumerate(states):
        t0, t1 = ends[n]*hop, ends[n+1]*hop
        if p is None:
            if t1-t0 > .05:
                P.append(("rest", t0, t1))
            continue
        P.append((p[0], t0, t1))
        W[o][1] = t0 if W[o][1] is None else W[o][1]
        W[o][2] = t1
    return W, P


if __name__ == "__main__":                              # worker started by prepare()
    from studio import voice as V                       # one shared module instance
    for who_, text_, mood_ in json.load(sys.stdin):
        V.speak(text_, who_, mood_)
