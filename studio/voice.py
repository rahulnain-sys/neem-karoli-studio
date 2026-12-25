"""Hindi narration: neural TTS (Kokoro, Apache-2.0) + mastering + forced alignment."""
import os, re, hashlib, json, urllib.request
import numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt, fftconvolve
from . import hindi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.environ.get("BABA_MODELS", os.path.join(ROOT, ".cache", "models"))
BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
SR = 24000

VOICES = {   # speaker -> model voice, speed, pitch factor, EQ warmth, room
    "narrator": dict(voice="hm_psi", speed=0.93, pitch=1.0, warm=1.5, room=0.05),
    "narrator_f": dict(voice="hf_alpha", speed=0.92, pitch=1.0, warm=1.0, room=0.05),
    "baba": dict(voice="hm_omega", speed=0.90, pitch=0.90, warm=3.5, room=0.13),
}
_k = None


def ensure_models():
    os.makedirs(MODELS, exist_ok=True)
    for f, size in (("kokoro-v1.0.onnx", 3e8), ("voices-v1.0.bin", 2e7)):
        p = os.path.join(MODELS, f)
        if os.path.exists(p) and os.path.getsize(p) > size:
            continue
        print(f"  downloading Hindi voice model {f} (first run only)...", flush=True)
        tmp = p+".part"
        with urllib.request.urlopen(BASE+f) as r, open(tmp, "wb") as o:
            while chunk := r.read(1 << 20):
                o.write(chunk)
        os.replace(tmp, p)


def _model():
    global _k
    if _k is None:
        ensure_models()
        import kokoro_onnx
        _k = kokoro_onnx.Kokoro(os.path.join(MODELS, "kokoro-v1.0.onnx"), os.path.join(MODELS, "voices-v1.0.bin"))
    return _k


def trim(a, th=0.006, pad=0.03):
    e = np.convolve(np.abs(a), np.ones(240)/240, "same") > th
    if not e.any():
        return a
    i = np.where(e)[0]
    p = int(pad*SR)
    return a[max(0, i[0]-p):i[-1]+p]


def speak(text, who, speed=1.0):
    """One phrase -> mono float32 @24k, cached on disk."""
    v = VOICES[who]
    key = hashlib.sha1(json.dumps([text, v, speed, 3], sort_keys=True).encode()).hexdigest()[:16]
    c = os.path.join(ROOT, ".cache", "tts", key+".wav")
    if os.path.exists(c):
        return sf.read(c, dtype="float32")[0]
    say = text.replace("॥", "।").replace("—", ", ").replace("…", ", ")
    a, _ = _model().create(say, voice=v["voice"], speed=float(np.clip(v["speed"]*speed/v["pitch"], .5, 2)), lang="hi")
    a = np.asarray(a, np.float32)
    if v["pitch"] != 1:                       # deeper, older timbre: resample (pace is pre-compensated)
        n = int(len(a)/v["pitch"])
        a = np.interp(np.linspace(0, len(a)-1, n), np.arange(len(a)), a).astype(np.float32)
    a = trim(a)
    os.makedirs(os.path.dirname(c), exist_ok=True)
    sf.write(c, a, SR)
    return a


def master(a, who):
    """High-pass, warmth, gentle compression, small room."""
    v = VOICES[who]
    a = sosfilt(butter(2, 70, "hp", fs=SR, output="sos"), a)
    a = a+(10**(v["warm"]/20)-1)*sosfilt(butter(1, 230, "lp", fs=SR, output="sos"), a)
    a = a+0.22*sosfilt(butter(1, 3200, "hp", fs=SR, output="sos"), a)
    env = np.sqrt(np.convolve(a**2, np.ones(960)/960, "same"))+1e-5
    a = a*(np.maximum(env, .03)/.12)**-0.35
    n = int(.9*SR)
    ir = np.random.default_rng(1).normal(size=n)*np.exp(-np.arange(n)/(.20*SR))
    ir = sosfilt(butter(2, [250, 4200], "bp", fs=SR, output="sos"), ir)
    ir /= np.sqrt((ir**2).sum())
    wet = fftconvolve(a, ir)[:len(a)]
    a = a+v["room"]*wet
    return (a/(np.abs(a).max()+1e-6)*.9).astype(np.float32)


def align(a, text, hop=0.01):
    """Viterbi alignment of the phoneme string to the audio.
    Returns words [(word, t0, t1)] and phones [(viseme, t0, t1)] in seconds."""
    words = [w for w in text.split() if re.search("[\u0900-\u097f]", w)]
    seq, owner = [], []
    for i, w in enumerate(words):
        for p in hindi.phones(w):
            seq.append(p)
            owner.append(i)
    H = int(hop*SR)
    T = max(1, len(a)//H)
    w = np.hanning(512)
    pad = np.pad(a, (256, 768))
    fr = np.stack([pad[t*H:t*H+512]*w for t in range(T)])
    S = np.abs(np.fft.rfft(fr))**2+1e-10
    f = np.fft.rfftfreq(512, 1/SR)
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
        hi = int(.9/hop) if silent else max(lo+2, int(exp[n]*2.6)+2)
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
