"""Original, royalty-free score: tanpura drone, bansuri phrases, bells. All synthesised here."""
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
SR = 44100

RAGAS = {   # semitones from Sa
    "bhupali": [0, 2, 4, 7, 9, 12, 14, 16],       # peaceful, devotional
    "yaman": [0, 2, 4, 6, 7, 9, 11, 12, 14, 16],  # evening, love
    "bhairav": [0, 1, 4, 5, 7, 8, 11, 12, 13],    # dawn, gravity
    "desh": [0, 2, 5, 7, 11, 12, 14, 17],         # story, monsoon
}


def pluck(f, dur, rng, bright=.5):
    """Tanpura string: harmonics that bloom one after another (jawari)."""
    t = np.arange(int(dur*SR))/SR
    out = np.zeros_like(t)
    for k in range(1, 26):
        if f*k > 9000:
            break
        bloom = .10*k**.75
        env = np.clip(t/(.004+bloom*.5), 0, 1)*np.exp(-t*(.55+.09*k))
        out += np.sin(2*np.pi*f*k*(1+.00004*k*k)*t+rng.uniform(0, 6.28))*env*k**-(1.25-.5*bright)
    return out


def flute(f0, f1, dur, rng, breath=.05):
    """Bansuri note with meend (glide), vibrato and breath noise."""
    n = int(dur*SR)
    t = np.arange(n)/SR
    g = 1/(1+np.exp(-(t-.14)/.030))
    f = f0*(f1/f0)**g
    vib = 1+.006*np.sin(2*np.pi*5.1*t+rng.uniform(0, 6))*np.clip((t-.45)/.6, 0, 1)
    ph = 2*np.pi*np.cumsum(f*vib)/SR
    a = np.sin(ph)+.34*np.sin(2*ph)+.13*np.sin(3*ph)+.04*np.sin(4*ph)
    ns = sosfilt(butter(2, [f1*.9, min(f1*3.2, 15000)], "bp", fs=SR, output="sos"), rng.normal(size=n))
    env = np.clip(t/.13, 0, 1)**1.4*np.clip((dur-t)/.35, 0, 1)
    return (a+breath*ns*2)*env*(1-.12*np.sin(2*np.pi*4.7*t)*np.clip(t-.5, 0, 1))


def bell(f, dur=5.0):
    t = np.arange(int(dur*SR))/SR
    r = [(1, 1, .8), (2.0, .55, 1.1), (2.42, .5, 1.4), (3.01, .32, 2.0), (4.15, .25, 2.8), (5.43, .18, 3.8), (6.8, .1, 5)]
    return sum(a*np.sin(2*np.pi*f*q*t)*np.exp(-t*d) for q, a, d in r)*np.clip(t/.002, 0, 1)


def score(dur, raga="bhupali", seed=0, sa=138.6, bells=()):
    rng = np.random.default_rng(seed)
    N = int((dur+6)*SR)
    L, R = np.zeros(N), np.zeros(N)

    def put(sig, t, g, pan=.5):
        i = int(t*SR)
        m = min(len(sig), N-i)
        if m > 0:
            L[i:i+m] += sig[:m]*g*np.cos(pan*np.pi/2)
            R[i:i+m] += sig[:m]*g*np.sin(pan*np.pi/2)
    strings = [pluck(sa*q, 6, rng) for q in (.75 if raga != "yaman" else .9375, 1, 1.0015, .5)]
    t, i = 0.0, 0
    while t < dur+1:
        put(strings[i % 4], t, .15, [.35, .55, .62, .45][i % 4])
        t += [.92, .80, .80, 1.35][i % 4]
        i += 1
    pad = np.arange(N)/SR
    for k, g in ((1, .030), (1.5, .018), (2, .013), (3, .006)):
        s = np.sin(2*np.pi*sa*k*pad+.5*np.sin(2*np.pi*.11*k*pad))*(1+.4*np.sin(2*np.pi*.05*pad+k))
        L += g*s
        R += g*np.roll(s, 700)
    sc = RAGAS[raga]
    t, idx, prev = 1.6, 2, sc[2]
    while t < dur-4:
        for _ in range(rng.integers(3, 6)):
            idx = int(np.clip(idx+rng.choice([-2, -1, -1, 1, 1, 2]), 0, len(sc)-1))
            d = rng.choice([.75, 1.0, 1.5, 2.3], p=[.3, .32, .24, .14])
            put(flute(sa*2*2**(prev/12), sa*2*2**(sc[idx]/12), d+.25, rng), t, .085, .42)
            prev = sc[idx]
            t += d
        t += rng.uniform(1.8, 3.6)
    for b in bells:
        put(bell(523), b, .060, .6)
        put(bell(659, 4), b+.03, .025, .3)
    n = int(2.6*SR)
    out = []
    for ch, sd in ((L, 1), (R, 2)):
        ir = np.random.default_rng(sd).normal(size=n)*np.exp(-np.arange(n)/(.62*SR))
        ir = sosfilt(butter(1, [180, 5200], "bp", fs=SR, output="sos"), ir)
        out.append(ch+.42*fftconvolve(ch, ir/np.sqrt((ir**2).sum()))[:N])
    m = np.stack(out, 1)[:int(dur*SR)]
    f = int(1.2*SR)
    m[:f] *= np.linspace(0, 1, f)[:, None]
    f = int(2.0*SR)
    m[-f:] *= np.linspace(1, 0, f)[:, None]**1.3
    return m/(np.abs(m).max()+1e-9)


def ambience(kind, dur, seed=0):
    """Light foley beds: river, fire, night, birds, train, wind."""
    rng = np.random.default_rng(seed)
    n = int(dur*SR)
    t = np.arange(n)/SR
    w = rng.normal(size=n)
    bp = lambda x, a, b: sosfilt(butter(2, [a, b], "bp", fs=SR, output="sos"), x)
    slow = lambda f: .6+.4*np.sin(2*np.pi*f*t+rng.uniform(0, 6))
    if kind == "river":
        x = bp(w, 300, 2600)*slow(.23)*.6+bp(w, 80, 400)*.5
    elif kind == "fire":
        x = bp(w, 60, 500)*.35
        for q in rng.integers(0, max(1, n-900), int(dur*11)):
            x[q:q+900] += rng.normal(size=min(900, n-q))*np.exp(-np.arange(min(900, n-q))/110)*rng.uniform(.2, 1)
    elif kind == "night":
        x = np.sin(2*np.pi*4350*t)*(np.sin(2*np.pi*17*t) > .2)*(np.sin(2*np.pi*1.15*t) > -.1)*.16+bp(w, 100, 420)*.12
        x = sosfilt(butter(1, 5000, "lp", fs=SR, output="sos"), x)
    elif kind == "birds":
        x = bp(w, 200, 900)*.06
        for q in rng.uniform(0, max(.1, dur-.5), int(dur*1.5)):
            f0, k = rng.uniform(2300, 4200), rng.integers(2, 5)
            for j in range(k):
                m = int(.085*SR)
                tt = np.arange(m)/SR
                i = int((q+j*.12)*SR)
                s = np.sin(2*np.pi*(f0*tt+rng.choice([-1, 1])*5200*tt**2))*np.hanning(m)*.30*rng.uniform(.4, 1)
                e = min(n, i+m)
                if e > i:
                    x[i:e] += s[:e-i]
    elif kind == "train":
        ph = (t*2.1) % 1
        x = bp(w, 180, 1900)*(np.exp(-ph*9)+.75*np.exp(-((ph-.25) % 1)*9)+.5*np.exp(-((ph-.5) % 1)*9))*.9+bp(w, 40, 160)*.8
        m = int(min(2.2, dur*.6)*SR)
        tt = np.arange(m)/SR
        x[:m] += sum(np.sin(2*np.pi*f*tt) for f in (415, 523, 622))*np.minimum(tt/.1, 1)*np.clip((m/SR-tt)/.4, 0, 1)*.32
    else:
        x = bp(w, 90, 700)*slow(.11)*slow(.07)*.6
    f = min(n//3, int(.5*SR))
    x[:f] *= np.linspace(0, 1, f)
    x[-f:] *= np.linspace(1, 0, f)
    return x/(np.abs(x).max()+1e-9)
