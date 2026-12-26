"""Plays the pre-rendered 3D character: any head pose x any mouth shape x blink, at any fps."""
import os, json, functools
import numpy as np, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOOP = 7.0                       # seconds for one idle/gesture loop


def load_rgba(p):
    from PIL import Image
    a = np.asarray(Image.open(p).convert("RGBA")).astype(np.float32)/255
    a = a.copy()
    a[..., :3] *= a[..., 3:]     # premultiplied from here on
    return a


def feather(h, w, r=16):
    y = np.minimum(np.arange(h), np.arange(h)[::-1])
    x = np.minimum(np.arange(w), np.arange(w)[::-1])
    m = np.clip(np.minimum.outer(y, x)/r, 0, 1)
    return (m*m*(3-2*m)).astype(np.float32)[..., None]


def flow(a, b):
    g = lambda q: (np.clip(q[..., :3].mean(2)*.85+.15*q[..., 3], 0, 1)*255).astype(np.uint8)
    d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return d.calc(g(a), g(b), None)


def morph(a, b, f, t, crisp=0.0, at=None):
    """Motion-compensated in-between. Averaging two renders softens beard hair, so `crisp`
    restores detail in proportion to the mix; otherwise the texture would pulse between poses.
    `at` = where to sample from (a head nod), so everything happens in one clean resampling."""
    h, w = a.shape[:2]
    X, Y = at or grid(h, w)
    q = cv2.INTER_CUBIC if crisp else cv2.INTER_LINEAR
    A = cv2.remap(a, X-t*f[..., 0], Y-t*f[..., 1], q, borderMode=cv2.BORDER_REPLICATE)
    B = cv2.remap(b, X+(1-t)*f[..., 0], Y+(1-t)*f[..., 1], q, borderMode=cv2.BORDER_REPLICATE)
    m = A*(1-t)+B*t
    if crisp:
        m = np.clip(m+crisp*(4*t*(1-t))*(m-cv2.GaussianBlur(m, (0, 0), 1.1)), 0, 1)
    return m


@functools.lru_cache(16)
def grid(h, w):
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return X, Y


class Take:
    def __init__(self, name):
        self.d = os.path.join(ROOT, "assets", "takes", name)
        self.meta = self._json("take")
        self.n = self.meta["n"]
        self.w, self.h = self.meta["size"]
        self.meta.setdefault("blinks", self.meta.get("lids", []))

    @functools.lru_cache(200)
    def _u8(self, i, tag):                      # kept as bytes: many workers share one machine
        p = os.path.join(self.d, f"p{i:02d}{'_'+tag if tag else ''}.webp")
        a = self._carry(i, tag) if tag and not os.path.exists(p) else load_rgba(p)
        if tag:                                 # the renderer may round a crop by one pixel
            x0, y0, x1, y1 = self.box(i)["eyes" if tag in ("half", "closed", "up") else "mouth"]
            if a.shape[:2] != (y1-y0, x1-x0):
                a = cv2.resize(a, (x1-x0, y1-y0), interpolation=cv2.INTER_CUBIC)
        return (np.clip(a, 0, 1)*255+.5).astype(np.uint8)

    def _carry(self, i, tag):
        """Expression crops exist for every second head pose; bring the neighbour's over along the head movement."""
        j, key = (i-1) % self.n, "eyes" if tag in ("half", "closed", "up") else "mouth"
        full = self.img(j).copy()
        x0, y0, x1, y1 = self.box(j)[key]
        full[y0:y1, x0:x1] = self.img(j, tag)
        f = self.pose_flow(j)
        x0, y0, x1, y1 = self.box(i)[key]
        X, Y = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
        g = f[y0:y1, x0:x1]
        return cv2.remap(full, X-g[..., 0], Y-g[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    def img(self, i, tag=""):
        return self._u8(i, tag).astype(np.float32)/255

    @functools.lru_cache(64)
    def box(self, i):
        return self._json(f"p{i:02d}")

    def _json(self, name):
        with open(os.path.join(self.d, name+".json")) as f:
            return json.load(f)

    @functools.lru_cache(24)
    def lights(self, i, tag=""):
        """Share of light from each studio lamp (keyL, keyR, fill, rimL, rimR), half size, bleeding past the outline."""
        from PIL import Image
        p = os.path.join(self.d, f"seat_{tag}_light.webp" if tag else f"p{i:02d}_light.webp")
        a = (np.asarray(Image.open(p).convert("RGB")).astype(np.float32)/255)**2
        h = a.shape[0]//2
        t, b = a[:h], a[h:]
        F = np.dstack([t[..., 0], t[..., 1], b[..., 1], t[..., 2], b[..., 0]])
        return F/np.maximum(F.sum(-1, keepdims=True), 1e-3)

    def light_at(self, t):
        p = float(t/LOOP % 1)*self.n
        i, f = int(p) % self.n, p-int(p)
        a = self.lights(i)
        return a if f < .02 else a*(1-f)+self.lights((i+1) % self.n)*f

    @functools.lru_cache(4)
    def seat(self, kind):
        return load_rgba(os.path.join(self.d, f"seat_{kind}.webp"))

    @functools.lru_cache(8)
    def pose_flow(self, i):
        a, b = self.img(i), self.img((i+1) % self.n)
        s = .5
        f = flow(cv2.resize(a, None, fx=s, fy=s), cv2.resize(b, None, fx=s, fy=s))
        return cv2.resize(cv2.GaussianBlur(f, (0, 0), 3), (self.w, self.h))/s

    def _crop(self, i, tag, key):
        if tag == "rest":
            x0, y0, x1, y1 = self.box(i)[key]
            return self.img(i)[y0:y1, x0:x1]
        return self.img(i, tag)

    def face(self, i, m1, m2, k, blink, brow=0.0):
        out = self.img(i).copy()
        if m1 not in self.meta["mouths"]:
            m1 = "rest"
        if m2 not in self.meta["mouths"]:
            m2 = "rest"
        if not (m1 == m2 == "rest"):
            a, b = self._crop(i, m1, "mouth"), self._crop(i, m2, "mouth")
            c = a if m1 == m2 or k < .04 else (b if k > .96 else morph(a, b, self.lip_flow(i, m1, m2), k))
            self._paste(out, c, self.box(i)["mouth"])
        if brow > .03 and blink <= .02 and "up" in self.meta["blinks"]:
            a = self._crop(i, "rest", "eyes")
            u = self.img(i, "up")
            self._paste(out, morph(a, u, flow(a, u), brow), self.box(i)["eyes"])
        if blink > .02 and "closed" in self.meta["blinks"]:
            a = self._crop(i, "rest", "eyes")
            h, c = self.img(i, "half"), self.img(i, "closed")
            e = a*(1-blink*2)+h*blink*2 if blink < .5 else h*(2-blink*2)+c*(blink*2-1)
            self._paste(out, e, self.box(i)["eyes"])
        return out

    @functools.lru_cache(160)
    def lip_flow(self, i, m1, m2):
        return flow(self._crop(i, m1, "mouth"), self._crop(i, m2, "mouth"))

    @staticmethod
    def _paste(out, c, box):
        x0, y0, x1, y1 = box
        m = feather(y1-y0, x1-x0)
        out[y0:y1, x0:x1] = out[y0:y1, x0:x1]*(1-m)+c*m

    def frame(self, t, mouth=("rest", "rest", 0.0), blink=0.0, brow=0.0, nod=None):
        """Premultiplied RGBA float frame at time t (seconds)."""
        p = float(t/LOOP % 1)*self.n
        i, f = int(p) % self.n, p-int(p)
        at = None if nod is None else self.nod(self.box(i)["mouth"], *nod)
        a = self.face(i, *mouth, blink, brow)
        if f < .01:
            return a if at is None else np.clip(cv2.remap(a, *at, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0, 1)
        return morph(a, self.face((i+1) % self.n, *mouth, blink, brow), self.pose_flow(i), f, .29, at)

    def nod(self, box, dy, dx, deg):
        """Small speech-driven head movement: a rigid move of the head that melts into the shoulders."""
        x0, y0, x1, y1 = box
        w = x1-x0
        cx, neck = (x0+x1)/2, y1-.04*(y1-y0)
        X, Y = grid(self.h//4+1, self.w//4+1)                        # smooth, so a coarse grid is enough
        X, Y = X*4, Y*4
        q = np.clip((neck+.16*w-Y)/(.34*w), 0, 1)
        side = np.clip(1.25-np.abs(X-cx)/(1.02*w), 0, 1)
        m = q*q*(3-2*q)*np.clip(side*3, 0, 1)
        c, s = np.cos(np.radians(deg))-1, np.sin(np.radians(deg))
        rx, ry = X-cx, Y-neck
        gx, gy = grid(self.h, self.w)
        up = lambda d: cv2.remap(d.astype(np.float32), gx/4, gy/4, cv2.INTER_LINEAR)
        return gx-up(m*(rx*c-ry*s+dx*w)), gy-up(m*(rx*s+ry*c+dy*w))


def mouth_track(phones, dur, fps, energy=None):
    """Co-articulated viseme track -> per-frame (shape A, shape B, blend)."""
    names = ["rest", "smile", "a1", "a2", "a3", "e1", "e2", "o1", "o2", "f"]
    S = 4
    n = int(dur*fps)+2
    W = np.zeros((n*S, len(names)), np.float32)
    W[:, 0] = 1e-3
    for v, t0, t1 in phones:
        a, b = int(t0*fps*S), max(int(t0*fps*S)+1, int(np.ceil(t1*fps*S)))
        W[a:b] = 0
        W[a:b, names.index(v)] = 1.15 if v == "rest" else 1
    k = np.exp(-.5*(np.arange(-10, 11)/(.034*fps*S))**2)
    k /= k.sum()
    W = np.stack([np.convolve(W[:, j], k, "same") for j in range(W.shape[1])], 1)
    out = []
    for i in range(n):
        w = W[min(len(W)-1, i*S)].copy()           # sampled a touch early reads as in-sync
        if energy is not None:                     # quiet audio closes the mouth, loud opens it
            e = energy[min(i, len(energy)-1)]
            w[0] += max(0, .30-e)*2.0
            up = float(np.clip((e-.30)*1.8, 0, .85))   # the moustache hides small shapes, so louder syllables open wider
            for small, big in ((2, 3), (5, 6), (7, 8)):
                w[big] += up*w[small]
                w[small] *= 1-up
            if e > .70:
                w[4] += .45*w[3]
                w[3] *= .60
        o = np.argsort(-w)[:2]
        out.append((names[o[0]], names[o[1]], float(w[o[1]]/(w[o[0]]+w[o[1]]+1e-9))))
    return out


def blink_track(n, fps, seed=0, closed=False):
    if closed:
        return np.ones(n)
    rng = np.random.default_rng(seed)
    b = np.zeros(n)
    t = rng.uniform(.8, 2.2)
    shape = [.45, 1, 1, .7, .35, .1]
    while int(t*fps)+8 < n:
        i = int(t*fps)
        b[i:i+6] = shape
        t += rng.uniform(2.2, 4.8)
    return b


def gesture_track(energy, n, fps, seed=0):
    """Per-frame (nod dy, dx, roll) and eyebrow lift from the loudness of the speech, so the body talks too."""
    rng = np.random.default_rng(seed)
    e = np.zeros(n)
    m = min(n, len(energy))
    e[:m] = np.clip(energy[:m], 0, 1.1)
    sm = lambda x, s: np.convolve(np.pad(x, 3*s, mode="edge"), np.exp(-.5*(np.arange(-3*s, 3*s+1)/s)**2)/(s*2.5066), "valid")
    fast, slow = sm(e, 3), sm(e, 14)
    talk = np.clip(slow*2, 0, 1)
    t = np.arange(n)/fps
    a, b, c = rng.uniform(0, 6.28, 3)
    dy = .034*(fast-slow)+.006*np.sin(1.1*t+a)
    dx = talk*.010*np.sin(1.7*t+b)+.004*np.sin(.6*t+c)
    roll = talk*1.3*np.sin(1.25*t+c)+.5*np.sin(.5*t+a)
    em = np.clip((fast-slow-.10)*3.2, 0, 1)
    brow = sm(np.clip(sm(em, 5)*2.2, 0, 1), 3)
    return np.stack([dy, dx, roll], 1), brow
