"""Plays the pre-rendered 3D character: any head pose x any mouth shape x blink, at any fps."""
import os, json, functools
import numpy as np, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOOP = 5.6                       # seconds for one idle/gesture loop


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


def morph(a, b, f, t, crisp=0.0):
    """Motion-compensated in-between. Averaging two renders softens beard hair, so `crisp`
    restores detail in proportion to the mix; otherwise the texture would pulse between poses."""
    h, w = a.shape[:2]
    X, Y = grid(h, w)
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

    @functools.lru_cache(160)
    def _u8(self, i, tag):                      # kept as bytes: many workers share one machine
        a = load_rgba(os.path.join(self.d, f"p{i:02d}{'_'+tag if tag else ''}.webp"))
        return (a*255+.5).astype(np.uint8)

    def img(self, i, tag=""):
        return self._u8(i, tag).astype(np.float32)/255

    @functools.lru_cache(64)
    def box(self, i):
        return self._json(f"p{i:02d}")

    def _json(self, name):
        with open(os.path.join(self.d, name+".json")) as f:
            return json.load(f)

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

    def face(self, i, m1, m2, k, blink):
        out = self.img(i).copy()
        if m1 not in self.meta["mouths"]:
            m1 = "rest"
        if m2 not in self.meta["mouths"]:
            m2 = "rest"
        if not (m1 == m2 == "rest"):
            a, b = self._crop(i, m1, "mouth"), self._crop(i, m2, "mouth")
            c = a if m1 == m2 or k < .04 else (b if k > .96 else morph(a, b, flow(a, b), k))
            self._paste(out, c, self.box(i)["mouth"])
        if blink > .02:
            a = self._crop(i, "rest", "eyes")
            h, c = self.img(i, "half"), self.img(i, "closed")
            e = a*(1-blink*2)+h*blink*2 if blink < .5 else h*(2-blink*2)+c*(blink*2-1)
            self._paste(out, e, self.box(i)["eyes"])
        return out

    @staticmethod
    def _paste(out, c, box):
        x0, y0, x1, y1 = box
        m = feather(y1-y0, x1-x0)
        out[y0:y1, x0:x1] = out[y0:y1, x0:x1]*(1-m)+c*m

    def frame(self, t, mouth=("rest", "rest", 0.0), blink=0.0):
        """Premultiplied RGBA float frame at time t (seconds)."""
        p = (t/LOOP % 1)*self.n
        i, f = int(p) % self.n, p-int(p)
        a = self.face(i, *mouth, blink)
        if f < .01:
            return a
        return morph(a, self.face((i+1) % self.n, *mouth, blink), self.pose_flow(i), f, crisp=.29)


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
            if e > .75:
                w[4] += .30*(w[3]+w[2])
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
