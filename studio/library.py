"""The picture library: photographic locations and 3D sets, each seen from several angles, ready to animate."""
import os, json, functools
import numpy as np, cv2, yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLATES = os.path.join(ROOT, "assets", "plates")
W, H = 1080, 1920


@functools.lru_cache(1)
def places():
    """{place id: {name, tags, views: [letters that exist], ...}} from library/locations.yaml and library/sets.yaml"""
    out = {}
    for f in ("locations.yaml", "sets.yaml"):
        p = os.path.join(ROOT, "library", f)
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as h:
            for k, v in (yaml.safe_load(h) or {}).items():
                v = dict(v, id=k, kind=f[:3])
                v["views"] = {a: b for a, b in (v.get("views") or {}).items() if os.path.exists(os.path.join(PLATES, f"{k}.{a}.json"))}
                if v["views"]:
                    out[k] = v
    return out


def meta(ref):
    with open(os.path.join(PLATES, ref+".json")) as f:
        return json.load(f)


def info(ref):
    """Everything known about one view, e.g. info("van_dhara.b"): place settings, then per-view overrides."""
    k, v = ref.split(".")
    p = places()[k]
    o = {**meta(ref), **{a: b for a, b in p.items() if a != "views"}}
    q = p["views"][v]
    if isinstance(q, dict):
        o.update({a: b for a, b in q.items() if a not in ("cam", "look")})
    o.update((p.get("only") or {}).get(v, {}))
    o["ref"] = ref
    return o


# ------------------------------------------------------------------ colour science
@functools.lru_cache(1)
def tone():
    """(scene-linear value for each 8-bit display value, display value for 4096 steps of log2 light)"""
    lut = np.load(os.path.join(ROOT, "assets", "tone.npy")).astype(np.float64)
    ex = -10+15*(np.arange(len(lut))+.5)/len(lut)
    lut = np.maximum.accumulate(lut+np.arange(len(lut))*1e-7)
    inv = (2.0**np.interp(np.arange(256)/255, lut, ex)).astype(np.float32)
    inv[0] = 0
    fwd = np.interp(np.linspace(-10, 5, 4096), ex, lut).astype(np.float32)
    return inv, fwd


def to_light(u8):
    return tone()[0][u8]


def to_display(e):
    f = tone()[1]
    i = (np.log2(np.maximum(e, 1e-3))+10)*(4095/15)
    return f[np.clip(i, 0, 4095).astype(np.int32)]


def relit(u8, gain):
    """Display picture after multiplying its light by 2**gain (both looked up in tables: no logarithms per pixel)."""
    inv, f = tone()
    t = _log(id(inv))
    i = (t[u8]+gain)*(4095/15)
    return np.take(f, np.clip(i, 0, 4095, out=i).astype(np.int16))


@functools.lru_cache(1)
def _log(_):
    return (np.log2(np.maximum(tone()[0], 1e-3))+10).astype(np.float32)


# ------------------------------------------------------------------ plates
def disc(r):
    y, x = np.mgrid[-r:r+1, -r:r+1]
    k = np.clip(r+.5-np.hypot(x, y), 0, 1).astype(np.float32)
    return k/k.sum()


def bokeh(im, r, calm=None):
    """Lens blur: small highlights open into soft discs; `calm` marks areas (sky) that must keep their tone."""
    s = max(1, r//5)
    q = cv2.resize(im, None, fx=1/s, fy=1/s, interpolation=cv2.INTER_AREA) if s > 1 else im
    lin = q**2.4
    hot = np.clip(q.max(2, keepdims=True)-.80, 0, 1)*4.0
    if calm is not None:
        hot = hot*(1-np.clip(cv2.resize(calm, (q.shape[1], q.shape[0]))[..., None]*1.6, 0, 1))
    lin = lin*(1+hot)
    b = cv2.filter2D(lin, -1, disc(max(1, round(r/s))), borderType=cv2.BORDER_REFLECT)
    b = np.clip(b, 0, 1.15)**(1/2.4)
    return cv2.resize(b, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_CUBIC) if s > 1 else b


def load_maps(ref):
    """(water, sky, leaf, sqrt of 1/metres), each 0..1 at a third of the picture's size"""
    b = os.path.join(PLATES, ref)
    im = cv2.imread(b+".maps.webp").astype(np.float32)/255
    h = im.shape[0]//2
    return im[:h, :, 0], im[:h, :, 1], im[:h, :, 2], im[h:].mean(2)


def layers(near):
    """Nearness for the camera, at a third of the size. Every object is smooth in itself, with a sharp outline, and keeps
    a rim of its surroundings, so its soft edge travels with it."""
    rim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    calm = cv2.bilateralFilter(near.astype(np.float32), 11, .10, 4)
    return cv2.bilateralFilter(cv2.dilate(calm, rim), 11, .12, 5)


class Plate:
    def __init__(self, ref):
        self.ref, self.info = ref, info(ref)
        b = os.path.join(PLATES, ref)
        self.pic = cv2.imread(b+".webp")
        rgb = self.pic.astype(np.float32)/255
        *m, root = load_maps(ref)
        self.h, self.w = self.pic.shape[:2]
        up = lambda q: cv2.resize(q, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        self.water, self.sky, self.leaf = (up(np.clip(q*1.04-.02, 0, 1)) for q in m)
        inv = root**2
        self.inv = up(cv2.GaussianBlur(cv2.dilate(inv, np.ones((3, 3), np.uint8)), (0, 0), 1.6))      # 1/metres
        self.near = np.clip(self.inv*2.6, 0, 1)
        self.solid = self.info.get("kind") == "set"           # 3D sets know how far every pixel is; photographs only roughly
        n = np.clip(inv*2.6, 0, 1)
        self.layers = layers(n) if self.solid else cv2.GaussianBlur(n, (0, 0), 36).astype(np.float32)
        self.lum = up(cv2.resize(rgb.mean(2), (self.w//8, self.h//8), interpolation=cv2.INTER_AREA))
        self.wet = bool(self.water.mean() > .004 and self.info.get("wet", 1))     # wet: 0 for lakes seen from a mountain
        self.green = bool(self.leaf.mean() > .03)
        self.f = self.info["f"]
        self.horizon = self.h/2+self.f*np.tan(np.radians(self.info.get("pitch", 0)))
        edge = lambda m, r: np.clip(cv2.GaussianBlur(cv2.erode(m, np.ones((r, r), np.uint8)), (0, 0), r/2), 0, 1)
        self.water_in = edge(self.water, 7) if self.wet else None
        # only open sky drifts, never the bright gaps between leaves
        open_ = np.clip((cv2.erode(cv2.GaussianBlur(self.sky, (0, 0), 4), np.ones((31, 31), np.uint8))-.72)/.2, 0, 1)
        disc = cv2.dilate(np.clip((cv2.GaussianBlur(rgb.min(2), (0, 0), 3)-.90)/.06, 0, 1), np.ones((61, 61), np.uint8))
        self.sky_in = cv2.GaussianBlur(open_*(1-disc), (0, 0), 14)*open_                      # sun and moon stay where they are
        self.airy = bool(self.sky_in.mean() > .03)
        flame = np.clip((rgb[..., 2]-.86)*9, 0, 1)*np.clip((rgb[..., 2]-rgb[..., 0]-.10)*5, 0, 1) if self.info.get("flick") else None
        self.glow = None
        if flame is not None:
            s = cv2.resize(flame, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
            g = cv2.GaussianBlur(s, (0, 0), 6)*.8+cv2.GaussianBlur(s, (0, 0), 26)*1.3
            self.glow = cv2.resize(g, (self.w, self.h))

    @functools.lru_cache(2)
    def soft(self, amount):
        """Shallow depth of field: far things melt away, things beside the subject stay readable."""
        rgb = self.pic.astype(np.float32)/255
        a, b = bokeh(rgb, int(8*amount), self.sky), bokeh(rgb, int(19*amount), self.sky)
        far = np.clip(1-self.near*1.25, 0, 1)[..., None]
        k1, k2 = np.clip(far*2, 0, 1), np.clip(far*2-1, 0, 1)
        x = np.clip((rgb*(1-k1)+a*k1)*(1-k2)+b*k2, 0, 1)*255
        return (x+np.random.default_rng(1).random(x.shape, np.float32)).astype(np.uint8)          # dithered: smooth skies never band


@functools.lru_cache(4)
def plate(ref):
    return Plate(ref)


# ------------------------------------------------------------------ light for the character
KEYS = dict(keyL=-132.0, keyR=132.0, rimL=-34.0, rimR=34.0)       # where each studio light sits, seen from the camera (0 = ahead)
SUN = [(-5, (.55, .62, .90)), (2, (1.0, .50, .22)), (10, (1.0, .66, .36)), (25, (1.0, .84, .64)), (50, (1.0, .95, .87)), (90, (1.0, .97, .93))]


def sun_colour(el):
    e = [q[0] for q in SUN]
    return np.array([np.interp(el, e, [q[1][i] for q in SUN]) for i in range(3)])


def light_for(ref):
    """RGB strength of the five studio lights (keyL, keyR, fill, rimL, rimR) so the figure belongs in this view."""
    o = info(ref)
    if "lights" in o:                                              # 3D sets and special moods say it directly
        L = o["lights"]
        return np.array([L.get(k, (0, 0, 0)) for k in ("keyL", "keyR", "fill", "rimL", "rimR")], np.float32)
    q = o["light"]
    tags = o.get("tags", [])
    night = bool({"night", "stars", "moon"} & set(tags))
    sky, gnd = np.maximum(q["sky"][::-1], 1e-4), np.maximum(q["ground"][::-1], 1e-4)       # BGR -> RGB
    lum = lambda c: float(np.dot(c, (.2126, .7152, .0722)))
    amb = .62*sky/lum(sky)+.38*gnd/lum(gnd)
    amb = 1+(amb-1)*.40                                              # eyes adapt: never a full colour cast
    level = float(np.clip((lum(sky)*.6+lum(gnd)*.8)/.22, .35, 1.25))
    S = q["sun"]**2*(0 if {"mist", "cloudy"} & set(tags) else 1)*o.get("sunny", 1.0)
    el, az = max(q["sun_el"], 0), q["sun_az"]
    if night:                                                      # an oil lamp on the face, moonlight behind
        moon, lamp_ = np.array((.50, .66, 1.0)), np.array((1.0, .74, .47))
        side = 1 if az > 0 else -1
        L = dict(fill=np.array((.86, .86, 1.0))*.86, keyL=lamp_*(1.25 if side > 0 else .35), keyR=lamp_*(1.25 if side < 0 else .35),
                 rimL=moon*(1.1 if side < 0 else .5), rimR=moon*(1.1 if side > 0 else .5))
        return np.array([L[k] for k in ("keyL", "keyR", "fill", "rimL", "rimR")], np.float32)*o.get("expose", 1.0)
    col = sun_colour(el)
    out = {"fill": amb*level*(1.45-.35*S)}
    for k, a in KEYS.items():
        c = max(0.0, np.cos(np.radians((az-a+180) % 360-180)))**1.3
        base = .34 if k.startswith("key") else .26
        gain = 1.75 if k.startswith("key") else 1.55
        out[k] = amb*level*base+col*S*gain*level*c*(1-.35*(el > 60))
    return np.array([out[k] for k in ("keyL", "keyR", "fill", "rimL", "rimR")], np.float32)*o.get("expose", 1.0)
