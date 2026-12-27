"""Shot compositor: living backgrounds, a re-lit 3D Baba, supporting cast, atmosphere and lens -> finished frames."""
import os, functools
import numpy as np, cv2
from . import actor, fx, library
from .library import plate, light_for

cv2.setNumThreads(1)
ROOT = actor.ROOT
W, H, FPS = 1080, 1920, 24

# camera moves: (zoom0, x0, y0) -> (zoom1, x1, y1); x,y in px at the reference plane
MOVES = {
    "push": ((1.0, 0, 0), (1.13, 0, -10)), "pull": ((1.13, 0, -10), (1.0, 0, 0)),
    "left": ((1.06, 42, 0), (1.06, -42, 0)), "right": ((1.06, -42, 0), (1.06, 42, 0)),
    "up": ((1.07, 0, 42), (1.07, 0, -34)), "down": ((1.07, 0, -42), (1.07, 0, 34)),
    "still": ((1.02, 0, 0), (1.045, 0, 0)), "orbit": ((1.03, -46, 6), (1.10, 40, -8)),
}
# how each performance is framed. close: (centre x, chin-to-crown centre y, height on screen, background zoom, lens blur)
CLOSE = {
    "front": (548, 1600, 1.30, 1.0), "left": (585, 1600, 1.34, 1.0), "right": (500, 1600, 1.34, 1.0),
    "low": (530, 1730, 1.22, .9), "profile": (560, 1590, 1.34, 1.0),
    "bless": (575, 1430, 1.14, .75), "teach": (585, 1430, 1.16, .75), "namaste": (540, 1430, 1.14, .75),
}
DROP = {"low": 165}                                               # pixels by which a take reaches below the frame (default 6)
FULL = {   # default distance from the camera in metres
    "sit": 2.32, "sit_bless": 2.32, "sit_left": 2.36, "sit_right": 2.36, "sit_back": 2.4,
    "stand": 2.8, "stand_side": 3.0, "stand_back": 3.0, "stand_bless": 2.8,
}
TAKES = {**CLOSE, **FULL}
SPEAKING = ("front", "left", "right", "low", "profile", "bless", "teach", "namaste", "sit", "sit_bless", "stand", "stand_bless")
VIEW = .93                                            # the plate is larger than the frame; this much of it is shown at zoom 1


def ease(q):
    q = np.clip(q, 0, 1)
    return q*q*(3-2*q)


class Cam:
    def __init__(self, move, q, t=0.0, seed=0):
        a, b = MOVES[move]
        e = .75*q+.25*ease(q)
        self.z, self.x, self.y = [u+(v-u)*e for u, v in zip(a, b)]
        self.x += 3.2*np.sin(.71*t+seed)+1.7*np.sin(1.37*t+seed*2)         # the operator breathes
        self.y += 2.6*np.sin(.57*t+seed*3)+1.4*np.sin(1.19*t+seed)

    def at(self, near):
        """Scale and offset of a plane; near = 0 (horizon) .. 1 (beside the lens)."""
        return 1+(self.z-1)*(.45+.9*near), self.x*(.30+1.2*near), self.y*(.30+1.2*near)


@functools.lru_cache(4)
def take(name):
    return actor.Take(name)


@functools.lru_cache(24)
def sprite(name):
    a = actor.load_rgba(os.path.join(ROOT, "assets", "cast", name+".webp"))
    return a


@functools.lru_cache(1)
def cast_info():
    import json
    p = os.path.join(ROOT, "assets", "cast", "cast.json")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------ background
@functools.lru_cache(1)
def ripples(n=512):
    """Tileable water normals (x, y) plus a foam texture."""
    r = np.random.default_rng(2)
    f = np.fft.fftfreq(n)*n
    kx, ky = np.meshgrid(f, f)
    k = np.hypot(kx, ky)
    k[0, 0] = 1
    spec = (k**-1.7)*np.exp(-(k/70)**2)*(k > 2.5)*(1+1.8*np.abs(ky)/k)
    h = np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n)))*spec).real
    gx, gy = np.roll(h, -1, 1)-np.roll(h, 1, 1), np.roll(h, -1, 0)-np.roll(h, 1, 0)
    q = np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n)))*(k**-1.1)*np.exp(-(k/90)**2)*(k > 5)).real
    return np.stack([gx/gx.std(), gy/gy.std(), q/q.std()], -1).astype(np.float32)


def tile(tex, u, v):
    n = tex.shape[0]
    return cv2.remap(tex, np.mod(u, 1).astype(np.float32)*(n-1), np.mod(v, 1).astype(np.float32)*(n-1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


@functools.lru_cache(1)
def sway_phase():
    r = np.random.default_rng(7)
    return [cv2.resize(cv2.resize(r.random((k, max(2, k*W//H))).astype(np.float32), (W//4, H//4), interpolation=cv2.INTER_CUBIC), (W//4, H//4))*6.28 for k in (5, 11, 19)]


def layout(P, zoom=1.0, horizon=None):
    """Scale and centre row that map the frame onto the plate; optionally slide it so the horizon sits at a given height."""
    sc = P.w/W*VIEW/zoom
    cy = P.h/2
    if horizon is not None:
        cy = P.horizon-(horizon*H-H/2)*sc
    m = H/2*sc+34
    return sc, float(np.clip(cy, m, P.h-m)) if P.h > 2*m else P.h/2


def depth_seen(P, cam, sc, cy, gentle=False, q=3, steps=12):
    """How near the thing is that each pixel shows (0 horizon .. 1 beside the lens) once the camera has moved.
    Near things move more than far ones. In a 3D set every line of sight is followed from the lens outwards until it
    meets something, so things keep their shape while they pass in front of each other; where a near thing has moved
    away, the background beside it is mirrored into the gap. Photographs move as one gently curved surface: their estimated
    depth misses thin things such as twigs, which would tear. So do blurred backgrounds, where a sharp edge would show."""
    gentle = gentle or P.solid is None
    near = P.gentle if gentle else P.solid
    x, y = actor.grid(H//q, W//q)
    x, y = (x+.5)*q-.5-W/2, (y+.5)*q-.5-H/2
    z = near.shape[1]/P.w
    up = lambda n: cv2.resize(n.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)

    def at(n):
        s, k = 1+(cam.z-1)*(.45+.9*n), .30+1.2*n
        mx, my = ((x/s-cam.x*k)*sc+P.w/2+.5)*z-.5, ((y/s-cam.y*k)*sc+cy+.5)*z-.5
        return cv2.remap(near, mx.astype(np.float32), my.astype(np.float32),
                         cv2.INTER_LINEAR if gentle else cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    if gentle:
        return up(at(at(np.float32(near.mean()))))
    step = max(float(near.max()), .08)/steps
    lo, found = np.zeros(x.shape, np.float32), np.zeros(x.shape, bool)
    for i in range(steps, 0, -1):                                    # the first layer from the lens that has something in it
        n = np.float32(i*step)
        new = ~found & (at(n) >= n)
        lo[new] = n
        found |= new
    hi = lo+np.float32(step)
    for _ in range(3):                                               # ... and then exactly where
        mid = (lo+hi)/2
        ok = at(mid) >= mid
        lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
    r, far = at(lo), at(hi)
    m = 2*hi-far
    return up(np.where(r-lo <= .5*step, r, np.where(at(m) <= far+step, m, hi)))       # mirror only what is background too


def background(P, cam, t, zoom=1.0, flip=False, soft=0.0, horizon=None, wind=1.0):
    """The living plate for one frame -> (picture, sky mask, leaf mask). Motion fields are smooth, so they are solved
    at a half or a quarter of the size and enlarged."""
    bg = P.soft(soft) if soft else P.pic
    X, Y = actor.grid(H, W)
    sc, cy = layout(P, zoom, horizon)
    near = depth_seen(P, cam, sc, cy, soft > 0)
    s = 1+(cam.z-1)*(.45+.9*near)
    k = .30+1.2*near
    mx = (((X-W/2)/s-cam.x*k)*sc+P.w/2).astype(np.float32)
    my = (((Y-H/2)/s-cam.y*k)*sc+cy).astype(np.float32)
    if flip:
        mx = P.w-1-mx
    up = lambda q: cv2.resize(q.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)

    def look(c):
        a, b = mx[c//2::c, c//2::c].copy(), my[c//2::c, c//2::c].copy()
        return a, b, lambda q: cv2.remap(q, a, b, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    sky = leaf = lit = None
    x4, y4, at4 = look(4)
    if "birds" in P.info.get("fx", []):
        sky = up(at4(P.sky))
    if P.green:
        lm = at4(P.leaf)
        leaf = up(lm)
        if wind:                                          # leaves and grass stir
            a, b, c = sway_phase()
            gust = .65+.35*np.sin(.47*t+a*.5)
            amp = lm*lm*wind*(.45+1.5*at4(P.near))*gust
            mx += up(amp*(np.sin(1.35*t+a)+.5*np.sin(2.7*t+b)+.16*np.sin(5.3*t+c)))
            my += up(amp*.40*(np.sin(1.7*t+b)+.3*np.sin(4.3*t+c)))
    kind, ang, speed = P.info.get("flow") or [None, 0, 0]
    if P.wet:
        c = 4 if soft else 2
        xs, ys, at = look(c)
        wm = at(P.water)
        rows = np.where(wm.max(1) > .01)[0]
        if len(rows):
            r0, r1 = rows[0], rows[-1]+1
            xs, ys, wm = xs[r0:r1], ys[r0:r1], wm[r0:r1]
            at = lambda q: cv2.remap(q, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            dist = 1/np.maximum(at(P.inv), .012)
            wx = (xs-P.w/2)/P.f*dist
            tex = ripples()
            nr = np.clip(4.5/dist, .06, 1)
            gentle = 1.0 if kind in (None, "still") else .35
            n1 = tile(tex, wx/2.6, dist/2.6+t*.10)
            n2 = tile(tex, wx/1.4+.3+t*.02, dist/1.4+t*.17)
            nx, ny = n1[..., 0]*.6+n2[..., 0]*.5, n1[..., 1]*.6+n2[..., 1]*.5
            ddx, ddy = nx*3.2*nr*wm*gentle, ny*4.6*nr*wm*gentle
            shade = ny*.045*wm*gentle
            spark = np.clip(n1[..., 1]*n2[..., 0]-1.4, 0, 2)*wm*.42*np.clip(at(P.lum)*1.6-.45, 0, 1)*(1-.85*min(1, soft))
            if kind == "sea":                             # swell rolling in
                ph = dist*.55+.8*np.sin(wx*.16+.3)+.4*np.sin(wx*.43+t*.2)+t*1.05
                fade = np.clip((dist-5)/5, 0, 1)*np.exp(-dist/90)
                ddy = ddy+np.sin(ph)*9*nr*fade*wm
                shade = shade+np.sin(ph)*.10*fade*wm
            a, b = r0*c, min(H, r1*c)
            band = lambda q: cv2.resize(q.astype(np.float32), (W, b-a), interpolation=cv2.INTER_LINEAR)
            mx[a:b] += band(ddx)
            my[a:b] += band(ddy)
            lit = a, b, band(shade), band(spark)
    im = cv2.remap(bg, mx, my, cv2.INTER_LINEAR if soft else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    im = np.multiply(im, np.float32(1/255), dtype=np.float32)

    def stream(im, home, mask, vx, vy, T):
        """Carry the picture's own texture along a flow, endlessly: two copies take turns while the other resets.
        Only texture from inside `home` (the open sky, the water) travels, so nothing beside it is smeared."""
        rows = np.where(mask.max(1) > .02)[0]
        if not len(rows):
            return im
        a, b = rows[0]*4, min(H, rows[-1]*4+4)
        cut = slice(rows[0], rows[-1]+1)
        band = lambda q: cv2.resize(q[cut].astype(np.float32), (W, b-a), interpolation=cv2.INTER_LINEAR)
        m, fx_, fy_ = np.clip(band(mask)*1.4, 0, 1), band(vx), band(vy)
        still = im[a:b].copy()
        for ph in (0.0, .5):
            p = (t/T+ph) % 1
            o = np.float32((p-.5)*T)
            ok = cv2.remap(home, x4[cut]-vx[cut]*o, y4[cut]-vy[cut]*o, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            ok = cv2.resize(np.clip(ok*1.6-.3, 0, 1).astype(np.float32), (W, b-a), interpolation=cv2.INTER_LINEAR)
            ok *= m*np.float32(1-abs(2*p-1))                                                       # the two turns sum to one
            e = np.multiply(cv2.remap(bg, mx[a:b]-fx_*o, my[a:b]-fy_*o, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT), np.float32(1/255), dtype=np.float32)
            e -= still
            e *= ok[..., None]
            im[a:b] += e
        return im
    drift = P.info.get("clouds", 0 if {"night", "stars"} & set(P.info.get("tags", [])) else 1)      # stars do not drift
    if P.airy and drift:
        m = at4(P.sky_in)
        im = stream(im, P.sky_in, m, m*8.0*drift, m*0, 11.0)
    if P.wet and kind == "run":
        m = at4(P.water_in)
        v = speed*np.clip(at4(P.near)*1.3+.12, 0, 1)*m
        r = np.radians(ang if not flip else 180-ang)
        im = stream(im, P.water_in, m, v*np.float32(np.cos(r)), v*np.float32(np.sin(r)), 1.5)
    if lit is not None:
        a, b, shade, spark = lit
        q = im[a:b]
        q *= (1+shade)[..., None]
        q += spark[..., None]*(q*1.3+.10)
    f = P.info.get("flick", 0)
    if f and P.glow is not None:
        n = .55+.25*np.sin(t*9.1)+.18*np.sin(t*15.7+1)+.12*np.sin(t*23.3+X[0:1, ::4]*.01)
        im += (up(at4(P.glow)*n[:, :x4.shape[1]])*f)[..., None]*np.array((.06, .30, .62), np.float32)
    return im, sky, leaf


# ------------------------------------------------------------------ people
def relight(rgba, F, L):
    """rgba: premultiplied RGBA as rendered; F: light shares; L: (5, 3) strengths. Works in linear light."""
    h, w = rgba.shape[:2]
    a = rgba[..., 3:]
    ys, xs = np.where(a[::4, ::4, 0] > .01)
    if not len(ys):
        return rgba
    y0, y1, x0, x1 = max(0, ys.min()*4-4), min(h, ys.max()*4+8), max(0, xs.min()*4-4), min(w, xs.max()*4+8)
    q, a = rgba[y0:y1, x0:x1], a[y0:y1, x0:x1]
    c = cv2.convertScaleAbs(q[..., :3]/np.maximum(a, 1e-3), alpha=255)       # clipped 8-bit display values
    gain = np.tensordot(F, L, axes=(2, 0)).astype(np.float32)             # (h/2, w/2, 3)
    g = np.log2(np.maximum(gain, 1e-3))
    g = cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR)[y0:y1, x0:x1]
    e = library.relit(c, g)
    m = cv2.transform(e, np.full((1, 3), 1/3, np.float32))[..., None]
    out = np.zeros_like(rgba)
    out[y0:y1, x0:x1, :3] = (m+(e-m)*.90)*a
    out[y0:y1, x0:x1, 3:] = a
    return out


def warp(spr, M):
    """Affine placement of a premultiplied picture into the frame -> (patch, x, y) or None."""
    h, w = spr.shape[:2]
    c = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], float) @ M.T
    a, b = max(0, int(np.floor(c[:, 0].min()))), max(0, int(np.floor(c[:, 1].min())))
    d, e = min(W, int(np.ceil(c[:, 0].max()))), min(H, int(np.ceil(c[:, 1].max())))
    if a >= d or b >= e:
        return None
    k = np.hypot(M[0, 0], M[1, 0])
    N = M.copy()
    if k < .55:                                                     # shrink cleanly
        q = .5 if k > .28 else .25
        spr = cv2.resize(spr, None, fx=q, fy=q, interpolation=cv2.INTER_AREA)
        N[:, :2] /= q
    N[0, 2] -= a
    N[1, 2] -= b
    r = cv2.warpAffine(spr, N.astype(np.float32), (d-a, e-b), flags=cv2.INTER_CUBIC if k > .9 else cv2.INTER_LINEAR, borderValue=0)
    return np.clip(r, 0, 1), a, b


def over(img, patch, wrap=None, gain=1.0):
    """Composite; `wrap` (a blurred background) spills light around the edges like a real lens."""
    if patch is None:
        return img
    r, a, b = patch
    h, w = r.shape[:2]
    al = r[..., 3:]
    c = r[..., :3]
    if wrap is not None:
        core = cv2.GaussianBlur(cv2.resize(al[..., 0], None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), (0, 0), 3.2)
        edge = np.clip(1-cv2.resize(core, (w, h)), 0, 1)[..., None]*al
        c = c+wrap[b:b+h, a:a+w]*edge*.42*(1-c)
    img[b:b+h, a:a+w] = img[b:b+h, a:a+w]*(1-al)+c*gain
    return img


def ground_shadow(img, alpha, M, foot, L, strength):
    """Soft contact shade under the figure plus, in sunshine, the shadow of his outline thrown along the ground."""
    h, w = alpha.shape
    q = .25
    s = cv2.resize(alpha, None, fx=q, fy=q, interpolation=cv2.INTER_AREA)
    k = np.hypot(M[0, 0], M[1, 0])
    lay = np.zeros((H//4, W//4), np.float32)
    fx_, fy_ = foot
    Y = (M @ [fx_, fy_, 1])[1]

    def put(sq, shear, blur, amt, lay):
        # keep x, squash height about the ground line (negative = towards the viewer)
        A = np.array([[M[0, 0], M[0, 0]*shear, M[0, 2]-M[0, 0]*shear*fy_], [0, M[1, 1]*sq, Y-M[1, 1]*sq*fy_]])
        A = A/4
        A[:, :2] /= q
        r = cv2.warpAffine(s, A.astype(np.float32), (W//4, H//4), flags=cv2.INTER_LINEAR)
        return np.maximum(lay, cv2.GaussianBlur(r, (0, 0), blur)*amt)
    lay = put(.075, 0, max(1.2, 6*k), .62*strength, lay)
    lay = put(.03, 0, max(.8, 2.2*k), .80*strength, lay)
    front = L[3:].mean()/(L.mean()+1e-6)                              # strong back light: the shadow falls towards us
    side = float((L[1]+L[4]-L[0]-L[3]).mean()/(L.mean()+1e-6))
    if front > 1.05:
        lay = put(-.30, .55*np.clip(side, -1.4, 1.4), max(1.5, 7*k), .46*strength*min(1, (front-1)*2.2), lay)
    elif abs(side) > .35:
        lay = put(.16, -.95*np.clip(side, -1.4, 1.4), max(1.5, 8*k), .40*strength, lay)
    m = cv2.resize(lay, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    return img*(1-m*np.array((.86, .93, 1.0), np.float32))


@functools.lru_cache(1)
def blades():
    r = np.random.default_rng(11)
    n = r.random(W+400).astype(np.float32)**1.6
    return np.convolve(n, (.2, .6, .2), "same")*np.convolve(r.random(W+400), np.ones(40)/40, "same")*2


def tuck(img, ground, patch, leaf, ppm, T, reach=.17):
    """Grass in front of whatever sits or stands in it: blades of the real background overlap the lower edge."""
    if patch is None or leaf is None:
        return img
    r, a, b = patch
    al = r[..., 3] > .5
    h, w = al.shape
    has = al.any(0)
    if not has.any():
        return img
    low = h-1-np.argmax(al[::-1], 0)+b                             # bottom edge of the figure in every column
    has &= low > low[has].max()-reach*ppm                         # only where it really touches the ground
    x = np.arange(a, a+w)
    green = leaf[np.clip(low+6, 0, H-1), x]
    tall = blades()[(x+int(2.5*np.sin(T*1.3)))+200]*ppm*.15*np.clip(green*1.5-.35, 0, 1)*has
    if tall.max() < 2:
        return img
    y0, y1 = int(max(0, low[has].min()-tall.max()-3)), int(min(H, low[has].max()+4))
    Y = np.arange(y0, y1, dtype=np.float32)[:, None]
    m = np.clip((Y-(low-tall))/2.2, 0, 1)*(Y <= low+3)*(tall > 1)
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), .6)[..., None]
    img[y0:y1, a:a+w] = img[y0:y1, a:a+w]*(1-m)+ground[y0:y1, a:a+w]*m
    return img


def project(P, dist, x, zoom, horizon):
    """Where a point on the ground lands in the frame, and pixels per metre there."""
    sc, cy = layout(P, zoom, horizon)
    f = P.f/sc
    pitch = np.radians(P.info.get("pitch", 0))
    y = P.h/2+P.f*np.tan(np.arctan(P.info.get("eye", 1.6)/dist)+pitch)
    return W/2+x*f/dist, (y-cy)/sc+H/2, f/dist


def place(M, cam, near):
    """Apply the camera move of a depth plane to an affine placement."""
    s, ox, oy = cam.at(near)
    A = np.array([[s, 0, W/2*(1-s)+ox], [0, s, H/2*(1-s)+oy], [0, 0, 1]])
    return (A @ np.vstack([M, [0, 0, 1]]))[:2]


def draw_baba(img, P, cam, shot, t, T, wrap, zoom, horizon, leaf=None):
    nm = shot["take"]
    tk = take(nm)
    i = int(t*FPS)
    pick = lambda k, d: shot[k][min(i, len(shot[k])-1)] if shot.get(k) else d
    m = pick("mouths", ("rest", "smile", .30))
    rgba = tk.frame(T, m, float(pick("blinks", 0)), float(pick("brows", 0)), pick("nods", None))
    L = light_for(P.ref)*shot.get("expose", 1.0)
    rgba = relight(rgba, tk.light_at(T), L)
    fl = P.info.get("flick", 0)
    if fl:                                                            # firelight plays on him too
        rgba[..., :3] *= 1+.05*fl*(np.sin(T*9.1)+.7*np.sin(T*15.7+1))
    spr = np.dstack([rgba[..., 2], rgba[..., 1], rgba[..., 0], rgba[..., 3]])
    mirror = shot.get("flip", False)
    if nm in CLOSE:
        cx, hh, _, _ = CLOSE[nm]
        size = shot.get("size", .88 if shot.get("opening") else 1+.045*np.sin(shot["seed"]*2.4))      # the title needs room above him
        k = hh*size/tk.h
        x, y = shot.get("x", cx), H+shot.get("y", DROP.get(nm, 6))
        M = np.array([[k, 0, x-tk.w*k/2], [0, k, y-tk.h*k]])
        near = .62
    else:
        d = shot.get("dist", FULL[nm])
        gx, gy, ppm = project(P, d, shot.get("side", 0.0), zoom, horizon)
        k = ppm/tk.meta["px_per_m"]*shot.get("size", 1.0)
        fx_, fy_ = tk.meta["foot"]
        seat = shot.get("seat", "takht") if tk.meta.get("seats") else None
        sh = tk.meta["seats"].get(seat, 0) if seat else 0
        fg = fy_+sh*tk.meta["px_per_m"]*np.cos(np.radians(tk.meta["tilt"]))
        M = np.array([[k, 0, gx-fx_*k], [0, k, gy-fg*k]])
        near = float(np.clip(2.6/d, 0, 1))
    if mirror:
        M = M @ np.array([[-1, 0, tk.w], [0, 1, 0], [0, 0, 1.0]])
    M = place(M, cam, near)
    if nm in FULL:
        al = rgba[..., 3]
        if seat:
            sp = tk.seat(seat)
            sp = relight(sp, tk.lights(0, seat), L)[..., [2, 1, 0, 3]]
            al = np.maximum(al, sp[..., 3])
            img = ground_shadow(img, al, M, (fx_, fg), L, .95)
            if seat == "takht" and tk.meta.get("legs"):               # the dark space under the bed
                q = (np.c_[np.array(tk.meta["legs"]), np.ones(4)] @ M.T)/4
                lay = np.zeros((H//4, W//4), np.float32)
                cv2.fillConvexPoly(lay, np.round(q).astype(np.int32), 1.0)
                lay = cv2.resize(cv2.GaussianBlur(lay, (0, 0), max(1.5, 9*k)), (W, H))[..., None]
                img = img*(1-.66*lay)
            base, pt = img.copy() if leaf is not None and seat == "mat" else None, warp(sp, M)
            img = over(img, pt, wrap)
            if base is not None:
                img = tuck(img, base, pt, leaf, ppm*shot.get("size", 1.0), T, 1.4)
        else:
            img = ground_shadow(img, al, M, (fx_, fg), L, .9)
            if leaf is not None:
                base, pt = img.copy(), warp(spr, M)
                return tuck(over(img, pt, wrap), base, pt, leaf, ppm, T)
    if shot.get("halo") and "mouth" in tk.box(0):
        x0, y0, x1, y1 = tk.box(0)["mouth"]
        c = M @ [(x0+x1)/2, y0-.35*(y1-y0), 1]
        r = int((x1-x0)*np.hypot(M[0, 0], M[1, 0])*1.45)
        hl = cv2.resize(fx.halo(T), (2*r, 2*r))
        X, Y = int(c[0])-r, int(c[1])-r
        a, b, d_, e = max(0, X), max(0, Y), min(W, X+2*r), min(H, Y+2*r)
        if a < d_ and b < e:
            g = hl[b-Y:e-Y, a-X:d_-X, None]*np.array((.16, .52, .95), np.float32)*float(shot["halo"])*.6
            img[b:e, a:d_] = 1-(1-np.clip(img[b:e, a:d_], 0, 1))*(1-np.clip(g, 0, 1))
    return over(img, warp(spr, M), wrap)


def draw_cast(img, P, cam, q, t, T, dur, wrap, zoom, horizon, leaf=None):
    """One supporting figure or prop: {name, dist, side, to, delay, time, flip}."""
    c = cast_info()[q["name"]]
    u = np.clip((t-q.get("delay", 0))/max(.1, q.get("time", dur)-q.get("delay", 0)), 0, 1)
    s0 = q.get("side", 0.0)
    x = s0+(q.get("to", s0)-s0)*(ease(u) if q.get("ease", True) else u)
    d0 = q.get("dist", c.get("dist", 3.4))
    d = d0+(q.get("to_dist", d0)-d0)*u
    gx, gy, ppm = project(P, d, x, zoom, horizon)
    ppm *= c.get("scale", 1.0)*q.get("size", 1.0)
    k = ppm/c["px_per_m"]
    fx_, fy_ = c["foot"]
    M = np.array([[k, 0, gx-fx_*k], [0, k, gy-fy_*k]])
    if not c.get("still"):                                            # people shift their weight
        r = .0045*np.sin(.9*T+x*3)
        M = M @ np.array([[1, -r, r*fy_], [0, 1+.0016*np.sin(1.6*T+x), -.0016*np.sin(1.6*T+x)*fy_], [0, 0, 1]])
    if "to" in q and u < 1 and not c.get("still"):
        M[1, 2] -= abs(np.sin(T*5.2))*.018*ppm
    if q.get("flip"):
        M = M @ np.array([[-1, 0, 2*fx_], [0, 1, 0], [0, 0, 1.0]])
    M = place(M, cam, float(np.clip(2.6/d, 0, 1)))
    L = light_for(P.ref)*q.get("expose", 1.0)
    if q.get("flip"):
        L = L[[1, 0, 2, 4, 3]]
    lit = relit_sprite(q["name"], tuple(np.round(L.ravel(), 3)))
    img = ground_shadow(img, lit[..., 3], M, (fx_, fy_), L, .85)
    base, pt = img.copy() if leaf is not None and not c.get("still") else None, warp(lit, M)
    img = over(img, pt, wrap)
    if base is not None:
        img = tuck(img, base, pt, leaf, ppm, T)
    if c.get("smoke"):
        x, y = (M @ [*c["smoke"], 1])
        img = plume(img, x, y, ppm, T, d0 != q.get("to_dist", d0), L)
    return img


def plume(img, X, Y, ppm, T, moving, L):
    """Coal smoke rolling out of the chimney: puffs that swell, tumble and tear apart in the wind."""
    h, w = H//3, W//3
    lay, tone = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    up, drift = (5.2, 4.2) if moving else (4.6, 2.4)
    R = np.random.default_rng(3).random((150, 7))
    for p in R:
        life = 3.4+p[0]*2.4
        q = ((T+p[1]*life)/life) % 1
        a, b = p[3]*6.283, p[6]*6.283
        r = (.13+.62*q**.8*(.45+1.0*p[4]))*ppm/3
        x = (X+(drift*q**1.5+.9*q*(p[2]-.5)*2+.30*q*np.sin(1.6*T+a)+.16*np.sin(2.3*T+b)*min(1, q*5))*ppm)/3
        y = (Y-(up*q**.66+.55*q*np.sin(1.1*T+b)+.35*q*(p[5]-.5))*ppm)/3
        g = fx.dot(max(1, round(r*2)/2), 2.6)
        gh, gw = g.shape
        a0, b0 = int(x)-gw//2, int(y)-gh//2
        c0, d0, c1, d1 = max(0, a0), max(0, b0), min(w, a0+gw), min(h, b0+gh)
        if c0 < c1 and d0 < d1:
            k = g[d0-b0:d1-b0, c0-a0:c1-a0]*(1-q)**1.25*(.34 if moving else .26)
            lit = np.linspace(1.18, .72, gh, dtype=np.float32)[d0-b0:d1-b0, None]          # each puff is lit from above
            lay[d0:d1, c0:c1] += k*(1-lay[d0:d1, c0:c1])
            tone[d0:d1, c0:c1] = tone[d0:d1, c0:c1]*(1-k)+k*lit*(.62+.38*p[5])
    n = fx.cloud(4)
    o = int(T*22) % n.shape[1]
    n = cv2.resize(np.roll(n, (-o, int(T*34) % n.shape[0]), (1, 0))[:, :540], (w, h))
    t = tone/np.maximum(lay, 1e-3)*(.72+.55*n)
    m = np.clip(lay*1.25-.42*np.clip(1-1.7*n, 0, 1)*(1-lay), 0, .88)
    m, t = cv2.resize(cv2.GaussianBlur(m, (0, 0), 1.0), (W, H))[..., None], cv2.resize(t, (W, H))[..., None]
    lum = float(np.clip(L.mean()*.80, .25, .85))
    return img+(np.array((.80, .80, .82), np.float32)*lum*t-img)*m


@functools.lru_cache(12)
def relit_sprite(name, L):
    from PIL import Image
    sp = sprite(name)
    p = os.path.join(ROOT, "assets", "cast", name+"_light.webp")
    a = (np.asarray(Image.open(p).convert("RGB")).astype(np.float32)/255)**2
    h = a.shape[0]//2
    F = np.dstack([a[:h, :, 0], a[:h, :, 1], a[h:, :, 1], a[:h, :, 2], a[h:, :, 0]])
    F /= np.maximum(F.sum(-1, keepdims=True), 1e-3)
    return relight(sp, F, np.array(L, np.float32).reshape(5, 3))[..., [2, 1, 0, 3]]


# ------------------------------------------------------------------ lens and grade
@functools.lru_cache(2)
def vignette():
    y, x = np.mgrid[-1:1:H*1j, -1:1:W*1j].astype(np.float32)
    v = 1-.34*np.clip((x*x*.55+y*y*.75)-.25, 0, 1)
    bot = 1-.20*np.clip((y-.18)/.30, 0, 1)*np.clip((1.02-y)/.35, 0, 1)      # calmer behind captions
    return (v*bot)[..., None].astype(np.float32)


GRADES = {   # (lift BGR, gain BGR, saturation)
    "natural": ((0, 0, 0), (1, 1, 1), 1.04), "warm": ((.004, .002, 0), (.90, .985, 1.05), 1.06),
    "night": ((.016, .007, .002), (1.05, .95, .90), .95), "memory": ((.012, .016, .022), (.88, .97, 1.03), .70),
}


@functools.lru_cache(8)
def lens(look):
    return (vignette()*np.array(GRADES[look][1], np.float32)).astype(np.float32)


def grade(img, look="natural"):
    s = cv2.resize(img, (W//4, H//4), interpolation=cv2.INTER_AREA)
    b = cv2.GaussianBlur(np.clip(s-.74, 0, .3), (0, 0), 9)+.4*cv2.GaussianBlur(np.clip(s-.84, 0, .3), (0, 0), 28)
    lift, _, sat = GRADES[look]
    img = cv2.multiply(cv2.scaleAdd(cv2.resize(b, (W, H)), .34, img.astype(np.float32)), lens(look))
    if any(lift):
        img += np.array(lift, np.float32)
    np.clip(img, 0, 1, out=img)
    c = img-.5                                                      # gentle contrast, strongest in the mid-tones
    k = np.abs(c)
    k *= -2
    k += 1
    k *= c
    img += k*.126
    g = cv2.transform(img, np.full((1, 3), 1/3, np.float32))
    img *= sat
    img += (g*(1-sat))[..., None]
    return img


def blend_text(img, strip, y, alpha=1.0, scale=1.0):
    h, w = strip.shape[:2]
    if abs(scale-1) > .003:
        M = np.array([[scale, 0, w/2*(1-scale)], [0, scale, h/2*(1-scale)]], np.float32)
        strip = cv2.warpAffine(strip, M, (w, h), flags=cv2.INTER_LINEAR)
    y = int(y)
    a, b = max(0, y), min(H, y+h)
    s = strip[a-y:b-y]*alpha
    img[a:b] = img[a:b]*(1-s[..., 3:])+s[..., :3]
    return img


def shot_frame(shot, t):
    """One finished picture (before captions) of a shot at local time t."""
    P = plate(shot["plate"])
    S = P.info
    q = t/max(shot["dur"], .01)
    T = t+shot["seed"]*3.7
    cam = Cam(shot.get("cam", "push"), q, T, shot["seed"])
    tk = shot.get("take")
    close = tk in CLOSE
    zoom = shot.get("zoom", CLOSE[tk][2] if close else 1.0)
    horizon = shot.get("horizon", (.47 if tk != "low" else .74) if close else None)
    soft = shot.get("blur", CLOSE[tk][3] if close else 0)
    img, sky, leaf = background(P, cam, T, zoom, shot.get("mirror", False), soft, horizon, S.get("wind", 1.0))
    layers = [(q_.get("dist", cast_info().get(q_["name"], {}).get("dist", 3.4)), 0, q_) for q_ in shot.get("cast", [])]
    if tk:
        layers.append((0.9 if close else shot.get("dist", FULL[tk]), 1, None))
    wrap, before = None, None
    if layers:
        before = img.copy()
        s = cv2.resize(img, (W//8, H//8), interpolation=cv2.INTER_AREA)
        wrap = cv2.resize(cv2.GaussianBlur(np.clip(s, 0, 1.3), (0, 0), 5), (W, H))
    for d, who, q_ in sorted(layers, key=lambda l: -l[0]):
        if who:
            img = draw_baba(img, P, cam, shot, t, T, wrap, zoom, horizon, leaf)
        else:
            img = draw_cast(img, P, cam, q_, t, T, shot["dur"], wrap, zoom, horizon, leaf)
    kinds = list(shot["fx"] if "fx" in shot else S.get("fx", []))
    if "birds" in kinds:                                              # birds belong to the open sky, behind everything
        kinds.remove("birds")
        if sky is not None and not soft and sky.mean() > .2:
            q_ = fx.apply(img.copy(), ["birds"], T, S)
            free = np.clip(sky*1.6-.5, 0, 1)*(1 if not layers else np.clip(1-np.abs(img-before).max(2)*30, 0, 1))
            img = img+(q_-img)*free[..., None]
    look = shot.get("look") or S.get("look") or ("night" if {"night", "stars"} & set(S.get("tags", [])) else "warm" if {"gold", "sunset", "dawn"} & set(S.get("tags", [])) else "natural")
    return grade(fx.apply(img, kinds, T, S), look)
