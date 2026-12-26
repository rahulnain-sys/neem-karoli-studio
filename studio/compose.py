"""Shot compositor: depth-parallax camera + 3D actor + sprites + fx + type -> frames."""
import os, functools
import numpy as np, cv2
from . import actor, fx, text

cv2.setNumThreads(1)
ROOT = actor.ROOT
W, H, FPS = 1080, 1920, 30

# Per-scene look: actor light (B,G,R gains), ground line, flicker of warm lights, water behaviour, default fx.
# water = (kind, flow speed m/s, wave size, strength)
SCENES = {
    "ashram": dict(light=(.86, .94, 1.02), foot=1690, flick=.55, fx=["dust", "rays"]),
    "veranda": dict(light=(.95, .98, 1.02), foot=1690, fx=["dust"]),
    "himalaya": dict(light=(.82, .93, 1.05), foot=1700, fx=["mist", "birds"]),
    "temple": dict(light=(.95, 1.0, 1.03), foot=1690, fx=["birds", "petals"]),
    "gate": dict(light=(.95, 1.0, 1.03), foot=1690, fx=["birds", "petals"]),
    "railway": dict(light=(.93, .99, 1.02), foot=1690, fx=["dust"]),
    "village": dict(light=(.92, .98, 1.03), foot=1690, fx=["dust", "birds"]),
    "kitchen": dict(light=(.74, .88, 1.05), foot=1720, flick=.9, fx=["steam", "embers"], steam=(560, 1130)),
    "hut": dict(light=(.80, .74, .82), foot=1700, flick=.6, fx=["fireflies"]),
    "banyan": dict(light=(.83, .95, 1.03), foot=1690, flick=.6, fx=["dust", "petals"]),
    "warfront": dict(light=(.42, .44, .62), foot=1700, fx=["smokefield", "flashes", "embers"]),
    # water world
    "river": dict(light=(.98, 1.0, 1.0), foot=1700, water=("flow", 1.5, 1.0, 1.0), fx=["rays_right", "birds"]),
    "kainchi": dict(light=(.95, 1.0, 1.02), foot=1700, water=("flow", 1.9, .8, 1.1), fx=["birds"]),
    "rapids": dict(light=(.95, .98, 1.02), foot=1720, water=("flow", 2.6, .6, 1.4), fx=["rays_right"]),
    "waterfall": dict(light=(.96, 1.0, .98), foot=1700, water=("flow", .8, .8, 1.0), fx=["spray", "mist"], steam=(540, 1370)),
    "ocean": dict(light=(.82, .92, 1.06), foot=1720, water=("sea", 1.0, 2.4, 1.5), fx=["birds"]),
    "pond": dict(light=(.92, .98, 1.02), foot=1720, water=("still", .12, 1.6, .55), fx=["dust", "petals"]),
    "ghat": dict(light=(.74, .74, .96), foot=1720, flick=.8, water=("flow", .45, 1.4, .8), fx=["embers"]),
    "diyas": dict(light=(.78, .76, .92), foot=1720, flick=.9, water=("still", .2, 1.4, .8), fx=["embers"]),
}
WET = {"river", "kainchi", "rapids", "waterfall"}         # the foreground itself is water: nobody can stand or sit there
# camera moves: (zoom0, x0, y0) -> (zoom1, x1, y1); x,y in px at the reference plane
MOVES = {
    "push": ((1.0, 0, 0), (1.13, 0, -10)), "pull": ((1.13, 0, -10), (1.0, 0, 0)),
    "left": ((1.06, 42, 0), (1.06, -42, 0)), "right": ((1.06, -42, 0), (1.06, 42, 0)),
    "up": ((1.07, 0, 42), (1.07, 0, -34)), "down": ((1.07, 0, -42), (1.07, 0, 34)),
    "still": ((1.02, 0, 0), (1.045, 0, 0)), "orbit": ((1.03, -46, 6), (1.10, 40, -8)),
}
TAKE_POS = {   # default (centre x, bottom y, height px), depth plane, background zoom
    "close": (560, 1960, 1560, .62, 1.30), "close_r": (520, 1960, 1560, .62, 1.30), "mid": (545, 1935, 1330, .56, 1.12),
    "wide": (540, 1760, 1160, .50, 1.0), "side": (540, 1745, 1060, .50, 1.0),
    "stand": (540, 1700, 1080, .50, 1.0), "back": (540, 1700, 1080, .50, 1.0),
}
SPEAKING = ("close", "close_r", "mid", "wide")


@functools.lru_cache(12)
def scene(name):
    d = os.path.join(ROOT, "assets", "scenes", name)
    bg = cv2.imread(d+".jpg").astype(np.float32)/255
    z = cv2.imread(d+"_depth.png", 0).astype(np.float32)/255
    z = cv2.GaussianBlur(cv2.dilate(z, np.ones((5, 5))), (0, 0), 2.5)
    z = cv2.resize(z, (bg.shape[1], bg.shape[0]))
    R = bg[..., 2]                                     # flames = small spots much brighter than their surroundings
    wide = cv2.resize(cv2.GaussianBlur(cv2.resize(R, None, fx=.125, fy=.125, interpolation=cv2.INTER_AREA), (0, 0), 5), (bg.shape[1], bg.shape[0]))
    warm = np.clip((R-wide-.22)*4, 0, 1)*np.clip((R-.80)*7, 0, 1)
    if SCENES[name].get("flick"):
        tint = warm if name == "banyan" else np.clip((R-.82)*8, 0, 1)
        bg = bg*(1-tint[..., None]*np.array((.62, .20, 0), np.float32))
    small = cv2.resize(warm, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    glow = cv2.GaussianBlur(small, (0, 0), 5)*.7+cv2.GaussianBlur(small, (0, 0), 22)*1.2
    glow = cv2.resize(glow, (bg.shape[1], bg.shape[0]))
    water = None
    if os.path.exists(d+"_water.png"):
        m = cv2.imread(d+"_water.png").astype(np.float32)/255
        water = cv2.resize(cv2.GaussianBlur(m[..., [2, 1]], (0, 0), 1.2), (bg.shape[1], bg.shape[0]))
    return bg, z, glow, water


@functools.lru_cache(24)
def sprite(name):
    a = actor.load_rgba(os.path.join(ROOT, "assets", "sprites", name+".webp"))[..., [2, 1, 0, 3]]
    ys, xs = np.where(a[..., 3] > .02)
    return a[ys.min():ys.max()+1, xs.min():xs.max()+1].copy()


@functools.lru_cache(3)
def take(name):
    return actor.Take(name)


@functools.lru_cache(1)
def ripples(n=512):
    """Tileable water normals (x, y) plus a foam texture."""
    r = np.random.default_rng(2)
    f = np.fft.fftfreq(n)*n
    kx, ky = np.meshgrid(f, f)
    k = np.hypot(kx, ky)
    k[0, 0] = 1
    spec = (k**-1.7)*np.exp(-(k/70)**2)*(k > 2.5)*(1+1.8*np.abs(ky)/k)       # crests lie across the flow
    h = np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n)))*spec).real
    gx, gy = np.roll(h, -1, 1)-np.roll(h, 1, 1), np.roll(h, -1, 0)-np.roll(h, 1, 0)
    q = np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n)))*(k**-1.1)*np.exp(-(k/90)**2)*(k > 5)).real
    return np.stack([gx/gx.std(), gy/gy.std(), q/q.std()], -1).astype(np.float32)


def tile(tex, u, v):
    n = tex.shape[0]
    return cv2.remap(tex, np.mod(u, 1).astype(np.float32)*(n-1), np.mod(v, 1).astype(np.float32)*(n-1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def ease(q):
    q = np.clip(q, 0, 1)
    return q*q*(3-2*q)


class Cam:
    def __init__(self, move, q):
        a, b = MOVES[move]
        # gentle continuous motion: linear with softened ends
        e = .75*q+.25*ease(q)
        self.z, self.x, self.y = [u+(v-u)*e for u, v in zip(a, b)]

    def at(self, d):
        """Scale and offset of the plane with inverse-depth d (near = 1)."""
        k = .35+1.15*d
        s = 1+(self.z-1)*(.55+.9*d)
        return s, self.x*k, self.y*k


@functools.lru_cache(6)
def soft_scene(name):
    """Shallow depth of field for close-ups."""
    return cv2.GaussianBlur(scene(name)[0], (0, 0), 5.5)


def background(name, cam, t, zoom=1.0, flip=False, soft=False):
    bg, z, glow, water = scene(name)
    if soft:
        bg = soft_scene(name)
    h, w = bg.shape[:2]
    X, Y = actor.grid(H, W)
    cx, cy = W/2, H*.48
    b = min(w/W, h/H)*.995                            # plate is oversized, giving room to move
    zz = cv2.resize(z, (W, H), interpolation=cv2.INTER_LINEAR)
    s = 1+(cam.z-1)*(.55+.9*zz)
    k = .35+1.15*zz
    mx = ((X-cx)/s+cx-cam.x*k)*w/W
    my = ((Y-cy)/s+cy-cam.y*k)*h/H
    mx, my = (mx-w/2)*.92/zoom+w/2, (my-h*.46)*.92/zoom+h*(.46 if zoom > 1 else .46)
    if flip:                                          # reverse angle: same set, seen from the other side
        mx = w-1-mx
    lit = None
    if water is not None:
        kind, speed, size, amt = SCENES[name]["water"]
        c = 2                                             # solve the surface at half resolution
        sx, sy = mx[::c, ::c].astype(np.float32), my[::c, ::c].astype(np.float32)
        wm = cv2.remap(water, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        zi = np.maximum(cv2.remap(z, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), .012)
        dist = 5/zi                                       # metres from camera, from the rendered depth
        wx = (sx-w/2)/(h*.92)*dist
        tex = ripples()
        s1 = 1/(3.1*size)
        n1 = tile(tex, wx*s1, dist*s1+t*speed*s1)
        n2 = tile(tex, wx*s1*1.9+.3+t*.02, dist*s1*1.9+t*speed*s1*1.35)
        near = np.clip(zi*1.7, .10, 1)
        N = (n1[..., :2]*.65+n2[..., :2]*.45)
        flat = wm[..., 0]
        ddx, ddy = N[..., 0]*7*near*amt*flat, N[..., 1]*11*near*amt*flat
        shade = N[..., 1]*.085*amt*flat
        spark = np.clip(n1[..., 1]*n2[..., 0]-1.5, 0, 2)*flat*.34*np.clip(amt, .4, 1.2)
        foam = 0
        if kind == "flow" and speed > 1:
            foam = np.clip(n1[..., 2]*.6+n2[..., 2]*.5-1.05, 0, 1)*flat*.55*np.clip(speed-.9, 0, 1.3)
        if kind == "sea":
            wob = .8*np.sin(wx*.16+.3)+.4*np.sin(wx*.43+t*.2)
            ph = dist*.62+wob+t*1.15
            crest = np.sin(ph)
            fade = np.clip((dist-6.5)/4, 0, 1)*np.exp(-dist/70)
            ddy = ddy+crest*13*near*fade*flat
            shade = shade+crest*.17*fade*flat
            foam = np.clip(crest-.72, 0, 1)*3.2*np.clip(n1[..., 2]*.5+.75, 0, 1.4)*fade*flat*np.exp(-(dist-8)/14)
            edge = 7.35-.75*np.sin(t*.75)+.35*np.sin(wx*.8)+.18*np.sin(wx*2.1+1)     # wash running up the sand
            wash = np.clip((dist-edge)/.10, 0, 1)*np.clip((8.6-dist)/.9, 0, 1)
            lace = np.exp(-((dist-edge-.10)/.13)**2)
            foam = foam+np.clip(lace*1.1+wash*np.clip(n2[..., 2]*.45+.22, 0, .8), 0, 1)
        if wm[..., 1].max() > .1:                         # falling water
            fw = wm[..., 1]
            st = tile(tex, sx/w*5.5, sy/h*1.1-t*1.05)[..., 2]*.6+tile(tex, sx/w*11+.4, sy/h*1.7-t*1.5)[..., 2]*.5
            shade = shade+st*.17*fw
            foam = foam+np.clip(st-.9, 0, 1)*.5*fw
            ddx = ddx+st*3*fw
        up = lambda q: cv2.resize(np.asarray(q, np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        mx, my = mx+up(ddx), my+up(ddy)
        lit = (up(shade), up(spark), up(foam))
    mx, my = mx.astype(np.float32), my.astype(np.float32)
    im = cv2.remap(bg, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    if lit is not None:
        im = im*(1+lit[0][..., None])
        im = im+lit[1][..., None]*(im*1.3+.10)
        im = im+(np.array((.93, .95, .96), np.float32)*np.clip(im.mean()*1.9, .35, 1)-im)*np.clip(lit[2], 0, .92)[..., None]
    f = SCENES[name].get("flick", 0)
    if f:
        g = cv2.remap(cv2.resize(glow, (w//3, h//3)), mx/3, my/3, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        n = .55+.25*np.sin(t*9.1)+.18*np.sin(t*15.7+1)+.12*np.sin(t*23.3+X[0:1]*.01)
        im += (g*n*f)[..., None]*np.array((.06, .30, .62), np.float32)
    return im


@functools.lru_cache(8)
def empty_below(name):
    a = take(name).img(0)[..., 3].max(1)
    return float(np.argmax(a[::-1] > .3))/len(a)


def over(img, spr, cx, bottom, height, cam, d, gain=(1, 1, 1), alpha=1.0, flip=False, shadow=0.0, bob=0.0, sharpen=0.0, seat=False, feet=0.0):
    """Composite a premultiplied BGRA sprite standing at (cx, bottom) on depth plane d."""
    h, w = spr.shape[:2]
    s, ox, oy = cam.at(d)
    k = height/h*s
    X = (cx-W/2)*s+W/2+ox
    Y = (bottom-H*.48)*s+H*.48+oy
    x0, y0 = X-w*k/2, Y-h*k+bob
    if shadow:
        sw, sh = w*k*(.50 if seat else .56), max(16., height*(.075 if seat else .035)*s)
        Yb = Y
        Y = Y-feet*height*s-(height*s*.055 if seat else height*s*.012)
        a, b = int(max(0, X-sw)), int(max(0, Y-sh*2.2))
        c, e = int(min(W, X+sw)), int(min(H, Y+sh*2.2))
        if a < c and b < e:
            yy, xx = np.mgrid[b:e, a:c].astype(np.float32)
            m = np.exp(-(((xx-X)/(sw*.66))**4+((yy-Y)/sh)**2))*shadow
            img[b:e, a:c] *= 1-m[..., None]
        Y = Yb
    a, b, c, e = int(max(0, np.floor(x0))), int(max(0, np.floor(y0))), int(min(W, np.ceil(x0+w*k))), int(min(H, np.ceil(y0+h*k)))
    if a >= c or b >= e:
        return img
    M = np.array([[k, 0, x0-a], [0, k, y0-b]], np.float32)
    if flip:
        spr = spr[:, ::-1]
    if k < .6:
        q = .5 if k > .3 else .25
        spr = cv2.resize(spr, None, fx=q, fy=q, interpolation=cv2.INTER_AREA)
        M[:, :2] /= q
    r = cv2.warpAffine(spr, M, (c-a, e-b), flags=cv2.INTER_CUBIC if k > 1 else cv2.INTER_LINEAR, borderValue=0)
    if sharpen:
        r = r+sharpen*(r-cv2.GaussianBlur(r, (0, 0), 1.6))
    r = np.clip(r, 0, 1)*alpha
    img[b:e, a:c] = img[b:e, a:c]*(1-r[..., 3:])+r[..., :3]*np.asarray(gain, np.float32)
    return img


@functools.lru_cache(2)
def vignette():
    y, x = np.mgrid[-1:1:H*1j, -1:1:W*1j].astype(np.float32)
    v = 1-.36*np.clip((x*x*.55+y*y*.75)-.25, 0, 1)
    bot = 1-.22*np.clip((y-.18)/.30, 0, 1)*np.clip((1.02-y)/.35, 0, 1)      # calmer behind captions
    return (v*bot)[..., None].astype(np.float32)


def grade(img):
    s = cv2.resize(img, (W//4, H//4), interpolation=cv2.INTER_AREA)
    b = cv2.GaussianBlur(np.clip(s-.62, 0, 1), (0, 0), 9)
    img = img+cv2.resize(b, (W, H))*.55
    img = img*vignette()
    img = np.clip(img, 0, 1)
    img = img+.10*(img-.5)*(1-np.abs(2*img-1))*1.4             # gentle contrast
    g = img.mean(2, keepdims=True)
    return g+(img-g)*1.10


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
    name = shot["scene"]
    S = SCENES[name]
    q = t/max(shot["dur"], .01)
    cam = Cam(shot.get("cam", "push"), q)
    T = t+shot["seed"]*3.7
    tk = shot.get("take")
    img = background(name, cam, T, shot.get("zoom", TAKE_POS[tk][4] if tk else 1.0), shot.get("mirror", tk in ("side", "close_r")), tk in ("close", "close_r", "mid"))
    layers = []
    for s in shot.get("sprites", []):
        layers.append((s.get("depth", .45), "sprite", s))
    if shot.get("take"):
        layers.append((TAKE_POS[shot["take"]][3], "baba", None))
    for d, kind, s in sorted(layers, key=lambda l: l[0]):
        if kind == "sprite":
            sp = sprite(s["name"])
            u = np.clip((t-s.get("delay", 0))/max(.1, s.get("time", shot["dur"])-s.get("delay", 0)), 0, 1)
            x0 = s.get("x", 540)
            x = x0+(s.get("to", x0)-x0)*(ease(u) if s.get("ease", True) else u)
            moving = "to" in s
            bob = 0 if s["name"] in ("train",) else 2.2*np.sin(T*1.7+x0)
            if s["name"] == "train" and moving and u < 1:
                bob = 1.3*np.sin(T*21)
            y = s.get("y", S["foot"])
            g = np.array(S["light"])*s.get("gain", 1.0)
            img = over(img, sp, x, y, s["h"], cam, d, g, flip=s.get("flip", False), shadow=.0 if s["name"] == "devotees" else .5, bob=bob)
            if s["name"] == "train":
                img = train_smoke(img, x, y, s["h"], sp, cam, d, T, moving and u < 1, s.get("flip", False), t)
        else:
            tk = take(shot["take"])
            cx, bot, hh = TAKE_POS[shot["take"]][:3]
            cx, bot, hh = shot.get("x", cx), shot.get("y", bot), hh*shot.get("size", 1.0)
            i = int(t*FPS)
            m = shot["mouths"][min(i, len(shot["mouths"])-1)] if shot.get("mouths") else ("rest", "smile", .35)
            bl = shot["blinks"][min(i, len(shot["blinks"])-1)]
            g = shot.get("nods")
            f = tk.frame(T, m, float(bl), float(shot["brows"][min(i, len(shot["brows"])-1)]) if g is not None else 0.0,
                         g[min(i, len(g)-1)] if g is not None else None)[..., [2, 1, 0, 3]]
            tight = shot["take"] in ("close", "close_r", "mid")
            if not tight:                                 # stand him on the ground line, ignoring empty canvas below
                bot += empty_below(shot["take"])*hh
                feet = empty_below(shot["take"])
            else:
                feet = 0.0
            if shot.get("halo"):
                x0, y0, x1, y1 = tk.box(0)["mouth"]       # head position comes from the take itself
                sc, ox, oy = cam.at(d)
                k = hh/tk.h
                hx, hy = cx+((x0+x1)/2-tk.w/2)*k, bot-(tk.h-(y0-.35*(y1-y0)))*k
                r = int((x1-x0)*k*1.75*sc)
                hl = cv2.resize(fx.halo(T), (2*r, 2*r))
                X, Y = int((hx-W/2)*sc+W/2+ox)-r, int((hy-H*.48)*sc+H*.48+oy)-r
                a, b, c, e = max(0, X), max(0, Y), min(W, X+2*r), min(H, Y+2*r)
                img[b:e, a:c] += hl[b-Y:e-Y, a-X:c-X, None]*np.array((.16, .52, .95), np.float32)*float(shot["halo"])*.8
            img = over(img, f, cx, bot, hh, cam, d, S["light"], shadow=0 if tight else .72 if shot["take"] in ("wide", "side") else .55,
                       sharpen=.22 if tight else .25, flip=shot.get("flip", False), seat=shot["take"] in ("wide", "side"), feet=feet)
    kinds = shot["fx"] if "fx" in shot else S.get("fx", [])
    return grade(fx.apply(img, kinds, T, S))


def train_smoke(img, cx, y, h, sp, cam, d, T, moving, flip, t):
    """Billowing steam from the funnel."""
    k = h/sp.shape[0]
    w = sp.shape[1]*k
    fx_ = cx+(w*.448 if flip else -w*.448)
    s, ox, oy = cam.at(d)
    X, Y = (fx_-W/2)*s+W/2+ox, (y-h*1.0-H*.48)*s+H*.48+oy
    lay = np.zeros((H//4, W//4), np.float32)
    for p in np.random.default_rng(3).random((30, 4)):
        L = 1.8+p[0]*1.6
        q = ((T+p[1]*L)/L) % 1
        r = (16+95*q)/4*h/300
        x = (X+(330*q if moving else 40*q)*(-1 if flip else 1)+(p[2]-.5)*40*q)/4
        yy = (Y-(210 if moving else 270)*q**.8+(p[3]-.5)*30)/4
        g = fx.dot(max(2, round(r)))
        gh, gw = g.shape
        a0, b0 = int(x)-gw//2, int(yy)-gh//2
        a, b, c, e = max(0, a0), max(0, b0), min(W//4, a0+gw), min(H//4, b0+gh)
        if a < c and b < e:
            lay[b:e, a:c] += g[b-b0:e-b0, a-a0:c-a0]*(1-q)**.8*.42
    lay = np.clip(cv2.resize(cv2.GaussianBlur(lay, (0, 0), 1.5), (W, H)), 0, .88)[..., None]
    return img+(np.array((.86, .90, .93), np.float32)-img)*lay
