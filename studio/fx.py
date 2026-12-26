"""Animated light and particles, all deterministic functions of time."""
import numpy as np, cv2, functools

W, H = 1080, 1920


@functools.lru_cache(32)
def dot(r, soft=2.2):
    n = int(r*3)*2+1
    y, x = np.mgrid[:n, :n]-n//2
    return np.exp(-((x*x+y*y)/(r*r))**(soft/2)).astype(np.float32)


def stamp(img, s, x, y, col):
    h, w = s.shape
    x0, y0 = int(x)-w//2, int(y)-h//2
    a, b, c, d = max(0, x0), max(0, y0), min(W, x0+w), min(H, y0+h)
    if a < c and b < d:
        img[b:d, a:c] += s[b-y0:d-y0, a-x0:c-x0, None]*np.asarray(col, np.float32)


def particles(img, t, n, seed, speed, size, col, sway=18, life=(5, 9), area=(0, 0, W, H), twinkle=2.0):
    r = np.random.default_rng(seed)
    P = r.random((n, 7))
    for p in P:
        L = life[0]+p[0]*(life[1]-life[0])
        q = ((t+p[1]*L)/L) % 1
        k = int((t+p[1]*L)//L)
        x = area[0]+((p[2]+k*.377) % 1)*(area[2]-area[0])+sway*np.sin(t*(.6+p[3])+p[4]*6)+speed[0]*q*L
        y = area[1]+((p[5]+k*.713) % 1)*(area[3]-area[1])+speed[1]*q*L
        a = np.sin(np.pi*q)*(.55+.45*np.sin(t*twinkle*(1+p[3])+p[4]*9))
        s = size[0]+p[6]**2*(size[1]-size[0])
        stamp(img, dot(round(s*2)/2), x, y, np.array(col)*max(a, 0))


@functools.lru_cache(8)
def cloud(seed=0, w=540, h=960):
    r = np.random.default_rng(seed)
    a = np.zeros((h, w*2), np.float32)
    for o in range(5):
        g = r.random((4*2**o+1, 6*2**o)).astype(np.float32)
        g = np.concatenate([g, g[:, :1]], 1)
        a += cv2.resize(g, (w*2, h), interpolation=cv2.INTER_CUBIC)*.55**o
    a = (a-a.min())/(a.max()-a.min())
    return a


@functools.lru_cache(8)
def ray_mask(cx, cy):
    y, x = np.mgrid[0:H:4, 0:W:4].astype(np.float32)
    return np.arctan2(y-cy, x-cx), np.sqrt((x-cx)**2+(y-cy)**2)/H


def petal(img, x, y, s, ang, tilt, col, blur, alpha):
    """A curled marigold petal with light across it."""
    n = int(s*2.6+blur*3)+2
    x0, y0 = int(x)-n, int(y)-n
    a, b, c, d = max(0, x0), max(0, y0), min(W, x0+2*n+1), min(H, y0+2*n+1)
    if a >= c or b >= d:
        return
    Y, X = np.mgrid[b:d, a:c].astype(np.float32)
    X, Y = X-x, Y-y
    u, v = X*np.cos(ang)+Y*np.sin(ang), -X*np.sin(ang)+Y*np.cos(ang)
    w = max(.22, abs(tilt))*.62
    r = np.hypot(u/s, v/(s*w)-.18*(u/s)**2)
    m = np.clip((1.0-r)*s*w/max(1, blur)+.5, 0, 1)
    if blur > 1.2:
        m = cv2.GaussianBlur(m, (0, 0), blur)
    sh = np.clip(.80+.30*u/s+.25*v/(s*w), .45, 1.25)
    img[b:d, a:c] += (np.array(col, np.float32)*sh[..., None]-img[b:d, a:c])*(m*alpha)[..., None]


def apply(img, kinds, t, scene):
    """img: float32 BGR 0..1, modified and returned."""
    for k in kinds:
        if k == "dust":
            particles(img, t, 34, 1, (6, -9), (1.6, 5), (.22, .42, .60), 26, (6, 11))
        elif k == "embers":
            particles(img, t, 46, 2, (8, -150), (1.6, 4.2), (.05, .38, 1.0), 30, (2.2, 4.4), (250, 1050, 830, 1500), 7)
        elif k == "fireflies":
            particles(img, t, 26, 3, (12, -14), (3, 6.5), (.12, .62, .70), 60, (4, 8), (0, 700, W, 1750), 3)
        elif k == "petals":
            for p in np.random.default_rng(5).random((20, 7)):
                near = p[6]**2.2                                   # a few drift close to the lens, large and soft
                L = 8.5+p[0]*5-3.5*near
                q = ((t+p[1]*L)/L) % 1
                x = p[2]*W+(50+60*near)*np.sin(t*1.1+p[3]*6)+(60+120*near)*q
                y = -90+q*(H+180)
                a, s = t*(.9+p[4]*1.8)+p[3]*6, 5.5+p[5]*4.5+15*near
                petal(img, x, y, s, a, np.sin(t*(1.5+p[4])+p[3]*5), (.03, .36+.18*p[5], .93) if p[4] > .42 else (.05, .17, .80), .8+3.4*near, .92-.25*near)
        elif k in ("rays", "rays_right"):
            cx, cy = (-120, -260) if k == "rays" else (W+120, -260)
            a, d = ray_mask(cx, cy)
            m = sum(np.maximum(0, np.sin(a*f+t*s+p))**3 for f, s, p in ((23, .10, 0), (37, -.07, 2), (11, .05, 4)))/3
            m = m*np.clip(1.35-d, 0, 1)*.30
            m = cv2.resize(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3), (W, H))[..., None]
            img += m*np.array((.42, .72, 1.0), np.float32)
        elif k == "mist":
            c = cloud(3)
            o = int(t*13) % c.shape[1]
            f = (t*13) % 1
            a = np.roll(c, -o, 1)[:, :541]
            a = a[:, :-1]*(1-f)+a[:, 1:]*f
            a = np.clip(a-.42, 0, 1)*1.5
            y = np.linspace(0, 1, 960, dtype=np.float32)[:, None]
            a = a*np.exp(-((y-.60)/.12)**2)*.62
            a = cv2.resize(a, (W, H))[..., None]
            img += (np.array((.80, .86, .98), np.float32)-img)*a
        elif k in ("steam", "smoke", "spray"):
            r = np.random.default_rng(8).random((44, 5))
            x0, y0 = scene.get("steam", (540, 980))
            lay = np.zeros((H//4, W//4), np.float32)
            for p in r:
                L = 2.6+p[0]*2
                q = ((t+p[1]*L)/L) % 1
                s = (34+120*q)/4
                x, y = (x0+(p[2]-.5)*560+50*np.sin(t+p[3]*6)*q)/4, (y0-520*q)/4
                g = dot(round(s))
                h, w = g.shape
                X, Y = int(x)-w//2, int(y)-h//2
                a, b, c, d = max(0, X), max(0, Y), min(W//4, X+w), min(H//4, Y+h)
                if a < c and b < d:
                    lay[b:d, a:c] += g[b-Y:d-Y, a-X:c-X]*np.sin(np.pi*q**.5)*.075
            lay = cv2.resize(cv2.GaussianBlur(lay, (0, 0), 4), (W, H))[..., None]
            col = np.array((.5, .5, .5) if k == "smoke" else (.86, .90, .95), np.float32)
            img += (col-img)*np.clip(lay, 0, .75)
        elif k == "birds":
            for i in range(7):
                x = ((t*62+i*83+37*np.sin(i*7)) % 1500)-200
                y = 330+42*np.sin(i*2.1)+i*21+14*np.sin(t*.7+i)
                f = np.sin(t*8.5+i*1.7)*10
                s = 11+(i % 3)*3
                pts = np.array([[x-s, y-f], [x-s*.4, y-f*.25-2], [x, y], [x+s*.4, y-f*.25-2], [x+s, y-f]], np.float32)
                cv2.polylines(img, [(pts*8).astype(np.int32)], False, (.18, .15, .13), 3, cv2.LINE_AA, 3)
        elif k == "flashes":
            r = np.random.default_rng(11)
            y, x = np.mgrid[0:H:8, 0:W:8].astype(np.float32)
            for q in range(3):                              # distant shells: slow glows, about one a second, never a strobe
                per, cx = 3.3, r.uniform(0, W)
                u = (t+per*q/3+r.uniform(-.2, .2)) % per
                a = min(u/.14, 1)*np.exp(-max(u-.14, 0)*3.4)
                if a > .02:
                    g = np.exp(-(((x-cx)/250)**2+((y-1010)/170)**2)).astype(np.float32)*a*.42
                    img += cv2.resize(g, (W, H))[..., None]*np.array((.18, .50, 1.0), np.float32)
            for q in range(7):                              # tracer rounds
                per, ph = r.uniform(.9, 2.2), r.uniform(0, 2)
                u = ((t+ph) % per)/per*3.2
                y0, d = r.uniform(880, 1130), r.choice((-1, 1))
                if u < 1:
                    x0 = (u*1500-200) if d > 0 else (W+200-u*1500)
                    cv2.line(img, (int(x0), int(y0)), (int(x0-d*120), int(y0+10)), (.35, .75, 1.3), 3, cv2.LINE_AA)
        elif k == "smokefield":
            c = cloud(5)
            o = int(t*20) % c.shape[1]
            a = np.clip(np.roll(c, -o, 1)[:, :540]-.40, 0, 1)*1.3
            y = np.linspace(0, 1, 960, dtype=np.float32)[:, None]
            a = cv2.resize(a*np.exp(-((y-.56)/.10)**2)*.6, (W, H))[..., None]
            img += (np.array((.10, .16, .27), np.float32)-img)*a
    return img


@functools.lru_cache(4)
def halo_base():
    y, x = np.mgrid[0:480, 0:480].astype(np.float32)-240
    return np.sqrt(x*x+y*y)/240, np.arctan2(y, x)


def halo(t):
    r, a = halo_base()
    ray = .62+.38*np.maximum(0, np.sin(a*18+t*.35))*np.maximum(0, np.sin(a*7-t*.22)+.6)
    g = np.exp(-(r/.52)**2)*.75+np.exp(-((r-.50)/.045)**2)*.22
    g = (g+np.clip(1-r, 0, 1)**1.6*.42*ray)*(.94+.06*np.sin(t*1.6))
    return g*np.clip((1-r)*4, 0, 1)
