"""Baba's skin as high-resolution textures (4096 x 4096): pigment, height and roughness.

Every texel knows its place on the head, so wrinkles traced on the photographs, pores, fine creases, sun spots and
flushed zones are painted directly on the surface. Nothing is copied from a photo.
"""
import os
import numpy as np
from scipy.spatial import cKDTree
import hero
from hero import ss

SIZE = int(os.environ.get("SKIN_SIZE", 4096))          # smaller for quick previews
NAMES = ("color", "height", "rough")
RELIEF = .030                                   # height range stored in the texture, in decimetres (mid grey = 0)
MOLES = [("10", (146, 256), .017, .75), ("10", (160, 241), .006, .6), ("10", (181, 167), .006, .5), ("10", (228, 142), .005, .5), ("7", (759, 584), .010, .55), ("7", (742, 878), .006, .45)]


def texels(UV, F, size=SIZE):
    """For every covered texel: (flat index, triangle, barycentric)."""
    tri = np.concatenate([np.stack([UV[:, 0], UV[:, 1], UV[:, 2]], 1), np.stack([UV[:, 0], UV[:, 2], UV[:, 3]], 1)]).astype(np.float64)
    p = np.stack([tri[..., 0]*size-.5, (1-tri[..., 1])*size-.5], -1)
    lo = np.floor(p.min(1)).astype(int)
    ext = np.ceil(p.max(1)).astype(int)-lo+1
    n = ext.max(1)
    det = (p[:, 1, 0]-p[:, 0, 0])*(p[:, 2, 1]-p[:, 0, 1])-(p[:, 2, 0]-p[:, 0, 0])*(p[:, 1, 1]-p[:, 0, 1])
    I, T, B = [], [], []
    prev = 0
    for k in (4, 7, 12, 20, 36, 72, 200):
        sel = np.where((n > prev) & (n <= k) & (np.abs(det) > 1e-9))[0]
        prev = k
        g = np.stack(np.meshgrid(np.arange(k), np.arange(k)), -1).reshape(-1, 2)
        for a in range(0, len(sel), max(1, 6000000//(k*k))):
            s = sel[a:a+max(1, 6000000//(k*k))]
            x = lo[s][:, None]+g[None]
            d = x-p[s, 0][:, None]
            e1, e2 = p[s, 1]-p[s, 0], p[s, 2]-p[s, 0]
            v = (d[..., 0]*e2[:, None, 1]-d[..., 1]*e2[:, None, 0])/det[s][:, None]
            w = (d[..., 1]*e1[:, None, 0]-d[..., 0]*e1[:, None, 1])/det[s][:, None]
            m = (v >= -1e-6) & (w >= -1e-6) & (v+w <= 1+1e-6) & (x >= 0).all(-1) & (x < size).all(-1)
            r, c = np.where(m)
            I.append(x[r, c, 1]*size+x[r, c, 0]), T.append(s[r]), B.append(np.stack([1-v[r, c]-w[r, c], v[r, c], w[r, c]], 1))
    I, T, B = np.concatenate(I), np.concatenate(T), np.concatenate(B)
    I, u = np.unique(I, return_index=True)
    return I, T[u], B[u].astype(np.float32)


def noise(P, scale, seed, octaves=3):
    """Value noise, computed in parallel slices."""
    from concurrent.futures import ThreadPoolExecutor
    s = np.array_split(P, 8)
    with ThreadPoolExecutor(4) as ex:
        return np.concatenate(list(ex.map(lambda q: hero.value_noise(q*scale, seed, octaves), s)))


def bake(D, E, skin, out):
    """Writes the three pictures; D, E = head and details from `hero`."""
    import cv2
    N, F = D["N"].astype(np.float64), D["F"]
    body = N+E["d"]
    I, T, B = texels(D["UV"], F)
    tri = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])[T]
    at = lambda a: (a[tri]*(B if a.ndim == 1 else B[..., None])).sum(1)
    P = at(body).astype(np.float32)
    M = {k: at(E[k].astype(np.float32)) for k in ("beard", "stubble", "moust", "brow", "hair", "lips", "ear", "nostril", "hollow")}
    x, y, z = P.T
    ax = np.abs(x-.02)
    H, low, high = (np.zeros(len(P), np.float32) for _ in range(3))
    crease = np.zeros(len(P), np.float32)
    # traced wrinkles
    for L, (depth, width, rim, taper, ink) in zip(E["lines"].astype(np.float64), E["linemeta"]):
        core = min(width, .012)
        lo, hi = L.min(0)-core*5, L.max(0)+core*5
        k = np.where(((P > lo) & (P < hi)).all(1))[0]
        d, j = cKDTree(L).query(P[k], distance_upper_bound=core*5, workers=4)
        ok = np.isfinite(d)
        k, d, j = k[ok], d[ok], j[ok]
        a = np.sin(np.pi*np.clip(j/(len(L)-1), .02, .98))**taper*(.65+.7*hero.value_noise(P[k].astype(float)*14, 3, 2))
        part = .72 if width < .016 else .26                              # broad folds are already sculpted: only their sharp heart
        h_ = hero.crease(d, core*(.75+.5*hero.value_noise(P[k].astype(float)*9, 5, 2)), a, min(depth, .0105)*part, rim*.55)
        low[k], high[k] = np.minimum(low[k], h_), np.maximum(high[k], h_)
        crease[k] = np.maximum(crease[k], np.exp(-(d/(core*1.25))**2)*a*min(1, depth/.0085)*ink)
    H += low+high
    # zones
    blob = lambda c, r: np.exp(-(((np.c_[ax, y, z]-np.array(c))/np.array(r))**2).sum(1))
    nose = np.clip(blob((0, -1.66, 7.36), (.17, .20, .15))+.8*blob((.17, -1.56, 7.40), (.09, .10, .10)), 0, 1)
    cheek = blob((.46, -1.28, 7.38), (.26, .26, .22))
    eye = blob((.30, -1.33, 7.72), (.24, .20, .11))
    fore = ss(7.98, 8.25, z)*ss(-.2, -.9, y)
    face = ss(.1, -.7, y)*ss(6.3, 6.6, z)
    m1, m2, m3, m4 = noise(P, 3.1, 1), noise(P, 9, 2), noise(P, 30, 3), noise(P, 95, 4, 2)
    # pores: scattered points, larger on nose and cheeks
    rng = np.random.default_rng(11)
    area = np.linalg.norm(np.cross(body[F[:, 2]]-body[F[:, 0]], body[F[:, 3]]-body[F[:, 1]]), axis=1)/2
    c = body[F].mean(1)
    want = area*(2600+3400*np.exp(-(((np.abs(c[:, 0])-.25)/.40)**2+((c[:, 2]-7.42)/.26)**2)))*(c[:, 1] < .2)*(c[:, 2] > 6.2)
    f = rng.choice(len(F), int(want.sum()), p=want/want.sum())
    u, v = rng.random((2, len(f), 1))
    q = (body[F[f, 0]]*(1-u)+body[F[f, 1]]*u)*(1-v)+(body[F[f, 3]]*(1-u)+body[F[f, 2]]*u)*v
    d, j = cKDTree(q).query(P, k=2, workers=4)
    big = np.clip(.35+.9*nose+.55*cheek, 0, 1.2)
    rad = (.0042+.0030*big)*(.7+.6*rng.random(len(q))[j[:, 0]])
    H -= (.0009+.0015*big)*np.exp(-(d[:, 0]/rad)**2)*(1-M["lips"])
    H += .0006*ss(.0, .012, d[:, 1]-d[:, 0])*face                       # leathery cells between the pores
    H += (.0018*(m3-.5)+.0010*(m4-.5))*(1-.6*M["lips"])
    # crepe lines: under the eyes sideways, on neck and cheeks downwards
    lines = lambda sx, sz, seed: noise(P*np.array([sx, .6*sx, sz], np.float32), 1.0, seed, 2)
    r = np.abs(lines(7, 62, 31)-.5)*2
    H -= .0030*(1-ss(0, .16, r))*np.clip(eye*1.1+.35*fore, 0, 1)*(1-M["brow"])
    r = np.abs(lines(46, 7, 32)-.5)*2
    H -= .0010*(1-ss(0, .15, r))*np.clip(cheek+.6*ss(6.9, 6.5, z), 0, 1)
    r = np.abs(noise(P*np.array([85, 20, 9], np.float32), 1.0, 33, 2)-.5)*2             # upright creases of the lips
    H -= .0050*(1-ss(0, .30, r))*M["lips"]
    # pigment
    col = np.tile(np.asarray(skin, np.float32), (len(P), 1))

    def tint(w, c):
        w = np.clip(w, 0, 1)[:, None].astype(np.float32)
        col[:] = col*(1-w)+np.asarray(c, np.float32)*w
    S = np.asarray(skin)
    tint(.42*fore*ss(.72, .35, ax), S*[1.16, 1.18, 1.16])                # sun-polished forehead
    tint(.35*ss(8.35, 8.8, z)*(1-M["hair"]), S*[1.10, 1.14, 1.16])
    tint(.62*nose, S*[1.10, .82, .74])
    tint(.40*cheek, S*[1.10, .84, .76])
    tint(.40*M["ear"], S*[1.02, .80, .72])
    tint(.80*M["hollow"]*M["ear"], S*[.46, .27, .22])                      # little light reaches the folds of the ear
    tint(.45*M["hollow"]*(1-M["ear"])*face, S*[.72, .55, .50])
    lid = np.where(z > 7.70, (z-7.70)/.135, (7.70-z)/.112)                                      # dark, brownish-purple lids and pouches
    lid = np.sqrt(((ax-.30)/.205)**2+lid**2)
    tint(.80*ss(1.18, .62, lid)*(y < -.95), S*[.50, .45, .54])
    tint(.55*blob((.150, -1.36, 7.72), (.055, .20, .085)), S*[.52, .42, .44])
    tint(.40*blob((.70, -.75, 8.0), (.18, .40, .30)), S*[.80, .74, .70])
    tint(.40*blob((0, -1.40, 7.10), (.42, .30, .17)), S*[.84, .74, .70])
    tint(.72*M["lips"], np.array([.345, .150, .108]))
    col *= (1+.34*(m1-.5)+.26*(m2-.5)+.16*(m3-.5)+.10*(m4-.5))[:, None]
    col *= 1+np.array([-.02, .10, .16], np.float32)*(m2-.5)[:, None]
    flush = ss(.56, .72, noise(P, 17, 8, 2))*np.clip(nose+.8*cheek, 0, 1)                       # fine broken veins
    tint(.22*flush, S*[1.10, .58, .52])
    k = np.where((c[:, 2] > 7.0) & (c[:, 1] < .1))[0]                      # freckles and age spots
    pts = c[rng.choice(k, 420)]
    size, dark = rng.gamma(2.0, .0044, 420)+.0035, rng.uniform(.10, .50, 420)
    d1, j1 = cKDTree(pts).query(P, distance_upper_bound=.07, workers=4)
    ok = np.isfinite(d1)
    w = np.zeros(len(P))
    w[ok] = dark[j1[ok]]*np.exp(-(d1[ok]/(size[j1[ok]]*(.7+.6*m3[ok])))**4)
    tint(w*(1-M["lips"]), S*[.55, .44, .40])
    T_ = hero.Tracer(D)
    for view, uv, r, a in MOLES:
        p0 = T_.line(view, [uv, (uv[0]+.3, uv[1]), (uv[0]+.6, uv[1])], 3)
        if len(p0):
            g = np.exp(-(np.linalg.norm(P-(p0[0]+E["d"][cKDTree(N).query(p0[0])[1]]), axis=1)/r)**4)
            tint(a*g, S*[.22, .17, .16])
            H += .006*g*(r > .012)
    col *= 1-np.clip(crease, 0, 1)[:, None]*np.array([.52, .60, .62], np.float32)
    col *= (1-.20*np.exp(-(d[:, 0]/(rad*1.1))**2)*np.clip(big, 0, 1))[:, None]                 # dark heart of each pore
    tint(.46*M["stubble"]*(1-.4*M["beard"]), S*[.70, .70, .74]+.012)                            # roots below the skin
    tint(.30*M["beard"], S*[.72, .74, .80]+.020)
    tint(.46*M["moust"], S*.42)
    tint(.66*M["hair"], S*[.42, .50, .60]+.030)
    tint(.62*M["brow"], S*.24)
    tint(.90*M["nostril"]*(z < 7.42), S*[.16, .10, .09])
    rough = .60+.05*ss(8.35, 8.8, z)+.05*ss(.45, .7, ax)*ss(7.9, 8.2, z)-.12*nose-.08*fore*ss(.7, .3, ax)-.05*cheek+.10*M["stubble"]+.06*M["hair"]+.14*(m3-.5)+.08*(m4-.5)-.10*M["lips"]+.10*crease
    rough += .26*np.clip(1.6*blob((.61, -1.05, 7.79), (.162, .40, .20)), 0, 1)      # no glare at the outer end of the brows: from afar it reads as spectacles
    # to pictures, bleeding a little over the island edges
    def picture(v, fill):
        im = np.full((SIZE*SIZE,)+v.shape[1:], fill, np.float32)
        im[I] = v
        im = im.reshape((SIZE, SIZE)+v.shape[1:])
        have = np.zeros(SIZE*SIZE, np.uint8)
        have[I] = 1
        have = have.reshape(SIZE, SIZE)
        for _ in range(10):
            k = cv2.dilate(have, np.ones((3, 3), np.uint8))
            edge = (k > 0) & (have == 0)
            s_ = cv2.blur(im*(have if im.ndim == 2 else have[..., None]).astype(np.float32), (3, 3))
            w_ = cv2.blur(have.astype(np.float32), (3, 3))
            im[edge] = s_[edge]/(w_[edge] if im.ndim == 2 else w_[edge][:, None])
            have = k
        return im
    col = np.clip(col, .002, 1)
    srgb = np.where(col <= .0031308, col*12.92, 1.055*np.power(col, 1/2.4)-.055)
    cv2.imwrite(out["color"], (np.clip(picture(srgb[:, ::-1], .4), 0, 1)*65535).astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    cv2.imwrite(out["height"], (np.clip(picture(H/RELIEF+.5, .5), 0, 1)*65535).astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    cv2.imwrite(out["rough"], (np.clip(picture(rough.astype(np.float32), .5), 0, 1)*255).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1])


def pictures(D, E, skin, force=False):
    p = {k: hero.cached(f"skin_{k}_{SIZE}.png", "skin.py") for k in NAMES}
    if force or not all(os.path.exists(q) for q in p.values()):
        bake(D, E, skin, p)
    return p


def material(p):
    """Physically based skin: blood-red scattering, oily film on top, wrinkles and pores in relief."""
    import bpy
    from mesh import mat
    m = mat("skin_baba", rough=.5, Subsurface_Weight=.42, Subsurface_Scale=.050, Coat_Weight=.0)
    nt = m.node_tree
    N, L = nt.nodes.new, nt.links.new
    b = nt.nodes["Principled BSDF"]
    b.inputs["Subsurface Radius"].default_value = (1, .30, .14)
    b.inputs["Specular IOR Level"].default_value = .38
    uv = N("ShaderNodeUVMap")

    def tex(k, data):
        t = N("ShaderNodeTexImage")
        t.image = bpy.data.images.load(p[k], check_existing=True)
        t.image.colorspace_settings.name = "Non-Color" if data else "sRGB"
        t.interpolation = "Cubic"
        L(uv.outputs[0], t.inputs[0])
        return t.outputs["Color"]
    L(tex("color", False), b.inputs["Base Color"]), L(tex("rough", True), b.inputs["Roughness"])
    k = N("ShaderNodeBump")
    k.inputs["Strength"].default_value, k.inputs["Distance"].default_value = 1.0, RELIEF
    L(tex("height", True), k.inputs["Height"])
    at = N("ShaderNodeAttribute")                                             # finest grain, beyond the texture
    at.attribute_name = "rest"
    n, k2 = N("ShaderNodeTexNoise"), N("ShaderNodeBump")
    n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = 150, 4
    k2.inputs["Strength"].default_value, k2.inputs["Distance"].default_value = .30, .0016
    L(at.outputs["Vector"], n.inputs["Vector"]), L(n.outputs[0], k2.inputs["Height"])
    L(k.outputs[0], k2.inputs["Normal"]), L(k2.outputs[0], b.inputs["Normal"])
    return m
