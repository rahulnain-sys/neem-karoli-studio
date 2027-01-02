"""Baba, production model: anatomical head fitted to photographs, sculpted folds, painted skin, real hair.

The head shape was solved from twelve photographs of Neem Karoli Baba plus a profile from old film: 468 face points and the
head outline in every picture, one shape for all of them (each photo has its own camera and expression). The photographs
were only measured; no photo pixels are used anywhere. Wrinkles, brows, moustache and beard follow lines traced on the
photos (traces.py) and projected on the surface through the recovered cameras.
"""
import contextlib, glob, hashlib, json, os
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
import human as H
import traces

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(os.path.dirname(HERE), ".cache", "3d")
# macro sliders of the body, and camera (rotation, offset, log scale, 1/distance) + expression recovered for each photo
REF = json.load(open(os.path.join(HERE, "baba_shape.json")))
UNITS = "expression/units/caucasian/"



def cached(name, *sources):
    """Path of a cache file that is renewed whenever the code or data behind it changes; older versions are removed."""
    k = hashlib.md5()
    for f in ("hero.py", "traces.py", "baba_shape.npz", "baba_shape.json")+sources:
        with open(os.path.join(HERE, f), "rb") as q:
            k.update(q.read())
    stem, ext = os.path.splitext(name)
    p = os.path.join(CACHE, f"{stem}-{k.hexdigest()[:8]}{ext}")
    if not os.path.exists(p):
        for old in glob.glob(os.path.join(CACHE, f"{stem}-*{ext}")):
            with contextlib.suppress(FileNotFoundError):        # another process may have tidied up already
                os.remove(old)
    return p


ss = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1))


def smooth_line(p, n=60):
    p = np.asarray(p, float)
    if len(p) < 3:
        t = np.linspace(0, 1, n)[:, None]
        return p[0]*(1-t)+p[-1]*t
    from scipy.interpolate import CubicSpline
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return CubicSpline(d, p)(np.linspace(0, d[-1], n))


class Camera:
    """Where a photo was taken from, relative to the head."""

    def __init__(self, view):
        p = np.array(REF["views"][view]["p"])
        self.R, self.t, self.s, self.k = Rot.from_rotvec(p[:3]).as_matrix(), p[3:5], float(np.exp(p[5])), p[6]
        self.c = np.array(REF["centre"])
        self.eye = self.c-self.R[1]/self.k

    def project(self, x):
        q = (x-self.c) @ self.R.T
        d = 1+q[:, 1]*self.k
        return np.stack([q[:, 0]/d, -q[:, 2]/d], 1)*self.s+self.t

    def ray(self, uv):
        u = (np.asarray(uv, float)-self.t)/self.s
        d = np.stack([u[:, 0], np.full(len(u), 1/self.k), -u[:, 1]], 1) @ self.R
        return self.eye, d/np.linalg.norm(d, axis=1, keepdims=True)


def subdivide(verts, quads, levels, uv=None):
    """Catmull-Clark through Blender; same topology gives the same vertex order, so shapes stay comparable."""
    import bpy
    me = bpy.data.meshes.new("t")
    f = [tuple(int(i) for i in (q if q[2] != q[3] else q[:3])) for q in quads]
    me.from_pydata([tuple(p) for p in verts], [], f)
    if uv is not None:
        l = me.uv_layers.new(name="UV")
        l.data.foreach_set("uv", np.concatenate([u[:len(g)] for u, g in zip(uv, f)]).astype(np.float32).ravel())
    ob = bpy.data.objects.new("t", me)
    bpy.context.scene.collection.objects.link(ob)
    m = ob.modifiers.new("s", "SUBSURF")
    m.levels = m.render_levels = levels
    m.boundary_smooth = "PRESERVE_CORNERS"
    dg = bpy.context.evaluated_depsgraph_get()
    e = ob.evaluated_get(dg)
    r = bpy.data.meshes.new_from_object(e)
    v = np.empty(len(r.vertices)*3, np.float32)
    r.vertices.foreach_get("co", v)
    F = np.empty(len(r.loops), np.int32)
    r.loops.foreach_get("vertex_index", F)
    U = None
    if uv is not None:
        U = np.empty(len(r.loops)*2, np.float32)
        r.uv_layers[0].data.foreach_get("uv", U)
        U = U.reshape(-1, 4, 2)
    bpy.data.objects.remove(ob), bpy.data.meshes.remove(r), bpy.data.meshes.remove(me)
    return v.reshape(-1, 3).astype(np.float64), F.reshape(-1, 4), U


def normals(v, f):
    n = np.cross(v[f[:, 2]]-v[f[:, 0]], v[f[:, 3]]-v[f[:, 1]])
    i, m = f.T.ravel(), len(v)
    o = np.stack([np.bincount(i, np.tile(n[:, k], 4), m) for k in range(3)], 1)
    return o/np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-12)


class Surface:
    """Ray casting and closest-point queries on a quad mesh (as triangles)."""

    def __init__(self, v, f):
        import bpy
        from mathutils.bvhtree import BVHTree
        self.v = v
        self.tri = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
        self.tree = BVHTree.FromPolygons(v.tolist(), self.tri.tolist())

    def cast(self, o, d):
        """-> (triangle ids, barycentric) ; -1 where nothing is hit"""
        from mathutils import Vector
        T, B = [], []
        for q in d:
            h = self.tree.ray_cast(Vector(o), Vector(q))
            if h[0] is None:
                T.append(-1); B.append((1, 0, 0))
                continue
            T.append(h[2])
            B.append(self.bary(h[2], np.array(h[0])))
        return np.array(T), np.array(B)

    def bary(self, t, p):
        a, b, c = self.v[self.tri[t]]
        m = np.stack([b-a, c-a], 1)
        uv = np.linalg.lstsq(m, p-a, rcond=None)[0]
        return 1-uv.sum(), uv[0], uv[1]


# ---------------------------------------------------------------- shape
def low_shape():
    off = np.load(os.path.join(HERE, "baba_shape.npz"))["offset"].astype(np.float64)
    return H.apply(H.base()[0], REF["macro"])+off


def unit(*names, w=1.0):
    d = np.zeros_like(H.base()[0])
    for n in names:
        i, o = H.target(UNITS+n)
        d[i] += o*w
    return d


def expressions():
    """Low-resolution offsets for every facial control."""
    both = lambda n, w=1.0: unit(n.replace("*", "left"), n.replace("*", "right"), w=w)
    return {
        "squint": both("eye-*-slit"), "blink": both("eye-*-closure"), "wide_eyes": both("eye-*-opened-up"),
        "brow_up": both("eyebrows-*-up"), "brow_in": both("eyebrows-*-inner-up"), "brow_down": both("eyebrows-*-down"),
        "smile": unit("mouth-corner-puller"), "open": unit("mouth-open"), "pucker": unit("mouth-protusion"), "purse": unit("mouth-pursing"),
        "stretch": unit("mouth-retraction"), "press": unit("mouth-compression"), "part": unit("mouth-parling"),
        "lip_up": unit("mouth-upward-retraction"),
        "calm": sum(unit(n, w=w) for n, w in zip(REF["units"], REF["calm"])),            # his usual expression: the average of the photographs
    }


def head_faces(v):
    """Head and neck part of the body mesh."""
    _, F, FT, T, _, FG = H.base()
    f = FG["body"]
    c = v[F[f]].mean(1)
    k = f[(c[:, 2] > 5.95) & (np.abs(c[:, 0]) < 1.25)]
    ids, inv = np.unique(F[k], return_inverse=True)
    return ids, inv.reshape(-1, 4), T[FT[k]]


def build(level=3, force=False, lo=None):
    """High-resolution neutral head, expression offsets and painted masks (cached for Baba; `lo` = another body shape)."""
    p = cached(f"head{level}.npz")
    if lo is None and os.path.exists(p) and not force:
        return dict(np.load(p))
    ids0, q0, uv0 = head_faces(low_shape())
    other = lo is not None
    lo = low_shape() if lo is None else lo
    ids, q, uv = ids0, q0, uv0
    N, F, UV = subdivide(lo[ids], q, level, uv)
    out = dict(N=N.astype(np.float32), F=F, UV=UV.astype(np.float32))
    X = expressions()
    for k, d in X.items():
        out["x_"+k] = (subdivide((lo+d)[ids], q, level)[0]-N).astype(np.float32)
    for k, v in ({} if other else REF["views"]).items():              # the face as it was in each photo
        d = sum(unit(n, w=w) for n, w in zip(REF["units"], v["e"]))
        out["v_"+k] = (subdivide((lo+d)[ids], q, level)[0]-N).astype(np.float32)
    for m in ("ears", "lips", "eyelids", "inside-mouth"):
        w = H.mask(m)[ids]
        out["m_"+m] = subdivide(np.c_[w, w, w], q, level)[0][:, 0].astype(np.float32)
    # helper parts that move with the face
    VG = H.base()[4]
    for g in ("helper-l-eye", "helper-r-eye", "helper-upper-teeth", "helper-lower-teeth", "helper-tongue", "helper-l-eyelashes-1", "helper-l-eyelashes-2", "helper-r-eyelashes-1", "helper-r-eyelashes-2"):
        out["h_"+g] = lo[VG[g]]
        for k, d in X.items():
            out[f"hx_{g}_{k}"] = d[VG[g]]
    for j in ("neck", "head", "head-2"):
        out["j_"+j] = H.joint(lo, j)
    if not other:
        np.savez(p, **out)
    return out


# ---------------------------------------------------------------- sculpting and painting
def region(view, polys, uv, soft):
    """Soft inside-ness (0..1) of projected points in traced polygons; `soft` in photo pixels."""
    import cv2
    W, H_ = traces.SIZE[view]
    k = 1500/W
    im = np.zeros((int(H_*k), int(W*k)), np.uint8)
    for p in polys:
        cv2.fillPoly(im, [np.round(smooth_closed(p)*k).astype(np.int32)], 255)
    im = cv2.GaussianBlur(im.astype(np.float32)/255, (0, 0), max(soft*k, .6))
    x = np.clip(np.round(uv*k).astype(int), 0, [im.shape[1]-1, im.shape[0]-1])
    return im[x[:, 1], x[:, 0]]


def smooth_closed(p, n=160):
    from scipy.interpolate import splprep, splev
    p = np.asarray(p, float)
    tck, _ = splprep(np.r_[p, p[:1]].T, s=len(p)*.6, per=True)
    return np.stack(splev(np.linspace(0, 1, n), tck), 1)


def scalp(N):
    """Cropped grey hair: full at the sides and back, bald in front and over the crown (hairline traced on photo 10)."""
    c = np.array([0, -.42, 7.95])
    q = N-c
    az = np.degrees(np.arctan2(np.abs(q[:, 0]), -q[:, 1]))                  # 0 front, 90 side, 180 back
    z = N[:, 2]
    start = np.interp(z, *HAIRLINE)+15*(value_noise(N*3.7, 41, 3)-.5)
    d = ss(start-15, start+24, az)**1.25                                      # thins out gradually, no hard edge
    d = np.maximum(d, .06*ss(8.35, 8.75, z)*ss(30, 75, az))                    # faint fuzz over the dome
    crown = np.linalg.norm((N-np.array([0, .10, 8.93]))/np.array([.52, .66, .42]), axis=1)
    d = d*(.10+.90*ss(.60, 1.30, crown))
    low = 7.06+.30*ss(140, 95, az)
    d = d*ss(low-.10, low+.12, z)
    side = ss(90, 74, az)*ss(7.80, 7.55, z)                                 # below the temple the sideburn (beard) takes over
    return np.clip(d*(1-side), 0, 1)


HAIRLINE = (7.55, 7.85, 8.10, 8.35, 8.55, 8.75, 8.95), (66, 65, 63, 67, 78, 96, 112)          # height -> angle from the front where the hair begins


class Tracer:
    """Moves lines and regions drawn on the photographs onto the neutral head."""

    def __init__(self, D):
        self.D, self.N, self.F = D, D["N"].astype(np.float64), D["F"]
        self.nN = normals(self.N, self.F)
        self.views = {}

    def view(self, k):
        if k not in self.views:
            P, cam = self.N+self.D["v_"+k], Camera(k)
            d = P-cam.eye
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            self.views[k] = cam, Surface(P, self.F), cam.project(P), -(d*normals(P, self.F)).sum(1)      # last: 1 = facing the camera
        return self.views[k]

    def line(self, view, pts, n=70):
        cam, surf, _, _ = self.view(view)
        o, d = cam.ray(smooth_line(pts, n))
        t, b = surf.cast(o, d)
        k = t >= 0
        return (self.N[surf.tri[t[k]]]*b[k][..., None]).sum(1)

    def fill(self, view, polys, soft=.02, facing=(.05, .30)):
        cam, _, uv, f = self.view(view)
        return region(view, polys, uv, soft*cam.s)*ss(*facing, f)


def mirror_max(N, w, tree=None):
    """Symmetrise a mask: right and left get whichever side was seen better."""
    t = tree or cKDTree(N)
    d, j = t.query(N*[-1, 1, 1])
    return np.maximum(w, np.where(d < .08, w[j], 0))


# fleshy volumes of the nose: (centre, radii); bridge, tip and wings as triangulated from the front and three-quarter photos
NOSE = [((0.032, -1.641, 7.320), (0.100, 0.121, 0.102)), ((-0.152, -1.533, 7.392), (0.069, 0.09, 0.083)), ((0.177, -1.523, 7.392), (0.069, 0.09, 0.083))]
BRIDGE = [(0.013, -1.513, 7.651, 0.068), (0.028, -1.62, 7.377, 0.096)]


def fleshy_nose(N, F, n, open_, hole):
    """Rounded tip, full wings and a broad bridge, blended into the head along its normals."""
    def smin(a, b, k):
        h = np.maximum(k-np.abs(a-b), 0)/k
        return np.minimum(a, b)-h*h*h*k/6

    def ellipsoid(p, c, r):
        q = p-np.array(c)
        k0, k1 = np.linalg.norm(q/r, axis=1), np.linalg.norm(q/np.square(r), axis=1)
        return k0*(k0-1)/np.maximum(k1, 1e-9)
    w = ss(.46, .27, np.linalg.norm((N-[.03, -1.60, 7.45])/[1.05, 1, 1.25], axis=1))
    w = w*(open_ < .2)*ss(.004, .060, hole)                             # hole = distance to the inside of the nostrils
    parts = NOSE+[(tuple(np.array(BRIDGE[0][:3])*(1-t)+np.array(BRIDGE[1][:3])*t), (BRIDGE[0][3]*(1-t)+BRIDGE[1][3]*t,)*3) for t in np.linspace(0, 1, 9)]
    i = np.where(w > 0)[0]
    t = np.zeros(len(N))
    for _ in range(14):
        x = N[i]+n[i]*t[i][:, None]
        d = t[i].copy()
        for c, r in parts:
            d = smin(d, ellipsoid(x, c, np.array(r)), .05)
        t[i] = np.clip(t[i]-.7*d, -.02, .16)
    d = n*(np.maximum(t, 0)*w)[:, None]
    skin_ = hole > .012                                                  # the nostrils only follow their surroundings, so their rims never crumple
    k, o = i[skin_[i]], i[~skin_[i]]
    q, j = cKDTree(N[k]).query(N[o], 40)
    g = np.exp(-(q/.05)**2)+1e-9
    d[o] = (d[k][j]*g[..., None]).sum(1)/g.sum(1, keepdims=True)*w[o][:, None]
    return relax(F, d, 9)


def relax(F, a, times):
    """Average a per-vertex quantity with its neighbours."""
    from scipy.sparse import coo_matrix
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]])
    A = coo_matrix((np.ones(2*len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (len(a),)*2).tocsr()
    A.data[:] = 1
    k = np.asarray(A.sum(1))
    lone = k[:, 0] == 0
    for _ in range(times):
        b = (A @ a)/np.maximum(k, 1)
        b[lone] = a[lone]
        a = .5*a+.5*b
    return a


def fleshy_ears(N, F, n, ear):
    """Deeper folds inside the ear and long, soft lobes."""
    w = relax(F, np.clip(ear*1.3, 0, 1)[:, None], 6)[:, 0]
    d = .85*(N-relax(F, N, 34))*w[:, None]
    for sd in (-1, 1):
        k = (ear > .4) & (N[:, 0]*sd > 0)
        lo = N[k, 2].min()
        d += n*(.026*ss(lo+.27, lo+.05, N[:, 2])*w*(N[:, 0]*sd > 0))[:, None]
    d = relax(F, d, 3)
    soft = relax(F, n, 10)
    soft /= np.linalg.norm(soft, axis=1, keepdims=True)+1e-9
    for sd in (-1, 1):                                                   # the rim is paper-thin where it meets the head: give it body, or its back shows through
        r = np.linalg.norm((N-[.665*sd, -.515, 7.775])/[1.25, 1, 1.1], axis=1)
        d += soft*(.034*np.exp(-(r/.105)**2))[:, None]
    return d


def full_cheeks(N, ns):
    """Soft flesh of the cheeks: full beside the nose and over the smile folds, as in every photograph."""
    ax = np.abs(N[:, 0]-.01)
    w = np.exp(-((ax-.47+.55*(N[:, 2]-7.36))/.165)**2-((N[:, 2]-7.37)/.185)**2)*ss(-.75, -1.1, N[:, 1])
    j = .55*np.exp(-((ax-.52)/.20)**2-((N[:, 2]-6.98)/.17)**2)*ss(-.55, -.9, N[:, 1])
    return ns*(.012*w+.005*j)[:, None]


def eye_hollows(N, ns):
    """Deep corners between the eyes and the root of the nose."""
    ax = np.abs(N[:, 0]-.012)
    return -ns*(.024*np.exp(-((ax-.108)/.036)**2-((N[:, 2]-7.725)/.095)**2)*ss(-1.05, -1.20, N[:, 1]))[:, None]


def nostrils(T, n):
    """Vertices inside the nose: their outward view is blocked right in front of them."""
    from mathutils import Vector
    N = T.N
    k = np.where(np.linalg.norm(N-[.03, -1.55, 7.38], axis=1) < .34)[0]
    t = Surface(N, T.F).tree
    hit = [t.ray_cast(Vector(N[i]+n[i]*.006), Vector(n[i]), .16)[0] is not None for i in k]
    return k[np.array(hit)]


def crease(d, w, a, depth, rim):
    """Height of a fold at distance d from its line: a valley with a raised rim."""
    x = d/w
    return depth*a*(-np.exp(-x**2)+rim*np.exp(-((x-1.9)/1.0)**2))


def details(D, force=False, level=3):
    """Sculpted displacement and region masks on the neutral head (cached)."""
    p = cached(f"detail{level}.npz")
    if os.path.exists(p) and not force:
        return dict(np.load(p))
    T = Tracer(D)
    N, n = T.N, T.nN
    hole = cKDTree(N[nostrils(T, n)]).query(N)[0]
    out = {"d": fleshy_nose(N, T.F, n, D["m_inside-mouth"], hole)+fleshy_ears(N, T.F, n, np.clip(D["m_ears"].astype(float), 0, 1))}
    ns = relax(T.F, n, 16)                                             # calm directions: folds must not follow every tiny curl of the surface
    ns /= np.linalg.norm(ns, axis=1, keepdims=True)
    out["ns"] = ns
    out["hollow"] = ss(.002, .030, ((relax(T.F, N, 24)-N)*ns).sum(1))        # how deep a spot lies below its surroundings
    out["d"] = out["d"]+full_cheeks(N, ns)+eye_hollows(N, ns)
    # what a smile adds: cheeks rise and round out, the folds beside the nose deepen
    ax = np.abs(N[:, 0]-.01)
    apple = np.exp(-((ax-.44)/.17)**2-((N[:, 2]-7.42)/.16)**2)*ss(-.75, -1.1, N[:, 1])
    grin = ns*(.050*apple)[:, None]+np.array([0, 0, .030])*apple[:, None]
    fine = np.zeros(len(N))
    low_, high = np.zeros(len(N)), np.zeros(len(N))                    # where folds meet, the deepest one wins instead of adding up
    tree = cKDTree(N)
    lines, meta = [], []
    for (view, pts), depth, width, rim, taper, ink in traces.FOLDS:
        L = T.line(view, pts, 90)
        lines.append(np.concatenate([L, np.repeat(L[-1:], 90-len(L), 0)]))
        meta.append((depth, width, rim, taper, ink))
        d, j = cKDTree(L).query(N, distance_upper_bound=max(width, .012)*5)
        ok = np.isfinite(d)
        a = np.sin(np.pi*np.clip(j[ok]/max(1, len(L)-1), .02, .98))**taper
        same = ss(.30, .80, (n[ok]*ns[tree.query(L[j[ok]])[1]]).sum(1))
        if width >= .016:                                              # broad folds are sculpted, fine ones go to the skin texture
            c = crease(d[ok], width, a, depth, rim)*same
            low_[ok], high[ok] = np.minimum(low_[ok], c), np.maximum(high[ok], c)
            if width > .043:
                grin[ok] += ns[ok]*(.55*c)[:, None]
        fine[ok] += np.exp(-(d[ok]/max(width, .012))**2)*a*same*min(1, depth/.010)
    h = (low_+high)*ss(.018, .075, hole)                                 # nothing is carved into the rims of the nostrils
    out["grin"] = grin*ss(.018, .075, hole)[:, None]
    out["lines"], out["linemeta"] = np.array(lines), np.array(meta)
    M = {}
    M["brow"] = np.maximum(*[T.fill(q[0], [q[1]], .010) for q in (traces.BROW_R, traces.BROW_L)])
    M["nostril"] = 1-ss(.0, .030, hole)
    M["moust"] = T.fill(traces.MOUST[0], [traces.MOUST[1]], .016)*ss(.020, .065, hole)
    for c, r in NOSE:                                                    # nothing grows on the nose itself
        M["moust"] = M["moust"]*ss(1.04, 1.24, np.linalg.norm((N+out["d"]-c)/r, axis=1))
    low = T.fill(traces.LOWER_LIP[0], [traces.LOWER_LIP[1]], .018)
    M["lips"] = np.maximum(np.clip(D["m_lips"].astype(float), 0, 1), low)
    h += .008*ss(.1, .9, low)
    thick = np.max([T.fill(v, [q], .055, (.02, .35)) for v, q in traces.BEARD], 0)
    ear = np.clip(D["m_ears"].astype(float), 0, 1)
    ear = np.maximum(ear, 1-ss(.02, .075, cKDTree(N[ear > .3]).query(N)[0]))                          # ear plus a small margin
    M["ear"] = ear
    bare = (1-M["lips"])*(1-ss(.10, .6, ear))*ss(6.42, 6.58, N[:, 2]-.55*ss(-.95, -.35, N[:, 1]))
    M["beard"] = mirror_max(N, thick, tree)*bare
    M["stubble"] = np.maximum(mirror_max(N, T.fill(traces.STUBBLE[0], [traces.STUBBLE[1]], .06, (.02, .30)), tree)*bare, M["beard"])
    M["hair"] = scalp(N)*(1-ss(.05, .5, ear))
    out.update({"h": h, "fine": np.clip(fine, 0, 1), **M})
    out = {k: np.asarray(v, np.float32) for k, v in out.items()}
    np.savez(p, **out)
    return out


# ---------------------------------------------------------------- skin colour
SKIN = np.array([.372, .184, .100])


def value_noise(p, seed=0, octaves=4, gain=.5):
    """3-D value noise on points."""
    rng = np.random.default_rng(seed)
    tab = rng.random(4096)
    out, amp, tot = np.zeros(len(p)), 1.0, 0
    for o in range(octaves):
        q = p*2.0**o+o*17.3
        i = np.floor(q).astype(np.int64)
        f = q-i
        f = f*f*(3-2*f)
        acc = 0
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    h = (((i[:, 0]+dx)*73856093) ^ ((i[:, 1]+dy)*19349663) ^ ((i[:, 2]+dz)*83492791)) & 4095
                    acc = acc+tab[h]*(f[:, 0] if dx else 1-f[:, 0])*(f[:, 1] if dy else 1-f[:, 1])*(f[:, 2] if dz else 1-f[:, 2])
        out += acc*amp
        tot += amp
        amp *= gain
    return out/tot


def paint(D, E, skin=SKIN):
    """Layered skin: undertone zones, mottling, age spots, stubble shadow. Returns colour and roughness per vertex."""
    N = D["N"].astype(float)
    x, y, z = N.T
    ax = np.abs(x)
    col = np.tile(skin, (len(N), 1))

    def tint(w, c):
        w = np.clip(w, 0, 1)[:, None]
        col[:] = col*(1-w)+np.asarray(c)*w
    blob = lambda c, r: np.exp(-(((np.c_[ax, y, z]-np.array(c))/np.array(r))**2).sum(1))
    red, rose, olive, deep = skin*[1.10, .74, .62], skin*[1.12, .86, .84], skin*[.98, 1.04, .92], skin*[.52, .43, .42]
    tint(.75*blob((0, -1.62, 7.45), (.17, .20, .14)), rose)                    # nose
    tint(.55*blob((.15, -1.42, 7.42), (.09, .12, .09)), red)
    tint(.45*blob((.40, -1.30, 7.42), (.24, .22, .20)), rose)                  # cheeks
    tint(.50*np.clip(D["m_ears"], 0, 1), red*[1.0, 1.0, .95])
    tint(.35*ss(8.0, 8.7, z)*ss(-.3, -.9, y), olive*1.10)                      # sun on the forehead
    tint(.60*blob((.30, -1.33, 7.80), (.20, .20, .075)), deep*1.25)            # lids and sockets
    tint(.30*blob((.30, -1.30, 7.62), (.20, .20, .07)), deep*1.45)
    tint(.30*blob((.66, -.80, 8.05), (.16, .35, .28)), deep*1.7)               # temples
    tint(.55*blob((0, -1.35, 7.10), (.34, .25, .20)), skin*[.82, .74, .72])    # around the mouth
    tint(.92*np.clip(E["lips"], 0, 1), np.array([.300, .098, .064]))
    m1, m2, m3 = value_noise(N*3.1, 1), value_noise(N*9, 2), value_noise(N*30, 3, 3)
    col *= (1+.30*(m1-.5)+.20*(m2-.5)+.22*(m3-.5))[:, None]
    col *= 1+np.array([0, .10, .14])*(m2-.5)[:, None]
    rng = np.random.default_rng(5)                                             # freckles and age spots
    front = np.where((z > 7.35) & (E["brow"] < .1) & (E["lips"] < .05))[0]
    pts = N[rng.choice(front, 260)]
    rad = rng.gamma(2.2, .0042, 260)+.004
    d, j = cKDTree(pts).query(N, distance_upper_bound=.06)
    ok = np.isfinite(d)
    w = np.zeros(len(N))
    w[ok] = rng.uniform(.12, .55, 260)[j[ok]]*np.exp(-(d[ok]/rad[j[ok]])**2)
    tint(w, deep*1.1)
    col *= (1-.34*E["fine"])[:, None]
    tint(.40*np.clip(E["beard"], 0, 1), skin*[.62, .62, .66]+.030)              # skin seen through the hair
    tint(.34*np.clip(E["moust"], 0, 1), skin*.45)
    tint(.42*np.clip(E["hair"], 0, 1), skin*[.52, .55, .60]+.012)
    tint(.36*np.clip(E["brow"], 0, 1), skin*.42)
    rough = .53-.02*ss(8.0, 8.5, z)*ss(-.4, -.9, y)-.12*blob((0, -1.62, 7.45), (.16, .2, .18))+.08*np.clip(E["beard"], 0, 1)+.10*(m3-.5)
    rough = rough-.12*np.clip(E["lips"], 0, 1)+.24*ss(.50, .70, ax)*ss(7.75, 8.05, z)*ss(8.95, 8.6, z)          # drier temples: no glare
    return np.clip(col, .002, 1), np.clip(rough, .2, .8)


# ---------------------------------------------------------------- hair
class Strands:
    """Hair rooted on triangles; follows any deformation of the head."""

    def __init__(self, N, F, nN, weight, count, rng, limit=None):
        tri = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])
        a, b, c = N[tri[:, 0]], N[tri[:, 1]], N[tri[:, 2]]
        area = np.linalg.norm(np.cross(b-a, c-a), axis=1)
        p = area*np.clip(weight[tri].mean(1), 0, None)
        t = rng.choice(len(tri), int(count), p=p/p.sum())
        u, v = rng.random((2, len(t)))
        k = u+v > 1
        u[k], v[k] = 1-u[k], 1-v[k]
        self.tri, self.b = tri[t], np.stack([1-u-v, u, v], 1)
        self.root = self.at(N)
        self.nrm = self.at(nN)
        self.nrm /= np.linalg.norm(self.nrm, axis=1, keepdims=True)
        self.w = (weight[self.tri]*self.b).sum(1)
        self.E0 = self.frame(N, self.nrm)

    def at(self, A):
        return (A[self.tri]*self.b[..., None]).sum(1)

    def frame(self, N, n):
        e = N[self.tri[:, 1]]-N[self.tri[:, 0]]
        t = e-(e*n).sum(1, keepdims=True)*n
        t /= np.linalg.norm(t, axis=1, keepdims=True)+1e-12
        return np.stack([t, np.cross(n, t), n], 1)

    def grow(self, flow, lift, length, rng, segs=6, curve=.25, wobble=.12, clump=0.0, clump_r=.03):
        """flow: preferred direction per root; lift: how much the hair stands off the skin."""
        f = flow-(flow*self.nrm).sum(1, keepdims=True)*self.nrm
        f /= np.linalg.norm(f, axis=1, keepdims=True)+1e-9
        lift = np.broadcast_to(lift, len(f))[:, None]
        d0 = f*(1-lift*.6)+self.nrm*lift
        d0 = d0+rng.normal(size=d0.shape)*wobble
        d0 /= np.linalg.norm(d0, axis=1, keepdims=True)
        side = np.cross(d0, self.nrm)*rng.normal(size=(len(f), 1))*wobble*2
        t = np.linspace(0, 1, segs)[None, :, None]
        L = np.asarray(length)[:, None, None]*rng.uniform(.72, 1.15, (len(f), 1, 1))
        P = d0[:, None]*t*L+(f-self.nrm*.25)[:, None]*(t**2)*L*curve+side[:, None]*(t**2)*L
        if clump:                                                       # neighbouring hairs lean together at the tips
            k = max(1, int(len(f)*.06))
            c = rng.choice(len(f), k, replace=False)
            d, j = cKDTree(self.root[c]).query(self.root)
            w = (clump*np.exp(-(d/clump_r)**2))[:, None, None]*t**1.5
            tgt = (self.root[c][j]-self.root)[:, None]+P[c][j]
            P = P*(1-w)+tgt*w
        self.off = P
        self.loc = np.einsum("nij,nsj->nsi", self.E0, P)                 # stored in the local skin frame
        return self

    def points(self, N, nN):
        n = self.at(nN)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        return self.at(N)[:, None]+np.einsum("nij,nsi->nsj", self.frame(N, n), self.loc)


def full_scalp(N, drop=0.0):
    """An ordinary head of hair, on the same head topology; `drop` lowers the hairline above the forehead."""
    c = np.array([0, -.42, 7.95])
    q = N-c
    az = np.degrees(np.arctan2(np.abs(q[:, 0]), -q[:, 1]))
    low = np.interp(az, [0, 25, 48, 66, 84, 100, 125, 180], [8.44, 8.40, 8.20, 7.86, 7.72, 7.52, 7.12, 7.02])
    return ss(-.05, .07, N[:, 2]-low+drop*ss(100, 55, az))


TONES = {   # chance of a dark hair, light range, dark colour
    "baba": None, "white": (.03, (.62, .60, .57), (.92, .91, .89), (.10, .09, .085)), "grey": (.45, (.45, .43, .41), (.80, .78, .75), (.030, .026, .024)),
    "black": (.985, (.30, .28, .27), (.55, .53, .5), (.0085, .0068, .0060)), "brown": (.97, (.40, .28, .18), (.6, .5, .4), (.085, .038, .016)),
}


def hair_groups(D, E, density=1.0, seed=7, look=None):
    """All hair as {name: (Strands, colours, radius)}. `look` recolours and restyles it for other people."""
    look = look or {}
    tone = TONES[look.get("tone", "baba")]
    rng = np.random.default_rng(seed)
    N, F = D["N"].astype(float), D["F"]
    nN = normals(N, F)
    T = Tracer(D)
    G = {}

    def mix(n, dark, lo=(.60, .575, .54), hi=(.97, .955, .93), dk=(.020, .016, .014), mid=.18):
        """White, silver and iron-grey hairs; `dark` = share of hairs that are still dark."""
        if tone:
            dark, lo, hi, dk = tone
        u = rng.random(n)
        c = np.array(lo)+(np.array(hi)-lo)*rng.random((n, 1))**.8
        c = np.where((u < dark+(1-dark)*mid)[:, None], c*rng.uniform(.30, .70, (n, 1)), c)               # some greys in between
        return np.where((u < dark)[:, None], np.array(dk)*rng.uniform(.5, 2.6, (n, 1)), c)
    # eyebrows: dark, thick and low, a few white hairs towards the tail
    for k, (view, poly), (_, inner, outer) in (("brow_r", traces.BROW_R, traces.BROW_ENDS[0]), ("brow_l", traces.BROW_L, traces.BROW_ENDS[1])):
        w = T.fill(view, [poly], .008)
        q = Strands(N, F, nN, w**1.15, 1300*max(density, .4)*look.get("brow", 1), rng)
        s_ = np.sign(outer[0]-inner[0])
        a, b = (T.line(view, [(u[0]+s_*o, u[1]), (u[0]+s_*(o+.6), u[1]), (u[0]+s_*(o+1.2), u[1])], 3)[0] for u, o in ((inner, 0), (outer, -1.2)))
        t = np.clip(((q.root-a) @ (b-a))/((b-a) @ (b-a)), 0, 1)
        flow = (b-a)/np.linalg.norm(b-a)+np.array([0, 0, 1])*(.72-1.30*t)[:, None]
        q.grow(flow, .13, .044+.030*np.sin(np.pi*np.clip(t, .05, 1)), rng, 6, .10, .19, .20, .02)
        G[k] = (q, mix(len(t), .92-.09*ss(.55, .95, t), lo=(.34, .32, .30), hi=(.66, .64, .61), dk=(.0115, .0088, .0075), mid=.55), .00054)
    if look.get("only_brows"):
        return G
    ax = np.abs(N[:, 0]-.02)
    # moustache: long silver brush, combed out and down from the middle, darker under the nose
    if look.get("moust", 1) > 0:
        q = Strands(N, F, nN, np.clip(E["moust"], 0, 1)**.85*(.12+.88*ss(.45, .37, ax)), 9000*density, rng)
        x = q.root[:, 0]-.02
        m = np.abs(x)
        flow = np.c_[np.sign(x)*(.08+1.20*np.minimum(m, .32)), -.10-.25*ss(.10, .0, m), -np.ones(len(x))]
        lip = cKDTree(T.line(*traces.MOUTH_LINE)).query(q.root)[0]                                  # trimmed to the line of the mouth
        near = np.min([np.linalg.norm((q.root+E["d"][q.tri[:, 0]]-c)/r, axis=1) for c, r in NOSE], 0)          # close to the nose: short, so no hair crosses it
        L = np.clip(lip*1.0, .034, .060+.046*ss(.05, .24, m))*np.exp(rng.normal(-.04, .20, len(m)))*(.42+.58*ss(1.20, 1.55, near))
        lift = .46-.36*ss(7.10, 7.19, q.root[:, 2])                                                   # hairs right under the nose lie flat
        q.grow(flow, lift, L, rng, 8, .55, .15-.09*ss(7.10, 7.19, q.root[:, 2])[:, None], .72, .030)
        G["moust"] = (q, mix(len(x), .74-.62*ss(.07, .22, m), lo=(.62, .60, .575), hi=(1.0, .99, .975), dk=(.016, .013, .011), mid=.26), .00070)
    if look.get("beard", 1) > 0:
        x, y, z = N.T
        low = ss(7.15, 6.80, z)
        # stubble everywhere on the lower face, thin in the middle of the chin and high on the cheek
        thin = 1-.55*np.exp(-((ax/.24)**2+((z-6.86)/.14)**2))
        q = Strands(N, F, nN, np.clip(E["stubble"], 0, 1)*thin, 26000*density, rng)
        r = q.root
        flow = np.c_[-.25*r[:, 0], -.15+.5*np.abs(r[:, 0]), -np.ones(len(r))]
        q.grow(flow, .62, .007+.007*rng.random(len(r)), rng, 4, .30, .26)
        G["stubble"] = (q, mix(len(r), .16), .00044)
        # short beard: patchy, longest along the jaw and under the chin
        patch = value_noise(N*5.5, 21, 3)
        w = np.clip(E["beard"], 0, 1)*(.30+.70*low)*(1-.72*ss(6.70, 6.52, z-.30*ss(-1.1, -.6, y)))*(.35+1.3*ss(.30, .66, patch))*(1-.72*np.exp(-((ax/.22)**2+((z-6.88)/.13)**2)))
        q = Strands(N, F, nN, w, 30000*density, rng)
        r = q.root
        rx, rz = np.abs(r[:, 0]), r[:, 2]
        throat = ss(6.70, 6.52, rz-.30*ss(-1.1, -.6, r[:, 1]))
        jaw = ss(6.95, 6.66, rz)
        flow = np.c_[-.30*r[:, 0], -.30+.55*rx, -np.ones(len(r))]
        L = (.019+.014*jaw)*(1-.45*throat)*np.exp(rng.normal(0, .28, len(r)))*(.6+.4*np.clip(q.w/.6, 0, 1))
        L = np.where(rng.random(len(r)) < .03, L*1.7, L)                                                   # a few flyaways
        q.grow(flow, .52, L, rng, 5, .46, .26, .30, .024)
        G["beard"] = (q, mix(len(r), .13+.20*ss(7.0, 7.3, rz)*ss(.45, .65, rx), lo=(.68, .66, .63), hi=(1.0, .99, .975)), .00050)
    # cropped head hair
    style = look.get("hair", "baba")
    if style == "none":
        return G
    if style != "baba":                                                  # combed: "short" for men, "parted" for women
        w = full_scalp(N, look.get("hairline", 0))*(1-ss(.05, .5, np.clip(E["ear"], 0, 1)))
        if look.get("hat"):                                               # nothing grows through a turban or cap
            w = w*(1-ss(8.00, 8.16, N[:, 2]-.10*N[:, 1]))
        q = Strands(N, F, nN, w, 60000*density, rng)
        x, y, z = q.root.T
        if style == "short":
            back = ss(-.2, .35, y)                                          # the parting ends at the crown
            flow = np.c_[.55*np.sign(x-.18)*(1-.95*back), .9*ss(-.2, -1.0, y)+.15, -.9*ss(8.5, 7.9, z)-.7*back]
            q.grow(flow, .24, .13+.10*ss(8.1, 8.7, z), rng, 6, .45, .12, .35, .05)
        else:
            flow = np.c_[np.sign(x)*np.ones(len(x)), .75*np.ones(len(x)), -.55*np.ones(len(x))]
            q.grow(flow, .05, .19+.05*rng.random(len(x)), rng, 6, .35, .05, .45, .04)
        G["scalp"] = (q, mix(len(x), .9), .00075)
        return G
    q = Strands(N, F, nN, np.clip(E["hair"], 0, 1), 110000*density, rng)
    flow = q.root-np.array([0, .22, 8.85])
    flow[:, 2] -= .35
    q.grow(flow, .46, (.010+.009*rng.random(len(q.root)))*(.55+.45*np.clip(q.w/.5, 0, 1)), rng, 5, .34, .16, .22, .03)
    side = np.abs(q.root[:, 0])
    G["scalp"] = (q, mix(len(q.root), .42-.16*ss(.55, .75, side)*ss(8.4, 7.9, q.root[:, 2]), lo=(.36, .345, .325), hi=(.72, .70, .67), dk=(.050, .045, .041), mid=.5), .00050)
    return G


# ---------------------------------------------------------------- eyes
def eyeball(R=.150, U=128, V=96, A=.435):
    """Sphere with a corneal bulge and a painted iris. Local forward is -y. Returns verts, faces, colour, roughness."""
    th = np.r_[np.linspace(0, .50, 60), np.linspace(.53, np.pi, V-60)]
    ph = np.linspace(0, 2*np.pi, U, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing="ij")
    t, p = T.ravel(), P.ravel()
    r = R*(1+.042*ss(A*1.12, A*.2, t))
    v = np.stack([r*np.sin(t)*np.cos(p), -r*np.cos(t), r*np.sin(t)*np.sin(p)], 1)
    f = np.array([[i*U+j, i*U+(j+1) % U, (i+1)*U+(j+1) % U, (i+1)*U+j] for i in range(V-1) for j in range(U)])
    rng = np.random.default_rng(3)
    fib = sum(rng.uniform(.3, 1)*np.sin(p*k+rng.uniform(0, 6.28)+2.2*np.sin(t*9+k)) for k in (17, 29, 43, 61, 83))/3
    white = np.array([.200, .142, .108])*(1-.55*ss(.50, 1.05, t))[:, None]
    white = white*(1-.30*ss(.1, .75, np.sin(p)))[:, None]                        # shade under the upper lid
    vein = ss(.80, 1.0, np.sin(p*7+3*np.sin(t*11)+np.sin(p*3))*.5+.5*np.sin(p*19+t*13))*ss(.75, 1.1, t)
    white = white*(1-.35*vein[:, None])+np.array([.50, .16, .12])*.35*vein[:, None]
    iris = np.array([.030, .011, .0045])*(1+.45*fib[:, None])*(.60+1.3*ss(A*.95, A*.5, t))[:, None]
    limb = ss(A*.80, A*.97, t)[:, None]
    iris = iris*(1-.88*limb)
    k = ss(A*1.05, A*.93, t)[:, None]
    col = white*(1-k)+iris*k
    pup = ss(A*.43, A*.37, t)[:, None]
    return v, f, np.clip(col*(1-pup)+.002*pup, .001, 1)


def eye_centres(D):
    """Eyeball centres, seated so the iris sits in the middle of the lid opening."""
    return [D["h_"+g].mean(0)+np.array([0, .004, -.022]) for g in ("helper-l-eye", "helper-r-eye")]


def keep_off_eyes(v, F, centres, R=.1525):
    """The outer lid surface rests on the eyeball and never cuts into it (inner lid faces stay hidden behind)."""
    near = np.zeros(len(v), bool)
    for c in centres:
        near |= np.linalg.norm(v-c, axis=1) < R*1.45
    ids = np.where(near)[0]
    keep = near[F].any(1)
    n = np.zeros_like(v)
    f = F[keep]
    q = np.cross(v[f[:, 2]]-v[f[:, 0]], v[f[:, 3]]-v[f[:, 1]])
    for k in range(4):
        np.add.at(n, f[:, k], q)
    for c in centres:
        d = v[ids]-c
        r = np.linalg.norm(d, axis=1)
        out = (n[ids]*d).sum(1)/(np.linalg.norm(n[ids], axis=1)*r+1e-12) > .05
        k = (r < R) & out & (d[:, 1] < .03)
        v[ids[k]] = c+d[k]/r[k, None]*R
    return v


REST = dict(calm=1.0, brow_down=.10, brow_in=.55, brow_up=.04, squint=-.25, smile=.64)          # a kind half-smile
# speech shapes, added to the resting face
VISEMES = {
    "rest": {}, "smile": dict(smile=.30, stretch=.12, squint=.06),
    "a1": dict(open=.13, press=-.05), "a2": dict(open=.27, press=-.05, smile=-.06), "a3": dict(open=.42, press=-.05, smile=-.10),
    "e1": dict(open=.10, stretch=.30, press=-.05, part=.10), "e2": dict(open=.21, stretch=.38, press=-.05, part=.08),
    "o1": dict(open=.14, pucker=.42, stretch=-.10, smile=-.22, press=-.05), "o2": dict(open=.27, pucker=.58, stretch=-.10, smile=-.26, press=-.05),
    "f": dict(open=.05, part=.35, lip_up=.12, press=-.05),
}
LIDS = {"half": .34, "closed": .80}


def face(viseme="rest", lids=0.0, brow=0.0, **extra):
    """Full expression: resting face + mouth shape + eyelids (0 open .. 1 shut) + raised brows."""
    e = dict(REST)
    for k, w in {**VISEMES[viseme], **extra}.items():
        e[k] = e.get(k, 0)+w
    e["squint"] = e.get("squint", 0)*(1-lids)
    if lids:
        e["blink"] = lids
    if brow:
        e["brow_up"] = e.get("brow_up", 0)+.55*brow
        e["brow_in"] = e.get("brow_in", 0)+.25*brow
        e["squint"] -= .22*brow
    return e



# ---------------------------------------------------------------- materials
def skin_material(name="skin"):
    import bpy
    from mesh import mat, use_vcol
    m = mat(name, rough=.5, Subsurface_Weight=.16, Subsurface_Scale=.040)
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Subsurface Radius"].default_value = (1, .34, .18)
    b.inputs["Specular IOR Level"].default_value = .48
    use_vcol(m)
    N, L = nt.nodes.new, nt.links.new
    at = N("ShaderNodeAttribute")
    at.attribute_name = "Rough"
    L(at.outputs["Fac"], b.inputs["Roughness"])
    tc = N("ShaderNodeAttribute")                       # pores live in rest space so they never swim
    tc.attribute_name = "rest"
    vo, no, b1, b2 = N("ShaderNodeTexVoronoi"), N("ShaderNodeTexNoise"), N("ShaderNodeBump"), N("ShaderNodeBump")
    vo.inputs["Scale"].default_value = 58
    no.inputs["Scale"].default_value, no.inputs["Detail"].default_value = 70, 6
    b1.inputs["Strength"].default_value, b1.inputs["Distance"].default_value = .34, .0035
    b2.inputs["Strength"].default_value, b2.inputs["Distance"].default_value = .45, .0035
    L(tc.outputs["Vector"], vo.inputs["Vector"]), L(tc.outputs["Vector"], no.inputs["Vector"])
    L(vo.outputs["Distance"], b1.inputs["Height"]), L(no.outputs[0], b2.inputs["Height"])
    L(b1.outputs[0], b2.inputs["Normal"]), L(b2.outputs[0], b.inputs["Normal"])
    return m


def hair_material(name="hair", physical=0.0):
    """Mostly a clean fibre shader for crisp strands, plus a physical part for the glow in back light."""
    import bpy
    from mesh import mat
    m = mat(name, rough=.36)
    nt = m.node_tree
    N, L = nt.nodes.new, nt.links.new
    p = nt.nodes["Principled BSDF"]
    p.inputs["Specular IOR Level"].default_value = .55
    a = N("ShaderNodeAttribute")
    a.attribute_name = "hcol"
    hi = N("ShaderNodeHairInfo")                        # hair is darker and shaded near the root
    r = N("ShaderNodeMapRange")
    r.inputs[1].default_value, r.inputs[2].default_value, r.inputs[3].default_value, r.inputs[4].default_value = 0, .5, .62, 1.0
    x = N("ShaderNodeMix")
    x.data_type, x.blend_type = "RGBA", "MULTIPLY"
    x.inputs[0].default_value = 1.0
    L(hi.outputs["Intercept"], r.inputs[0]), L(a.outputs["Color"], x.inputs[6]), L(r.outputs[0], x.inputs[7])
    if not physical:                                    # crisp and twice as fast; looks the same in front light
        L(x.outputs[2], p.inputs["Base Color"])
        return m
    h = N("ShaderNodeBsdfHairPrincipled")
    h.parametrization = "COLOR"
    h.inputs["Roughness"].default_value, h.inputs["Radial Roughness"].default_value = .30, .45
    mx = N("ShaderNodeMixShader")
    mx.inputs[0].default_value = physical
    L(a.outputs["Color"], p.inputs["Base Color"]), L(a.outputs["Color"], h.inputs["Color"])
    L(p.outputs[0], mx.inputs[1]), L(h.outputs[0], mx.inputs[2])
    L(mx.outputs[0], nt.nodes["Material Output"].inputs[0])
    return m


def curves_object(name, P, col, radius, m):
    import bpy
    K, Q = P.shape[:2]
    c = bpy.data.hair_curves.new(name)
    c.add_curves([Q]*K)
    c.attributes["position"].data.foreach_set("vector", P.astype(np.float32).ravel())
    r = c.attributes.get("radius") or c.attributes.new("radius", "FLOAT", "POINT")
    r.data.foreach_set("value", np.tile(radius*np.linspace(1, .30, Q)**.6, K).astype(np.float32))
    a = c.attributes.new("hcol", "FLOAT_COLOR", "CURVE")
    a.data.foreach_set("color", np.c_[col, np.ones(K)].astype(np.float32).ravel())
    o = bpy.data.objects.new(name, c)
    bpy.context.scene.collection.objects.link(o)
    c.materials.append(m)
    return o


class Hero:
    """The assembled head in Blender: set an expression, a head turn and a gaze, then render."""

    def __init__(self, density=1.0, level=3, lo=None, look=None):
        import bpy
        from mesh import make_mesh, mat, use_vcol, set_vcol
        look = look or {}
        self.other = lo is not None
        D0 = build(level)
        E = self.E = dict(details(D0, level=level))
        D = self.D = D0 if lo is None else build(level, lo=lo)
        if lo is not None:                                    # someone else: Baba's masks, their own shape and hair
            E["h"] = E["h"]*look.get("wrinkles", .25)
            E["fine"] = E["fine"]*look.get("wrinkles", .25)
            E["beard"], E["moust"] = E["beard"]*min(1, look.get("beard", 0)), E["moust"]*min(1, look.get("moust", 0))
            E["hair"] = 0*E["hair"] if look.get("hair") == "none" else full_scalp(D0["N"].astype(float), look.get("hairline", 0))*2.2
        self.eye_r = 1.0
        self.N, self.F = D["N"].astype(np.float64), D["F"]
        self.C = eye_centres(D)
        rim = np.minimum(*[np.linalg.norm(self.N-c, axis=1) for c in self.C])
        self.disp = (E["ns"] if lo is None else normals(self.N, self.F))*(E["h"]*ss(.158, .215, rim))[:, None]     # folds fade out before the lid edge
        if lo is None:
            self.disp = self.disp+E["d"]
        self.X = {k[2:]: D[k].astype(np.float64) for k in D if k.startswith("x_")}
        if lo is None:
            import skin
            self.ob = make_mesh("face", self.N+self.disp, self.F, skin.material(skin.pictures(D0, E, SKIN)))
            self.ob.data.uv_layers.new(name="UV").data.foreach_set("uv", D["UV"].reshape(-1, 2).astype(np.float32).ravel())
        else:
            col, rough = paint(D0, E, np.array(look.get("skin", SKIN)))
            self.ob = make_mesh("face", self.N+self.disp, self.F, skin_material())
            set_vcol(self.ob, col)
            a = self.ob.data.attributes.new("Rough", "FLOAT", "POINT")
            a.data.foreach_set("value", rough.astype(np.float32))
        a = self.ob.data.attributes.new("rest", "FLOAT_VECTOR", "POINT")
        a.data.foreach_set("vector", self.N.astype(np.float32).ravel())
        self.hairs, hm = {}, hair_material()
        self.wear = []                                        # (object, resting vertices) of anything worn on the neck
        nN = normals(self.N, self.F)
        for k, (q, c, r) in hair_groups(D0, E, density, look=look if lo is not None else None).items():
            self.hairs[k] = (q, curves_object(k, q.points(self.N, nN), c, r*min(2.4, density**-.9), hm))      # fewer hairs in wide shots are thicker: same fullness
        self.eye_r = float(np.linalg.norm(D["h_helper-l-eye"]-D["h_helper-l-eye"].mean(0), axis=1).mean()/.1600)
        em = mat("eye", rough=.22, Coat_Weight=.55, Coat_Roughness=.015, Specular_IOR_Level=.12)
        use_vcol(em)
        ev, ef, ec = eyeball()
        self.eyes = []
        for c in self.C:
            e = make_mesh("eye", ev*self.eye_r, ef, em)
            set_vcol(e, ec)
            self.eyes.append(e)
        if lo is None:                                        # pink flesh in the inner corners
            em2 = mat("corner", (.150, .058, .044), .34, Subsurface_Weight=.3, Subsurface_Scale=.02)
            s_ = Surface(self.N+self.disp, self.F)
            for x in (.182, -.162):
                t, b = s_.cast((x, -4.0, 7.697), np.array([[0, 1.0, 0]]))
                y = float((s_.v[s_.tri[t[0]]]*b[0][:, None]).sum(0)[1]) if t[0] >= 0 else -1.40
                a, z = np.meshgrid(np.linspace(0, 2*np.pi, 20, endpoint=False), np.linspace(-1, 1, 11))
                r = np.sqrt(np.maximum(1-z**2, 0))
                v = np.stack([.026*r*np.cos(a), .022*r*np.sin(a), .015*z], -1).reshape(-1, 3)
                f = [(i*20+j, i*20+(j+1) % 20, (i+1)*20+(j+1) % 20, (i+1)*20+j) for i in range(10) for j in range(20)]
                self.C.append(np.array([x, max(y, -1.42)+.026, 7.697]))
                self.eyes.append(make_mesh("corner", v, f, em2))
        self.pivot = D["j_neck"]*.35+D["j_head"]*.65
        self._lashes(hm)
        self.jaw, self.jawmove = [], {}
        if look.get("teeth", lo is None):
            self._mouth(make_mesh, mat)
        self.set()

    def _lashes(self, m):
        """Short, sparse lashes rooted on the lid edges (strips 1 = lower lid, 2 = upper lid)."""
        rng = np.random.default_rng(12)
        self.lash = []
        for sd, c in zip("lr", self.C):
            for row, count, k in ((2, 95, .80), (1, 60, .45)):
                g = f"helper-{sd}-eyelashes-{row}"
                a = self.D["h_"+g]
                d = np.linalg.norm(a-c, axis=1)
                root, tip = np.where(d < np.median(d))[0], np.where(d >= np.median(d))[0]
                root, tip = root[np.argsort(a[root, 0])], tip[np.argsort(a[tip, 0])]
                t = np.sort(rng.uniform(.04, .96, count))
                L = k*rng.uniform(.55, 1.1, count)
                self.lash.append((g, root, tip, t, L, rng.normal(size=(count, 3))*.006, 1 if row == 2 else -1, c))
        P = np.concatenate(self._lash_points({}, np.eye(3), np.zeros(3)))
        self.lash_ob = curves_object("lashes", P, np.tile([.018, .014, .012], (len(P), 1))*rng.uniform(.6, 2.2, (len(P), 1)), .00042, m)

    def _lash_points(self, expr, R, pivot):
        out = []
        for g, root, tip, t, L, jit, sg, c in self.lash:
            a = self.D["h_"+g]+sum((w*self.D[f"hx_{g}_{k}"] for k, w in expr.items()), 0*self.D["h_"+g])
            q = np.linspace(0, 1, len(root)), np.linspace(0, 1, len(tip))
            p = np.stack([np.interp(t, q[0], a[root, k]) for k in range(3)], 1)
            e = np.stack([np.interp(t, q[1], a[tip, k]) for k in range(3)], 1)
            r = p-c                                                   # seat the root on the eyeball surface
            p = c+r/np.linalg.norm(r, axis=1, keepdims=True)*.1535*self.eye_r
            d = (e-p)*L[:, None]+jit
            s_ = np.linspace(0, 1, 5)[None, :, None]
            x = p[:, None]+d[:, None]*s_+np.array([0, 0, sg*.016])*L[:, None, None]*s_**2
            out.append((x-pivot) @ R.T+pivot)
        return out

    def _mouth(self, make_mesh, mat):
        """Teeth, gums and tongue; the lower set travels with the jaw."""
        from sdf import Grid, union
        D = self.D
        up, lo = D["h_helper-upper-teeth"], D["h_helper-lower-teeth"]
        tm = mat("teeth", (.37, .30, .21), .30, Subsurface_Weight=.12, Subsurface_Scale=.02)
        gm = mat("gum", (.36, .085, .075), .35, Subsurface_Weight=.2, Subsurface_Scale=.03)
        self.jaw = []
        yf, zc = min(up[:, 1].min(), lo[:, 1].min())+.045, .5*(up[:, 2].min()+lo[:, 2].max())
        widths = [.082, .066, .074, .070, .070, .096, .096]
        for top in (True, False):
            g = Grid((-.46, yf-.10, zc-.36), (.46, yf+.62, zc+.36), .0085)
            sg = 1 if top else -1
            a, b, k = (.335, .56, 1.0) if top else (.310, .53, .84)
            d, gum, arc = None, None, 0.0
            for i, w in enumerate(widths):
                w = w*k
                arc += w/2
                t = arc/.40                                       # walk along the dental arch
                arc += w/2+.002
                for s_ in (1, -1):
                    c = (s_*a*np.sin(t), yf+(0 if top else .028)+b*(1-np.cos(t)), zc+(.088 if top else -.126))              # lower row sits behind the lip: only a hint shows, even on a wide "aa"
                    e = g.ellipsoid(c, (w*.60, .040+.018*(i > 3), (.076 if top else .070)-.008*(i > 3)), np.array(Rot.from_euler("z", s_*np.degrees(np.arctan2(b*np.sin(t), a*np.cos(t))), degrees=True).as_matrix()))
                    d = e if d is None else union(d, e, .010)
                    q = g.sphere((c[0]*.98, c[1]+.012, c[2]+sg*.070), .062)
                    gum = q if gum is None else union(gum, q, .04)
            objs = [make_mesh("teeth", *g.mesh(d), tm), make_mesh("gum", *g.mesh(gum), gm)]
            if not top:
                g = Grid((-.34, yf, zc-.40), (.34, yf+.95, zc+.14), .014)
                tg = union(g.ellipsoid((0, yf+.36, zc-.120), (.215, .30, .075)), g.ellipsoid((0, yf+.62, zc-.14), (.23, .30, .16)), .10)
                objs.append(make_mesh("tongue", *g.mesh(tg+.006*np.sin(38*g.x)*np.sin(33*g.y)), mat("tongue", (.42, .12, .105), .38, Subsurface_Weight=.25, Subsurface_Scale=.04)))
            self.jaw += [(o, top) for o in objs]
        self.jawmove = {k[len("hx_helper-lower-teeth_"):]: D[k].mean(0) for k in D if k.startswith("hx_helper-lower-teeth_")}

    def shape(self, expr):
        v = self.N+self.disp
        for k, w in expr.items():
            if abs(w) > 1e-4 and not (k == "calm" and self.other):
                v = v+self.X[k]*w
        g = expr.get("smile", 0)-.28
        if g > 0 and not self.other:
            v = v+self.E["grin"]*g
        return keep_off_eyes(v, self.F, self.C[:2], .1525*self.eye_r)

    def set(self, expr=None, turn=(0, 0, 0), gaze=(0, 0), only=None):
        """turn = (pitch, roll, yaw) degrees ; gaze = (yaw, pitch) degrees relative to the head"""
        v = self.shape(REST if expr is None else expr)
        R = Rot.from_euler("xyz", turn, degrees=True).as_matrix()
        nz = self.D["j_neck"][2]-6.52
        w = ss(6.35+nz, 7.25+nz, self.N[:, 2]+.35*ss(-.9, .1, self.N[:, 1]))[:, None]      # the neck twists smoothly below the skull
        v = v*(1-w)+((v-self.pivot) @ R.T+self.pivot)*w
        self.v = v
        self.ob.data.vertices.foreach_set("co", v.astype(np.float32).ravel())
        self.ob.data.update()
        for o, V in self.wear:                                 # a collar moves with the neck it sits on
            k = ss(6.35+nz, 7.25+nz, V[:, 2]+.35*ss(-.9, .1, V[:, 1]))[:, None]
            o.data.vertices.foreach_set("co", (V*(1-k)+((V-self.pivot) @ R.T+self.pivot)*k).astype(np.float32).ravel())
            o.data.update()
        n = normals(v, self.F)
        for k, (q, o) in self.hairs.items():
            if only is None or k in only:
                o.data.attributes["position"].data.foreach_set("vector", q.points(v, n).astype(np.float32).ravel())
                o.data.update_tag()
        for e, c in zip(self.eyes, self.C):
            e.location = R @ (c-self.pivot)+self.pivot
            g = Rot.from_euler("xz", [-gaze[1], gaze[0]], degrees=True) if e.name.startswith("eye") else Rot.identity()
            e.rotation_euler = (Rot.from_matrix(R)*g).as_euler("xyz")
        self.lash_ob.data.attributes["position"].data.foreach_set("vector", np.concatenate(self._lash_points(REST if expr is None else expr, R, self.pivot)).astype(np.float32).ravel())
        self.lash_ob.data.update_tag()
        m = 1.2*sum((w_*self.jawmove.get(k, 0) for k, w_ in (REST if expr is None else expr).items()), np.zeros(3))
        for o, top in self.jaw:
            t = np.zeros(3) if top else m
            o.rotation_euler = Rot.from_matrix(R).as_euler("xyz")
            o.location = self.pivot-R @ self.pivot+R @ t
        self.R = R
        return self

    def look_at(self, cam):
        c = np.mean([self.R @ (c-self.pivot)+self.pivot for c in self.C[:2]], 0)
        d = self.R.T @ (np.array(cam, float)-c)
        return float(np.clip(np.degrees(np.arctan2(d[0], -d[1])), -28, 28)), float(np.clip(np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1]))), -16, 16))
