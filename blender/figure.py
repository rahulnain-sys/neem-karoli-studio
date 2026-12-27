"""Baba, complete: head, hands and feet, clothes, on his seat. Pose him, turn his head, let him speak, light him."""
import numpy as np
import hero, human as H, poses, outfit
from hero import ss


def _attr(ob, name, a, kind="FLOAT"):
    d = ob.data.attributes.new(name, kind, "POINT")
    d.data.foreach_set("vector" if kind == "FLOAT_VECTOR" else "value", np.asarray(a, np.float32).ravel())


def _smooth(ob, levels=1, thick=0.0, offset=0.0):
    m = ob.modifiers.new("s", "SUBSURF")
    m.levels = m.render_levels = levels
    if thick:
        t = ob.modifiers.new("t", "SOLIDIFY")
        t.thickness, t.offset, t.use_even_offset = thick, offset, False
    return ob


def body_skin(lo, ids, q, x, level=2, skin=hero.SKIN):
    """Everything below the neck: hands get creases, paler palms and nails."""
    v, F, _ = hero.subdivide(x[ids], q, level)
    rest = hero.subdivide(lo[ids], q, level)[0]
    n = hero.normals(rest, F)
    order, _, W = H.rig()
    b = np.array(order)[np.asarray(W.argmax(1)).ravel()][ids]
    P = H.bone_points(lo)
    up = lambda a: hero.subdivide(np.c_[a, a, a], q, level)[0][:, 0]
    hand = up(np.array([w.startswith(("wrist", "finger", "metacarpal")) for w in b], float))
    foot = up(np.array([w.startswith(("foot", "toe")) for w in b], float))
    palm = np.zeros(len(rest))
    for sd, k in (("R", 1), ("L", -1)):
        wr, i1, l1 = P["wrist."+sd][0], P["finger2-1."+sd][0], P["finger5-1."+sd][0]
        m = np.cross(i1-wr, l1-wr)*k
        side = rest[:, 0]*(-1 if sd == "R" else 1) > 0
        palm = np.maximum(palm, side*ss(-.05, .45, n @ (m/np.linalg.norm(m))))
    nails = sum(np.clip(up(H.mask(m)[ids]), 0, 1) for m in ("fingernails", "toenails"))
    m1, m2, m3 = hero.value_noise(rest*2.6, 1), hero.value_noise(rest*8, 2), hero.value_noise(rest*26, 3, 3)
    col = np.tile(skin*[.90, .88, .86], (len(v), 1))*(1+.26*(m1-.5)+.24*(m2-.5)+.18*(m3-.5))[:, None]
    mix = lambda w, c: col*(1-np.clip(w, 0, 1)[:, None])+np.asarray(c)*np.clip(w, 0, 1)[:, None]
    col = mix(.62*hand*palm, skin*[1.22, 1.16, 1.12])
    col = mix(.45*foot*ss(.2, .8, -n[:, 2]), skin*[1.12, 1.02, .95])
    knuckle = np.zeros(len(rest))
    for k, (a, _) in P.items():
        if k.startswith("finger") and not k.startswith("finger1"):
            d = np.linalg.norm(rest-a, axis=1)
            knuckle = np.maximum(knuckle, np.exp(-(d/.10)**2)*(1-palm))
    col = mix(.40*knuckle, skin*[.62, .50, .45])
    col = mix(.85*ss(.35, .8, nails), np.array([.56, .33, .25]))
    rough = .58-.16*ss(.4, .8, nails)+.10*(m3-.5)
    disp = .010*knuckle*np.sin(95*(rest @ np.array([.5, .3, .8])))*(1-palm)
    return v+hero.normals(v, F)*disp[:, None], F, rest, np.clip(col, .002, 1), rough


def under(V, out, blanket, faces, gap=.085):
    """Keep clothes below the blanket that lies on them: vertices that touch or pierce it are pressed inwards."""
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    t = BVHTree.FromPolygons([tuple(p) for p in blanket], [tuple(int(i) for i in f) for f in faces])
    V = V.copy()
    for i, (p, o) in enumerate(zip(V, out)):
        q = t.find_nearest(Vector(p), .5)[0]
        if q is None:
            continue
        d = p-np.array(q)
        h = d @ o
        side = np.linalg.norm(d-h*o)
        if h > -gap:
            V[i] = p-o*(h+gap)*(1-ss(.03, .16, side))
    return V


def pierced(V, blanket, faces, core=(0, -.2, 5.0)):
    """Which points lie on the outer side of the blanket that should cover them."""
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    t = BVHTree.FromPolygons([tuple(p) for p in blanket], [tuple(int(i) for i in f) for f in faces])
    out = np.zeros(len(V), bool)
    for i, p in enumerate(V):
        q, n, _, _ = t.find_nearest(Vector(p), .45)
        if q is None:
            continue
        q, n = np.array(q), np.array(n)
        n = n*np.sign(n @ (q-np.array(core)))
        d = p-q
        h = d @ n
        out[i] = h > -.045 and np.linalg.norm(d-h*n) < .05
    return out


def tuck_in(D, blanket, faces, rows=44, gap=.11):
    """Standing: folds of the dhoti that came through the blanket at the back are drawn in below it."""
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    from scipy.ndimage import gaussian_filter, maximum_filter
    t = BVHTree.FromPolygons([tuple(p) for p in blanket], [tuple(int(i) for i in f) for f in faces])
    axis = np.array([0, np.median(D[:, 1]), 0])
    d = axis-D*[1, 1, 0]
    L = np.linalg.norm(d, axis=1)
    d /= L[:, None]
    a = np.zeros(len(D))
    for i, (p, q) in enumerate(zip(D, d)):
        h = t.ray_cast(Vector(p), Vector(q), float(L[i]))
        if h[0] is not None and h[3] < .8:                       # the blanket lies between this point and the body
            a[i] = h[3]+gap
            continue
        h = t.ray_cast(Vector(p), Vector(-q), gap)
        if h[0] is not None:
            a[i] = gap-h[3]
    g = a.reshape(-1, rows)
    g = np.maximum(g, gaussian_filter(maximum_filter(g, (7, 5), mode=("wrap", "nearest")), (2.5, 2), mode=("wrap", "nearest")))
    return D+d*g.reshape(-1, 1)


class Figure:
    def __init__(self, pose="seated", style="shoulder", density=1.0, fuzz=0, clothes=True):
        import bpy
        from mesh import make_mesh, set_vcol, mat
        self.pose = pose
        self.head = hero.Hero(density)
        lo = hero.low_shape()
        self.P = H.bone_points(lo)
        turns = poses.make(pose, self.P)
        x, self.M = H.pose(lo, turns)
        self.lo, self.x = lo, x
        _, F, _, _, _, FG = H.base()
        f = FG["body"]
        c = lo[F[f]].mean(1)
        f = f[~((c[:, 2] > 6.02) & (np.abs(c[:, 0]) < 1.15))]
        if clothes:                                              # hands that rest under the blanket are not built at all
            order, _, W = H.rig()
            b = np.array(order)[np.asarray(W.argmax(1)).ravel()]
            covered = "RL" if style == "shoulder" else "L" if pose.endswith(("bless", "teach")) else ""
            gone = np.array([n[-1:] in covered and n[-2:-1] == "." and n.startswith(("lowerarm", "wrist", "finger", "metacarpal")) for n in b])
            inside = np.array([n.startswith(("spine", "breast", "clavicle", "shoulder", "upperarm", "pelvis", "root")) for n in b]) & (lo[:, 2] < 5.45)
            for sd in "RL":                                      # skin that the kurta covers cannot show through it
                inside |= np.array([n.startswith("lowerarm") and n.endswith(sd) for n in b]) & (outfit._forearm(lo, sd) < (.42 if sd == "R" else .02))
            f = f[~(gone | inside)[F[f]].any(1)]
        ids, inv = np.unique(F[f], return_inverse=True)
        v, bf, rest, col, rough = body_skin(lo, ids, inv.reshape(-1, 4), x)
        if clothes:                                              # below the high-neck
            k = (rest[:, 2] > 5.25) & (np.abs(rest[:, 0]) < 1.6)
            col[k], rough[k] = outfit.JERSEY, .95
        self.body = make_mesh("body", v, bf, hero.skin_material("skin_body"))
        set_vcol(self.body, col)
        _attr(self.body, "Rough", rough)
        _attr(self.body, "rest", rest, "FLOAT_VECTOR")
        if not clothes:
            return
        V, Q = outfit.high_neck(self.head.N+self.head.disp, self.head.F)
        self.jersey = make_mesh("jersey", V, Q, outfit.knit_material())
        self.head.wear.append((self.jersey, V))
        o = self.o = outfit.dress(pose, style)
        self.floor = float(o["floor"])
        cotton = outfit.cotton_material()
        self.kurta = _smooth(make_mesh("kurta", o["kurta"], o["kurta_f"], cotton), 2, .022, 1)
        joint = lambda b_: (self.M[b_] @ np.r_[self.P[b_][0], 1])[:3]
        kv, kf = np.asarray(o["kurta"], float), o["kurta_f"]
        tuck = style == "open"
        trims, loops = outfit.trims(kv, kf, joint("neck01"))
        edge = outfit.cuff(kv, loops, joint("wrist.R"), joint("lowerarm01.R"))
        self.trims = []
        if tuck:
            bl = np.asarray(o["blanket"], float), o["blanket_f"]
            kv = under(kv, hero.normals(kv, kf), *bl)
            self.kurta.data.vertices.foreach_set("co", kv.astype(np.float32).ravel())
            c = joint("neck01")*[1, 1, 0]
            flat = lambda V: (V*[1, 1, 0]-c)/np.linalg.norm(V*[1, 1, 0]-c, axis=1, keepdims=True)
            trims = [(k, under(V, flat(V), *bl) if k == "cloth" else V, Q) for k, V, Q in trims]
        for i, (kind, V, Q) in enumerate(trims):                 # parts of the collar that would come through the blanket are left out
            if kind == "cloth":
                trims[i] = kind, V, Q[~pierced(V, np.asarray(o["blanket"], float), o["blanket_f"])[Q].any(1)]
        for kind, V, Q in trims+([edge] if edge else []):
            m = cotton if kind == "cloth" else mat("button", (.50, .42, .30), .35)
            self.trims.append((make_mesh(kind, V, Q, m), np.asarray(V, float)))
        dv = np.asarray(o["dhoti"], float)
        if pose.startswith("stand"):
            dv = tuck_in(dv, np.asarray(o["blanket"], float), o["blanket_f"])
        self.dhoti = _smooth(make_mesh("dhoti", dv, o["dhoti_f"], cotton), 1, .018, 0)
        w, h = o["size"]
        self.blanket = make_mesh("blanket", o["blanket"], o["blanket_f"], outfit.wool_material(w, h))
        l = self.blanket.data.uv_layers.new(name="UV")
        li = np.empty(len(self.blanket.data.loops), np.int32)
        self.blanket.data.loops.foreach_get("vertex_index", li)
        uv = o["blanket_uv"][li]
        l.data.foreach_set("uv", np.c_[uv[:, 0]/w+.5, 1-uv[:, 1]/h].astype(np.float32).ravel())
        _smooth(self.blanket, 1, .045, 0)
        self.fringe(hero.hair_material("yarn"))
        if fuzz:
            self.wool(fuzz)
        self.cloth0 = dict(kurta=kv, blanket=np.asarray(o["blanket"], float))

    def fringe(self, m, gap=.085, length=.46):
        """Twisted tassels along both short ends of the blanket."""
        o = self.o
        X, UV = np.asarray(o["blanket"], float), np.asarray(o["blanket_uv"], float)
        rng = np.random.default_rng(4)
        P, C = [], []
        a, _ = outfit.tartan(*o["size"], px=1)
        for s_ in (-1, 1):
            e = np.where(np.abs(UV[:, 0]-s_*o["size"][0]/2) < 1e-3)[0]
            e = e[np.argsort(UV[e, 1])]
            i = np.where(np.abs(np.abs(UV[:, 0])-np.sort(np.unique(np.abs(UV[:, 0])))[-2]) < 1e-3)[0]
            i = i[np.sign(UV[i, 0]) == s_]
            i = i[np.argsort(UV[i, 1])]
            t = np.arange(gap/2, o["size"][1], gap)
            root = np.stack([np.interp(t, UV[e, 1], X[e, k]) for k in range(3)], 1)
            inner = np.stack([np.interp(t, UV[i, 1], X[i, k]) for k in range(3)], 1)
            d = root-inner
            d /= np.linalg.norm(d, axis=1, keepdims=True)+1e-9
            for r_, u, tt in zip(root, d, t):
                c = a[min(int(tt/.0092), a.shape[0]-1), 0 if s_ < 0 else -1]
                for _ in range(7):
                    j = rng.normal(size=3)*.10
                    q = np.linspace(0, 1, 7)[:, None]
                    p = r_+(u+j)*q*length*rng.uniform(.8, 1.05)
                    p[:, 2] -= (q[:, 0]**1.6)*length*.55
                    p[:, 2] = np.maximum(p[:, 2], self.floor+.03+.02*rng.random())
                    P.append(p+rng.normal(size=3)*.012)
                    C.append(c*rng.uniform(.8, 1.35))
        self.tassels = hero.curves_object("fringe", np.array(P), np.clip(np.array(C), .004, 1), .0085, m)

    def wool(self, count=60000):
        """Loose fibres standing off the blanket: the soft halo of real wool."""
        o = self.o
        X, F, UV = np.asarray(o["blanket"], float), o["blanket_f"], np.asarray(o["blanket_uv"], float)
        rng = np.random.default_rng(9)
        count = int(count*2.2)
        n = hero.normals(X, F)
        v2, f2, _ = hero.subdivide(X, F, 1)
        uv2 = hero.subdivide(np.c_[UV, UV[:, :1]], F, 1)[0][:, :2]
        n = hero.normals(v2, f2)
        q = hero.Strands(v2, f2, n, np.ones(len(v2)), count, rng)
        flip = rng.random(count) < .5
        q.nrm[flip] *= -1
        flow = rng.normal(size=(count, 3))
        q.root = q.root+q.nrm*.021
        L = rng.gamma(2.0, .0075, count)+.010
        q.grow(flow, .62, L, rng, 5, .5, .35)
        a, _ = outfit.tartan(*o["size"], px=1)
        w, h = o["size"]
        uv = q.at(uv2)
        c = a[np.clip(((uv[:, 1])/h*a.shape[0]).astype(int), 0, a.shape[0]-1), np.clip(((uv[:, 0]/w+.5)*a.shape[1]).astype(int), 0, a.shape[1]-1)]
        self.fibres = hero.curves_object("fibres", q.root[:, None]+q.off, np.clip(c*1.05+.006, .004, 1), .0009, hero.hair_material("fibre"))

    def breathe(self, a):
        """a in -1..1: chest and shoulders rise a little."""
        for ob, X in [(self.kurta, self.cloth0["kurta"]), (self.blanket, self.cloth0["blanket"])]+self.trims:
            w = ss(1.0, 4.6, X[:, 2])*ss(7.2, 6.2, X[:, 2])
            Y = X+np.c_[X[:, 0]*.006, -.020*np.ones(len(X)), .016*np.ones(len(X))]*(a*w)[:, None]
            ob.data.vertices.foreach_set("co", Y.astype(np.float32).ravel())
            ob.data.update()
