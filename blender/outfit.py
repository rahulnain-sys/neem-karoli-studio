"""Baba's clothes: cotton kurta, dhoti and the wool blanket, each simulated on the posed body and cached per pose."""
import os, sys
import numpy as np
import hero, human as H, poses, drape

CACHE = hero.CACHE


# ------------------------------------------------------------------ wool
# colours and stripe widths (decimetres) measured on the photograph of Baba by the river at Kainchi
NAVY, STEEL, SKY, RED, CREAM = (.0062, .0088, .0240), (.040, .086, .150), (.088, .180, .310), (.330, .0170, .0230), (.400, .385, .360)
SETT = [(NAVY, .98), (SKY, .35), (STEEL, .20), (CREAM, .15), (RED, .32), (CREAM, .15), (STEEL, .42), (CREAM, .15), (RED, .32), (CREAM, .15), (STEEL, .62)]


def tartan(width, height, thread=.0092, px=2, seed=0):
    """Soft, brushed wool tartan at thread level. Returns (albedo, height map) with v running down."""
    period = sum(w for _, w in SETT)

    def yarn(L):
        n = int(L/thread)
        t = (np.arange(n)+.5)*thread % period
        e = np.cumsum([w for _, w in SETT])
        return np.array([c for c, _ in SETT])[np.searchsorted(e, t)]
    rng = np.random.default_rng(seed)
    U, V = yarn(width), yarn(height)
    nu, nv = len(U), len(V)
    U = U*rng.uniform(.80, 1.22, (nu, 1))
    V = V*rng.uniform(.80, 1.22, (nv, 1))
    j, i = np.meshgrid(np.arange(nu), np.arange(nv))
    over = ((i+j) % 4) < 2                                             # 2/2 twill
    img = np.where(over[..., None], U[None], V[:, None])
    img = img*rng.uniform(.72, 1.30, (nv, nu, 1))                      # heathered wool
    import cv2
    img = img.astype(np.float32)
    img = .15*img+.85*cv2.GaussianBlur(img, (0, 0), 1.9)              # brushed wool: neighbouring yarns felt into each other
    img *= 1+.55*(cv2.GaussianBlur(rng.random((nv, nu, 1)).astype(np.float32), (0, 0), 1.6)[..., None]-.5)*2.2
    fibre = rng.random((nv, nu)) < .085
    img[fibre] = img[fibre]*.6+np.array([.17, .155, .15])*.34*rng.uniform(.1, 1, (fibre.sum(), 1))
    h = np.where(over, 1.0, .35)
    img, h = np.repeat(np.repeat(img, px, 0), px, 1), np.repeat(np.repeat(h, px, 0), px, 1)
    y, x = np.mgrid[:h.shape[0], :h.shape[1]]
    prof = np.where(np.repeat(np.repeat(over, px, 0), px, 1), np.sin(np.pi*((x % px)+.5)/px), np.sin(np.pi*((y % px)+.5)/px))
    return img.astype(np.float32), (h*(.6+.4*prof)).astype(np.float32)


def image(name, a, color=True):
    import bpy
    h, w = a.shape[:2]
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, -1)
    im = bpy.data.images.new(name, w, h, float_buffer=True)
    im.colorspace_settings.name = "Linear Rec.709" if color else "Non-Color"
    im.pixels.foreach_set(np.concatenate([a[::-1], np.ones((h, w, 1), np.float32)], -1).astype(np.float32).ravel())
    im.pack()
    return im


def wool_material(width, height):
    import bpy
    from mesh import mat
    m = mat("wool", rough=.95, Sheen_Weight=.55, Sheen_Roughness=.45)
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Specular IOR Level"].default_value = .15
    b.inputs["Sheen Tint"].default_value = (.75, .72, .70, 1)
    a, h = tartan(width, height)
    N, L = nt.nodes.new, nt.links.new
    c, k, uv = N("ShaderNodeTexImage"), N("ShaderNodeTexImage"), N("ShaderNodeUVMap")
    c.image, k.image = image("tartan", a), image("weave", h, False)
    n = N("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = 28, 5
    b1, b2 = N("ShaderNodeBump"), N("ShaderNodeBump")
    b1.inputs["Strength"].default_value, b1.inputs["Distance"].default_value = .22, .005
    b2.inputs["Strength"].default_value, b2.inputs["Distance"].default_value = .35, .012
    for t in (c, k):
        L(uv.outputs[0], t.inputs["Vector"])
    L(c.outputs["Color"], b.inputs["Base Color"])
    L(k.outputs["Color"], b1.inputs["Height"]), L(n.outputs[0], b2.inputs["Height"])
    L(b1.outputs[0], b2.inputs["Normal"]), L(b2.outputs[0], b.inputs["Normal"])
    return m


def cotton_material(color=(1.0, .955, .87)):
    """Hand-spun khadi: warm off-white (never blown out), with thread-level weave and soft creases from wear."""
    import pbr
    m = pbr.material("rough_linen", 1.25, 1.1, tint=color, sat=0, bright=1.14, rough=.92, Sheen_Weight=.22, Subsurface_Weight=.06, Subsurface_Scale=.03)
    if "creases" in m:
        return m
    m["creases"] = 1
    nt = m.node_tree
    N, L = nt.nodes.new, nt.links.new
    b = nt.nodes["Principled BSDF"]
    tc, mp = N("ShaderNodeTexCoord"), N("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.0, 1.0, .38)                          # creases hang downwards
    n, r, k = N("ShaderNodeTexNoise"), N("ShaderNodeMath"), N("ShaderNodeBump")
    n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Distortion"].default_value = 2.1, 3, 1.1
    r.operation = "SMOOTH_MIN"
    r.inputs[1].default_value, r.inputs[2].default_value = .55, .12              # ridged: sharp valleys, soft tops
    k.inputs["Strength"].default_value, k.inputs["Distance"].default_value = .5, .16
    L(tc.outputs["Object"], mp.inputs[0]), L(mp.outputs[0], n.inputs["Vector"]), L(n.outputs[0], r.inputs[0]), L(r.outputs[0], k.inputs["Height"])
    old = b.inputs["Normal"].links
    if old:
        L(old[0].from_socket, k.inputs["Normal"])
    L(k.outputs[0], b.inputs["Normal"])
    return m


# ------------------------------------------------------------------ garments
def _bones(v):
    order, _, W = H.rig()
    return np.array(order)[np.asarray(W.argmax(1)).ravel()]


def _forearm(v, sd):
    """0 at the elbow, 1 at the wrist, for every vertex."""
    P = H.bone_points(v)
    a, w = P["lowerarm01."+sd][0], P["wrist."+sd][0]
    return ((v-a) @ (w-a))/((w-a) @ (w-a))


def cut_kurta(v):
    """Pattern of the kurta on the body mesh: torso, right sleeve to the wrist, left sleeve to the elbow (it stays in the blanket)."""
    _, F, _, _, _, FG = H.base()
    b = _bones(v)
    ok = np.array([n.startswith(("spine", "breast", "clavicle", "shoulder", "upperarm", "pelvis", "root", "lowerarm")) for n in b])
    for sd, end in (("R", .86), ("L", .10)):
        ok &= ~(np.array([n.startswith("lowerarm") and n.endswith(sd) for n in b]) & (_forearm(v, sd) > end))
    y = np.clip((v[:, 1]+.60)/.95, 0, 1)                                       # close round neck: lower in front, high behind
    ok &= ~((v[:, 2] > 6.00+.42*y*y*(3-2*y)+.30*(np.abs(v[:, 0])/1.02)**4.4) & (np.abs(v[:, 0]) < 1.25)) & (v[:, 2] > -.35)
    f = F[FG["body"]]
    f = f[ok[f].all(1)]
    ids, inv = np.unique(f, return_inverse=True)
    return ids, _even(v[ids], inv.reshape(-1, 4))


def _even(p, q, tiny=.115):
    """Melt anatomical detail (navel, nipples) in the body mesh into single points: cloth sewn from such tiny
    patches knots up in the simulation. Faces that collapse are dropped, unused points are left loose."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.unique(np.sort(np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]]), 1), axis=0)
    L = np.linalg.norm(p[e[:, 0]]-p[e[:, 1]], axis=1)
    front = (p[:, 1] < 0) & (np.abs(p[:, 0]) < 1.9) & (p[:, 2] < 5.6)
    k = (L < tiny) & front[e].all(1)
    _, c = connected_components(coo_matrix((np.ones(k.sum()), (e[k, 0], e[k, 1])), (len(p),)*2), directed=False)
    first = np.full(c.max()+1, -1)
    for i in np.argsort(np.linalg.norm(p-0, axis=1))[::-1]:
        first[c[i]] = i
    q = first[c][q]
    out = []
    for f in q:
        u = [a for i, a in enumerate(f) if a != f[i-1]]
        if len(set(u)) == len(u) and len(u) >= 3:
            out.append(u if len(u) == 4 else [u[0], u[1], u[2], u[2]])
    return np.array(out)


def drape_on(v, x, ids, q):
    """The pattern sewn loosely around the body in the shape x: room at the belly and in the sleeves, edges cut clean."""
    from scipy.sparse import coo_matrix
    b = _bones(v)[ids]
    p, r = x[ids].copy(), v[ids]
    e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]])
    A = coo_matrix((np.ones(2*len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (len(ids),)*2).tocsr()
    A.data[:] = 1
    d = np.asarray(A.sum(1))
    n = hero.normals(p, q)
    for _ in range(14):
        n = (A @ n)/d
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    for _ in range(8):
        p = .5*p+.5*(A @ p)/d
    sleeve = np.array([k.startswith(("lowerarm", "upperarm")) for k in b], float)[:, None]
    for _ in range(6):
        sleeve = .5*sleeve+.5*(A @ sleeve)/d
    belly = hero.ss(5.3, 3.4, r[:, 2])[:, None]*(1-sleeve)
    p = p+n*(.13+.17*belly+.13*sleeve)
    for l in boundary(p, q):                                                   # tailor's edges: no stair-steps from the body mesh
        for _ in range(12):
            p[l] = .5*p[l]+.25*(p[np.roll(l, 1)]+p[np.roll(l, -1)])
    return p


def shirt(v, x, nk):
    """Kurta cut for straight arms and simulated on the posed body: like real cotton it bunches where the arm bends,
    gathers at the armpit and hangs loose at the belly. The hand is left out of the body it falls on."""
    import bpy
    b = _bones(v)
    hand = np.array([n.startswith(("wrist", "finger", "metacarpal")) for n in b])
    y = x.copy()
    for sd in (".R", ".L"):                                       # fold each hand into its wrist, so the body stays closed
        k = hand & np.array([n.endswith(sd) for n in b])
        w = x[np.array([n == "lowerarm02"+sd for n in b])]
        tip = w[np.argsort(np.linalg.norm(w-x[k].mean(0), axis=1))[:12]].mean(0)
        y[k] = tip+(x[k]-tip)*.04
    bv, bf, _, _ = H.submesh(y)
    skin = drape.as_collider(drape.collider(bv, bf, .13, .015), 10, .04)
    ids, q = cut_kurta(v)
    used, q = np.unique(q, return_inverse=True)
    ids, q = ids[used], q.reshape(-1, 4)
    kv, kf, _ = hero.subdivide(drape_on(v, x, ids, q), q, 1)
    flat, _, _ = hero.subdivide(drape_on(v, v, ids, q), q, 1)       # the cloth's own size, as cut
    c = flat.mean(0)
    flat = (flat-c)*[1.10, 1.10, 1.13]+c
    kv = kv+hero.normals(kv, kf)*(.05*(hero.value_noise(kv*1.3, 4)-.4))[:, None]
    top = np.where(kv[:, 2] > nk[2]-.50)[0]
    kv = drape.simulate(kv, kf, [(top, .85, None)], rest=flat, frames=56, mass=.14, bend=.05, stiff=14, selfcol=True, gap=.03)
    bpy.data.objects.remove(skin)
    return kv, kf


def boundary(p, q):
    """Open edges of a mesh as ordered loops of vertex ids, highest first."""
    e = np.sort(np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]]), 1)
    u, c = np.unique(e[e[:, 0] != e[:, 1]], axis=0, return_counts=True)
    nb = {}
    for a, b in u[c == 1]:
        nb.setdefault(a, []).append(b), nb.setdefault(b, []).append(a)
    loops, seen = [], set()
    for a in nb:
        if a in seen:
            continue
        L, k = [a], a
        seen.add(a)
        while True:
            n = [t for t in nb[k] if t not in seen]
            if not n:
                break
            k = n[0]
            L.append(k), seen.add(k)
        loops.append(np.array(L))
    return sorted((l for l in loops if len(l) > 12), key=lambda l: -p[l, 2].mean())


JERSEY = (.225, .0095, .0140)                                                 # deep red, measured on the photograph by the river


def high_neck(N, F, ribs=104, per=8, rows=22):
    """The red ribbed high-neck he wears below everything: a knitted tube laid on the skin of the neck (N, F at rest)."""
    from mathutils import Vector
    from scipy.ndimage import gaussian_filter
    t = hero.Surface(N, F).tree
    m = ribs*per
    a = np.linspace(0, 2*np.pi, m, endpoint=False)
    dx, dy = np.sin(a), -np.cos(a)                                             # a = 0 is the throat
    lo, hi = 6.075-.105*np.cos(a), 6.735-.150*np.cos(a)                         # lower in front, higher at the nape
    s = np.linspace(0, 1, rows)[:, None]
    Z = lo*(1-s)+hi*s
    Y0 = -.20-.16*(Z-6.0)
    r = np.full(Z.shape, np.nan)
    for i in range(rows):
        for j in range(0, m, 4):
            h = t.ray_cast(Vector((0, Y0[i, j], Z[i, j])), Vector((dx[j], dy[j], 0)), 1.6)
            if h[0] is not None:
                r[i, j] = h[3]
    for i in range(rows):                                                      # fill between the rays and over any gap
        k = np.where(np.isfinite(r[i]))[0]
        r[i] = np.interp(np.arange(m), np.r_[k-m, k, k+m], np.tile(r[i, k], 3))
    for i in range(1, rows):                                                   # stay on the neck: do not climb out along the chin
        r[i] = np.minimum(r[i], r[i-1]+.012)
    r = gaussian_filter(np.minimum(r, 1.12), (1.2, 14), mode=("nearest", "wrap"))
    e = np.linspace(0, 1, rows)[:, None]
    off = .046+.016*hero.ss(.80, 1.0, e)
    rib = .011*np.cos(ribs*a)[None]*(1-.55*hero.ss(.90, 1.0, e))
    P = [np.stack([dx*(r[i]+off[i]+rib[i]), Y0[i]+dy*(r[i]+off[i]+rib[i]), Z[i]], 1) for i in range(rows)]
    for up, inw in ((.016, .016), (.018, .040), (.004, .058), (-.05, .066)):   # rolled edge that turns in to the skin
        q = r[-1]+off[-1]+.4*rib[-1]-inw
        P.append(np.stack([dx*q, Y0[-1]+dy*q, Z[-1]+up], 1))
    n = len(P)
    i, j = np.meshgrid(np.arange(n-1), np.arange(m), indexing="ij")
    g = lambda i, j: (i*m+j % m).ravel()
    return np.concatenate(P), np.stack([g(i, j), g(i, j+1), g(i+1, j+1), g(i+1, j)], 1)


def knit_material(color=JERSEY):
    """Soft wool knit."""
    from mesh import mat
    m = mat("knit", color, .95, Sheen_Weight=.45, Sheen_Roughness=.5)
    nt = m.node_tree
    N, L = nt.nodes.new, nt.links.new
    b = nt.nodes["Principled BSDF"]
    b.inputs["Specular IOR Level"].default_value = .15
    b.inputs["Sheen Tint"].default_value = (.85, .45, .42, 1)
    n, k = N("ShaderNodeTexNoise"), N("ShaderNodeBump")
    n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = 46, 4
    k.inputs["Strength"].default_value, k.inputs["Distance"].default_value = .5, .006
    L(n.outputs[0], k.inputs["Height"]), L(k.outputs[0], b.inputs["Normal"])
    return m


def _loop(p, l, n=160, smooth=14):
    """A boundary loop as an even, smooth closed curve."""
    L = p[l]
    for _ in range(smooth):
        L = .5*L+.25*(np.roll(L, 1, 0)+np.roll(L, -1, 0))
    c = np.r_[L, L[:1]]
    s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    t = np.linspace(0, s_[-1], n, endpoint=False)
    return np.stack([np.interp(t, s_, c[:, k]) for k in range(3)], 1)


def _band(L, up, out, height, thick=.030, closed=True):
    """A stitched strip of doubled cloth standing on the curve L. up/out: unit vectors per point."""
    prof = [(-.05, 0), (0, thick), (height*.5, thick*1.15), (height*.94, thick), (height, .4*thick), (height*.96, -.3*thick), (0, -.2*thick)]
    V = np.concatenate([L+up*a+out*o for a, o in prof])
    m, k = len(L), len(prof)
    i = np.arange(m if closed else m-1)
    Q = np.concatenate([np.stack([j*m+i, j*m+(i+1) % m, (j+1)*m+(i+1) % m, (j+1)*m+i], 1) for j in range(k-1)])
    return V, Q


def trims(p, q, nk, tree=None):
    """Collar band, button placket, buttons and the right cuff: list of (kind, verts, quads)."""
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    loops = boundary(p, q)
    d = [np.linalg.norm(p[l].mean(0)-nk) for l in loops]
    neck = loops[int(np.argmin(d))]
    L = _loop(p, neck)
    c = L.mean(0)
    front = int(np.argmin(L[:, 1]+.6*np.abs(L[:, 0]-c[0])))
    L = np.roll(L, -front, 0)
    out = L-c
    out[:, 2] = 0
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    L = L+out*.035                                                             # room for the high-neck worn below
    up = np.array([0, 0, 1.0])-out*.10
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    k = slice(2, -1)                                                           # small opening at the throat
    T = [("cloth", *_band(L[k], up[k], out[k], .235, closed=False))]
    bvh = BVHTree.FromPolygons([tuple(a) for a in p], [tuple(int(t) for t in f) for f in q])
    top = L[0]
    cols, rows = np.linspace(-.17, .17, 7), np.linspace(.02, 2.05, 30)
    G = np.full((len(rows), len(cols), 3), np.nan)
    for a, dz in enumerate(rows):
        for b_, dx in enumerate(cols):
            h = bvh.ray_cast(Vector((top[0]+dx, -9, top[2]-dz)), Vector((0, 1, 0)))[0]
            if h is not None:
                G[a, b_] = h
    if np.isfinite(G).all():
        for _ in range(3):
            G[1:-1] = .5*G[1:-1]+.25*(G[2:]+G[:-2])
        lift = np.array([.004, .034, .040, .040, .040, .034, .004])
        V = (G+np.array([0, -1, 0])*lift[None, :, None]).reshape(-1, 3)
        g = np.arange(len(V)).reshape(len(rows), len(cols))
        T.append(("cloth", V, np.stack([g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]], -1).reshape(-1, 4)))
        for dz in (.26, .86, 1.46):
            i = int(np.argmin(np.abs(rows-dz)))
            o = G[i, 3]+[0, -.058, 0]
            a = np.linspace(0, 2*np.pi, 18, endpoint=False)
            rings = [(.0, -.012), (.030, -.010), (.047, -.016), (.055, -.004), (.050, .018)]
            V = np.concatenate([o+np.stack([r_*np.cos(a), np.full(18, y), r_*np.sin(a)], 1) for r_, y in rings])
            j = np.arange(18)
            T.append(("button", V, np.concatenate([np.stack([m*18+j, m*18+(j+1) % 18, (m+1)*18+(j+1) % 18, (m+1)*18+j], 1) for m in range(4)])))
    return T, loops


def cuff(p, loops, wrist, elbow):
    """Turned-back edge of the right sleeve."""
    w = loops[int(np.argmin([np.linalg.norm(p[l].mean(0)-wrist) for l in loops]))]
    if np.linalg.norm(p[w].mean(0)-wrist) > 1.6:
        return None
    L = _loop(p, w, 90, 8)
    ax = np.asarray(wrist, float)-elbow
    ax /= np.linalg.norm(ax)
    out = L-L.mean(0)
    out -= (out @ ax)[:, None]*ax
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return ("cloth", *_band(L-ax*.16, np.tile(ax, (len(L), 1)), out, .19, .026))


def dress(pose, style, step=.17, force=False, log=print):
    """Simulated garments for a pose: dict with kurta / dhoti / blanket vertices."""
    import bpy
    from mesh import make_mesh
    p = os.path.join(CACHE, f"outfit_{pose}_{style}.npz")
    if os.path.exists(p) and not force:
        return dict(np.load(p))
    v = hero.low_shape()
    P = H.bone_points(v)
    x, M = H.pose(v, poses.make(pose, P))
    bv, bf, _, _ = H.submesh(x)
    nk = (M["neck01"] @ np.r_[P["neck01"][0], 1])[:3]
    floor = bv[:, 2].min()
    junk = []

    def ground(z):
        o = make_mesh("ground", [(-40, -40, z), (40, -40, z), (40, 40, z), (-40, 40, z)], [(0, 1, 2, 3)], None)
        junk.append(drape.as_collider(o, 25))
    ground(floor-.05)
    skin = drape.as_collider(drape.collider(bv, bf, .13, .015), 10, .04)
    junk.append(skin)
    out = dict(floor=floor)
    bpy.data.objects.remove(skin)
    junk.remove(skin)
    kv, kf = shirt(v, x, nk)
    skin = drape.as_collider(drape.collider(bv, bf, .13, .015), 10, .04)
    junk.append(skin)
    out.update(kurta=kv, kurta_f=kf)
    # dhoti
    if pose.startswith("seated"):
        UV, df, (nu, nv) = drape.sheet(9.6, 4.7, .17)
        X = np.stack([UV[:, 0], -1.0-UV[:, 1]*.92, np.full(len(UV), floor+3.1)-.10*UV[:, 1]], 1)
        g = np.arange(nu*nv).reshape(nu, nv)
        waist = g[np.abs(np.linspace(-4.8, 4.8, nu)) < 1.6][:, 0].ravel()
        flat = np.stack([UV[:, 0], np.zeros(len(UV)), -UV[:, 1]], 1)
        dv = drape.simulate(X, df, [(waist, .7, None)], rest=flat, frames=60, mass=.16, bend=.30, stiff=12, gap=.04)
    else:
        th = np.linspace(-np.pi, np.pi, 120, endpoint=False)
        zz = np.linspace(2.0, floor+.75, 44)
        T, Z = np.meshgrid(th, zz, indexing="ij")
        k = (Z-zz[0])/(zz[-1]-zz[0])
        r = 1.55+.75*k+.12*k*np.sin(9*T+2*np.sin(3*T))
        X = np.stack([r*1.12*np.sin(T), -.25-r*np.cos(T)*.88, Z], -1).reshape(-1, 3)
        i = np.arange(120)[:, None]*44+np.arange(43)[None]
        j = ((np.arange(120)+1) % 120)[:, None]*44+np.arange(43)[None]
        df = np.stack([i, j, j+1, i+1], -1).reshape(-1, 4)
        waist = (np.arange(120)*44)[:, None]+np.arange(2)[None]
        rest = X.copy()
        rest[:, :2] *= 1.10
        dv = drape.simulate(X, df, [(waist.ravel(), 1.0, None)], rest=rest, frames=45, mass=.16, bend=.30, stiff=12, gap=.04)
    out.update(dhoti=dv, dhoti_f=df)
    bpy.data.objects.remove(skin)
    junk.remove(skin)
    # everything worn so far becomes what the blanket lies on
    n1, n2 = len(bv), len(bv)+len(kv)
    allv = np.concatenate([bv, kv, dv])
    allf = np.concatenate([bf, kf+n1, df+n2])
    junk.append(drape.as_collider(drape.collider(allv, allf, .15, .02), 14))
    bl, blf, buv, _ = drape.wrap(nk, floor, style, step, log=log)
    out.update(blanket=bl, blanket_f=blf, blanket_uv=buv, size=np.array([23.0, 14.0]))
    for o in junk:
        bpy.data.objects.remove(o)
    np.savez_compressed(p, **{k: (np.asarray(a, np.float32) if np.asarray(a).dtype.kind == "f" else a) for k, a in out.items()})
    return out


if __name__ == "__main__":
    import bpy, stage
    stage.reset(64, 64, 1)
    for a in [q for q in sys.argv[1:] if ":" in q]:
        ps, st = a.split(":")
        if "--shirt" in sys.argv:                                  # refit only the kurta under an existing blanket
            p = os.path.join(CACHE, f"outfit_{ps}_{st}.npz")
            o = dict(np.load(p))
            v = hero.low_shape()
            P = H.bone_points(v)
            x, M = H.pose(v, poses.make(ps, P))
            o["kurta"], o["kurta_f"] = shirt(v, x, (M["neck01"] @ np.r_[P["neck01"][0], 1])[:3])
            np.savez_compressed(p, **o)
        else:
            dress(ps, st, force=True)
        print("dressed", a, flush=True)
