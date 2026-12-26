"""Baba's clothes: cotton kurta, dhoti and the wool blanket, each simulated on the posed body and cached per pose."""
import os, sys
import numpy as np
import hero, human as H, poses, drape

CACHE = hero.CACHE


# ------------------------------------------------------------------ wool
NAVY, RED, CREAM, DARK, WINE = (.0135, .0200, .047), (.235, .0170, .0210), (.50, .44, .36), (.0060, .0080, .017), (.100, .0115, .019)
SETT = [(NAVY, 1.10), (CREAM, .05), (NAVY, .16), (CREAM, .20), (NAVY, .10), (RED, .34), (DARK, .06), (WINE, .22), (NAVY, .74), (WINE, .07),
        (NAVY, .20), (CREAM, .09), (NAVY, .08), (RED, .26), (DARK, .06), (NAVY, .30)]


def tartan(width, height, thread=.0108, px=2, seed=0):
    """Twill-woven tartan at thread level. Returns (albedo, height map) with v running down."""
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
    fibre = rng.random((nv, nu)) < .085
    img[fibre] = img[fibre]*.55+np.array([.17, .155, .15])*.40*rng.uniform(.1, 1, (fibre.sum(), 1))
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
    b1.inputs["Strength"].default_value, b1.inputs["Distance"].default_value = .75, .008
    b2.inputs["Strength"].default_value, b2.inputs["Distance"].default_value = .35, .012
    for t in (c, k):
        L(uv.outputs[0], t.inputs["Vector"])
    L(c.outputs["Color"], b.inputs["Base Color"])
    L(k.outputs["Color"], b1.inputs["Height"]), L(n.outputs[0], b2.inputs["Height"])
    L(b1.outputs[0], b2.inputs["Normal"]), L(b2.outputs[0], b.inputs["Normal"])
    return m


def cotton_material(color=(.90, .87, .80)):
    """Hand-spun khadi."""
    import pbr
    return pbr.material("rough_linen", 1.25, .8, tint=color, sat=0, bright=1.6, rough=.92, Sheen_Weight=.25, Subsurface_Weight=.08, Subsurface_Scale=.03)


# ------------------------------------------------------------------ garments
def _bones(v):
    order, _, W = H.rig()
    return np.array(order)[np.asarray(W.argmax(1)).ravel()]


def kurta(v, x):
    """Loose cotton shirt grown from the torso and upper arms, softened so no anatomy shows through."""
    _, F, _, _, _, FG = H.base()
    b = _bones(v)
    ok = np.array([n.startswith(("spine", "breast", "clavicle", "shoulder", "upperarm", "pelvis", "root")) or n.startswith("lowerarm01") for n in b])
    neck = (v[:, 2] > 6.30+.20*np.abs(v[:, 1]+.05)) & (np.abs(v[:, 0]) < 1.1)            # round neck opening
    ok &= ~neck & (v[:, 2] > -.35)
    f = F[FG["body"]]
    f = f[ok[f].all(1)]
    ids, inv = np.unique(f, return_inverse=True)
    q = inv.reshape(-1, 4)
    p, r = x[ids].copy(), v[ids].copy()
    from scipy.sparse import coo_matrix
    e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]])
    A = coo_matrix((np.ones(2*len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (len(ids),)*2).tocsr()
    A.data[:] = 1
    d = np.asarray(A.sum(1))
    n = hero.normals(p, q)
    for _ in range(14):
        n = (A @ n)/d
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    for _ in range(6):
        p = .5*p+.5*(A @ p)/d
    return p+n*.15, q


def shirt(v, x, nk):
    """Kurta cut generously and simulated finely, so real cotton wrinkles gather at the elbows, armpits and belly.
    Hands are left out of the body it falls on: resting in the lap they would pinch the cloth."""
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
    kv, kf = kurta(v, x)
    kv, kf, _ = hero.subdivide(kv, kf, 1)
    c = kv.mean(0)
    kv = kv+hero.normals(kv, kf)*(.05*(hero.value_noise(kv*1.3, 4)-.4))[:, None]
    rest = (kv-c)*[1.13, 1.08, 1.12]+c
    top = np.where(kv[:, 2] > nk[2]-.55)[0]
    kv = drape.simulate(kv, kf, [(top, .85, None)], rest=rest, frames=44, mass=.12, bend=.10, stiff=14, selfcol=True, gap=.03)
    bpy.data.objects.remove(skin)
    return kv, kf


def boundary(p, q):
    """Open edges of a mesh as ordered loops of vertex ids, highest first."""
    e = np.sort(np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]]), 1)
    u, c = np.unique(e, axis=0, return_counts=True)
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


def hem(p, q, width=.075):
    """A neat stitched band along the neckline."""
    L = p[boundary(p, q)[0]]
    for _ in range(10):
        L = .5*L+.25*(np.roll(L, 1, 0)+np.roll(L, -1, 0))
    c = L.mean(0)
    t = np.roll(L, -1, 0)-np.roll(L, 1, 0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    o = L-c
    o -= (o*t).sum(1, keepdims=True)*t
    o /= np.linalg.norm(o, axis=1, keepdims=True)
    n = np.cross(t, o)
    n *= np.sign(n[:, 2].mean())
    a = np.linspace(0, 2*np.pi, 11)[:-1]
    V = np.concatenate([L+o*.030*np.cos(k)+n*width*np.sin(k)+o*.012 for k in a])
    m = len(L)
    i = np.arange(m)
    Q = np.concatenate([np.stack([j*m+i, j*m+(i+1) % m, ((j+1) % 10)*m+(i+1) % m, ((j+1) % 10)*m+i], 1) for j in range(10)])
    return V, Q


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
