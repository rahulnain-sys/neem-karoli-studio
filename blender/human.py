"""Anatomical people from the MakeHuman base mesh (CC0): sliders, expressions, skeleton, posing.

Pure numpy, no Blender needed. Coordinates are converted to Blender's: x = person's left, -y = forward, z = up,
in decimetres (a 1.7 m man is 17 units tall).
"""
import os, json, gzip, functools
import numpy as np

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "3d", "mh")


def to_blender(v):
    v = np.asarray(v, np.float64)
    return np.stack([v[..., 0], -v[..., 2], v[..., 1]], -1)


@functools.lru_cache(1)
def base():
    """(verts, quads, quad uvs, uv coords, {group: vertex ids}, {group: face ids})"""
    V, T, F, FT, G = [], [], [], [], []
    g = None
    for ln in open(os.path.join(SRC, "3dobjs", "base.obj")):
        p = ln.split()
        if not p:
            continue
        if p[0] == "v":
            V.append([float(q) for q in p[1:4]])
        elif p[0] == "vt":
            T.append([float(q) for q in p[1:3]])
        elif p[0] == "g":
            g = p[1]
        elif p[0] == "f":
            q = [t.split("/") for t in p[1:]]
            i = [int(t[0])-1 for t in q]
            j = [int(t[1])-1 if len(t) > 1 and t[1] else 0 for t in q]
            if len(i) == 3:
                i.append(i[2]); j.append(j[2])
            F.append(i); FT.append(j); G.append(g)
    F, FT, G = np.array(F), np.array(FT), np.array(G)
    vg = {k: np.unique(F[G == k]) for k in np.unique(G)}
    fg = {k: np.where(G == k)[0] for k in np.unique(G)}
    return to_blender(V), F, FT, np.array(T), vg, fg


@functools.lru_cache(2048)
def target(name):
    """Sparse slider: (vertex ids, offsets). `name` is a path below targets/ without extension."""
    p = os.path.join(SRC, "targets", name+".target.gz")
    I, D = [], []
    for ln in gzip.open(p, "rt"):
        q = ln.split()
        if len(q) == 4 and not ln.startswith("#"):
            I.append(int(q[0])); D.append([float(t) for t in q[1:]])
    return np.array(I, int), to_blender(np.array(D, float).reshape(-1, 3))


def apply(v, weights):
    v = v.copy()
    for n, w in weights.items():
        if abs(w) > 1e-6:
            i, d = target(n)
            v[i] += d*w
    return v


def _axis(x, names):
    """Piecewise blend between named stops at 0, .5, 1 (or given positions)."""
    out = {}
    for (p0, n0), (p1, n1) in zip(names, names[1:]):
        if p0 <= x <= p1:
            t = (x-p0)/(p1-p0)
            if t < 1:
                out[n0] = out.get(n0, 0)+1-t
            if t > 0:
                out[n1] = out.get(n1, 0)+t
            break
    return out


def macro(gender=1.0, age=.5, muscle=.5, weight=.5, race=(1/3, 1/3, 1/3), height=.5, proportions=.5):
    """MakeHuman's whole-body character sliders -> {target: weight}. race = (african, asian, caucasian)."""
    G = {k: w for k, w in (("female", 1-gender), ("male", gender)) if w > 0}
    A = _axis(age, [(0, "baby"), (.1875, "child"), (.5, "young"), (1, "old")])
    M = _axis(muscle, [(0, "minmuscle"), (.5, "averagemuscle"), (1, "maxmuscle")])
    W = _axis(weight, [(0, "minweight"), (.5, "averageweight"), (1, "maxweight")])
    R = {k: w/sum(race) for k, w in zip(("african", "asian", "caucasian"), race)}
    out = {}
    for g, a in G.items():
        for y, b in A.items():
            for r_, c in R.items():
                out[f"macrodetails/{r_}-{g}-{y}"] = a*b*c
            for m, d in M.items():
                for w, e in W.items():
                    out[f"macrodetails/universal-{g}-{y}-{m}-{w}"] = a*b*d*e
                    if abs(height-.5) > .01:
                        out[f"macrodetails/height/{g}-{y}-{m}-{w}-{'max' if height > .5 else 'min'}height"] = a*b*d*e*abs(height-.5)*2
                    if abs(proportions-.5) > .01:
                        out[f"macrodetails/proportions/{g}-{y}-{m}-{w}-{'ideal' if proportions > .5 else 'uncommon'}proportions"] = a*b*d*e*abs(proportions-.5)*2
    return {k: w for k, w in out.items() if w > 1e-6 and os.path.exists(os.path.join(SRC, "targets", k+".target.gz"))}


def body(**kw):
    return apply(base()[0], macro(**kw))


HEAD_DIRS = ("head", "forehead", "eyebrows", "eyes", "nose", "cheek", "mouth", "chin", "ears", "neck")


def head_sliders():
    return [f"{d}/{f[:-10]}" for d in HEAD_DIRS for f in sorted(os.listdir(os.path.join(SRC, "targets", d))) if f.endswith(".target.gz")]


def joint(v, name):
    """Centre of a skeleton joint marker cube."""
    return v[base()[4]["joint-"+name]].mean(0)


def submesh(v, groups=("body",)):
    """Compact (verts, quads, quad-uv ids, original vertex ids) for the named groups."""
    _, F, FT, _, _, fg = base()
    f = np.concatenate([fg[g] for g in groups])
    ids, inv = np.unique(F[f], return_inverse=True)
    return v[ids], inv.reshape(-1, 4), FT[f], ids


@functools.lru_cache(32)
def mask(name):
    """Painted region (ears, lips, eyelids, face, inside-mouth, fingernails, toenails) as a value per vertex."""
    from PIL import Image
    B, F, FT, T, _, _ = base()
    im = np.asarray(Image.open(os.path.join(SRC, "textures", f"mpfb_{name}.jpg")).convert("L"), np.float32)/255
    h, w = im.shape
    uv = T[FT.ravel()]
    px = im[np.clip(((1-uv[:, 1])*h).astype(int), 0, h-1), np.clip((uv[:, 0]*w).astype(int), 0, w-1)]
    s, n = np.zeros(len(B)), np.zeros(len(B))
    np.add.at(s, F.ravel(), px)
    np.add.at(n, F.ravel(), 1)
    return s/np.maximum(n, 1)


@functools.lru_cache(1)
def neighbours():
    """Sparse vertex adjacency, for smoothing masks and offsets over the surface."""
    from scipy.sparse import coo_matrix
    F = base()[1]
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]])
    e = e[e[:, 0] != e[:, 1]]
    n = len(base()[0])
    A = coo_matrix((np.ones(len(e)*2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr()
    A.data[:] = 1
    d = np.asarray(A.sum(1)).ravel()
    return A, np.maximum(d, 1)


def spread(w, rounds=4, keep_max=True):
    """Soften a per-vertex weight outward over the surface."""
    A, d = neighbours()
    o = w.copy()
    for _ in range(rounds):
        s = (A @ w)/d
        w = np.maximum(o, .5*w+.5*s) if keep_max else .5*w+.5*s
    return w


# ------------------------------------------------------------------ skeleton
@functools.lru_cache(1)
def rig():
    """(bone names in parent-first order, {name: definition}, sparse weights verts x bones)"""
    from scipy.sparse import csr_matrix
    d = json.load(open(os.path.join(SRC, "rigs", "standard", "rig.default.json")))
    order, todo = [], list(d)
    while todo:
        for b in list(todo):
            if not d[b]["parent"] or d[b]["parent"] in order:
                order.append(b)
                todo.remove(b)
    w = json.load(open(os.path.join(SRC, "rigs", "standard", "weights.default.json")))["weights"]
    I, J, X = [], [], []
    for j, b in enumerate(order):
        for i, x in w.get(b, []):
            I.append(i); J.append(j); X.append(x)
    n = len(base()[0])
    W = csr_matrix((X, (I, J)), (n, len(order)))
    s = np.asarray(W.sum(1)).ravel()
    W = W.multiply(1/np.maximum(s, 1e-9)[:, None]).tocsr()
    return order, d, W


def bone_points(v):
    """{bone: (head, tail)} on a given body shape"""
    vg = base()[4]

    def at(p):
        if p["strategy"] == "CUBE":
            return v[vg[p["cube_name"]]].mean(0)
        if p["strategy"] == "VERTEX":
            return v[p["vertex_index"]]
        return v[p["vertex_indices"]].mean(0)
    return {b: (at(q["head"]), at(q["tail"])) for b, q in rig()[1].items()}


def _hinge(P, b, curl, spread):
    """Finger bend toward the palm. The hinge is square to the finger and lies in the plane of the hand."""
    from scipy.spatial.transform import Rotation as Rot
    sd = b[-1]
    wr, i1, l1 = P["wrist."+sd][0], P["finger2-1."+sd][0], P["finger5-1."+sd][0]
    palm = np.cross(i1-wr, l1-wr)*(1 if sd == "R" else -1)
    palm /= np.linalg.norm(palm)
    d = P[b][1]-P[b][0]
    d /= np.linalg.norm(d)
    h = np.cross(d, palm)
    h /= np.linalg.norm(h)
    if b.startswith("finger1"):                                  # the thumb folds across the palm
        across = l1-i1
        h = np.cross(d, across/np.linalg.norm(across))
        h /= np.linalg.norm(h)
    return (Rot.from_rotvec(palm*np.radians(spread))*Rot.from_rotvec(h*np.radians(curl))).as_matrix()


def pose(v, turns, move=(0, 0, 0)):
    """Linear-blend posing. turns = {bone: (rx, ry, rz) degrees about the world axes of the rest pose}, applied
    relative to the parent. Returns posed verts and {bone: 4x4 transform}."""
    from scipy.spatial.transform import Rotation as Rot
    order, d, W = rig()
    P = bone_points(v)
    M = {}
    for b in order:
        A = np.eye(4)
        if b in turns:
            t = turns[b]
            if isinstance(t, tuple) and t[0] == "curl":          # bend about the finger's own hinge
                R = _hinge(P, b, t[1], t[2])
            else:
                R = np.asarray(t)
            A[:3, :3] = R
            A[:3, 3] = P[b][0]-R @ P[b][0]
        p = d[b]["parent"]
        M[b] = (M[p] if p else np.eye(4)) @ A
    T = np.stack([M[b] for b in order]).reshape(len(order), 16)
    X = np.asarray(W @ T).reshape(-1, 4, 4)
    lost = np.asarray(W.sum(1)).ravel() < 1e-6                     # helper geometry follows the root
    X[lost] = M[order[0]]
    out = np.einsum("nij,nj->ni", X[:, :3, :3], v)+X[:, :3, 3]+np.asarray(move)
    for b in M:
        M[b] = M[b].copy()
        M[b][:3, 3] += move
    return out, M
