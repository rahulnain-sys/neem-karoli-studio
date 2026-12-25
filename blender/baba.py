"""Procedural stylised 3D character: an elderly saint wrapped in a plaid blanket.

Everything is sculpted from code (no photos, no downloaded models), then rigged
with real shape keys for speech and rotating eyelids for blinks.
"""
import bpy, numpy as np
from scipy.spatial import cKDTree
from mathutils import Matrix, Vector
from sdf import Grid, union, cut, smoothstep, rot

EYE_X, EYE_Y, EYE_Z, EYE_R = 0.285, -0.665, 0.10, 0.165
MZ, MW = -0.47, 0.285          # mouth line height, half width


SLIT = 0.0155                 # half thickness of the lip gap in the sculpt; closed by speech()


def mouth_line(x):
    """Resting smile curve of the lips."""
    return MZ + 0.075*(np.abs(x)/MW)**2


# ---------------------------------------------------------------- materials
def mat(name, color=(1, 1, 1), rough=0.5, **kw):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    for k, v in kw.items():
        b.inputs[k.replace("_", " ")].default_value = v
    return m


def add_bump(m, scale, strength, detail=4, dist=0.02):
    nt = m.node_tree
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
    c = nt.nodes.new("ShaderNodeTexCoord")
    nt.links.new(c.outputs["Object"], n.inputs["Vector"])
    b = nt.nodes.new("ShaderNodeBump")
    b.inputs["Strength"].default_value = strength
    b.inputs["Distance"].default_value = dist
    nt.links.new(n.outputs[0], b.inputs["Height"])
    nt.links.new(b.outputs[0], nt.nodes["Principled BSDF"].inputs["Normal"])


def use_vcol(m, layer="Col"):
    nt = m.node_tree
    a = nt.nodes.new("ShaderNodeVertexColor")
    a.layer_name = layer
    nt.links.new(a.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])


def make_mesh(name, v, f, m, smooth=True):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", np.asarray(v, np.float32).ravel())
    f = np.asarray(f, np.int32)
    me.loops.add(f.size)
    me.loops.foreach_set("vertex_index", f.ravel())
    me.polygons.add(len(f))
    me.polygons.foreach_set("loop_start", np.arange(0, f.size, f.shape[1], dtype=np.int32))
    me.update(calc_edges=True)
    me.validate()
    if smooth:
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    if m:
        me.materials.append(m)
    return ob


def set_vcol(ob, col, layer="Col"):
    a = ob.data.color_attributes.new(layer, "FLOAT_COLOR", "POINT")
    a.data.foreach_set("color", np.c_[col, np.ones(len(col))].astype(np.float32).ravel())


def hair(name, roots, dirs, length, radius, m, segs=5, curl=0.0, droop=0.0, seed=0):
    """Real curve strands: roots (n,3), dirs (n,3), length scalar/array."""
    rng = np.random.default_rng(seed)
    n = len(roots)
    dirs = dirs/np.linalg.norm(dirs, axis=1, keepdims=True)
    length = np.broadcast_to(length, n)*rng.uniform(0.7, 1.2, n)
    t = np.linspace(0, 1, segs)[None, :, None]
    side = rng.normal(size=(n, 3))
    side -= (side*dirs).sum(1, keepdims=True)*dirs
    p = roots[:, None]+dirs[:, None]*t*length[:, None, None]
    p = p+side[:, None]*(t**2)*length[:, None, None]*curl
    p[..., 2] -= (t[..., 0]**2)*length[:, None]*droop
    c = bpy.data.hair_curves.new(name)
    c.add_curves([segs]*n)
    c.attributes["position"].data.foreach_set("vector", p.astype(np.float32).ravel())
    r = c.attributes.get("radius") or c.attributes.new("radius", "FLOAT", "POINT")
    r.data.foreach_set("value", np.tile(radius*np.linspace(1, 0.25, segs), n).astype(np.float32))
    ob = bpy.data.objects.new(name, c)
    bpy.context.scene.collection.objects.link(ob)
    c.materials.append(m)
    return ob, p


# ---------------------------------------------------------------- head sculpt
def head_sdf(step):
    g = Grid((-1.12, -1.35, -1.75), (1.12, 1.15, 1.35), step)
    S = (1, -1)
    d = g.ellipsoid((0, 0.08, 0.36), (0.86, 0.92, 0.76))
    d = union(d, g.ellipsoid((0, -0.10, -0.22), (0.78, 0.72, 0.68)), 0.22)
    for s in S:
        d = union(d, g.sphere((s*0.41, -0.49, -0.21), 0.30), 0.15)     # cheeks
        d = union(d, g.sphere((s*0.44, -0.28, -0.55), 0.31), 0.2)      # jowls
    d = union(d, g.ellipsoid((0, -0.60, -0.78), (0.23, 0.19, 0.16)), 0.17)
    d = union(d, g.ellipsoid((0, -0.25, -0.88), (0.42, 0.40, 0.20)), 0.2)  # soft under-chin
    d = union(d, g.ellipsoid((0, -0.64, -0.46), (0.33, 0.22, 0.22)), 0.14)  # muzzle
    for s in S:                                                          # brow + sockets
        d = union(d, g.path([(s*0.10, -0.80, 0.27), (s*0.30, -0.79, 0.35), (s*0.50, -0.62, 0.27)],
                            [0.06, 0.075, 0.05]), 0.12)
        d = cut(d, g.sphere((s*EYE_X, -0.92, EYE_Z), 0.17), 0.13)
    # nose
    d = union(d, g.path([(0, -0.78, 0.22), (0, -0.90, 0.02), (0, -1.00, -0.17)], [0.07, 0.085, 0.12], 0.05), 0.09)
    d = union(d, g.ellipsoid((0, -1.01, -0.20), (0.15, 0.13, 0.115)), 0.06)
    for s in S:
        d = union(d, g.ellipsoid((s*0.135, -0.90, -0.225), (0.085, 0.11, 0.08)), 0.05)
        d = cut(d, g.ellipsoid((s*0.075, -0.965, -0.315), (0.04, 0.06, 0.045)), 0.03)
    # lips
    xs = np.linspace(-MW, MW, 9)
    yl = lambda x: -0.865+0.55*(x/MW)**2*0.22
    up = [(x, yl(x)-0.012, mouth_line(x)+0.036-0.012*(abs(x) < 0.03)) for x in xs]
    lo = [(x, yl(x)-0.002, mouth_line(x)-0.046+0.02*(abs(x)/MW)**2) for x in xs]
    taper = 1-0.72*(np.abs(xs)/MW)**2
    d = union(d, g.path(up, 0.040*taper+0.006, 0.02), 0.035)
    d = union(d, g.path(lo, 0.052*taper+0.006, 0.02), 0.035)
    # philtrum, smile folds, forehead lines, crow's feet
    d = cut(d, g.capsule((0, -0.92, -0.33), (0, -0.90, -0.40), 0.018), 0.05)
    for s in S:
        d = cut(d, g.path([(s*0.20, -0.86, -0.22), (s*0.315, -0.78, -0.36), (s*0.36, -0.70, -0.52)],
                          [0.012, 0.02, 0.008]), 0.07)
        for k, (dz, L) in enumerate([(0.05, .1), (0.0, .12), (-0.05, .1)]):
            d = cut(d, g.capsule((s*0.50, -0.625, EYE_Z+dz*0.7), (s*(0.50+L), -0.52, EYE_Z+dz*2.1), 0.004), 0.03)
        d = cut(d, g.path([(s*0.15, -0.80, -0.07), (s*0.27, -0.81, -0.125), (s*0.38, -0.80, -0.08)],
                          [0.004, 0.008, 0.004]), 0.04)           # eye bags
    for z, w in ((0.54, .40), (0.65, .44), (0.76, .36)):
        xw = np.linspace(-w, w, 9)
        surf = [(x, 0.075-0.92*np.sqrt(max(0, 1-(x/.86)**2-((z-.36)/.76)**2)), z+0.020*np.cos(np.abs(x)*9)) for x in xw]
        d = cut(d, g.path(surf, 0.008*(1-0.7*(np.abs(xw)/w)**2), 0.01), 0.045)
    # ears - big, as in his pictures
    for s in S:
        R = rot("z", -s*22) @ rot("y", s*10)
        c = np.array((s*0.89, 0.06, 0.02))
        e = g.ellipsoid(c, (0.075, 0.20, 0.30), R)
        e = union(e, g.sphere(c+[s*0.0, -0.04, -0.27], 0.085), 0.07)
        e = cut(e, g.ellipsoid(c+[s*0.075, -0.03, 0.05], (0.06, 0.125, 0.19), R), 0.04)
        e = union(e, g.sphere(c+[s*0.015, -0.13, -0.03], 0.045), 0.04)
        d = union(d, e, 0.05)
    d = union(d, g.capsule((0, 0.10, -0.75), (0, 0.22, -1.72), 0.47, 0.44), 0.14)
    for z in (-1.08, -1.22):
        d = cut(d, g.path([(-.35, -.28, z+.06), (0, -.40, z), (.35, -.28, z+.06)], [.004, .010, .004]), 0.05)
    # mouth slit + cavity
    cav = g.ellipsoid((0, -0.585, MZ+0.005), (0.24, 0.20, 0.115))
    th = SLIT
    slit = np.maximum(np.maximum(np.abs(g.z-(MZ+0.075*(g.x/MW)**2))-th, np.abs(g.x)-MW*0.97), g.y+0.60)
    slit = np.maximum(slit, -(g.y+1.2))
    d = np.maximum(d, -np.minimum(cav, slit))
    # eye holes so the balls sit inside the skull
    for s in S:
        hole = np.maximum(g.sphere((s*EYE_X, EYE_Y, EYE_Z), EYE_R+0.004), EYE_Z-0.075-g.z)
        d = np.maximum(d, -hole)
    return g, d


def speech(v, open_=0.0, wide=0.0, rnd=0.0):
    """Deform any point set on the face for a mouth shape. Continuous everywhere but the slit."""
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    front = smoothstep(-0.05, -0.50, y)
    u = np.abs(x)/MW
    line = mouth_line(np.clip(x, -MW, MW))
    c = np.sqrt(np.clip(1-u**2, 0, 1))*smoothstep(1.0, 0.75, u)**0.5
    below, above = z < line, z >= line
    dist = np.abs(z-line)
    jaw = smoothstep(0.02, 0.34, line-z)*smoothstep(0.85, 0.2, np.abs(x))*smoothstep(-1.12, -0.86, z)
    low = np.maximum(c*smoothstep(0.55, 0.05, dist), jaw)
    out = v.copy()
    # lips press together wherever the mouth is not open (always true at the corners)
    snap = SLIT*np.exp(-(np.maximum(dist-SLIT, 0)/0.05)**2)*(1-np.clip(open_*c*9, 0, 1))*smoothstep(1.5, 1.1, u)*(y < -0.5)
    out[:, 2] += np.where(below, snap, -snap)
    out[:, 2] -= np.where(below, open_*0.205*low*front, 0)
    out[:, 1] += np.where(below, open_*0.045*low*front, 0)
    out[:, 2] += np.where(above, open_*0.040*c*smoothstep(0.17, 0.0, dist)*front, 0)
    near = np.exp(-(dist/0.17)**2)*smoothstep(2.1, 0.7, u)*front
    sx = np.sign(x)*smoothstep(0.0, 0.9, u)
    out[:, 0] += near*sx*(0.050*wide-0.095*rnd)
    out[:, 1] -= near*smoothstep(1.3, 0.2, u)*0.075*rnd
    out[:, 2] += near*0.030*wide*smoothstep(0.3, 1.0, u)
    chk = np.exp(-(((np.abs(x)-0.40)/0.17)**2+((z+0.20)/0.17)**2))*front     # cheeks lift on smile
    out[:, 2] += chk*0.03*wide
    out[:, 1] -= chk*0.02*wide
    return out


# mouth shape library: name -> (open, wide, round)
MOUTHS = {
    "rest": (0, 0.55, 0), "smile": (0.0, 1.0, 0),
    "a1": (0.30, 0.35, 0), "a2": (0.62, 0.3, 0), "a3": (0.95, 0.2, 0),
    "e1": (0.22, 0.75, 0), "e2": (0.48, 0.8, 0),
    "o1": (0.20, 0, 0.75), "o2": (0.55, 0, 0.85), "f": (0.10, 0.25, 0),
}


class Baba:
    def __init__(self, step=0.015, hair_density=1.0, pose="bless", seat=True):
        self.root = bpy.data.objects.new("root", None)
        self.head = bpy.data.objects.new("head", None)
        for o in (self.root, self.head):
            bpy.context.scene.collection.objects.link(o)
        self.head.parent = self.root
        self.follow = []      # (object, neutral points, kind) deformed with speech
        self._head(step, hair_density)
        self._body(pose, seat)

    def _par(self, ob, to=None):
        ob.parent = to or self.head
        return ob

    def _head(self, step, dens):
        g, d = head_sdf(step)
        v, f = g.mesh(d)
        v = v.astype(np.float64)
        skin = self.skin = mat("skin", rough=0.47, Subsurface_Weight=0.22, Subsurface_Scale=0.07)
        skin.node_tree.nodes["Principled BSDF"].inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.18)
        skin.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.42
        use_vcol(skin)
        add_bump(skin, 34, 0.16, 6, 0.012)
        ob = self._par(make_mesh("face", v, f, skin))
        x, y, z = v.T
        base = np.array([0.50, 0.265, 0.150])
        col = np.tile(base, (len(v), 1))
        rng = np.random.default_rng(3)

        def tint(w, c):
            col[:] = col*(1-w[:, None])+np.array(c)*w[:, None]
        blob = lambda cx, cy, cz, r: np.exp(-(((np.abs(x)-cx)**2+(y-cy)**2+(z-cz)**2)/r**2))
        tint(0.45*blob(.42, -.66, -.17, .24), (0.60, 0.20, 0.12))
        tint(0.50*blob(0, -1.06, -.20, .16), (0.58, 0.20, 0.125))
        tint(0.45*blob(.86, 0, .02, .28), (0.55, 0.19, 0.12))
        tint(0.38*blob(EYE_X, -.78, EYE_Z-.02, .20), (0.27, 0.125, 0.08))
        beard = smoothstep(-0.26, -0.40, z)*smoothstep(0.10, -0.25, y)*smoothstep(-1.12, -0.92, z)
        tint(0.30*beard, (0.42, 0.33, 0.28))
        yl = -0.865+0.121*(x/MW)**2
        ll = smoothstep(0.105, 0.045, np.abs(z-(mouth_line(x)-0.006)))*smoothstep(1.0, .75, np.abs(x)/MW)*smoothstep(-0.80, -0.86, y)
        tint(0.72*ll, (0.40, 0.125, 0.095))
        inside = (np.abs(x) < 0.24) & (y > yl+0.05) & (y > -0.775) & (y < -.40) & (np.abs(z-MZ-0.01) < 0.118)
        tint(inside*1.0, (0.085, 0.012, 0.012))
        col *= (1+0.035*rng.normal(size=(len(v), 1)))
        # red tilak with a sandal-paste base
        fore = smoothstep(-0.55, -0.7, y)
        tint(fore*smoothstep(0.052, 0.038, np.abs(x))*smoothstep(0.36, 0.385, z)*smoothstep(0.80, 0.77, z), (0.80, 0.58, 0.22))
        tint(fore*smoothstep(0.024, 0.016, np.abs(x))*smoothstep(0.38, 0.40, z)*smoothstep(0.76, 0.72, z), (0.62, 0.02, 0.01))
        set_vcol(ob, np.clip(col, 0, 1))
        # hair is rooted on the untouched sculpt; the hidden neck base is tapered so nodding never pokes the blanket
        def tuck(q):
            q = q.copy()
            w = smoothstep(-1.18, -1.50, q[:, 2])*0.55
            q[:, 0] *= 1-w
            q[:, 1] += (0.30-q[:, 1])*w
            return q
        n0 = np.empty(len(v)*3, np.float32)
        ob.data.vertices.foreach_get("normal", n0)
        ob.data.vertices.foreach_set("co", tuck(v).astype(np.float32).ravel())
        ob.shape_key_add(name="Basis")
        for name, p in MOUTHS.items():
            k = ob.shape_key_add(name=name)
            k.data.foreach_set("co", tuck(speech(v, *p)).astype(np.float32).ravel())
        self.face = ob
        n = n0.reshape(-1, 3)
        self._hair(v, n, dens, rng)
        self._eyes(skin, base)
        self._mouth()

    def _hair(self, v, n, dens, rng):
        x, y, z = v.T
        white = mat("hair", (0.86, 0.83, 0.77), 0.45)
        white.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.3
        ax = np.abs(x)

        def pick(w, count):
            w = w*(np.abs(n).sum(1) > 0)
            idx = rng.choice(len(v), int(count*dens), p=w/w.sum())
            return v[idx]+rng.normal(scale=0.005, size=(len(idx), 3)), n[idx]
        # cropped hair, receding on top
        hl = 0.72-0.62*smoothstep(0.50, 0.86, ax)            # receding hairline height
        front = smoothstep(-0.62, -0.30, y+0.35*smoothstep(0.55, 0.85, ax)*-1+0.30*smoothstep(hl, hl+0.35, z)*0)
        scalp = front*smoothstep(hl-0.10, hl+0.14, z+0.75*smoothstep(-0.10, 0.35, y))
        side = smoothstep(0.66, 0.80, ax)*smoothstep(-0.34, -0.18, y)*(z > -0.25)
        scalp = np.maximum(scalp*(0.30+0.70*smoothstep(1.05, 0.65, z)), side)
        ear = (ax > 0.86) & (np.abs(y-0.06) < 0.24) & (np.abs(z) < 0.33)
        scalp = scalp*(~ear)*(z > -0.62)
        r, m = pick(scalp, 52000)
        self._par(hair("hair_top", r, m*0.60+np.array([0, 0.40, -0.35]), 0.105, 0.0030, white, curl=0.3, seed=1)[0])
        # brows
        bw = np.exp(-((z-(0.335+0.05*np.sin((ax-0.08)*6.0)-0.10*smoothstep(.38, .56, ax)))/0.036)**2)*smoothstep(0.09, 0.15, ax)*smoothstep(0.58, 0.46, ax)*(y < -0.5)
        r, m = pick(bw, 1500)
        dirn = np.c_[np.sign(r[:, 0])*0.9, np.full(len(r), -0.30), 0.40-1.3*np.abs(r[:, 0])]+m*0.35
        self._par(hair("brows", r, dirn, 0.105, 0.0040, white, curl=0.2, seed=2)[0])
        # moustache + short beard follow the speech deformation
        mline = mouth_line(np.clip(x, -MW, MW))
        ms = np.exp(-((z-(-0.375-0.16*(ax/0.33)**2))/0.040)**2)*smoothstep(0.012, 0.05, ax)*smoothstep(0.40, 0.30, ax)*(y < -0.62)*(z > mline+0.052)
        r, m = pick(ms, 4600)
        dirn = np.c_[np.sign(r[:, 0])*0.75, np.full(len(r), -0.20), -0.45-0.2*np.abs(r[:, 0])]+m*0.38
        self._soft("moustache", r, dirn, 0.105, 0.0036, white, 0.18, 0.15, 3)
        lip = (np.abs(z-(mline-0.02)) < 0.105) & (ax < MW*1.12) & (y < -0.7)
        bd = smoothstep(-0.30, -0.50, z+0.35*smoothstep(0.35, .75, ax)*-1)*smoothstep(0.16, -0.10, y)*smoothstep(-1.08, -0.94, z)*(~lip)
        bd = bd*(1-0.75*np.exp(-(((ax-.40)/.15)**2+((z+.30)/.13)**2)))*(y < 0.12)*(ax < 0.80)
        inner = (ax < 0.25) & (y > -0.80) & (np.abs(z-MZ) < 0.18)
        bd = bd*(~inner)
        r, m = pick(bd, 34000)
        self._soft("beard", r, m*0.50+np.array([0, -0.10, -0.62]), 0.080, 0.0026, white, 0.35, 0.1, 4)

    def _soft(self, name, r, dirn, length, radius, m, curl, droop, seed):
        ob, p = hair(name, r, dirn, length, radius, m, curl=curl, droop=droop, seed=seed)
        self._par(ob)
        self.follow.append((ob, p))

    def _eyes(self, skin, base):
        white = mat("eyeball", rough=0.08)
        nt = white.node_tree
        b = nt.nodes["Principled BSDF"]
        b.inputs["Coat Weight"].default_value = 1.0
        b.inputs["Coat Roughness"].default_value = 0.02
        use_vcol(white)
        self.eyes, self.lids = [], []
        lidm = mat("lid", rough=0.5, Subsurface_Weight=0.2, Subsurface_Scale=0.05)
        lidm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.40, 0.20, 0.118, 1)
        add_bump(lidm, 34, 0.12, 6, 0.01)
        lash = mat("lash", (0.09, 0.055, 0.04), 0.6)
        for s in (1, -1):
            U, V = 96, 72
            th = np.linspace(0, np.pi, V)
            ph = np.linspace(0, 2*np.pi, U, endpoint=False)
            T, P = np.meshgrid(th, ph, indexing="ij")
            vv = np.stack([np.sin(T)*np.cos(P), -np.cos(T), np.sin(T)*np.sin(P)], -1).reshape(-1, 3)
            faces = np.array([[i*U+j, i*U+(j+1) % U, (i+1)*U+(j+1) % U, (i+1)*U+j] for i in range(V-1) for j in range(U)])
            t, p = T.ravel(), P.ravel()
            col = np.tile([0.82, 0.77, 0.70], (len(t), 1))
            iris = smoothstep(0.57, 0.53, t)[:, None]
            streak = 0.75+0.25*np.sin(p*23)*np.sin(p*7+1)
            ic = np.array([0.115, 0.045, 0.016])*streak[:, None]*(0.45+1.3*smoothstep(0.48, 0.28, t))[:, None]
            col = col*(1-iris)+ic*iris
            pup = smoothstep(0.255, 0.225, t)[:, None]
            col = col*(1-pup)+0.004*pup
            red = smoothstep(0.75, 1.25, t)[:, None]*0.4
            col = col*(1-red)+np.array([0.62, 0.32, 0.25])*red
            vv *= 1+0.03*smoothstep(0.5, 0.1, t)[:, None]
            e = make_mesh("eye", vv*EYE_R, faces, white)
            set_vcol(e, col)
            e.location = (s*EYE_X, EYE_Y, EYE_Z)
            self._par(e)
            self.eyes.append(e)
            for kind in ("up", "lo"):
                R = EYE_R*(1.105 if kind == "up" else 1.085)
                a = np.linspace(0, np.pi, 40)          # hemisphere, pole up/down, rim at the slit
                h = np.linspace(-0.10, np.pi/2, 26)
                sg = 1 if kind == "up" else -1
                A, H = np.meshgrid(np.linspace(0, 2*np.pi, 80, endpoint=False), h, indexing="xy")
                rr = R*(1+0.035*np.exp(-((H+0.02)/0.13)**2))
                pv = np.stack([rr*np.cos(H)*np.cos(A), rr*np.cos(H)*np.sin(A), sg*rr*np.sin(H)], -1).reshape(-1, 3)
                pf = np.array([[i*80+j, i*80+(j+1) % 80, (i+1)*80+(j+1) % 80, (i+1)*80+j] for i in range(25) for j in range(80)])
                if sg < 0:
                    pf = pf[:, ::-1]
                l = make_mesh("lid_"+kind, pv, pf, lidm)
                l.modifiers.new("s", "SOLIDIFY").thickness = 0.012
                l.location = (s*EYE_X, EYE_Y, EYE_Z)
                self._par(l)
                self.lids.append((l, kind, s))
                if kind == "up":
                    aa = np.linspace(np.pi*1.12, np.pi*1.88, 70)
                    rt = np.c_[1.03*R*np.cos(aa), 1.03*R*np.sin(aa), np.full(70, -0.012)]
                    lo, _ = hair("lash", rt, np.c_[rt[:, 0], rt[:, 1], np.full(70, -0.05)], 0.035, 0.0028, lash, seed=9)
                    lo.parent = l
        self.set_eyes(0)

    def set_eyes(self, blink, look=(0, 0), squint=0.0):
        """blink 0..1 ; look = (yaw, pitch) degrees."""
        for e in self.eyes:
            e.rotation_euler = (np.radians(look[1]), 0, np.radians(look[0]))
        for l, kind, s in self.lids:
            if kind == "up":
                a = -33+13*squint+blink*(49-13*squint)+look[1]*-0.4*(1-blink)
                l.rotation_euler = (np.radians(a), np.radians(s*(3-1*blink)), 0)
            else:
                a = 25-13*squint-blink*7
                l.rotation_euler = (np.radians(a), np.radians(-s*3), 0)

    def _mouth(self):
        tooth = mat("teeth", (0.74, 0.66, 0.52), 0.25, Subsurface_Weight=0.1, Subsurface_Scale=0.03)
        gum = mat("tongue", (0.42, 0.09, 0.085), 0.35, Subsurface_Weight=0.2, Subsurface_Scale=0.04)
        g = Grid((-0.30, -0.95, MZ-0.25), (0.30, -0.30, MZ+0.2), 0.008)
        up = lo = None
        for i in range(-4, 5):
            a = i*0.245
            cx, cy = 0.205*np.sin(a), -0.585-0.215*np.cos(a)
            w = 0.030 if i else 0.034
            t = g.ellipsoid((cx, cy, MZ+0.022), (w, 0.021, 0.052), rot("z", np.degrees(a)))
            up = t if up is None else union(up, t, 0.006)
            t = g.ellipsoid((cx*0.93, cy+0.022, MZ-0.050), (w*0.88, 0.019, 0.042), rot("z", np.degrees(a)))
            lo = t if lo is None else union(lo, t, 0.006)
        self.t_up = self._par(make_mesh("teeth_up", *g.mesh(up), tooth))
        self.t_lo = self._par(make_mesh("teeth_lo", *g.mesh(lo), tooth))
        tg = union(g.ellipsoid((0, -0.62, MZ-0.10), (0.135, 0.16, 0.05)), g.sphere((0, -0.5, MZ-0.12), 0.08), 0.08)
        self.tongue = self._par(make_mesh("tongue", *g.mesh(tg), gum))

    def set_mouth(self, name):
        for k in self.face.data.shape_keys.key_blocks[1:]:
            k.value = 1.0 if k.name == name else 0.0
        o, w, r = MOUTHS[name]
        for ob, p in self.follow:
            root = p[:, 0]
            moved = speech(root, o, w, r)-root
            q = (p+moved[:, None]).astype(np.float32)
            ob.data.attributes["position"].data.foreach_set("vector", q.ravel())
            ob.data.update_tag()
        self.t_lo.location.z = -o*0.165
        self.t_lo.location.y = o*0.03
        self.tongue.location.z = -o*0.115
        for t in (self.t_up, self.t_lo):
            t.scale.x = 1-0.12*r

    # ------------------------------------------------------------ body, blanket, hand
    def _body(self, pose, seat):
        g = Grid((-3.0, -2.2, -4.55), (3.0, 1.9, -0.7), 0.045)
        S = (1, -1)
        d = g.ellipsoid((0, 0.32, -1.95), (1.42, 0.78, 0.80))
        d = union(d, g.ellipsoid((0, 0.10, -2.95), (1.36, 1.00, 1.05)), 0.35)
        d = union(d, g.ellipsoid((0, -0.55, -3.80), (1.55, 1.05, 0.55)), 0.35)
        for s in S:
            d = union(d, g.ellipsoid((s*1.42, -0.55, -3.86), (0.98, 0.85, 0.48)), 0.35)
            d = union(d, g.capsule((s*1.10, 0.25, -1.85), (s*1.45, 0.05, -2.85), 0.42, 0.46), 0.3)
        self.elbow = np.array([-1.52, -0.45, -2.95])
        self.wrist = np.array([-1.30, -1.12, -1.98])
        if pose == "bless":
            d = union(d, g.capsule(self.elbow, self.elbow*0.35+self.wrist*0.65, 0.42, 0.33), 0.22)
        d = np.maximum(d, -(g.z+4.27))
        # thick rolled collar and the diagonal front edge
        th = np.linspace(0, 2*np.pi, 25)
        col = [(0.62*np.sin(t), 0.20-0.62*np.cos(t), -1.36-0.20*np.cos(t)+0.03*np.sin(3*t)) for t in th]
        d = union(d, g.path(col, [0.17+0.03*np.sin(5*t) for t in th], 0.05), 0.10)
        inner = d+0.10
        wrinkles = (0.030*np.sin(5.2*g.x+3.2*g.z+1.6*np.sin(1.7*g.z))
                    + 0.022*np.sin(8.5*(g.x*0.6+g.z*0.9)+2.2*np.sin(2.3*g.x)))*smoothstep(-1.5, -2.1, g.z)
        cloth = self._par(make_mesh("blanket", *g.mesh(d+wrinkles), None), self.root)
        body = make_mesh("collider", *g.mesh(inner), None)
        self._drape(cloth, body)
        n = len(cloth.data.vertices)
        co = np.empty(n*3, np.float32)
        cloth.data.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        # overlapping front edge: raise one side of a diagonal so the wrap reads as two layers
        nb = np.empty(n*3, np.float32)
        cloth.data.vertices.foreach_get("normal", nb)
        nb = nb.reshape(-1, 3)
        t = np.clip((-1.45-co[:, 2])/2.7, 0, 1)
        side = co[:, 0]-(0.62-1.55*t**0.85+0.05*np.sin(t*14))
        isfront = smoothstep(0.35, 0.0, co[:, 1])
        lift = smoothstep(-0.012, 0.012, side)*(0.045+0.045*np.exp(-(side/0.10)**2))*isfront*smoothstep(-1.42, -1.62, co[:, 2])
        cloth.data.vertices.foreach_set("co", (co+nb*lift[:, None]).astype(np.float32).ravel())
        co = co+nb*lift[:, None]
        hemd = np.where((isfront > 0.5) & (co[:, 2] < -1.5), side, 9.0)
        wool = mat("wool", rough=0.92, Sheen_Weight=0.5, Sheen_Roughness=0.4)
        nt = wool.node_tree
        img = nt.nodes.new("ShaderNodeTexImage")
        img.image = plaid()
        at = nt.nodes.new("ShaderNodeAttribute")
        at.attribute_name = "hem"
        rp = nt.nodes.new("ShaderNodeValToRGB")          # woven border along the edge
        rp.color_ramp.interpolation = "CONSTANT"
        e = rp.color_ramp.elements
        e[0].position, e[0].color = 0.0, (0.05, 0.015, 0.012, 0)
        e[1].position, e[1].color = 0.002, (0.42, 0.19, 0.035, 1)
        for pos, c4 in ((0.05, (0.055, 0.018, 0.015, 1)), (0.11, (0.50, 0.24, 0.05, 1)), (0.135, (0.055, 0.018, 0.015, 1)), (0.16, (0, 0, 0, 0))):
            q = e.new(pos)
            q.color = c4
        mx = nt.nodes.new("ShaderNodeMix")
        mx.data_type = "RGBA"
        nt.links.new(at.outputs["Fac"], rp.inputs[0])
        nt.links.new(rp.outputs["Alpha"], mx.inputs["Factor"])
        nt.links.new(img.outputs["Color"], mx.inputs["A"])
        nt.links.new(rp.outputs["Color"], mx.inputs["B"])
        nt.links.new(mx.outputs["Result"], nt.nodes["Principled BSDF"].inputs["Base Color"])
        add_bump(wool, 26, 0.35, 8, 0.02)
        sleeve = self._sleeve() if pose == "bless" else None
        for ob in filter(None, (cloth, sleeve)):
            ob.data.materials.clear()
            ob.data.materials.append(wool)
            me = ob.data
            c = np.empty(len(me.vertices)*3, np.float32)
            me.vertices.foreach_get("co", c)
            c = c.reshape(-1, 3)
            uv = np.c_[c[:, 0]*0.95+0.30*c[:, 2]*0, c[:, 2]*0.95-0.80*c[:, 1]]
            h = me.attributes.new("hem", "FLOAT", "POINT")
            h.data.foreach_set("value", (hemd if ob is cloth else self.cuff).astype(np.float32))
            li = np.empty(len(me.loops), np.int32)
            me.loops.foreach_get("vertex_index", li)
            l = me.uv_layers.new(name="UV")
            l.data.foreach_set("uv", (uv[li]/1.15).astype(np.float32).ravel())
        self.blanket = cloth
        self.neck_drop = -0.30
        if seat:
            self._seat()

    def _sleeve(self):
        self._hand()
        w = self.wrist-self.elbow
        L = np.linalg.norm(w)
        a = w/L
        g = Grid((-0.75, -1.25, -1.05), (0.95, 0.75, 1.05), 0.026)
        t = (g.x*a[0]+g.y*a[1]+g.z*a[2])
        ang = np.arctan2(g.x, g.y+0.3*g.z)
        fold = 0.022*np.sin(ang*5+t*6)+0.018*np.sin(t*17+ang*2)
        d = g.capsule(-a*0.05, a*0.80, 0.40, 0.335)
        d = union(d, g.ellipsoid((0.18, 0.22, -0.40), (0.42, 0.50, 0.62)), 0.35)+fold
        hollow = g.capsule(a*0.40, a*1.6, 0.27, 0.29)
        d = np.maximum(np.maximum(d, t-0.74-0.05*np.sin(ang*2)), -hollow)
        v, f = g.mesh(d)
        o = self._par(make_mesh("sleeve", v, f, None), self.arm)
        self.cuff = np.where(v@a > 0.45, 0.74-(v@a)-0.05*np.sin(2*np.arctan2(v[:, 0], v[:, 1]+0.3*v[:, 2]))*-1+0.004, 9.0)
        return o

    def _drape(self, cloth, body):
        """Let real cloth physics settle the blanket over the body so folds are natural."""
        sc = bpy.context.scene
        body.modifiers.new("col", "COLLISION")
        body.collision.thickness_outer = 0.02
        body.collision.cloth_friction = 25
        m = cloth.modifiers.new("cloth", "CLOTH")
        c = m.settings
        c.quality, c.mass = 5, 0.35
        c.tension_stiffness = c.compression_stiffness = 14
        c.bending_stiffness = 0.35
        c.shrink_min = -0.065
        m.collision_settings.distance_min = 0.02
        co = np.array([v.co.z for v in cloth.data.vertices])
        pin = cloth.vertex_groups.new(name="pin")
        w = np.maximum(smoothstep(-2.15, -1.45, co), smoothstep(-4.05, -4.22, co))
        for i in np.where(w > 0.01)[0]:
            pin.add([int(i)], float(w[i]), "REPLACE")
        c.vertex_group_mass = "pin"
        m.point_cache.frame_end = 16
        for f in range(1, 17):
            sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        me = bpy.data.meshes.new_from_object(cloth.evaluated_get(dg))
        cloth.modifiers.clear()
        cloth.data = me
        s = cloth.modifiers.new("smooth", "SMOOTH")
        s.factor, s.iterations = 0.5, 3
        cloth.modifiers.new("sub", "SUBSURF").render_levels = 1
        bpy.data.objects.remove(body)
        sc.frame_set(1)

    def _hand(self):
        """Right hand raised in blessing (abhaya mudra)."""
        self.arm = bpy.data.objects.new("arm", None)
        bpy.context.scene.collection.objects.link(self.arm)
        self.arm.parent = self.root
        self.arm.location = Vector(self.elbow)
        w = self.wrist-self.elbow
        g = Grid((-0.75, -1.5, -0.4), (1.05, 0.55, 2.25), 0.0145)
        W = lambda *p: np.array(p)+w
        d = g.capsule((0.0, 0, 0), W(0, 0, 0), 0.27, 0.165)
        palm = g.ellipsoid(W(0.0, -0.03, 0.34), (0.265, 0.115, 0.33))
        palm = union(palm, g.ellipsoid(W(0.13, -0.09, 0.22), (0.13, 0.10, 0.20)), 0.08)    # thumb mound
        palm = union(palm, g.ellipsoid(W(-0.15, -0.08, 0.24), (0.10, 0.085, 0.20)), 0.08)
        d = union(d, palm, 0.10)
        fingers = [(0.185, 0.60, 0.46, 0.074, 7), (0.062, 0.64, 0.53, 0.077, 1.5),
                   (-0.062, 0.62, 0.48, 0.073, -4), (-0.178, 0.555, 0.37, 0.064, -11)]
        for x, z, L, r, a in fingers:
            sx, cz = np.sin(np.radians(a)), np.cos(np.radians(a))
            pts = [W(x-sx*0.12, -0.03, z-0.12), W(x+sx*L*0.42, -0.035, z+cz*L*0.42),
                   W(x+sx*L*0.74, -0.065, z+cz*L*0.74), W(x+sx*L, -0.115, z+cz*L*0.985)]
            f = g.path(pts, [r*1.08, r*1.03, r*0.97, r*0.84], 0.02)
            for k in (1, 2):
                p = pts[k]
                f = cut(f, g.capsule(p+[-r, -r*1.02, 0], p+[r, -r*1.02, 0], 0.004), 0.022)
            d = union(d, f, 0.028)
        th = [W(0.17, -0.06, 0.20), W(0.335, -0.10, 0.43), W(0.40, -0.13, 0.60), W(0.425, -0.15, 0.74)]
        d = union(d, g.path(th, [0.10, 0.088, 0.080, 0.066], 0.03), 0.06)
        for a, b in (((-0.22, -.155, 0.47), (0.12, -.165, 0.52)), ((-0.17, -.17, 0.36), (0.19, -.175, 0.43)),
                     ((0.03, -.19, 0.12), (0.10, -.185, 0.40))):
            d = cut(d, g.capsule(W(*a), W(*b), 0.004), 0.03)
        v, f = g.mesh(d)
        o = self._par(make_mesh("hand", v, f, self.skin), self.arm)
        q = v-w
        c = np.tile([0.50, 0.265, 0.150], (len(v), 1))
        front = smoothstep(0.0, -0.10, q[:, 1])*smoothstep(-0.05, 0.12, q[:, 2])
        c = c*(1-0.6*front[:, None])+np.array([0.62, 0.32, 0.215])*0.6*front[:, None]
        tip = front*0
        for x, z, L, r, a in fingers:
            e = np.array([x+np.sin(np.radians(a))*L, -0.11, z+L*0.98])
            tip = np.maximum(tip, np.exp(-((q-e)**2).sum(1)/0.10**2))
        c = c*(1-0.4*tip[:, None])+np.array([0.62, 0.22, 0.15])*0.4*tip[:, None]
        set_vcol(o, c)

    def _seat(self):
        wood = mat("wood", (0.16, 0.065, 0.028), 0.42)
        nt = wood.node_tree
        w = nt.nodes.new("ShaderNodeTexNoise")
        w.inputs["Scale"].default_value = 3.0
        w.inputs["Detail"].default_value = 8
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (0.35, 5, 5)
        tc = nt.nodes.new("ShaderNodeTexCoord")
        rp = nt.nodes.new("ShaderNodeValToRGB")
        rp.color_ramp.elements[0].position, rp.color_ramp.elements[1].position = 0.35, 0.7
        rp.color_ramp.elements[0].color, rp.color_ramp.elements[1].color = (0.055, 0.02, 0.009, 1), (0.25, 0.105, 0.042, 1)
        nt.links.new(tc.outputs["Object"], mp.inputs[0])
        nt.links.new(mp.outputs[0], w.inputs["Vector"])
        nt.links.new(w.outputs[0], rp.inputs[0])
        nt.links.new(rp.outputs[0], nt.nodes["Principled BSDF"].inputs["Base Color"])
        cot = mat("cushion", (0.70, 0.60, 0.44), 0.9, Sheen_Weight=0.3)
        add_bump(cot, 6, 0.35, 5, 0.06)

        def box(c, s, m, bev=0.05, seg=4):
            x, y, z = [q/2 for q in s]
            v = [(a*x, b*y, e*z) for a in (-1, 1) for b in (-1, 1) for e in (-1, 1)]
            f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
            o = make_mesh("box", v, f, m, smooth=True)
            b = o.modifiers.new("b", "BEVEL")
            b.width, b.segments = bev, seg
            o.location = c
            return self._par(o, self.root)
        box((0, -0.15, -4.36), (5.7, 3.7, 0.24), cot, 0.11, 6)
        box((0, -0.15, -4.60), (6.2, 4.1, 0.26), wood, 0.03)
        for x in (-2.85, 2.85):
            for y in (-1.95, 1.65):
                box((x, y, -4.98), (0.30, 0.30, 0.70), wood, 0.05)
        box((0, -2.05, -4.86), (5.5, 0.10, 0.26), wood, 0.03)

    def animate(self, ph, talk=1.0):
        """Seamless idle/speaking loop. ph in [0,1)."""
        w = 2*np.pi*ph
        breathe = np.sin(2*w)
        self.head.rotation_euler = (np.radians(1.2+2.3*talk*np.sin(2*w+0.6)+1.1*talk*np.sin(3*w)),
                                    np.radians(2.4*np.sin(w+1.0)),
                                    np.radians(5.0*np.sin(w)+1.8*talk*np.sin(3*w+0.4)))
        self.head.location = (0.018*np.sin(w), -0.04, self.neck_drop+0.014*breathe)
        self.blanket.scale = (1+0.004*breathe, 1+0.007*breathe, 1)
        if hasattr(self, "arm"):
            self.arm.rotation_euler = (np.radians(2.6*np.sin(2*w+0.9)*talk), np.radians(2.8*np.sin(w+0.3)),
                                       np.radians(2.0*np.sin(w+1.7)))


def plaid(n=1024):
    """Woven check blanket texture, generated so the repo carries no third-party art."""
    base, dark = np.array([0.215, 0.050, 0.030]), np.array([0.060, 0.022, 0.020])
    ochre, cream = np.array([0.48, 0.225, 0.045]), np.array([0.62, 0.50, 0.33])
    t = np.arange(n)/n

    def stripes(t):
        c = np.tile(base, (n, 1))
        for a, b, k in ((.00, .16, dark), (.42, .58, dark), (.205, .222, ochre), (.36, .377, ochre),
                        (.285, .300, cream), (.70, .712, ochre), (.785, .81, cream), (.88, .892, ochre)):
            c[(t >= a) & (t < b)] = k
        return c
    s = stripes(t)
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    warp = (((i+j)//4) % 2)[..., None]
    img = np.where(warp, s[None, :, :]*1.12, s[:, None, :]*0.92)
    img = img*0.75+0.25*(s[None]+s[:, None])/2
    img *= 1+0.10*np.random.default_rng(0).normal(size=(n, n, 1))
    im = bpy.data.images.new("plaid", n, n, float_buffer=True)
    im.colorspace_settings.name = "Linear Rec.709"
    im.pixels.foreach_set(np.concatenate([np.clip(img, 0, 1), np.ones((n, n, 1))], -1).astype(np.float32).ravel())
    im.pack()
    return im
