"""Procedural stylised 3D character: an elderly saint wrapped in a plaid blanket.

Everything is sculpted from code (no photos, no downloaded models), then rigged
with real shape keys for speech and rotating eyelids for blinks.
"""
import bpy, numpy as np
from scipy.spatial import cKDTree
from mathutils import Matrix, Vector
from sdf import Grid, union, cut, smoothstep, rot

EYE_X, EYE_Y, EYE_Z, EYE_R = 0.288, -0.640, 0.095, 0.150
MZ, MW, SMILE = -0.555, 0.280, 0.068          # mouth line height, half width


SLIT = 0.0155                 # half thickness of the lip gap in the sculpt; closed by speech()


def mouth_line(x):
    """Resting smile curve of the lips."""
    return MZ + SMILE*(np.abs(x)/MW)**2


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
    length = np.broadcast_to(length, n)*rng.uniform(0.6, 1.25, n)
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
# Proportions measured from archival photographs and film (front, both three-quarters, profile).
FACES = {
    "baba": dict(skull=(0.735, 0.95, 0.85), jaw=0.44, chin=0.0, nose=1.0, nosew=1.0, age=1.0, ear=1.0, cheek=1.0, brow=1.0),
    "young": dict(skull=(0.74, 0.90, 0.80), jaw=0.40, chin=0.02, nose=0.80, nosew=0.92, age=0.0, ear=0.85, cheek=0.9, brow=0.6),
    "woman": dict(skull=(0.72, 0.88, 0.80), jaw=0.33, chin=0.05, nose=0.68, nosew=0.80, age=0.12, ear=0.8, cheek=1.1, brow=0.3),
    "elder": dict(skull=(0.72, 0.90, 0.80), jaw=0.39, chin=0.0, nose=0.92, nosew=1.05, age=1.2, ear=1.05, cheek=0.8, brow=0.9),
    "oldwoman": dict(skull=(0.71, 0.88, 0.78), jaw=0.34, chin=0.04, nose=0.78, nosew=0.95, age=1.1, ear=0.9, cheek=1.0, brow=0.4),
}


def head_sdf(step, f=None):
    f = f or FACES["baba"]
    A = f["age"]
    g = Grid((-1.12, -1.42, -1.75), (1.12, 1.15, 1.42), step)
    S = (1, -1)
    d = g.ellipsoid((0, 0.10, 0.42), f["skull"])
    d = union(d, g.ellipsoid((0, -0.28, 0.42), (0.60, 0.60, 0.52)), 0.16)          # tall frontal bone
    d = union(d, g.ellipsoid((0, -0.10, -0.26), (0.645, 0.70, 0.70)), 0.20)
    for s in S:
        d = union(d, g.ellipsoid((s*0.43, -0.53, -0.07), (0.215*f["cheek"], 0.20, 0.17)), 0.15)   # cheekbones
        d = union(d, g.sphere((s*f["jaw"], -0.26, -0.62), 0.245), 0.20)            # square jaw
        d = union(d, g.ellipsoid((s*0.29, -0.61, -0.36), (0.195, 0.18, 0.20)), 0.13)   # soft lower cheek
    d = union(d, g.ellipsoid((0, -0.64, -0.90+f["chin"]), (0.24, 0.20, 0.155)), 0.15)
    d = union(d, g.ellipsoid((0, -0.25, -0.95), (0.40, 0.42, 0.18)), 0.2)
    d = union(d, g.ellipsoid((0, -0.655, -0.545), (0.33, 0.215, 0.20)), 0.13)      # muzzle
    d = union(d, g.capsule((0, -0.655, 0.18), (0, -0.665, -0.42), 0.185, 0.215), 0.14)   # mid-face carries the nose
    for s in S:
        # heavy brow sitting low over deep sockets
        k = f["brow"]
        d = union(d, g.path([(s*0.09, -0.81, 0.245), (s*0.29, -0.80, 0.325), (s*0.50, -0.62, 0.24)],
                            [0.050+.028*k, 0.055+.032*k, 0.05], 0.05), 0.10)
        d = cut(d, g.ellipsoid((s*0.30, -0.95, 0.10), (0.20, 0.19, 0.145)), 0.11)
        d = cut(d, g.sphere((s*0.70, -0.60, 0.33), 0.10), 0.18)                     # temples
    # long straight nose with a firm bridge
    N, w = f["nose"], f["nosew"]
    tip = -0.885-0.145*N
    d = union(d, g.path([(0, -0.79, 0.25), (0, -0.835-0.045*N, 0.06), (0, tip+0.050, -0.17), (0, tip+0.01, -0.285)],
                        [0.066*w, 0.080*w, 0.098*w, 0.098*w], 0.05), 0.075)
    d = union(d, g.ellipsoid((0, tip+0.015, -0.305), (0.128*w, 0.115, 0.095)), 0.05)
    for s in S:
        d = union(d, g.ellipsoid((s*0.138*w, -0.880, -0.315), (0.074*w, 0.115, 0.078)), 0.045)
        d = cut(d, g.ellipsoid((s*0.070*w, -0.935, -0.395), (0.034, 0.055, 0.042)), 0.028)
        d = cut(d, g.path([(s*0.215*w, -0.87, -0.245), (s*0.225*w, -0.84, -0.33)], [.006, .008]), 0.035)
    # lips
    xs = np.linspace(-MW, MW, 9)
    yl = lambda x: -0.872+0.13*(x/MW)**2
    up = [(x, yl(x)-0.008, mouth_line(x)+0.032-0.010*(abs(x) < 0.03)) for x in xs]
    lo = [(x, yl(x)-0.006, mouth_line(x)-0.044+0.02*(abs(x)/MW)**2) for x in xs]
    taper = 1-0.72*(np.abs(xs)/MW)**2
    full = 0.9 if A > .5 else 1.12
    d = union(d, g.path(up, 0.033*full*taper+0.006, 0.02), 0.032)
    d = union(d, g.path(lo, 0.048*full*taper+0.006, 0.02), 0.035)
    d = cut(d, g.capsule((0, -0.93, -0.42), (0, -0.91, -0.485), 0.016), 0.045)
    d = cut(d, g.path([(-.16, -.79, -.715), (0, -.845, -.70), (.16, -.79, -.715)], [.004, .012, .004]), 0.06)
    def on(d, x, z, sink=0.0):
        """Point on the front surface at (x, z)."""
        i, k = int(round((x-g.lo[0])/step)), int(round((z-g.lo[2])/step))
        col = d[i, :, k]
        j = int(np.argmax(col < 0))
        y = g.lo[1]+step*(j-col[j]/(col[j-1]-col[j]+1e-9)*-1) if j else -.8
        return (x, float(y)-0.004+sink, z)

    def crease(d, pts, rad, k, sink=0.0):
        n = len(pts)
        t = np.linspace(0, n-1, 13)
        q = [(np.interp(a, range(n), [p[0] for p in pts]), np.interp(a, range(n), [p[1] for p in pts])) for a in t]
        rr = rad*np.sin(np.linspace(.12, np.pi-.12, 13))**.7+.0008
        return cut(d, g.path([on(d, x, z, sink) for x, z in q], rr, .008), k)
    if A > 0.05:                                             # a lived-in face
        for s in S:
            d = crease(d, [(s*.205, -.29), (s*.30, -.40), (s*.375, -.54), (s*.385, -.63)], .022*A, .055+.03*A)     # smile folds
            d = crease(d, [(s*.47, -.28), (s*.525, -.42), (s*.52, -.56)], .009*A, .07)
            for a, b in (((.485, .125), (.60, .20)), ((.49, .085), (.625, .095)), ((.48, .045), (.60, -.01))):
                d = crease(d, [(s*a[0], a[1]), (s*b[0], b[1])], .0060*A, .024)
            d = crease(d, [(s*.16, -.035), (s*.28, -.092), (s*.41, -.045)], .0080*A, .030)                        # under-eye folds
            d = crease(d, [(s*.20, -.10), (s*.31, -.155), (s*.43, -.125)], .0050*A, .034)
            d = crease(d, [(s*.048, .19), (s*.055, .30)], .0055*A, .026)                                          # frown lines
        for z, wd in ((0.47, .36), (0.565, .41), (0.655, .39), (0.74, .30)):
            d = crease(d, [(x, z+.018*np.cos(abs(x)*9)) for x in np.linspace(-wd, wd, 9)], .0062*A, .030)
    for s in S:                                              # large, long-lobed ears
        E = f["ear"]*.93
        R = rot("z", -s*24) @ rot("y", s*9)
        c = np.array((s*0.765, 0.08, 0.00))
        e = g.ellipsoid(c, (0.070, 0.20*E, 0.305*E), R)
        e = union(e, g.ellipsoid(c+[s*0.000, -0.045, -0.265*E], (0.046, 0.085, 0.105*E)), 0.10)
        e = cut(e, g.ellipsoid(c+[s*0.075, -0.02, 0.05], (0.055, 0.125*E, 0.20*E), R), 0.035)
        e = union(e, g.path([c+[s*0.03, -0.02, 0.17*E], c+[s*0.045, 0.055, 0.02], c+[s*0.02, 0.0, -0.13]], [.022, .03, .02], .02), 0.03)
        e = union(e, g.ellipsoid(c+[s*0.004, -0.135, -0.03], (.030, .040, .050)), 0.05)
        d = union(d, e, 0.045)
    d = union(d, g.capsule((0, 0.10, -0.80), (0, 0.22, -1.72), 0.44, 0.44), 0.13)
    for s in S:
        d = union(d, g.capsule((s*.33, .02, -.72), (s*.10, -.18, -1.6), .055, .065), 0.10)
    for z in (-1.12, -1.24):
        d = cut(d, g.path([(-.33, -.24, z+.06), (0, -.36, z), (.33, -.24, z+.06)], [.004, .009*A+.001, .004]), 0.05)
    cav = g.ellipsoid((0, -0.585, MZ+0.005), (0.235, 0.20, 0.115))
    th = SLIT
    slit = np.maximum(np.maximum(np.abs(g.z-(MZ+SMILE*(g.x/MW)**2))-th, np.abs(g.x)-MW*0.97), g.y+0.60)
    slit = np.maximum(slit, -(g.y+1.2))
    d = np.maximum(d, -np.minimum(cav, slit))
    for s in S:
        hole = np.maximum(g.sphere((s*EYE_X, EYE_Y, EYE_Z), EYE_R+0.004), EYE_Z-0.068-g.z)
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
    jaw = smoothstep(0.02, 0.34, line-z)*smoothstep(0.85, 0.2, np.abs(x))*smoothstep(-1.20, -0.93, z)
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
    chk = np.exp(-(((np.abs(x)-0.40)/0.17)**2+((z+0.22)/0.17)**2))*front     # cheeks lift on smile
    out[:, 2] += chk*0.03*wide
    out[:, 1] -= chk*0.02*wide
    return out


# mouth shape library: name -> (open, wide, round)
MOUTHS = {
    "rest": (0, 0.85, 0), "smile": (0.0, 1.0, 0),
    "a1": (0.30, 0.35, 0), "a2": (0.62, 0.3, 0), "a3": (0.95, 0.2, 0),
    "e1": (0.22, 0.75, 0), "e2": (0.48, 0.8, 0),
    "o1": (0.20, 0, 0.75), "o2": (0.55, 0, 0.85), "f": (0.10, 0.25, 0),
}


LOOKS = {   # skin base (linear), hair colours and styling per character
    "baba": dict(face="baba", skin=(0.325, 0.165, 0.098), scalp="shaved", beard="stubble", mous="heavy", brows="thick", browgrey=.24,
                 light=(0.74, 0.71, 0.66), dark=(0.075, 0.062, 0.055), lid=-28, iris=(0.050, 0.020, 0.010)),
    "elder": dict(face="elder", skin=(0.30, 0.145, 0.082), scalp="short", beard="none", mous="heavy", brows="thick",
                  light=(0.78, 0.76, 0.72), dark=(0.62, 0.60, 0.57), lid=-18, iris=(0.06, 0.025, 0.012)),
    "oldwoman": dict(face="oldwoman", skin=(0.36, 0.185, 0.110), scalp="parted", beard="none", mous="none", brows="thin",
                     light=(0.70, 0.68, 0.65), dark=(0.35, 0.33, 0.32), lid=-18, iris=(0.06, 0.025, 0.012)),
    "man": dict(face="young", skin=(0.33, 0.165, 0.095), scalp="full", beard="none", mous="neat", brows="thick",
                light=(0.016, 0.012, 0.010), dark=(0.012, 0.009, 0.008), lid=-22, iris=(0.055, 0.022, 0.010)),
    "youth": dict(face="young", skin=(0.37, 0.190, 0.112), scalp="full", beard="none", mous="none", brows="thick",
                  light=(0.016, 0.012, 0.010), dark=(0.012, 0.009, 0.008), lid=-23, iris=(0.055, 0.022, 0.010)),
    "woman": dict(face="woman", skin=(0.40, 0.210, 0.125), scalp="parted", beard="none", mous="none", brows="thin",
                  light=(0.016, 0.012, 0.010), dark=(0.012, 0.009, 0.008), lid=-23, iris=(0.055, 0.022, 0.010)),
    "western": dict(face="young", skin=(0.62, 0.345, 0.245), scalp="full", beard="none", mous="neat", brows="thick",
                    light=(0.20, 0.105, 0.045), dark=(0.13, 0.065, 0.030), lid=-22, iris=(0.10, 0.17, 0.22)),
}


class Baba:
    """The main character; also the base for every other person, so the whole cast shares one style."""

    def __init__(self, step=0.015, hair_density=1.0, pose="bless", seat=True, look="baba", body=True):
        self.L = LOOKS[look]
        self.root = bpy.data.objects.new("root", None)
        self.head = bpy.data.objects.new("head", None)
        for o in (self.root, self.head):
            bpy.context.scene.collection.objects.link(o)
        self.head.parent = self.root
        self.neck_drop = 0
        self.follow = []      # (object, neutral points, kind) deformed with speech
        self._head(step, hair_density)
        if body:
            self._body(pose, seat)

    def _par(self, ob, to=None):
        ob.parent = to or self.head
        return ob

    def _head(self, step, dens):
        L = self.L
        g, d = head_sdf(step, FACES[L["face"]])
        v, f = g.mesh(d)
        v = v.astype(np.float64)
        skin = self.skin = mat("skin", rough=0.50, Subsurface_Weight=0.16, Subsurface_Scale=0.05)
        b = skin.node_tree.nodes["Principled BSDF"]
        b.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.18)
        b.inputs["Specular IOR Level"].default_value = 0.38
        use_vcol(skin)
        add_bump(skin, 58, 0.50, 8, 0.010)
        ob = self._par(make_mesh("face", v, f, skin))
        x, y, z = v.T
        ax = np.abs(x)
        base = np.array(L["skin"])
        col = np.tile(base, (len(v), 1))
        rng = np.random.default_rng(3)

        def tint(w, c):
            col[:] = col*(1-w[:, None])+np.asarray(c)*w[:, None]
        blob = lambda cx, cy, cz, r: np.exp(-(((ax-cx)**2+(y-cy)**2+(z-cz)**2)/r**2))
        red, deep = base*[1.30, 0.86, 0.80], base*[0.50, 0.42, 0.42]
        tint(0.55*blob(.44, -.66, -.10, .22), red)
        tint(0.60*blob(0, -1.08, -.28, .15), red)
        tint(0.45*blob(.80, 0, .0, .27), red)
        tint((0.62 if L["face"] in ("baba", "elder") else 0.35)*blob(EYE_X, -.80, EYE_Z+.01, .19), deep)   # deep-set eyes
        tint(0.45*np.exp(-((ax-(.225+.36*np.clip(-.30-z, 0, .4)))/.028)**2)*smoothstep(-.28, -.34, z)*smoothstep(-.66, -.56, z)*(y < -.62)*FACES[L["face"]]["age"], deep)
        # broad mottling and age spots
        mott = np.sin(x*9+3*np.sin(z*7))*np.sin(z*11+2*np.sin(y*8))*np.sin(y*10+x*5)
        col *= 1+0.09*mott[:, None]
        if FACES[L["face"]]["age"] > .5:
            for _ in range(34):
                a, h = rng.uniform(-1.3, 1.3), rng.uniform(.3, 1.2)
                q = np.array([.74*np.sin(a), -.86*np.cos(a), h])
                tint(.30*np.exp(-(((v-q)**2).sum(1))/rng.uniform(.012, .035)**2), deep)
        shadow = np.array(L["dark"])*.55+base*.45
        if L["beard"] != "none":
            tint(0.42*self._beard_mask(v)[0], shadow*[1.0, 1.0, 1.05]+.02)
        if L["scalp"] in ("shaved", "short"):
            tint(0.36*self._scalp_mask(v), base*.42+np.array([.045, .045, .050]))
        if L["scalp"] in ("full", "parted"):
            tint(0.92*self._scalp_mask(v), np.array(L["dark"])*1.2)
        yl = -0.872+0.13*(x/MW)**2
        ll = smoothstep(0.095, 0.040, np.abs(z-(mouth_line(x)-0.006)))*smoothstep(1.0, .75, ax/MW)*smoothstep(-0.80, -0.86, y)
        tint((0.80 if L["face"] == "woman" else 0.62)*ll, base*[.95, .52, .52] if L["face"] != "woman" else (0.40, 0.075, 0.075))
        inside = (ax < 0.24) & (y > yl+0.05) & (y > -0.775) & (y < -.40) & (np.abs(z-MZ-0.01) < 0.118)
        tint(inside*1.0, (0.075, 0.012, 0.012))
        col *= (1+0.030*rng.normal(size=(len(v), 1)))
        if L["face"] in ("woman", "oldwoman"):                 # bindi
            tint(((x**2+(z-.40)**2) < .030**2)*(y < -.6)*1.0, (0.55, 0.01, 0.01))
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
        k = ob.shape_key_add(name="browup")
        w = np.exp(-(((ax-.30)/.26)**2+((z-.36)/.20)**2))*(y < -.45)
        up = tuck(v+np.c_[0*w, 0*w, .062*w])
        k.data.foreach_set("co", up.astype(np.float32).ravel())
        self.face = ob
        self._hair(v, n0.reshape(-1, 3), dens, rng)
        self._eyes(skin, base)
        self._mouth()

    # masks shared by skin tint and strand placement
    def _scalp_mask(self, v):
        x, y, z = v.T
        ax = np.abs(x)
        if self.L["scalp"] in ("shaved", "short"):
            hl = 0.80-0.62*smoothstep(0.40, 0.76, ax)                       # receding front, full sides and back
            m = smoothstep(-0.55, -0.15, y+0.10*smoothstep(.5, .75, ax))*smoothstep(hl-0.12, hl+0.16, z+0.85*smoothstep(-0.15, 0.35, y))
            m = m*(0.35+0.65*np.maximum(smoothstep(1.15, 0.70, z), smoothstep(.1, .5, y)))
            m = np.maximum(m, smoothstep(0.58, 0.70, ax)*smoothstep(-0.42, -0.25, y)*smoothstep(-0.22, 0.0, z))
        else:
            hl = 0.72-0.50*smoothstep(0.42, 0.74, ax)
            m = smoothstep(hl-0.02, hl+0.05, z+1.2*smoothstep(-0.10, 0.25, y)+0.10*smoothstep(-.6, -.3, y))
            m = np.maximum(m, smoothstep(0.62, 0.70, ax)*smoothstep(-0.36, -0.28, y)*smoothstep(-0.10, -0.02, z))
        ear = (ax > 0.76) & (np.abs(y-0.06) < 0.26) & (np.abs(z) < 0.36)
        return m*(~ear)*(z > -0.60)

    def _beard_mask(self, v):
        """Returns (coverage, extra length weight): short all over the jaw, fullest on the chin."""
        x, y, z = v.T
        ax = np.abs(x)
        line = mouth_line(np.clip(x, -MW, MW))
        lip = (np.abs(z-(line-0.015)) < 0.078) & (ax < MW*1.05) & (y < -0.7)
        edge = -0.47+0.55*smoothstep(0.44, 0.70, ax)                         # cheek line rises toward the ears
        bd = smoothstep(edge+0.09, edge-0.10, z)*smoothstep(0.12, -0.12, y)*smoothstep(-1.16, -0.99, z)*(~lip)*(ax < 0.72)
        bd = bd*(1-smoothstep(-0.40, -0.24, z)*smoothstep(-0.30, -0.42, y))      # sideburns stay by the ears
        inner = (ax < 0.26) & (y > -0.80) & (np.abs(z-MZ) < 0.18)
        bd = bd*(~inner)
        chin = np.exp(-((ax/0.30)**2+((z+0.84)/0.20)**2))
        return np.clip(bd*(0.55+0.45*np.maximum(chin, smoothstep(.62, .45, ax)*smoothstep(-.55, -.7, z))), 0, 1), chin

    def _hair(self, v, n, dens, rng):
        L = self.L
        x, y, z = v.T
        ax = np.abs(x)
        light, dark = mat("hair_l", L["light"], 0.42), mat("hair_d", L["dark"], 0.42)
        for m in (light, dark):
            m.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.35

        def pick(w, count):
            w = np.maximum(w, 0)
            idx = rng.choice(len(v), max(8, int(count*dens)), p=w/w.sum())
            return v[idx]+rng.normal(scale=0.005, size=(len(idx), 3)), n[idx], idx

        def split(fn, r, d, frac, length, radius, curl, droop, seed, soft=True, nm="h"):
            """Salt-and-pepper: scatter strands between the light and dark material."""
            k = rng.random(len(r)) < frac
            for q, mt, sd in ((k, light, 0), (~k, dark, 1)):
                if q.sum() > 4:
                    ln = length[q] if np.ndim(length) else length
                    if soft:
                        self._soft(nm, r[q], d[q], ln, radius, mt, curl, droop, seed+sd)
                    else:
                        self._par(hair(nm, r[q], d[q], ln, radius, mt, curl=curl, droop=droop, seed=seed+sd)[0])
        sc = self._scalp_mask(v)
        if L["scalp"] in ("shaved", "short"):
            r, m, _ = pick(sc, 26000)
            split(None, r, m*0.8+np.array([0, 0.30, -0.30]), .55, 0.030 if L["scalp"] == "shaved" else .06, 0.0024, .2, 0, 1, False, "scalp")
        else:
            r, m, _ = pick(sc, 42000)
            side = np.sign(r[:, 0]+(0 if L["scalp"] == "parted" else .22))
            comb = np.c_[side*0.9, 0.55+0*r[:, 0], -0.55+0*r[:, 0]]
            split(None, r, comb+m*0.34, .5, 0.26 if L["scalp"] == "parted" else 0.20, 0.0030, .10, .25, 1, False, "scalp")
        # eyebrows: thick, dark, arched, close to the eyes
        arch = 0.300+0.060*np.sin(np.clip((ax-0.07)*5.6, 0, 3.0))-0.075*smoothstep(.40, .56, ax)
        thick = (0.030 if L["face"] in ("baba", "elder") else .021) if L["brows"] == "thick" else 0.016
        bw = np.exp(-((z-arch)/thick)**2)*smoothstep(0.075, 0.13, ax)*smoothstep(0.575, 0.47, ax)*(y < -0.5)
        r, m, _ = pick(bw, 3000 if L["brows"] == "thick" else 1000)
        dirn = np.c_[np.sign(r[:, 0])*0.95, np.full(len(r), -0.22), 0.50-1.45*np.abs(r[:, 0])]+m*0.24
        n0 = set(bpy.data.objects)
        split(None, r, dirn, L.get("browgrey", .1), 0.080, 0.0030, .16, 0, 20, False, "brows")
        self.brows = [o for o in bpy.data.objects if o not in n0]
        mline = mouth_line(np.clip(x, -MW, MW))
        if L["mous"] != "none":                                  # moustache falls over the upper lip and past the corners
            hv = L["mous"] == "heavy"
            cz = -0.445-0.215*(ax/0.36)**1.7
            ms = np.exp(-((z-cz)/(0.050 if hv else .030))**2)*smoothstep(0.004, 0.035, ax)*smoothstep(0.43 if hv else .34, 0.31 if hv else .26, ax)*(y < -0.62)*(z > mline+0.030)
            r, m, _ = pick(ms, 13000 if hv else 9000)
            dirn = np.c_[np.sign(r[:, 0])*(0.42+0.9*np.abs(r[:, 0])), np.full(len(r), -0.16), -0.72+0.4*np.abs(r[:, 0])]+m*0.40
            split(None, r, dirn, .66, 0.150 if hv else .055, 0.0025, .16, .10, 30, True, "moustache")
        if L["beard"] != "none":
            bd, chin = self._beard_mask(v)
            r, m, idx = pick(bd**1.15, 52000)
            ln = 0.062+0.070*chin[idx]
            dirn = m*0.62+np.array([0, -0.12, -0.55])
            split(None, r, dirn, .68, ln, 0.0026, .42, .08, 40, True, "beard")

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
        lidm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*(np.asarray(base)*[.84, .76, .76]), 1)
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
            col = np.tile([0.70, 0.62, 0.54], (len(t), 1))
            iris = smoothstep(0.57, 0.53, t)[:, None]
            streak = 0.75+0.25*np.sin(p*23)*np.sin(p*7+1)
            ic = np.array(self.L["iris"])*2.0*streak[:, None]*(0.45+1.3*smoothstep(0.48, 0.28, t))[:, None]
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
                R = EYE_R*(1.075 if kind == "up" else 1.060)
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
                o = self.L["lid"]
                a = o+10*squint+blink*(16-o-10*squint)+look[1]*0.45*(1-blink)
                l.rotation_euler = (np.radians(a), np.radians(s*(4-2*blink)), 0)
            else:
                a = 20-10*squint-blink*4
                l.rotation_euler = (np.radians(a), np.radians(-s*3), 0)

    def set_brow(self, a):
        self.face.data.shape_keys.key_blocks["browup"].value = a
        for o in self.brows:
            o.location.z = .056*a

    def look_at(self, cam):
        """Eye direction (yaw, pitch) that meets the camera from the current head pose."""
        bpy.context.view_layer.update()
        q = self.head.matrix_world.inverted() @ Vector(cam)
        q = np.array(q)-[0, EYE_Y, EYE_Z]
        yaw = np.degrees(np.arctan2(q[0], -q[1]))
        pit = -np.degrees(np.arctan2(q[2], np.hypot(q[0], q[1])))
        return float(np.clip(yaw, -26, 26)), float(np.clip(pit, -14, 16))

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
            if k.name != "browup":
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
    def _wool(self):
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
        e[1].position, e[1].color = 0.002, (0.020, 0.030, 0.075, 1)
        for pos, c4 in ((0.055, (0.50, 0.48, 0.44, 1)), (0.075, (0.020, 0.030, 0.075, 1)), (0.11, (0, 0, 0, 0))):
            q = e.new(pos)
            q.color = c4
        mx = nt.nodes.new("ShaderNodeMix")
        mx.data_type = "RGBA"
        nt.links.new(at.outputs["Fac"], rp.inputs[0])
        nt.links.new(rp.outputs["Alpha"], mx.inputs["Factor"])
        nt.links.new(img.outputs["Color"], mx.inputs["A"])
        nt.links.new(rp.outputs["Color"], mx.inputs["B"])
        nt.links.new(mx.outputs["Result"], nt.nodes["Principled BSDF"].inputs["Base Color"])
        add_bump(wool, 90, 0.40, 6, 0.010)
        return wool

    @staticmethod
    def _plaid_uv(ob, hem, rest=None):
        me = ob.data
        c = np.empty(len(me.vertices)*3, np.float32)
        me.vertices.foreach_get("co", c)
        c = c.reshape(-1, 3) if rest is None else rest
        uv = np.c_[c[:, 0]*0.92+0.22*c[:, 2], c[:, 2]*0.92-0.70*c[:, 1]-0.12*c[:, 0]]
        h = me.attributes.new("hem", "FLOAT", "POINT")
        h.data.foreach_set("value", hem.astype(np.float32))
        li = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", li)
        l = me.uv_layers.new(name="UV")
        l.data.foreach_set("uv", (uv[li]/1.75).astype(np.float32).ravel())

    def _stand(self):
        """Walking figure wrapped shoulder to shin in the blanket."""
        self.neck_drop = -0.26
        self.head.scale = (0.91,)*3
        g = Grid((-2.0, -1.5, -7.6), (2.0, 1.6, -0.7), 0.05)
        d = g.ellipsoid((0, 0.26, -1.98), (1.36, 0.74, 0.78))
        d = union(d, g.capsule((0, .12, -2.7), (0, .10, -5.8), 1.10, .98), .4)
        for s in (1, -1):
            d = union(d, g.capsule((s*1.05, .2, -1.95), (s*1.02, -.10, -3.5), .42, .44), .3)
        d = union(d, g.capsule((-.55, -.55, -3.25), (.50, -.72, -3.05), .30, .28), .3)       # arms folded under the cloth
        th = np.linspace(0, 2*np.pi, 25)
        d = union(d, g.path([(0.62*np.sin(t), 0.20-0.62*np.cos(t), -1.36-0.20*np.cos(t)) for t in th], [.17+.03*np.sin(5*t) for t in th], .05), .10)
        a = np.arctan2(g.x, -g.y)
        k = smoothstep(-2.6, -5.5, g.z)
        d = d+.055*k*np.sin(a*9+1.2*np.sin(g.z*1.3))+.030*np.sin(3.2*g.x+4.5*g.z+1.5*np.sin(g.z))*(1-k*.5)
        d = np.maximum(d, -6.10+.18*np.sin(a*2+.5)-g.z)
        cl = self._par(make_mesh("blanket", *g.mesh(d), None), self.root)
        cl.modifiers.new("s", "SMOOTH").iterations = 3
        cl.modifiers.new("sub", "SUBSURF").render_levels = 1
        cl.data.materials.append(self._wool())
        self._plaid_uv(cl, np.full(len(cl.data.vertices), 9.0))
        self.blanket = cl
        g = Grid((-1.2, -1.1, -7.3), (1.2, 1.1, -5.7), 0.04)
        a = np.arctan2(g.x, -g.y)
        d = np.maximum(g.capsule((0, .1, -5.8), (0, .1, -6.9), .84, .80)+.04*np.sin(a*13), -6.85-g.z)
        dh = mat("dhoti", (0.70, 0.67, 0.60), 0.92, Sheen_Weight=0.35)
        self._par(make_mesh("dhoti", *g.mesh(d), dh), self.root)
        for s in (1, -1):
            g = Grid((-.4, -.95, -.25), (.4, .35, .5), .022)
            d = union(g.ellipsoid((0, -.35, -.05), (.17, .50, .11)), g.capsule((0, 0, .5), (0, 0, 0), .15, .15), .1)
            o = self._par(make_mesh("foot", *g.mesh(d), self.skin), self.root)
            set_vcol(o, np.tile(np.array(self.L["skin"])*.92, (len(o.data.vertices), 1)))
            o.location, o.rotation_euler.z = (s*.38, -.10, -7.0), s*.15

    def _body(self, pose, seat):
        if pose == "stand":
            return self._stand()
        g = Grid((-3.0, -2.3, -4.0), (3.0, 1.9, -0.7), 0.040)
        S = (1, -1)
        d = g.ellipsoid((0, 0.32, -1.98), (1.46, 0.78, 0.78))
        d = union(d, g.ellipsoid((0, 0.12, -2.95), (1.40, 1.00, 1.05)), 0.35)
        for s in S:
            d = union(d, g.capsule((s*1.12, 0.25, -1.88), (s*1.52, 0.00, -2.95), 0.43, 0.48), 0.3)
        d = union(d, g.ellipsoid((0, -0.25, -3.45), (1.75, 1.15, 0.50)), 0.35)
        for s in ((1,) if pose in ("bless", "teach") else S):            # cloth over the resting forearm
            d = union(d, g.capsule((s*1.52, -.05, -2.95), (s*1.40, -.88, -3.22), .44, .30), .25)
        self.elbow = np.array([-1.52, -0.45, -2.95])
        self.wrist = np.array([-1.18, -1.22, -2.10]) if pose == "teach" else np.array([-1.30, -1.12, -1.98])
        raised = pose in ("bless", "teach")
        if raised:
            d = union(d, g.capsule(self.elbow, self.elbow*0.35+self.wrist*0.65, 0.42, 0.33), 0.22)
        hemz = -3.52+0.10*np.sin(g.x*2.3+.6)+0.05*np.sin(g.x*5.1)-0.30*smoothstep(0.2, 1.0, g.y)
        d = np.maximum(d, hemz-g.z)
        # thick rolled collar and the diagonal front edge
        th = np.linspace(0, 2*np.pi, 25)
        col = [(0.62*np.sin(t), 0.20-0.62*np.cos(t), -1.36-0.20*np.cos(t)+0.03*np.sin(3*t)) for t in th]
        d = union(d, g.path(col, [0.17+0.03*np.sin(5*t) for t in th], 0.05), 0.10)
        inner = d+0.10
        wrinkles = (0.030*np.sin(5.2*g.x+3.2*g.z+1.6*np.sin(1.7*g.z))
                    + 0.022*np.sin(8.5*(g.x*0.6+g.z*0.9)+2.2*np.sin(2.3*g.x)))*smoothstep(-1.5, -2.1, g.z)
        cv, cf = g.mesh(d+wrinkles)
        cloth = self._par(make_mesh("blanket", cv, cf, None), self.root)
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
        lift = smoothstep(-0.030, 0.030, side)*(0.045+0.045*np.exp(-(side/0.10)**2))*isfront*smoothstep(-1.42, -1.62, co[:, 2])
        cloth.data.vertices.foreach_set("co", (co+nb*lift[:, None]).astype(np.float32).ravel())
        co = co+nb*lift[:, None]
        hemd = np.where((isfront > 0.5) & (co[:, 2] < -1.5), side, 9.0)
        wool = self._wool()
        self._legs()
        self._rest_hand(1)
        if not raised:
            self._rest_hand(-1)
        sleeve = self._sleeve(pose) if raised else None
        for ob in filter(None, (cloth, sleeve)):
            ob.data.materials.clear()
            ob.data.materials.append(wool)
            self._plaid_uv(ob, hemd if ob is cloth else self.cuff, cv if ob is cloth else None)
        self.blanket = cloth
        self.neck_drop = -0.26
        self.head.scale = (0.91,)*3
        if seat:
            self._seat()

    def _sleeve(self, pose):
        self._hand(pose)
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
        w = np.maximum(smoothstep(-2.15, -1.45, co), smoothstep(-3.20, -3.40, co))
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

    @staticmethod
    def _hand_sdf(g, W, kind="bless", mirror=1):
        """Hand with wrist at W(0,0,0), fingers toward +z, palm toward -y."""
        X = lambda x, y, z: W(x*mirror, y, z)
        d = g.ellipsoid(X(0.0, -0.03, 0.34), (0.250, 0.105, 0.32))
        d = union(d, g.ellipsoid(X(0.13, -0.09, 0.22), (0.125, 0.095, 0.20)), 0.08)
        d = union(d, g.ellipsoid(X(-0.15, -0.07, 0.24), (0.095, 0.08, 0.20)), 0.08)
        fingers = [(0.175, 0.60, 0.47, 0.066, 6), (0.058, 0.64, 0.54, 0.069, 1), (-0.058, 0.62, 0.49, 0.066, -4), (-0.168, 0.555, 0.38, 0.058, -10)]
        for n, (x, z, L, r, a) in enumerate(fingers):
            sx, cz = np.sin(np.radians(a)), np.cos(np.radians(a))
            curl = {"bless": 0.0, "teach": 0.0 if n == 0 else 1.0, "rest": 0.32}[kind]
            pts, ang, p = [X(x-sx*0.12, -0.03, z-0.12)], 0.0, np.array([x, -0.03, z])
            for seg, bend in ((.42, 70), (.33, 95), (.25, 55)):
                ang += np.radians(5+bend*curl)
                p = p+L*seg*np.array([sx*np.cos(ang), -np.sin(ang), cz*np.cos(ang)])
                pts.append(X(*p))
            f = g.path(pts, [r*1.08, r*1.05, r*0.98, r*0.84], 0.018)
            f = union(f, g.sphere(pts[1], r*1.10), .02)                       # knuckle
            for k in (1, 2):
                f = cut(f, g.capsule(pts[k]+[-r, r*1.04, 0], pts[k]+[r, r*1.04, 0], 0.004), 0.020)
            d = union(d, f, 0.026)
        if kind == "teach":
            th = [X(0.17, -0.06, 0.20), X(0.27, -0.20, 0.40), X(0.16, -0.31, 0.54), X(0.04, -0.33, 0.60)]
        else:
            th = [X(0.17, -0.06, 0.20), X(0.32, -0.10, 0.42), X(0.385, -0.13, 0.58), X(0.41, -0.15, 0.71)]
        d = union(d, g.path(th, [0.095, 0.082, 0.074, 0.061], 0.03), 0.05)
        for a in (-.10, 0, .10):                                             # tendons on the back of an old hand
            d = union(d, g.capsule(X(a*.55, .060, .10), X(a, .052, .56), .012), .035)
        return d

    def _skin_hand(self, name, v, f, q, parent):
        o = self._par(make_mesh(name, v, f, self.skin), parent)
        base = np.array(self.L["skin"])
        c = np.tile(base*.95, (len(v), 1))
        front = (smoothstep(0.0, -0.10, q[:, 1])*smoothstep(-0.05, 0.12, q[:, 2]))[:, None]
        c = c*(1-0.55*front)+base*[1.55, 1.45, 1.40]*0.55*front
        c *= (1+.07*np.sin(q[:, 0]*30+4*np.sin(q[:, 2]*14))*np.sin(q[:, 2]*26))[:, None]
        set_vcol(o, c)
        return o

    def _rest_hand(self, side):
        """Hand resting on the knee."""
        g = Grid((-0.62, -0.62, -0.75), (0.62, 0.42, 1.35), 0.0165)
        W = lambda *p: np.array(p, float)
        d = union(self._hand_sdf(g, W, "rest", mirror=-side), g.capsule((0, .0, -.70), (0, 0, .05), .20, .145), .08)
        v, f = g.mesh(d)
        o = self._skin_hand("rest_hand", v, f, v*[-side, 1, 1], self.root)
        o.scale = (.92,)*3
        o.location = (side*1.30, -1.06, -3.30)
        o.rotation_euler = (np.radians(97), np.radians(-side*8), np.radians(-side*20))

    def _legs(self):
        """White dhoti over crossed legs, one bare foot showing."""
        g = Grid((-3.0, -2.35, -4.55), (3.0, 1.2, -3.0), 0.042)
        d = g.ellipsoid((0, -0.35, -3.88), (1.60, 1.15, 0.46))
        for s in (1, -1):
            d = union(d, g.capsule((s*.55, -.10, -3.80), (s*1.72, -.78, -3.86), .46, .40), .22)
            d = union(d, g.capsule((s*1.72, -.80, -3.90), (-s*.10, -1.48, -4.00), .37, .24), .16)
        fold = .020*np.sin(9*g.x+5*g.y+2*np.sin(3*g.z))+.016*np.sin(15*(g.x*.5-g.y)+3*np.sin(2.2*g.x))+.012*np.sin(22*g.y+6*g.x)
        d = np.maximum(d+fold, -(g.z+4.27))
        dh = mat("dhoti", (0.70, 0.67, 0.60), 0.92, Sheen_Weight=0.35)
        add_bump(dh, 60, 0.25, 5, 0.01)
        o = self._par(make_mesh("dhoti", *g.mesh(d), dh), self.root)
        o.modifiers.new("s", "SMOOTH").iterations = 2
        g = Grid((-0.75, -0.55, -0.42), (1.15, 0.55, 0.50), 0.020)       # foot, heel at origin, toes toward +x
        d = union(g.ellipsoid((0.0, 0, 0), (.20, .165, .17)), g.ellipsoid((.42, 0, -.02), (.42, .165, .125)), .12)
        d = union(d, g.capsule((-.62, .06, .16), (-.06, 0, .08), .17, .145), .10)
        d = union(d, g.ellipsoid((.70, 0, -.03), (.20, .185, .10)), .08)
        for k, (y, x, rr) in enumerate(((-.125, .93, .072), (-.045, .955, .052), (.028, .935, .048), (.092, .90, .045), (.150, .855, .041))):
            d = union(d, g.capsule((x-.17, y*.92, -.03), (x, y, -.045), rr*.95, rr), .022)
        v, f = g.mesh(d)
        o = self._par(make_mesh("foot", v, f, self.skin), self.root)
        base = np.array(self.L["skin"])
        c = np.tile(base*.92, (len(v), 1))*(1+.06*np.sin(v[:, :1]*25)*np.sin(v[:, 1:2]*31))
        set_vcol(o, c)
        o.location, o.scale = (0.30, -1.74, -4.02), (1.06,)*3
        o.rotation_euler = (np.radians(58), 0, np.radians(-7))

    def _hand(self, pose):
        """Raised right hand on the forearm."""
        self.arm = bpy.data.objects.new("arm", None)
        bpy.context.scene.collection.objects.link(self.arm)
        self.arm.parent = self.root
        self.arm.location = Vector(self.elbow)
        w = self.wrist-self.elbow
        g = Grid((-0.75, -1.5, -0.4), (1.05, 0.55, 2.25), 0.0145)
        W = lambda *p: np.array(p)+w
        d = union(g.capsule((0.0, 0, 0), W(0, 0, 0), 0.26, 0.145), self._hand_sdf(g, W, pose), 0.09)
        v, f = g.mesh(d)
        self._skin_hand("hand", v, f, v-w, self.arm)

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
        cot = mat("durrie", (0.70, 0.60, 0.44), 0.95, Sheen_Weight=0.3)
        n2 = cot.node_tree
        ti, tg = n2.nodes.new("ShaderNodeTexImage"), n2.nodes.new("ShaderNodeTexCoord")
        ti.image = durrie()
        n2.links.new(tg.outputs["Generated"], ti.inputs["Vector"])
        n2.links.new(ti.outputs["Color"], n2.nodes["Principled BSDF"].inputs["Base Color"])
        add_bump(cot, 9, 0.35, 6, 0.04)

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
        self.head.rotation_euler = (np.radians(2.0+2.0*talk*np.sin(2*w+0.6)),
                                    np.radians(2.6*np.sin(w+1.0)),
                                    np.radians(4.6*np.sin(w)+1.4*talk*np.sin(2*w+0.4)))
        self.head.location = (0.018*np.sin(w), -0.04, self.neck_drop+0.012*breathe)
        self.blanket.scale = (1+0.004*breathe, 1+0.007*breathe, 1)
        if hasattr(self, "arm"):
            self.arm.rotation_euler = (np.radians(5.0*np.sin(2*w+0.9)*talk), np.radians(4.5*np.sin(w+0.3)),
                                       np.radians(4.0*np.sin(w+1.7)))


def durrie(n=1024):
    cols = {"m": (.13, .022, .018), "w": (.60, .53, .42), "k": (.030, .018, .016), "b": (.24, .10, .045)}
    seq = "mmmwkwmmbbmmwwkkwwmmbmmwkwmmm"*2
    row = np.array([cols[c] for c in seq])[(np.arange(n)*len(seq)//n)]
    img = np.tile(row[None], (n, 1, 1))*(1+.16*(((np.arange(n)[:, None]//3+np.arange(n)[None]//3) % 2)[..., None]-.5))
    return pack_image("durrie", img)


def pack_image(name, img):
    n = img.shape[0]
    im = bpy.data.images.new(name, n, n, float_buffer=True)
    im.colorspace_settings.name = "Linear Rec.709"
    im.pixels.foreach_set(np.concatenate([np.clip(img, 0, 1), np.ones((n, n, 1))], -1).astype(np.float32).ravel())
    im.pack()
    return im


def plaid(n=2048):
    """Woven check blanket texture, generated so the repo carries no third-party art."""
    base, navy = np.array([0.045, 0.095, 0.200]), np.array([0.013, 0.022, 0.060])
    red, cream = np.array([0.34, 0.030, 0.034]), np.array([0.66, 0.63, 0.57])
    t = np.arange(n)/n

    def stripes(t):
        c = np.tile(base, (n, 1))
        for a, b, k in ((.00, .20, navy), (.20, .235, cream), (.235, .40, red), (.40, .435, cream), (.435, .60, navy),
                        (.68, .70, cream), (.80, .92, red), (.92, .94, cream)):
            c[(t >= a) & (t < b)] = k
        return c
    s = stripes(t)
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    warp = (((i+j)//2) % 2)[..., None]
    img = np.where(warp, s[None, :, :]*1.05, s[:, None, :]*0.97)
    img = img*0.35+0.65*(s[None]+s[:, None])/2
    img *= 1+0.10*np.random.default_rng(0).normal(size=(n, n, 1))
    return pack_image("plaid", img)
