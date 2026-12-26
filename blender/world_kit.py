"""Procedural set-building kit: terrain, trees, temple, train, people, props."""
import bpy, numpy as np
from mathutils import Vector
from sdf import Grid, union, cut, smoothstep, rot
import baba
from baba import make_mesh, mat, add_bump, use_vcol, set_vcol, hair


def vnoise(x, y, seed=0, octaves=5, gain=0.5):
    """Cheap value-noise fBm."""
    rng = np.random.default_rng(seed)
    out, amp, tot = 0, 1.0, 0
    for o in range(octaves):
        t = rng.random((64, 64))
        f = 2.0**o
        xi, yi = np.floor(x*f).astype(int), np.floor(y*f).astype(int)
        u, v = x*f-xi, y*f-yi
        u, v = u*u*(3-2*u), v*v*(3-2*v)
        g = lambda a, b: t[a % 64, b % 64]
        out = out+amp*((g(xi, yi)*(1-u)+g(xi+1, yi)*u)*(1-v)+(g(xi, yi+1)*(1-u)+g(xi+1, yi+1)*u)*v)
        tot += amp
        amp *= gain
    return out/tot


def link(o):
    bpy.context.scene.collection.objects.link(o)
    return o


def box(c, s, m, bev=0.03, rz=0.0):
    x, y, z = [q/2 for q in s]
    v = [(a*x, b*y, e*z) for a in (-1, 1) for b in (-1, 1) for e in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    o = make_mesh("box", v, f, m, smooth=bev > 0)
    if bev:
        b = o.modifiers.new("b", "BEVEL")
        b.width, b.segments = bev, 3
    o.location, o.rotation_euler.z = c, rz
    return o


def lathe(profile, c, m, seg=48, ribs=0, rib=0.0, rx=0.0, ry=0.0):
    """Revolve [(radius, z), ...]."""
    p = np.array(profile, float)
    a = np.linspace(0, 2*np.pi, seg, endpoint=False)
    k = 1+rib*np.abs(np.sin(a*ribs/2)) if ribs else np.ones(seg)
    v = np.stack([p[:, :1]*np.cos(a)*k, p[:, :1]*np.sin(a)*k, np.repeat(p[:, 1:], seg, 1)], -1).reshape(-1, 3)
    f = [[i*seg+j, i*seg+(j+1) % seg, (i+1)*seg+(j+1) % seg, (i+1)*seg+j] for i in range(len(p)-1) for j in range(seg)]
    o = make_mesh("lathe", v, f, m)
    o.location, o.rotation_euler = c, (rx, ry, 0)
    return o


def cyl(a, b, r, m, seg=20, r2=None):
    a, b = Vector(a), Vector(b)
    L = (b-a).length
    o = lathe([(0, 0), (r, 0), (r if r2 is None else r2, L), (0, L)], a, m, seg)
    o.rotation_euler = (b-a).to_track_quat("Z", "Y").to_euler()
    return o


def ground(size, m, height=lambda x, y: 0*x, n=220, z=0.0, center=(0, 0), ymax=None):
    ax = np.linspace(-size, size, n)
    X, Y = np.meshgrid(ax+center[0], ax+center[1], indexing="ij")
    Z = height(X, Y)+z
    v = np.stack([X, Y, Z], -1).reshape(-1, 3)
    i = np.arange((n-1)*n).reshape(n-1, n)[:, :-1].ravel()
    return make_mesh("ground", v, np.c_[i, i+n, i+n+1, i+1], m)


def noise_mat(name, c1, c2, scale=3.0, rough=0.9, bump=0.4, detail=8, bscale=None, c3=None):
    m = mat(name, c1, rough)
    nt = m.node_tree
    t = nt.nodes.new("ShaderNodeTexNoise")
    t.inputs["Scale"].default_value, t.inputs["Detail"].default_value = scale, detail
    g = nt.nodes.new("ShaderNodeNewGeometry")
    r = nt.nodes.new("ShaderNodeValToRGB")
    e = r.color_ramp.elements
    e[0].position, e[0].color = 0.36, (*c1, 1)
    e[1].position, e[1].color = 0.64, (*c2, 1)
    if c3:
        q = e.new(0.52)
        q.color = (*c3, 1)
    nt.links.new(g.outputs["Position"], t.inputs["Vector"])
    nt.links.new(t.outputs[0], r.inputs[0])
    nt.links.new(r.outputs[0], nt.nodes["Principled BSDF"].inputs["Base Color"])
    add_bump(m, bscale or scale*5, bump, 8, 0.08)
    return m


def emit(name, color, strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0, 0, 0, 1)
    b.inputs["Emission Color"].default_value = (*color, 1)
    b.inputs["Emission Strength"].default_value = strength
    return m


def haze(m, color, start, end, amount=0.9):
    """Aerial perspective baked into a material: fades to `color` with camera distance."""
    nt = m.node_tree
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    src = out.inputs["Surface"].links[0].from_socket
    cam = nt.nodes.new("ShaderNodeCameraData")
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = start, end
    mr.inputs["To Max"].default_value = amount
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs[0].default_value = (*color, 1)
    mx = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(cam.outputs["View Z Depth"], mr.inputs["Value"])
    nt.links.new(mr.outputs[0], mx.inputs[0])
    nt.links.new(src, mx.inputs[1])
    nt.links.new(em.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs["Surface"])
    return m


def sky(top, horizon, strength=1.0, stars=False, sun=None, glow=(1, .7, .4), clouds=0.0, ccol=(1, .95, .9), cseed=0.0):
    """Gradient sky with optional stars and sun glow (direction vector)."""
    nt = bpy.context.scene.world.node_tree
    nt.nodes.clear()
    L = nt.links.new
    N = nt.nodes.new
    tc, sp, rp = N("ShaderNodeTexCoord"), N("ShaderNodeSeparateXYZ"), N("ShaderNodeValToRGB")
    e = rp.color_ramp.elements
    e[0].position, e[0].color = 0.0, (*horizon, 1)
    e[1].position, e[1].color = 0.55, (*top, 1)
    L(tc.outputs["Generated"], sp.inputs[0])
    L(sp.outputs["Z"], rp.inputs[0])
    col = rp.outputs[0]

    def add(sock):
        nonlocal col
        a = N("ShaderNodeMix")
        a.data_type, a.blend_type = "RGBA", "ADD"
        a.inputs["Factor"].default_value = 1
        L(col, a.inputs["A"])
        L(sock, a.inputs["B"])
        col = a.outputs["Result"]
    if sun is not None:
        d = N("ShaderNodeVectorMath")
        d.operation = "DOT_PRODUCT"
        d.inputs[1].default_value = Vector(sun).normalized()
        L(tc.outputs["Generated"], d.inputs[0])
        r2 = N("ShaderNodeValToRGB")
        q = r2.color_ramp.elements
        q[0].position, q[0].color = 0.86, (0, 0, 0, 1)
        q[1].position, q[1].color = 1.0, (*[g*1.6 for g in glow], 1)
        x = q.new(0.965)
        x.color = (*[g*0.22 for g in glow], 1)
        x2 = q.new(0.9975)
        x2.color = (*[g*0.75 for g in glow], 1)
        L(d.outputs["Value"], r2.inputs[0])
        add(r2.outputs[0])
    if stars:
        v = N("ShaderNodeTexVoronoi")
        v.inputs["Scale"].default_value = 95
        r3 = N("ShaderNodeValToRGB")
        q = r3.color_ramp.elements
        q[0].position, q[0].color = 0.0, (2.2, 2.2, 2.4, 1)
        q[1].position, q[1].color = 0.075, (0, 0, 0, 1)
        L(tc.outputs["Generated"], v.inputs["Vector"])
        L(v.outputs["Distance"], r3.inputs[0])
        add(r3.outputs[0])
    if clouds:
        # project the view ray on a flat cloud deck so clouds shrink toward the horizon
        dv, cb = N("ShaderNodeVectorMath"), N("ShaderNodeCombineXYZ")
        mz = N("ShaderNodeMath")
        mz.operation, mz.inputs[1].default_value = "ADD", 0.10
        L(sp.outputs["Z"], mz.inputs[0])
        for q in ("X", "Y", "Z"):
            L(mz.outputs[0], cb.inputs[q])
        dv.operation = "DIVIDE"
        L(tc.outputs["Generated"], dv.inputs[0]), L(cb.outputs[0], dv.inputs[1])
        mp = N("ShaderNodeMapping")
        mp.inputs["Location"].default_value = (cseed, cseed*1.7, 0)
        mp.inputs["Scale"].default_value = (.55, .8, 0)
        L(dv.outputs[0], mp.inputs[0])
        nz, rm, fade, mul = N("ShaderNodeTexNoise"), N("ShaderNodeValToRGB"), N("ShaderNodeMapRange"), N("ShaderNodeMath")
        nz.inputs["Scale"].default_value, nz.inputs["Detail"].default_value, nz.inputs["Roughness"].default_value = 1.25, 9, .56
        L(mp.outputs[0], nz.inputs["Vector"]), L(nz.outputs[0], rm.inputs[0])
        rm.color_ramp.elements[0].position, rm.color_ramp.elements[1].position = .47, .70
        fade.inputs["From Min"].default_value, fade.inputs["From Max"].default_value = .01, .16
        L(sp.outputs["Z"], fade.inputs["Value"])
        mul.operation = "MULTIPLY"
        L(rm.outputs[0], mul.inputs[0]), L(fade.outputs[0], mul.inputs[1])
        m2 = N("ShaderNodeMath")
        m2.operation, m2.inputs[1].default_value = "MULTIPLY", clouds
        L(mul.outputs[0], m2.inputs[0])
        cm = N("ShaderNodeMix")
        cm.data_type = "RGBA"
        cm.inputs["B"].default_value = (*ccol, 1)
        L(m2.outputs[0], cm.inputs["Factor"]), L(col, cm.inputs["A"])
        col = cm.outputs["Result"]
    bg, o = N("ShaderNodeBackground"), N("ShaderNodeOutputWorld")
    bg.inputs[1].default_value = strength
    L(col, bg.inputs[0])
    L(bg.outputs[0], o.inputs[0])


def sun(direction, power, color, angle=2.0):
    l = bpy.data.lights.new("sun", "SUN")
    l.energy, l.color, l.angle = power, color, np.radians(angle)
    o = bpy.data.objects.new("sun", l)
    o.rotation_euler = (-Vector(direction)).to_track_quat("-Z", "Y").to_euler()
    return link(o)


def point(loc, power, color, r=0.1):
    l = bpy.data.lights.new("p", "POINT")
    l.energy, l.color, l.shadow_soft_size = power, color, r
    o = bpy.data.objects.new("p", l)
    o.location = loc
    return link(o)


def scatter(obs, pts, scales, seed=0, tilt=0.06):
    rng = np.random.default_rng(seed)
    for p, s in zip(pts, scales):
        src = obs[rng.integers(len(obs))]
        o = bpy.data.objects.new("i", src.data)
        for m in src.modifiers:
            pass
        o.location, o.scale = p, (s, s, s*rng.uniform(.9, 1.15))
        o.rotation_euler = (rng.normal()*tilt, rng.normal()*tilt, rng.uniform(0, 6.28))
        link(o)


# ------------------------------------------------------------------ nature
def leaf_cloud(centers, radii, m, per=900, size=0.13, seed=0):
    """Thousands of little leaf quads around blob centres, one mesh."""
    rng = np.random.default_rng(seed)
    C, R = np.asarray(centers, float), np.asarray(radii, float)
    k = np.repeat(np.arange(len(C)), (per*(R/R.mean())**2).astype(int))
    n = len(k)
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    p = C[k]+d*(R[k]*rng.uniform(0.55, 1.05, n)**0.6)[:, None]*[1, 1, .8]
    a = np.cross(d, rng.normal(size=(n, 3)))
    a /= np.linalg.norm(a, axis=1, keepdims=True)+1e-9
    b = np.cross(d+0.8*rng.normal(size=(n, 3)), a)
    b /= np.linalg.norm(b, axis=1, keepdims=True)+1e-9
    s = size*rng.uniform(.6, 1.3, n)[:, None]
    v = np.stack([p-a*s, p-b*s*.42, p+a*s, p+b*s*.42], 1).reshape(-1, 3)
    o = make_mesh("leaves", v, np.arange(4*n).reshape(-1, 4), m, smooth=False)
    shade = np.repeat(rng.uniform(.55, 1.35, n), 4)
    set_vcol(o, np.repeat(shade[:, None], 3, 1))
    return o


def leaf_mat(color, name="leaf"):
    m = mat(name, color, 0.55)
    nt = m.node_tree
    a = nt.nodes.new("ShaderNodeVertexColor")
    a.layer_name = "Col"
    x = nt.nodes.new("ShaderNodeMix")
    x.data_type, x.blend_type = "RGBA", "MULTIPLY"
    x.inputs["Factor"].default_value = 1
    x.inputs["A"].default_value = (*color, 1)
    nt.links.new(a.outputs[0], x.inputs["B"])
    nt.links.new(x.outputs["Result"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    return m


def big_tree(loc, h=9.0, spread=5.0, leaf=(0.075, 0.17, 0.025), seed=0, per=1500, bark=None, lsize=0.16):
    """Old neem / banyan: sculpted trunk with roots, limbs, leaf canopy."""
    rng = np.random.default_rng(seed)
    bark = bark or noise_mat("bark", (0.07, 0.040, 0.022), (0.20, 0.13, 0.08), 2.5, .95, .9, bscale=7)
    g = Grid((-spread, -spread, -0.4), (spread, spread, h*0.86), 0.085)
    d = g.path([(0, 0, -.2), (.15, 0, h*.2), (-.1, .1, h*.42)], [.85, .55, .5], .2)
    for i in range(7):
        a = i/7*6.28+rng.uniform(-.2, .2)
        d = union(d, g.path([(0, 0, .9), (np.cos(a)*.8, np.sin(a)*.8, .25), (np.cos(a)*1.9, np.sin(a)*1.9, -.2)], [.3, .28, .1], .1), .25)
    tips = []
    for i in range(8):
        a = i/8*6.28+rng.uniform(-.3, .3)
        r = spread*rng.uniform(.5, .82)
        q = np.array([np.cos(a)*r, np.sin(a)*r, h*rng.uniform(.62, .82)])
        mid = np.array([np.cos(a)*r*.45, np.sin(a)*r*.45, h*rng.uniform(.5, .6)])
        d = union(d, g.path([(-.1, .1, h*.36), mid, q], [.34, .22, .07], .06), .15)
        tips += [q, mid*.4+q*.6+[0, 0, .8], q+rng.normal(size=3)*.9]
    o = make_mesh("trunk", *g.mesh(d), bark)
    tips.append(np.array([0, 0, h*.92]))
    l = leaf_cloud(tips, rng.uniform(1.1, 1.9, len(tips))*spread/5, leaf_mat(leaf), int(per*2.4), lsize*.62, seed)
    o.location = l.location = loc
    return o, l


def pine(seed=0, h=7.0, color=(0.018, 0.065, 0.030), trunk=True):
    """Himalayan deodar: drooping tiers of needles."""
    rng = np.random.default_rng(seed)
    n = 5200
    t = rng.uniform(0.10, 1, n)**0.85
    tier = np.round(t*15)/15
    r = (1-t)**0.85*h*0.24*(0.55+0.45*np.abs(np.sin(tier*47)))*rng.uniform(.15, 1, n)**.5+.03
    a = rng.uniform(0, 6.28, n)
    p = np.c_[np.cos(a)*r, np.sin(a)*r, tier*h-r*.35+rng.normal(size=n)*.05]
    out = np.c_[np.cos(a), np.sin(a), np.full(n, -.45)]
    sd = np.c_[-np.sin(a), np.cos(a), rng.normal(size=n)*.4]
    L, W = .30*rng.uniform(.6, 1.2, n)[:, None], .085
    v = np.stack([p-sd*W, p+out*L, p+sd*W], 1).reshape(-1, 3)
    o = make_mesh("pine", v, np.arange(3*n).reshape(-1, 3), None, smooth=False)
    set_vcol(o, np.repeat(np.repeat((rng.uniform(.5, 1.5, n)*(0.7+.6*t))[:, None], 3, 0), 3, 1))
    o.data.materials.append(leaf_mat(color, "pine"))
    return o


def rock(seed, m, sub=.10):
    rng = np.random.default_rng(seed)
    g = Grid((-1.4, -1.4, -1.1), (1.4, 1.4, 1.2), sub)
    d = g.ellipsoid((0, 0, 0), rng.uniform(.65, 1.0, 3)*[1, 1, .75])
    for _ in range(7):
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        d = -union(-d, -(g.x*n[0]+g.y*n[1]+g.z*n[2]-rng.uniform(.45, .7)), .06)
    return make_mesh("rock", *g.mesh(d), m)


# ------------------------------------------------------------------ people (story extras)
def person(robe, look="man", turban=None, seated=True, namaste=False, cap=None, legs=False, shawl=None, pallu=False, gaze=(0, 0)):
    """Supporting cast. Head and hands come from the same sculpt as Baba, so everyone belongs to one film."""
    g = Grid((-1.9, -2.1, -.1), (1.9, 1.5, 5.2), 0.045)
    up = 0 if seated else 2.4
    if seated:
        d = union(g.ellipsoid((0, .1, 1.05), (.78, .60, 1.05)), g.ellipsoid((0, -.35, .35), (1.42, 1.0, .40)), .35)
    elif legs:
        d = union(g.ellipsoid((0, .0, 3.4), (.80, .52, .95)), g.capsule((0, 0, 2.55), (0, 0, 3.0), .64, .54), .25)
        d = np.maximum(d, 2.05-g.z)
        for s in (1, -1):
            d = union(d, g.capsule((s*.36, 0, .22), (s*.34, 0, 2.3), .26, .35), .06)
    else:
        a = np.arctan2(g.y, g.x)
        d = g.capsule((0, 0, .1), (0, 0, 3.0), .94, .50)+.045*np.sin(a*11+.8*np.sin(g.z*2))*smoothstep(2.9, .4, g.z)
        d = np.maximum(d, .16-g.z)
        d = union(d, g.ellipsoid((0, .0, 3.4), (.78, .52, .8)), .3)
    d = union(d, g.ellipsoid((0, .06, 1.80+up), (.88, .46, .36)), .25)
    d = union(d, g.capsule((0, .06, 1.9+up), (0, .04, 2.18+up), .30, .27), .12)
    hands = []
    for s in (1, -1):
        sh = (s*.80, .05, 1.72+up)
        if namaste:
            wr = np.array((s*.13, -.90, 1.18+up))
            d = union(d, g.path([sh, (s*.98, -.38, .98+up), wr], [.25, .22, .155], .08), .10)
            hands.append((s, np.array((s*.070, -.95, 1.24+up)), (-.10, 0, -s*np.pi/2)))
        else:
            wr = np.array((s*.66, -.72, .72+up))
            d = union(d, g.path([sh, (s*1.05, -.15, .98+up), wr], [.25, .22, .155], .08), .10)
            hands.append((s, wr, (np.radians(120), 0, s*.5)))
    fold = .020*np.sin(7*g.x+4*g.z+2*np.sin(2.2*g.z))+.014*np.sin(13*(g.x*.6-g.z*.8)+2*np.sin(3*g.x))
    d = d+fold
    cl = mat("cloth", robe, .92, Sheen_Weight=.4)
    add_bump(cl, 42, .22, 6, .012)
    body = make_mesh("robe", *g.mesh(d), cl)
    sm = body.modifiers.new("s", "SMOOTH")
    sm.iterations = 2
    parts = [body]
    hz = 2.92+up
    H = baba.Baba(0.021, .42, look=look, body=False)
    H.set_mouth("rest")
    for k in H.face.data.shape_keys.key_blocks[1:]:
        k.value = .30 if k.name == "smile" else 0.0        # relaxed, faint smile
    H.set_eyes(0, look=gaze, squint=.15)
    H.head.scale = (.62,)*3
    H.head.location = (0, .04, hz)
    parts.append(H.root)
    G2 = Grid((-0.62, -0.62, -0.35), (0.62, 0.42, 1.35), 0.024)
    for s, at, rot_ in hands:
        q = union(baba.Baba._hand_sdf(G2, lambda *p: np.array(p, float), "bless" if namaste else "rest", mirror=-s), G2.capsule((0, 0, -.35), (0, 0, .05), .16, .145), .06)
        v, f = G2.mesh(q)
        o = H._skin_hand("hand", v, f, v*[-s, 1, 1], None) if False else make_mesh("hand", v, f, H.skin)
        set_vcol(o, np.tile(np.array(H.L["skin"]), (len(v), 1)))
        o.location, o.rotation_euler, o.scale = at, rot_, (.60,)*3
        parts.append(o)
    dark = mat("dark", (.015, .010, .008), .3)
    if not seated:
        for s in (1, -1):
            fg = np.maximum(g.ellipsoid((s*.36, -.32, .10), (.20, .46, .18)), -g.z)
            ft = make_mesh("foot", *g.mesh(fg), dark if legs else H.skin)
            if not legs:
                set_vcol(ft, np.tile(np.array(H.L["skin"])*.9, (len(ft.data.vertices), 1)))
            parts.append(ft)
    if legs:
        parts.append(lathe([(.55, -.09), (.665, -.07), (.665, .07), (.55, .09)], (0, 0, 2.62), mat("belt", (.12, .05, .02), .4), 48))
        gd = mat("btn", (.85, .55, .15), .25, Metallic=1.0)
        for q in (3.0, 3.3, 3.6):
            parts.append(lathe([(0, -.05), (.04, 0), (0, .05)], (0, -.54, q), gd, 12))
    if shawl:
        sg = Grid((-1.3, -1.1, .7+up), (1.3, 1.0, 2.6+up), .035)
        d = sg.path([(-.40, -.66, .98+up), (-.46, -.50, 1.50+up), (-.42, -.20, 1.98+up), (-.22, .26, 2.16+up), (.22, .26, 2.16+up), (.42, -.20, 1.98+up), (.46, -.50, 1.50+up), (.40, -.66, .98+up)], [.13, .17, .18, .17, .17, .18, .17, .13], .08)
        d = d+.025*np.sin(14*sg.x+6*sg.z)
        sw = mat("shawl", shawl, .92, Sheen_Weight=.4)
        parts.append(make_mesh("shawl", *sg.mesh(d), sw))
    if pallu:                                             # sari over the head, open around the face
        pg = Grid((-1.2, -1.0, .9+up), (1.2, 1.5, hz+1.25), .035)
        o_ = pg.ellipsoid((0, .12, hz+.12), (.62, .72, .76))
        o_ = np.maximum(o_, -pg.ellipsoid((0, -.40, hz-.02), (.445, .72, .66)))
        o_ = np.maximum(o_, -pg.ellipsoid((0, .10, hz+.06), (.535, .64, .69)))
        bk = np.maximum(pg.ellipsoid((0, .22, hz-1.05), (.92, .60, 1.05)), -pg.ellipsoid((0, -.10, hz-1.05), (.84, .62, 1.05)))
        d = union(o_, np.maximum(bk, 1.05+up-pg.z), .10)+.012*np.sin(16*pg.x+8*pg.z)
        parts.append(make_mesh("pallu", *pg.mesh(d), cl))
    if turban:
        tm = mat("turban", turban, .95, Sheen_Weight=.3)
        add_bump(tm, 50, .25, 5, .01)
        tg = Grid((-1.0, -1.0, hz-.1), (1.0, 1.1, hz+1.2), .03)
        d = tg.ellipsoid((0, .08, hz+.52), (.56, .66, .36))
        for i in range(6):
            t = np.linspace(0, 6.283, 22)
            R = rot("x", -16+i*8) @ rot("y", (-1)**i*(9+i*3))
            pts = [R @ np.array([.53*np.cos(q), .63*np.sin(q), 0])+[0, .08, hz+.34+i*.075] for q in t]
            d = union(d, tg.path(pts, [.100]*22, .03), .025)
        parts.append(make_mesh("tb", *tg.mesh(d), tm))
    if cap:
        cm = mat("cap", cap, .7)
        parts.append(lathe([(0, .40), (.55, .39), (.60, .28), (.52, .0), (.53, -.05)], (0, .07, hz+.40), cm, 40))
        parts.append(lathe([(.34, 0), (.53, -.02), (.55, .015), (.34, .03)], (0, -.24, hz+.37), dark, 40))
    e = link(bpy.data.objects.new("person", None))
    for p in parts:
        p.parent = e
    return e


# ------------------------------------------------------------------ temple
def temple(loc, s=1.0, wall=(0.80, 0.70, 0.46), trim=(0.66, 0.130, 0.020), rz=0.0):
    """North-Indian shikhara temple with porch, amalaka, kalash and flag."""
    root = link(bpy.data.objects.new("temple", None))
    W = noise_mat("twall", wall, tuple(c*.80 for c in wall), 1.2, .75, .12)
    R = mat("ttrim", trim, .55)
    G = mat("gold", (.85, .50, .12), .22, Metallic=1.0)
    D = mat("tdark", (.02, .010, .006), .9)
    P = []
    for i, (w, h) in enumerate(((9.5, .35), (8.8, .35), (8.1, .35))):
        P.append(box((0, 0, .17+i*.35), (w, w, h), W, .04))
    P.append(box((0, .8, 3.0), (5.0, 5.0, 4.0), W, .06))
    P.append(box((0, .8, 5.05), (5.6, 5.6, .30), R, .08))
    P.append(box((0, .8, 1.25), (5.3, 5.3, .35), R, .06))
    # curvilinear tower, square plan with ribs
    zs = np.linspace(0, 1, 26)
    sec, faces = [], []
    ns = 64
    a = np.linspace(0, 2*np.pi, ns, endpoint=False)+np.pi/4
    for z in zs:
        r = 2.55*(1-z**2.1*.80)
        sq = 1/np.maximum(np.abs(np.cos(a)), np.abs(np.sin(a)))
        k = .55*sq+.45*1.12+.055*np.cos(a*12)
        band = 1+.030*(np.sin(z*26*np.pi/1.0) > 0)
        sec.append(np.c_[np.cos(a)*r*k*band, np.sin(a)*r*k*band, np.full(ns, z*6.2)])
    v = np.concatenate(sec)
    faces = [[i*ns+j, i*ns+(j+1) % ns, (i+1)*ns+(j+1) % ns, (i+1)*ns+j] for i in range(len(zs)-1) for j in range(ns)]
    t = make_mesh("shikhara", v, faces, R)
    t.location = (0, .8, 5.2)
    P.append(t)
    for i in range(8):                                    # raised cream ribs, as on the Kainchi shrine
        an = i/8*2*np.pi+np.pi/4+.0
        pts = []
        for z in np.linspace(.02, .97, 16):
            r0 = 2.55*(1-z**2.1*.80)
            sq = 1/max(abs(np.cos(an)), abs(np.sin(an)))
            k0 = .55*sq+.45*1.12+.055*np.cos(an*12)
            pts.append((np.cos(an)*r0*k0, np.sin(an)*r0*k0+.8, 5.2+z*6.2))
        for a0, b0 in zip(pts, pts[1:]):
            P.append(cyl(a0, b0, .10, W, 8))
    for z in (.22, .45, .66):
        r0 = 2.62*(1-z**2.1*.80)
        ring = lathe([(r0*1.10, -.05), (r0*1.15, 0), (r0*1.10, .05)], (0, .8, 5.2+z*6.2), W, 4)
        ring.rotation_euler.z = np.pi/4
        ring.scale = (1.16, 1.16, 1)
        P.append(ring)
    P.append(lathe([(0, 0), (.62, .02), (.95, .28), (.62, .54), (0, .56)], (0, .8, 11.3), W, 72, 24, .10))
    P.append(lathe([(0, 0), (.22, 0), (.12, .12), (.36, .40), (.30, .62), (.10, .74), (.15, .86), (.03, 1.25), (0, 1.27)], (0, .8, 11.8), G, 32))
    P.append(cyl((.55, .8, 11.2), (.55, .8, 14.2), .035, G))
    fl = make_mesh("flag", [(.55, .8, 14.1), (2.3, .7, 13.65), (.55, .8, 13.1)], [(0, 1, 2)], mat("flag", (.9, .20, .01), .8))
    P.append(fl)
    # porch
    P.append(box((0, -2.6, 4.35), (5.0, 2.8, .28), R, .07))
    P.append(box((0, -2.6, 4.62), (4.4, 2.3, .28), W, .07))
    for x in (-2.0, 2.0, -.95, .95):
        P.append(lathe([(.30, 0), (.30, .22), (.19, .34), (.21, 1.5), (.18, 2.75), (.30, 2.95), (.32, 3.15)], (x, -3.6, 1.05), W, 24))
    P.append(box((0, -1.72, 2.45), (1.7, .1, 2.8), D, .02))
    for x in (-.95, .95):
        P.append(box((x, -1.76, 2.5), (.20, .16, 3.0), G, .03))
    P.append(box((0, -1.76, 3.98), (2.1, .16, .20), G, .03))
    for sx in (-1, 1):                                    # small side turrets
        for y in (-1.2, 2.8):
            P.append(lathe([(.60, 0), (.60, .3), (.52, .8), (.25, 1.45), (.28, 1.55), (.05, 1.9), (0, 2.1)], (sx*2.25, y, 5.2), R, 40, 12, .06))
    # marigold garlands
    mg = [mat("mg1", (.95, .30, .005), .8), mat("mg2", (.95, .52, .01), .8)]
    rng = np.random.default_rng(1)
    for j in range(2):
        pts = []
        for seg in range(3):
            for q in np.linspace(0, 1, 20):
                pts.append((-2.0+seg*1.333+q*1.333, -4.02, 4.10-.55*(1-(2*q-1)**2)))
        pts = [p for i, p in enumerate(pts) if i % 2 == j]
        P += beads(pts, .085, mg[j])
    for p in P:
        p.parent = root
    root.location, root.scale, root.rotation_euler.z = loc, (s,)*3, rz
    return root


def beads(pts, r, m):
    """Marigold-like balls joined into one mesh."""
    g = Grid((-1.2,)*3, (1.2,)*3, .16)
    v, f = g.mesh(g.sphere((0, 0, 0), .85)+.10*np.sin(9*g.x)*np.sin(9*g.y)*np.sin(9*g.z))
    pts = np.asarray(pts, float)
    V = (v[None]*r+pts[:, None]).reshape(-1, 3)
    F = (f[None]+np.arange(len(pts))[:, None, None]*len(v)).reshape(-1, 3)
    return [make_mesh("beads", V, F, m)]


def diya(loc, s=.2, light=12):
    """Clay lamp; the flame itself is animated later in the compositor."""
    c = mat("clay", (.30, .10, .04), .8)
    o = lathe([(0, 0), (.45, .02), (.85, .30), (1.0, .52), (.9, .52), (.75, .34), (0, .25)], loc, c, 32)
    o.scale = (s,)*3
    fl = lathe([(0, 0), (.16, .18), (.20, .36), (.12, .66), (0, 1.05)], (loc[0], loc[1], loc[2]+.42*s), emit("flame", (1, .46, .10), 26), 16)
    fl.scale = (s*.9,)*3
    if light:
        point((loc[0], loc[1]-.1*s, loc[2]+1.6*s), light, (1, .50, .18), .06)
    return o


# ------------------------------------------------------------------ railway
def track(y=0, x0=-60, x1=60, z=0):
    st = mat("rail", (.30, .26, .24), .28, Metallic=1.0)
    wd = noise_mat("sleeper", (.05, .030, .018), (.12, .075, .045), 4, .9, .5)
    gv = noise_mat("ballast", (.10, .085, .075), (.30, .27, .24), 9, .95, 1.0, bscale=16)
    box(((x0+x1)/2, y, z+.02), (x1-x0, 3.6, .34), gv, .15)
    for d in (-.85, .85):
        box(((x0+x1)/2, y+d, z+.42), (x1-x0, .10, .20), st, .02)
    base = box((0, y, z+.24), (.34, 2.7, .18), wd, .03)
    for x in np.arange(x0, x1, .95):
        o = link(bpy.data.objects.new("s", base.data))
        o.location = (x, y, z+.24)
    return base


def train(coaches=3, x=0, y=0, z=.5):
    """Old steam locomotive with coaches; engine faces -X."""
    root = link(bpy.data.objects.new("train", None))
    K = mat("black", (.018, .018, .022), .32, Metallic=.6)
    R = mat("tred", (.42, .025, .015), .45)
    B = mat("brass", (.80, .48, .13), .22, Metallic=1.0)
    M = noise_mat("maroon", (.20, .025, .018), (.26, .038, .026), 1.0, .45, .05)
    C = mat("creamt", (.72, .58, .36), .55)
    GL = emit("glass", (1.0, .62, .25), 1.6)
    P = []
    seg = lambda x0, x1, r, m, zc=1.95: P.append(cyl((x0, 0, zc), (x1, 0, zc), r, m, 40))
    seg(-5.2, 0, .95, K)
    seg(-5.45, -4.2, 1.02, K)
    for q in (-4.0, -2.6, -1.2):
        seg(q, q+.09, .975, B)
    seg(-5.56, -5.44, .55, B)
    P.append(lathe([(.30, 0), (.26, .8), (.42, 1.05), (.42, 1.15), (.24, 1.15)], (-4.75, 0, 2.8), K, 32))
    P.append(lathe([(.42, 0), (.40, .3), (.22, .55), (0, .62)], (-3.2, 0, 2.8), B, 32))
    P.append(lathe([(.36, 0), (.34, .25), (.18, .45), (0, .5)], (-1.8, 0, 2.8), K, 32))
    P.append(box((1.0, 0, 2.55), (2.1, 2.3, 2.6), K, .06))
    P.append(box((1.0, 0, 3.95), (2.6, 2.6, .16), R, .07))
    for sy in (-1, 1):
        P.append(box((1.0, sy*1.16, 2.95), (1.1, .04, .85), GL, .02))
        P.append(box((-2.3, sy*1.0, 1.12), (5.8, .35, .14), R, .03))
    P.append(box((-5.4, 0, .72), (.24, 2.5, .42), R, .04))
    P.append(cyl((-5.78, 0, 3.05), (-5.45, 0, 3.05), .24, B, 24))
    P.append(cyl((-5.80, 0, 3.05), (-5.77, 0, 3.05), .20, emit("lamp", (1, .85, .55), 14), 24))
    P.append(make_mesh("cow", [(-5.4, -1.1, .55), (-5.4, 1.1, .55), (-6.5, 0, .05), (-5.4, -1.1, .05), (-5.4, 1.1, .05)],
                       [(0, 2, 3), (1, 4, 2), (0, 1, 2)], K, False))

    def wheel(cx, r, m=R):
        for sy in (-1, 1):
            P.append(cyl((cx, sy*.92, r), (cx, sy*1.05, r), r, K, 36))
            P.append(cyl((cx, sy*1.04, r), (cx, sy*1.08, r), r*.84, m, 36))
            P.append(cyl((cx, sy*1.05, r), (cx, sy*1.16, r), r*.2, B, 20))
    for q in (-3.6, -2.2, -.8):
        wheel(q, .66)
    for q in (-5.0, 1.2):
        wheel(q, .38)
    for sy in (-1, 1):
        P.append(box((-2.2, sy*1.17, .55), (3.2, .07, .16), B, .02))
    x0 = 2.6
    for c in range(coaches):
        L = 7.6
        cx = x0+L/2
        P.append(box((cx, 0, 2.25), (L, 2.4, 2.35), M, .08))
        P.append(box((cx, 0, 2.62), (L+.02, 2.44, .95), C, .06))
        P.append(lathe([(0, -L/2-.1), (1.32, -L/2-.1), (1.32, L/2+.1), (0, L/2+.1)], (cx, 0, 3.15), mat("roof", (.10, .10, .11), .6), 40, ry=np.pi/2))
        P[-1].scale = (.42, 1, 1)
        P.append(box((cx, 0, .92), (L-.4, 2.0, .3), K, .04))
        for i in range(7):
            wx = cx-L/2+.75+i*1.02
            for sy in (-1, 1):
                P.append(box((wx, sy*1.225, 2.65), (.62, .04, .72), GL, .02))
                for b in (-.12, .08):
                    P.append(box((wx, sy*1.26, 2.65+b), (.64, .03, .03), K, 0))
        for q in (-2.7, -1.8, 1.8, 2.7):
            wheel(cx+q, .40, K)
        x0 += L+.45
    for p in P:
        p.parent = root
    root.location = (x, y, z)
    return root


def lantern(loc, s=.3, power=40):
    K = mat("lk", (.03, .03, .035), .4, Metallic=.8)
    lathe([(0, 0), (.5, 0), (.55, .15), (.38, .3), (.38, .32), (0, .32)], loc, K, 24).scale = (s,)*3
    lathe([(.30, .32), (.42, .6), (.40, .95), (.28, 1.15)], loc, emit("lg", (1, .55, .18), 9), 24).scale = (s,)*3
    lathe([(.36, 1.12), (.42, 1.2), (.22, 1.45), (0, 1.5)], loc, K, 24).scale = (s,)*3
    point((loc[0], loc[1]-.5*s, loc[2]+.8*s), power, (1, .55, .22), .12)


# ------------------------------------------------------------------ water, gates, props
def water(size, z=0.1, center=(0, 14), color=(.03, .115, .115), bump=.55, scale=2.0, rough=.05, height=None, n=60):
    """Water surface. Named WATER so a mask pass can hand it to the animated-water shader in the compositor."""
    w = mat("water", color, rough)
    w.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = .9
    add_bump(w, scale, bump, 7, .10)
    o = ground(size, w, height or (lambda x, y: 0*x), n, z=z, center=center)
    o.name = "WATER"
    return o


def stone_gate(loc, s=1.0):
    """Carved stone gateway like the one at Kainchi."""
    st = noise_mat("gate", (.30, .23, .19), (.44, .36, .30), 2.2, .85, .5, bscale=12)
    g = Grid((-4.2, -.9, 0), (4.2, .9, 7.6), .055)
    d = None
    U = lambda a, b: b if a is None else union(a, b, .03)
    bx = lambda c, h: np.maximum(np.maximum(np.abs(g.x-c[0])-h[0], np.abs(g.y-c[1])-h[1]), np.abs(g.z-c[2])-h[2])
    for x in (-3.0, 3.0):
        for z, w, h in ((.45, .75, .45), (1.1, .62, .22), (2.5, .50, 1.3), (3.95, .66, .22), (4.35, .78, .20), (5.25, .60, .20)):
            d = U(d, bx((x, 0, z), (w, w*.95, h)))
        d = U(d, g.ellipsoid((x, 0, 5.75), (.42, .42, .48)))
        d = U(d, g.sphere((x, 0, 6.25), .16))
    d = U(d, bx((0, 0, 4.72), (3.9, .62, .26)))
    d = U(d, bx((0, 0, 5.08), (3.6, .50, .16)))
    ring = np.maximum(np.abs(np.sqrt(g.x**2+(g.z-6.15)**2)-.72)-.16, np.abs(g.y)-.25)
    d = U(d, np.maximum(ring, 5.4-g.z))
    d = U(d, g.ellipsoid((0, 0, 5.85), (.34, .28, .42)))
    o = make_mesh("gate", *g.mesh(d), st)
    o.location, o.scale = loc, (s,)*3
    pl = make_mesh("plate", [(-2.1, -.64, 4.55), (2.1, -.64, 4.55), (2.1, -.64, 4.90), (-2.1, -.64, 4.90)], [(0, 1, 2, 3)], mat("pl", (.62, .60, .54), .7))
    pl.parent = o
    return o


def boat(loc, s=1.0, rz=0.0):
    wd = noise_mat("boatw", (.09, .040, .018), (.20, .10, .045), 3, .7, .5)
    g = Grid((-2.4, -.9, -.6), (2.4, .9, .9), .05)
    w = .66*np.sqrt(np.clip(1-(g.x/2.25)**2, 0, 1))
    hull = np.maximum(np.maximum(np.abs(g.y)-w*(1+.35*g.z), g.z-.22-.10*(g.x)**2*.55), -.36+.02*g.x**2-g.z)
    inner = np.maximum(np.maximum(np.abs(g.y)-w*(1+.35*g.z)+.09, -.22-g.z), np.abs(g.x)-2.05)
    o = make_mesh("boat", *g.mesh(np.maximum(hull, -inner)), wd)
    o.location, o.scale, o.rotation_euler.z = loc, (s,)*3, rz
    return o


def lotus(loc, s=.3, color=(.78, .16, .34)):
    m = mat("petal", color, .5, Subsurface_Weight=.3, Subsurface_Scale=.05)
    V, F = [], []
    for ring, (n, tilt, L) in enumerate(((8, 68, 1.0), (8, 45, .95), (6, 20, .85))):
        for i in range(n):
            a = (i+.5*(ring % 2))/n*2*np.pi
            t = np.radians(tilt)
            up, out = np.cos(t), np.sin(t)
            b = len(V)
            for q, w in ((0, .05), (.35, .26), (.7, .24), (1, .0)):
                for sg in (-1, 1):
                    r_, z_ = out*L*q, up*L*q+.12*q*q
                    V.append((np.cos(a)*r_-np.sin(a)*sg*w, np.sin(a)*r_+np.cos(a)*sg*w, z_+.06*abs(sg)*w))
            F += [(b+2*k, b+2*k+1, b+2*k+3, b+2*k+2) for k in range(3)]
    o = make_mesh("lotus", V, F, m)
    o.modifiers.new("s", "SUBSURF").render_levels = 1
    o.modifiers.new("t", "SOLIDIFY").thickness = .02
    lathe([(0, 0), (.16, .02), (.20, .26), (0, .28)], loc, mat("yl", (.85, .50, .03), .6), 16).scale = (s,)*3
    o.location, o.scale = loc, (s,)*3
    return o


def lily_pads(pts, m, seed=0):
    rng = np.random.default_rng(seed)
    V, F = [], []
    for x, y, z, r_ in pts:
        a0 = rng.uniform(0, 6.28)
        b = len(V)
        V.append((x, y, z))
        for t in np.linspace(.18, 2*np.pi-.18, 26):
            V.append((x+r_*np.cos(t+a0), y+r_*np.sin(t+a0), z+.02+.02*np.sin(5*t)))
        F += [(b, b+k, b+k+1) for k in range(1, 26)]
    return make_mesh("pads", V, F, m)
