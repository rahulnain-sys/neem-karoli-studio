"""Supporting cast on the same anatomical body, face and cloth system as Baba.

    python blender/people.py                 render every missing cast sprite
    python blender/people.py --preview DIR couple babu
"""
import sys, os, json, time, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import human as H, hero, poses, drape, pbr

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "cast")
INDIAN = (.18, .30, .52)
TAN, BROWN, DEEP, PALE = (.400, .190, .105), (.330, .150, .080), (.250, .108, .056), (.560, .330, .235)

# body = MakeHuman character sliders, face = a few feature sliders, look = skin and hair, wear = clothes
WHO = {
    "dada": dict(body=dict(gender=1, age=.98, weight=.34, muscle=.30, height=.45), face={"nose/nose-volume-incr": .3, "cheek/l-cheek-bones-incr": .5, "cheek/r-cheek-bones-incr": .5},
                 look=dict(skin=BROWN, tone="white", moust=1, beard=.0, hair="short", wrinkles=1.0), wear=[("dhoti", (.86, .82, .74)), ("shirt", (.84, .80, .72)), ("turban", (.78, .22, .05)), ("shawl", (.30, .16, .09))]),
    "dadi": dict(body=dict(gender=0, age=.97, weight=.46, muscle=.3, height=.42), face={}, look=dict(skin=TAN, tone="white", hair="parted", brow=.45, wrinkles=.9), wear=[("skirt", (.42, .035, .05), (.78, .50, .12)), ("blouse", (.55, .40, .12)), ("pallu", (.42, .035, .05), (.78, .50, .12))]),
    "babu": dict(body=dict(gender=1, age=.70, weight=.58, muscle=.45, height=.52), face={"chin/chin-width-incr": .4}, look=dict(skin=TAN, tone="black", moust=1, hair="short", wrinkles=.35), wear=[("shoes", (.22, .18, .16)), ("pants", (.055, .060, .085)), ("coat", (.050, .056, .085)), ("cap", (.045, .050, .078))]),
    "sainik": dict(body=dict(gender=1, age=.54, weight=.47, muscle=.68, height=.58), face={}, look=dict(skin=BROWN, tone="black", moust=.6, hair="short", wrinkles=.05), wear=[("shoes", (.75, .45, .25)), ("pants", (.24, .20, .105)), ("coat", (.25, .21, .11), "belt"), ("sidecap", (.23, .19, .10))]),
    "kisan": dict(body=dict(gender=1, age=.76, weight=.42, muscle=.55, height=.50), face={"nose/nose-scale-horiz-incr": .3}, look=dict(skin=DEEP, tone="grey", moust=1, beard=.5, hair="short", wrinkles=.7), wear=[("dhoti", (.88, .85, .78)), ("shirt", (.62, .58, .48)), ("turban", (.82, .56, .10))]),
    "mahila": dict(body=dict(gender=0, age=.60, weight=.48, muscle=.4, height=.50), face={}, look=dict(skin=TAN, tone="black", hair="parted", brow=.55, wrinkles=.05), wear=[("skirt", (.75, .36, .04), (.55, .03, .05)), ("blouse", (.50, .04, .06)), ("pallu", (.75, .36, .04), (.55, .03, .05))]),
    "mahila2": dict(body=dict(gender=0, age=.70, weight=.56, muscle=.4, height=.46), face={"head/head-fat-incr": .4}, look=dict(skin=BROWN, tone="black", hair="parted", brow=.5, wrinkles=.25), wear=[("skirt", (.05, .22, .16), (.80, .55, .15)), ("blouse", (.60, .42, .10)), ("pallu", (.05, .22, .16), (.80, .55, .15))]),
    "yuvak": dict(body=dict(gender=1, age=.55, weight=.45, muscle=.5, height=.55), face={}, look=dict(skin=TAN, tone="black", hair="short", moust=.35, wrinkles=.05), wear=[("pants", (.80, .77, .70)), ("shirt", (.80, .74, .60)), ("gamcha", (.65, .10, .05))]),
    "rasoiya": dict(body=dict(gender=1, age=.66, weight=.66, muscle=.5, height=.48), face={"head/head-fat-incr": .5}, look=dict(skin=BROWN, tone="black", hair="short", moust=1, wrinkles=.2), wear=[("dhoti", (.84, .80, .72)), ("shirt", (.86, .84, .78), "short"), ("gamcha", (.70, .12, .05))]),
    "videshi": dict(body=dict(gender=1, age=.62, weight=.44, muscle=.42, height=.60, race=(0, .05, .95)), face={"nose/nose-point-up": .2}, look=dict(skin=PALE, tone="brown", moust=1, beard=1, hair="short", wrinkles=.3), wear=[("dhoti", (.88, .86, .80)), ("shirt", (.88, .86, .80)), ("shawl", (.60, .30, .10))]),
    # one man, twice: as a guest of the ashram and at work (a general figure, nobody's portrait)
    "sadhak": dict(body=dict(gender=1, age=.57, weight=.45, muscle=.46, height=.60, race=(0, .05, .95)), face={"chin/chin-width-incr": .5, "nose/nose-volume-incr": .2}, look=dict(skin=PALE, tone="black", hair="short", hairline=.20, brow=.5, squint=-.55, wrinkles=.1), wear=[("dhoti", (.88, .86, .80)), ("shirt", (.80, .62, .36)), ("shawl", (.52, .13, .07))]),
    "doctor": dict(body=dict(gender=1, age=.57, weight=.45, muscle=.46, height=.60, race=(0, .05, .95)), face={"chin/chin-width-incr": .5, "nose/nose-volume-incr": .2}, look=dict(skin=PALE, tone="black", hair="short", hairline=.20, brow=.5, squint=-.55, wrinkles=.1), wear=[("shoes", (.10, .07, .05)), ("pants", (.17, .15, .12)), ("coat", (.84, .84, .82), None, .45, 1.55), ("stethoscope",)]),
    "yatri": dict(body=dict(gender=1, age=.50, weight=.40, muscle=.44, height=.58, race=(0, .05, .95)), face={}, look=dict(skin=PALE, tone="brown", hair="short", wrinkles=0), wear=[("shoes", (.20, .13, .08)), ("pants", (.085, .125, .215)), ("shirt", (.66, .52, .34)), ("jhola", (.50, .15, .055))]),
    "balak": dict(body=dict(gender=.8, age=.24, weight=.45, muscle=.45, height=.5), face={}, look=dict(skin=BROWN, tone="black", hair="short", brow=.6, wrinkles=0), wear=[("pants", (.42, .34, .22)), ("shirt", (.70, .30, .10))]),
}
# sprite: people as (who, pose, x, y, turn), camera height and distance (dm), canvas
CAST = {
    "couple": dict(people=[("dada", "stand_namaste", -3.1, 0, 14), ("dadi", "stand_namaste", 2.9, .4, -12)], size=(1000, 1150)),
    "dada": dict(people=[("dada", "stand_namaste", 0, 0, 22)], size=(620, 1200)),
    "mahila2": dict(people=[("mahila2", "stand_namaste", 0, 0, -20)], size=(620, 1150)),
    "dadi": dict(people=[("dadi", "stand_namaste", 0, 0, -20)], size=(620, 1150)),
    "babu": dict(people=[("babu", "stand_ticket", 0, 0, 38)], size=(700, 1200)),
    "sainik": dict(people=[("sainik", "stand_namaste", 0, 0, 26)], size=(620, 1200)),
    "gaonwale": dict(people=[("kisan", "stand_namaste", -6.6, .8, 16), ("mahila", "stand_namaste", -.9, 0, 4), ("yuvak", "stand_namaste", 4.6, 1.2, -14)], size=(1300, 1100)),
    "rasoiya": dict(people=[("rasoiya", "stand_stir", 0, 0, 52)], size=(800, 1200)),
    "videshi": dict(people=[("videshi", "seated_namaste", 0, 0, 24)], size=(900, 900), seated=True),
    "sadhak": dict(people=[("sadhak", "seated_namaste", 0, 0, -22)], size=(900, 900), seated=True),
    "doctor": dict(people=[("doctor", "stand_ticket", 0, 0, 30)], size=(700, 1200)),
    "yatri": dict(people=[("yatri", "stand_rest", 0, 0, 168)], size=(560, 1200)),                 # seen from behind, never a portrait
    "balak": dict(people=[("balak", "stand_namaste", 0, 0, 18)], size=(560, 1000)),
    "bhakt": dict(people=[("mahila2", "seated_namaste", -9.5, 0, 176), ("kisan", "seated_namaste", 0, -1.5, 184), ("mahila", "seated_namaste", 9.2, .3, 190)], size=(1500, 760), seated=True),
}


# ------------------------------------------------------------------ garments
def cloth(col, tile=1.8, rough=.9):
    return pbr.material("rough_linen", tile, .55, tint=col, sat=0, bright=1.55, rough=rough, Sheen_Weight=.25)


def sari_cloth(col, border, along=1.0):
    """Woven cotton with a contrasting striped border along the edge (uses the UV map: v = distance from the edge in dm)."""
    import bpy
    m = cloth(col).copy()
    nt = m.node_tree
    N, L = nt.nodes.new, nt.links.new
    b = nt.nodes["Principled BSDF"]
    uv, sp, rp, mx = N("ShaderNodeUVMap"), N("ShaderNodeSeparateXYZ"), N("ShaderNodeValToRGB"), N("ShaderNodeMix")
    L(uv.outputs[0], sp.inputs[0]), L(sp.outputs[1], rp.inputs[0])
    c = rp.color_ramp
    c.interpolation = "CONSTANT"
    c.elements[0].position, c.elements[0].color = 0, (1, 1, 1, 1)
    c.elements[1].position, c.elements[1].color = .055, (0, 0, 0, 1)
    for p, v in ((.070, 1), (.080, 0)):
        e = c.elements.new(p)
        e.color = (v, v, v, 1)
    mx.data_type = "RGBA"
    L(rp.outputs[0], mx.inputs[0]), L(b.inputs["Base Color"].links[0].from_socket, mx.inputs[6])
    mx.inputs[7].default_value = (*border, 1)
    L(mx.outputs[2], b.inputs["Base Color"])
    return m


def set_uv(ob, uv):
    l = ob.data.uv_layers.new(name="UV")
    li = np.empty(len(ob.data.loops), np.int32)
    ob.data.loops.foreach_get("vertex_index", li)
    l.data.foreach_set("uv", np.asarray(uv)[li].astype(np.float32).ravel())


def body_part(v, x, keep, grow, smooth=6):
    """Garment surface grown from chosen body faces."""
    _, F, _, _, _, FG = H.base()
    f = F[FG["body"]]
    f = f[keep[f].all(1)]
    ids, inv = np.unique(f, return_inverse=True)
    q = inv.reshape(-1, 4)
    p = x[ids].copy()
    from scipy.sparse import coo_matrix
    e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]])
    A = coo_matrix((np.ones(2*len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (len(ids),)*2).tocsr()
    A.data[:] = 1
    d = np.maximum(np.asarray(A.sum(1)), 1)
    n = hero.normals(p, q)
    for _ in range(14):
        n = (A @ n)/d
    n /= np.linalg.norm(n, axis=1, keepdims=True)+1e-9
    for _ in range(smooth):
        p = .5*p+.5*(A @ p)/d
    return p+n*grow, q, v[ids]


class Person:
    def __init__(self, who, pose, density=.42, level=2, seed=0):
        import bpy
        from mesh import make_mesh, set_vcol
        import figure
        C = WHO[who]
        look = dict(moust=0, beard=0, **{k: v for k, v in C["look"].items() if k not in ("moust", "beard")})
        look.update({k: C["look"][k] for k in ("moust", "beard") if k in C["look"]})
        look["hat"] = any(w[0] in ("turban", "cap", "sidecap") for w in C["wear"])
        before = set(bpy.context.scene.objects)
        m = H.macro(**{"race": INDIAN, **C["body"]})
        lo = H.apply(H.apply(H.base()[0], m), {k: w for k, w in C["face"].items() if os.path.exists(os.path.join(H.SRC, "targets", k+".target.gz"))})
        P = H.bone_points(lo)
        x, M = H.pose(lo, poses.make(pose, P))
        self.lo, self.x, self.M, self.P, self.pose = lo, x, M, P, pose
        self.head = hero.Hero(density, level, lo=lo, look=look)
        self.head.set(dict(squint=look.get("squint", -.18), smile=.45, brow_in=.15), (4 if "namaste" in pose else 0, 0, 0), (0, -4))
        _, F, _, _, _, FG = H.base()
        f = FG["body"]
        base_c = hero.low_shape()[F[f]].mean(1)
        f = f[~((base_c[:, 2] > 6.02) & (np.abs(base_c[:, 0]) < 1.15))]
        ids, inv = np.unique(F[f], return_inverse=True)
        v, bf, rest, col, rough = figure.body_skin(lo, ids, inv.reshape(-1, 4), x, 1, np.array(look["skin"]))
        self.body = make_mesh("body", v, bf, self.head.ob.data.materials[0])
        set_vcol(self.body, col)
        figure._attr(self.body, "Rough", rough), figure._attr(self.body, "rest", rest, "FLOAT_VECTOR")
        bv, bff, _, _ = H.submesh(x)
        self.floor = float(bv[:, 2].min())
        self.nk = (M["neck01"] @ np.r_[P["neck01"][0], 1])[:3]
        self.layers = [(bv, bff)]
        order, _, W = H.rig()
        self.bone = np.array(order)[np.asarray(W.argmax(1)).ravel()]
        for w in C["wear"]:
            getattr(self, w[0])(*w[1:])
        new = [o for o in bpy.context.scene.objects if o not in before]
        self.root = bpy.data.objects.new(who, None)
        bpy.context.scene.collection.objects.link(self.root)
        for o in new:
            if o.name.startswith(("body_col", "ground", "cloth", "grip")):
                continue
            if o.parent is None:
                o.parent = self.root

    # .... helpers
    def ground(self):
        from mesh import make_mesh
        z = self.floor-.05
        return drape.as_collider(make_mesh("ground", [(-40, -40, z), (40, -40, z), (40, 40, z), (-40, 40, z)], [(0, 1, 2, 3)], None), 25)

    def collide(self, voxel=.15, grow=.02):
        n, V, Q = 0, [], []
        for v, f in self.layers:
            V.append(v), Q.append(np.asarray(f)+n)
            n += len(v)
        return drape.as_collider(drape.collider(np.concatenate(V), np.concatenate(Q), voxel, grow), 14)

    def add(self, name, v, f, m, thick=.03, levels=1):
        import figure
        from mesh import make_mesh
        self.layers.append((np.asarray(v, float), np.asarray(f)))
        o = make_mesh(name, v, f, m)
        return figure._smooth(o, levels, thick, 0)

    def drop(self, objs):
        import bpy
        for o in objs:
            bpy.data.objects.remove(o)

    def wear_sim(self, v, f, pins, rest_scale=(1.08, 1.06, 1.06), frames=34, **k):
        c = self.collide()
        q = v.mean(0)
        out = drape.simulate(v, f, pins, rest=(v-q)*rest_scale+q, frames=frames, **{**dict(mass=.13, bend=.10, stiff=13, selfcol=False, gap=.03), **k})
        self.drop([c])
        return out

    def tail(self, p, q, hem, flare, rings=9):
        """Continue a torso garment below the waist as one free-hanging skirt."""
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
            loops.append(L)
        L = min((l for l in loops if len(l) > 12 and abs(p[l, 0].mean()) < .8), key=lambda l: p[l, 2].mean())      # the waist, never a cuff
        w = p[L]
        ctr = w.mean(0)
        d = w-ctr
        d[:, 2] = 0
        d /= np.linalg.norm(d, axis=1, keepdims=True)+1e-9
        V, Q, n, m = [p], [q], len(p), len(L)
        ids = [np.array(L)]
        for i in range(1, rings+1):
            t = i/rings
            r_ = w+d*(flare*t+.05*np.sin(np.arange(m)*.9)[:, None]*t)
            r_[:, 2] = w[:, 2]*(1-t)+hem*t
            V.append(r_)
            ids.append(n+np.arange(m)+(i-1)*m)
        for a, b in zip(ids, ids[1:]):
            Q.append(np.stack([a, np.roll(a, -1), np.roll(b, -1), b], 1))
        return np.concatenate(V), np.concatenate(Q)

    def _torso(self, sleeve, hem, grow, neck=-.20):
        b, v = self.bone, self.lo
        ok = np.array([n.startswith(("spine", "breast", "clavicle", "shoulder", "upperarm", "pelvis", "root", "upperleg01")+sleeve) for n in b])
        nz = self.P["neck01"][0][2]
        ok &= ~((v[:, 2] > nz+neck+.20*np.abs(v[:, 1]+.05)) & (np.abs(v[:, 0]) < 1.1))
        ok &= v[:, 2] > hem
        return body_part(v, self.x, ok, grow)

    # .... clothes
    def shirt(self, col, cut="long"):
        seated = self.pose.startswith("seated")
        p, q, _ = self._torso(() if cut == "short" else ("lowerarm",), -.6 if seated else .95, .17)
        if not seated:
            p, q = self.tail(p, q, -2.2, .30)
        p, q, _ = hero.subdivide(p, q, 1)
        top = np.where(p[:, 2] > self.nk[2]-.6)[0]
        p = self.wear_sim(p, q, [(top, .5, None)], (1.11, 1.09, 1.08), 36)
        self.add("shirt", p, q, cloth(col), .022)

    def blouse(self, col):
        p, q, _ = self._torso(("lowerarm01",), .6, .09)
        self.add("blouse", *hero.subdivide(p, q, 1)[:2], cloth(col), .02)

    def coat(self, col, belt=None, flare=.34, cut=.95):
        """`cut`: where the skirt of the coat begins; it must lie above the legs, so higher up on tall people."""
        from world_kit import lathe
        p, q, _ = self._torso(("lowerarm",), cut, .20, -.05)
        p, q = self.tail(p, q, -1.1, flare)
        p, q, _ = hero.subdivide(p, q, 1)
        top = np.where(p[:, 2] > self.nk[2]-.8)[0]
        p = self.wear_sim(p, q, [(top, .8, None)], (1.05, 1.05, 1.04), 26, bend=1.2, stiff=20)
        self.add("coat", p, q, pbr.material("denim_fabric_03", 1.6, .6, tint=tuple(3.4*c for c in col), sat=0, bright=1.2, rough=.85, Sheen_Weight=.3), .05)
        br = pbr.material("metal_plate", .5, .4, tint=(.95, .66, .28), bright=1.7, sat=.2, rough=.25, Metallic=1.0)
        front = p[(np.abs(p[:, 0]) < .12)]
        for k in range(6):
            z = self.nk[2]-.55-.78*k
            c = front[np.abs(front[:, 2]-z) < .25]
            if len(c):
                lathe([(0, .035), (.05, .03), (.065, 0), (0, 0)], (0, c[:, 1].min()-.02, z), br, 20, rx=np.pi/2)
        if belt:
            z = self.nk[2]-4.0
            ring = p[np.abs(p[:, 2]-z) < .22]
            ring = ring[np.abs(ring[:, 0]) < 1.9]
            a = np.linspace(0, 2*np.pi, 49)[:-1]
            c = ring.mean(0)
            r = [np.max((ring[:, :2]-c[:2]) @ [np.sin(t), -np.cos(t)])+.05 for t in a]
            v = [(c[0]+r_*np.sin(t), c[1]-r_*np.cos(t), z+h) for h in (-.20, .20) for t, r_ in zip(a, r)]
            self.add("belt", v, [(i, (i+1) % 48, 48+(i+1) % 48, 48+i) for i in range(48)], pbr.material("brown_leather", 1.5, .6, bright=.8), .05)

    def jhola(self, col):
        """Cloth bag on the back, its strap running over the far shoulder."""
        n, top = self.nk, self.layers[-1][0]

        def on(x, z, side):                                              # a point just outside the shirt, side 1 = back, -1 = front
            k = np.hypot(top[:, 0]-x, top[:, 2]-z) < .45
            return (top[k, 1]*side).max()*side+.10*side if k.any() else n[1]+.8*side
        t = np.linspace(0, 1, 15)
        back = [(1.02-2.15*a, on(1.02-2.15*a, n[2]-.15-5.1*a, 1), n[2]-.15-5.1*a) for a in t[1:]]
        front = [(1.02-2.6*a, on(1.02-2.6*a, n[2]-.15-5.6*a, -1), n[2]-.15-5.6*a) for a in t[1:]]
        path = np.array(front[::-1]+[(1.06, n[1]+.05, n[2]+.16)]+back)
        d = np.gradient(path, axis=0)
        out = path-np.array([0, n[1]+.1, 0])
        out[:, 2] = 0
        w = np.cross(d, out)
        w = w/np.linalg.norm(w, axis=1, keepdims=True)*.20
        m = len(path)
        self.add("strap", np.concatenate([path-w, path+w]), [(i, i+1, m+i+1, m+i) for i in range(m-1)], cloth(col), .05)
        u, v = np.meshgrid(np.linspace(-1, 1, 17), np.linspace(-1, 1, 17))
        u, v = u.ravel(), v.ravel()
        puff = .46*(1-u**6)*(1-np.abs(v)**5)
        c = np.array([-1.15, 0, n[2]-6.2])
        yb = on(c[0], c[2], 1)+.20
        x, z = c[0]+1.25*u*(1+.05*v), c[2]+1.10*v-.16*(1-u**2)*(v < 0)*-v
        g = np.arange(289).reshape(17, 17)
        q = np.stack([g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]], -1).reshape(-1, 4)
        self.add("bag", np.concatenate([np.c_[x, yb+puff, z], np.c_[x, yb-.5*puff, z]]), np.concatenate([q, q[:, ::-1]+289]), cloth(col), .03)

    def stethoscope(self):
        """Hangs around the neck over the coat."""
        import bpy
        from mesh import mat
        from world_kit import lathe
        n = self.nk
        coat = self.layers[-1][0]

        def on(x, z):                                                    # a point just in front of the coat
            k = np.hypot(coat[:, 0]-x, coat[:, 2]-z) < .32
            return x, (coat[k, 1].min() if k.any() else n[1]-1.0)-.07, z
        m = mat("rubber", (.012, .013, .016), .38)
        side = lambda s: [(0, n[1]+.95, n[2]+.42), (.62*s, n[1]+.72, n[2]+.36), (.98*s, n[1]-.05, n[2]+.16), on(.80*s, n[2]-.62), on(.58*s, n[2]-1.30), on(.30*s, n[2]-1.95), on(.05*s, n[2]-2.30)]
        end = on(.16, n[2]-3.05)
        for path in (side(-1), side(1), [on(0, n[2]-2.25), on(.04, n[2]-2.65), end]):
            c = bpy.data.curves.new("stethoscope", "CURVE")
            c.dimensions, c.bevel_depth, c.bevel_resolution, c.resolution_u = "3D", .050, 4, 10
            s = c.splines.new("NURBS")
            s.points.add(len(path)-1)
            for p, q in zip(s.points, path):
                p.co = (*q, 1)
            s.use_endpoint_u, s.order_u = True, 4 if len(path) > 3 else 3
            o = bpy.data.objects.new("stethoscope", c)
            c.materials.append(m)
            bpy.context.scene.collection.objects.link(o)
        lathe([(0, .10), (.10, .10), (.21, .07), (.23, .02), (.21, 0), (0, 0)], end, pbr.material("metal_plate", .5, .4, bright=1.8, sat=0, rough=.22, Metallic=1.0), 32, rx=np.pi/2)

    def shoes(self, col):
        b = self.bone
        ok = np.array([n.startswith(("foot", "toe")) for n in b]) | ((self.lo[:, 2] < self.floor+.75) & np.array([n.startswith("lowerleg") for n in b]))
        p, q, _ = body_part(self.lo, self.x, ok, .13, 46)
        p[:, 2] = np.maximum(p[:, 2], self.floor+.02)
        self.add("shoes", *hero.subdivide(p, q, 1)[:2], pbr.material("brown_leather", 1.5, .4, tint=col, bright=.9, rough=.30), .04)

    def pants(self, col):
        b, v = self.bone, self.lo
        ok = np.array([n.startswith(("upperleg", "lowerleg", "pelvis", "root", "spine05")) for n in b]) & (v[:, 2] > self.floor+.30 if not self.pose.startswith("seated") else True) & (v[:, 2] < 2.2)
        p, q, _ = body_part(v, self.x, ok, .17, 8)
        p, q, _ = hero.subdivide(p, q, 1)
        if not self.pose.startswith("seated"):
            top = np.where(p[:, 2] > 1.4)[0]
            p = self.wear_sim(p, q, [(top, 1.0, None)], (1.05, 1.05, 1.03), 26, bend=.4)
        self.add("pants", p, q, cloth(col), .03)

    def _round(self, n, m, z0, z1, r0, r1, pleat, seed=0):
        """Tube of cloth from the waist down."""
        th = np.linspace(-np.pi, np.pi, n, endpoint=False)
        zz = np.linspace(z0, z1, m)
        T, Z = np.meshgrid(th, zz, indexing="ij")
        k = (Z-z0)/(z1-z0)
        r = r0+(r1-r0)*k+pleat*k*np.sin(11*T+2*np.sin(3*T+seed))
        X = np.stack([r*1.10*np.sin(T), -.20-r*np.cos(T)*.90, Z], -1).reshape(-1, 3)
        i = np.arange(n)[:, None]*m+np.arange(m-1)[None]
        j = ((np.arange(n)+1) % n)[:, None]*m+np.arange(m-1)[None]
        return X, np.stack([i, j, j+1, i+1], -1).reshape(-1, 4), np.c_[(T/np.pi*3).ravel(), (Z-z1).ravel()/10]

    def dhoti(self, col, skirt=None):
        if self.pose.startswith("seated"):
            return self._lap(col, skirt)
        X, f, uv = self._round(128, 46, 2.0, self.floor+(.28 if skirt else .85), 1.50, 2.35 if skirt else 2.15, .15)
        waist = (np.arange(128)*46)[:, None]+np.arange(2)[None]
        g, c = self.ground(), self.collide()
        R = X.copy()
        R[:, :2] *= 1.12
        p = drape.simulate(X, f, [(waist.ravel(), 1.0, None)], rest=R, frames=44, mass=.15, bend=.18, stiff=13, gap=.035)
        self.drop([g, c])
        o = self.add("dhoti", p, f, sari_cloth(col, skirt) if skirt else cloth(col), .02)
        set_uv(o, uv)

    def _lap(self, col, border):
        self.pants(col)                                              # legs are covered from every side
        UV, f, (nu, nv) = drape.sheet(11.0, 6.4, .19)
        X = np.stack([UV[:, 0], -.6-UV[:, 1]*.92, np.full(len(UV), self.floor+3.0)-.08*UV[:, 1]], 1)
        g = np.arange(nu*nv).reshape(nu, nv)
        waist = g[np.abs(np.linspace(-5.5, 5.5, nu)) < 1.6][:, 0].ravel()
        c, gr = self.collide(), self.ground()
        p = drape.simulate(X, f, [(waist, .7, None)], rest=np.stack([UV[:, 0], 0*UV[:, 0], -UV[:, 1]], 1), frames=54, mass=.15, bend=.3, stiff=12, gap=.035)
        self.drop([c, gr])
        o = self.add("dhoti", p, f, sari_cloth(col, border) if border else cloth(col), .02)
        set_uv(o, np.c_[UV[:, 0]/3, (6.4-UV[:, 1])/10])

    def skirt(self, col, border):
        self.dhoti(col, border)

    def pallu(self, col, border):
        """Sari end over the head and shoulders."""
        h = (self.M["head"] @ np.r_[self.P["head"][0], 1])[:3]
        top = self.head.v[:, 2].max()
        w, L = 10.5, 13.0
        UV, f, (nu, nv) = drape.sheet(w, L, .21)
        X = np.stack([UV[:, 0], h[1]-.62+UV[:, 1], np.full(len(UV), top+.12)], 1)
        X[:, 2] += .02*np.sin(UV[:, 0]*2)
        g = np.arange(nu*nv).reshape(nu, nv)
        u = np.linspace(-w/2, w/2, nu)
        pin = g[np.abs(u) < .55][:, 1:6].ravel()
        c, gr = self.collide(.13, .03), self.ground()
        # two hands bring the front corners down and in under the chin
        a, b = g[np.abs(u+3.0) < .35][:, :3].ravel(), g[np.abs(u-3.0) < .35][:, :3].ravel()
        N = 60
        tgt = lambda s_: [(1, *X[a if s_ < 0 else b].mean(0)), (26, s_*1.9, h[1]-1.5, h[2]-.4), (N, s_*1.05, h[1]-1.45, h[2]-1.75)]
        mv = lambda s_, ids: (lambda fr: (drape.path(tgt(s_), fr)-X[ids].mean(0), (0, 0, 0)))
        p = drape.simulate(X, f, [(pin, .9, None), (a, .9, mv(-1, a)), (b, .9, mv(1, b))], rest=np.stack([UV[:, 0], UV[:, 1], 0*UV[:, 0]], 1), frames=N, mass=.13, bend=.12, stiff=12, gap=.035)
        p = drape.simulate(p, f, [(pin, .8, None), (a, .5, None), (b, .5, None)], rest=np.stack([UV[:, 0], UV[:, 1], 0*UV[:, 0]], 1), frames=22, mass=.13, bend=.12, stiff=12, gap=.035)
        self.drop([c, gr])
        o = self.add("pallu", p, f, sari_cloth(col, border), .02)
        set_uv(o, np.c_[UV[:, 0]/3, np.minimum(UV[:, 1], np.minimum(w/2-np.abs(UV[:, 0]), L-UV[:, 1])+.0)/10])

    def shawl(self, col):
        c, gr = self.collide(), self.ground()
        p, f, uv, _ = drape.wrap(self.nk, self.floor, "open" if "namaste" in self.pose else "shoulder", .24, 21.0, 9.0 if not self.pose.startswith("seated") else 11.0, log=lambda *a: None)
        self.drop([c, gr])
        self.add("shawl", p, f, pbr.material("knitted_fleece", 1.6, .8, tint=col, sat=0, bright=1.6, rough=.95, Sheen_Weight=.5), .045)

    def gamcha(self, col):
        """Cotton towel hung around the neck."""
        UV, f, (nu, nv) = drape.sheet(15.0, 3.4, .20)
        X = np.stack([UV[:, 0]*.36, self.nk[1]+.35+(np.abs(UV[:, 0])/7.5)**2*-2.6+UV[:, 1]*.24, np.full(len(UV), self.nk[2]+.55)-.12*np.abs(UV[:, 0])*0], 1)
        t = UV[:, 0]/7.5
        X = np.stack([1.25*np.sin(np.clip(t*2.2, -np.pi/2, np.pi/2)), self.nk[1]+.75-1.9*np.clip(np.abs(t)*1.25, 0, 1)-.02*UV[:, 1], self.nk[2]+.5-5.6*np.maximum(np.abs(t)-.34, 0)+.0*UV[:, 1]], 1)
        X[:, 0] += np.sign(UV[:, 0])*.24*UV[:, 1]*(np.abs(t) > .2)
        X[:, 1] += .25*UV[:, 1]*(np.abs(t) <= .2)
        g = np.arange(nu*nv).reshape(nu, nv)
        pin = g[np.abs(np.linspace(-7.5, 7.5, nu)) < .8].ravel()
        c = self.collide()
        p = drape.simulate(X, f, [(pin, .5, None)], rest=np.stack([UV[:, 0], 0*UV[:, 0], -UV[:, 1]], 1), frames=44, mass=.14, bend=.15, stiff=10, gap=.03, selfcol=False)
        self.drop([c])
        o = self.add("gamcha", p, f, sari_cloth(col, (.85, .80, .70)), .02)
        set_uv(o, np.c_[UV[:, 1]/3, (7.5-np.abs(UV[:, 0]))/10])

    def _crown(self):
        """Centre and radii of the skull above the brow, following the head turn."""
        v = self.head.v
        b = hero.build(self.level if hasattr(self, "level") else 2)["N"]
        k = hero.full_scalp(b.astype(float)) > .5
        p = v[k]
        lo, hi = p.min(0), p.max(0)
        return (lo+hi)/2, (hi-lo)/2, p

    def _band(self, p):
        """Height of the hat line at the front, and the top of the head."""
        front = p[p[:, 1] < p[:, 1].min()+.45]
        return front[:, 2].min(), p[:, 2].max()

    def turban(self, col):
        c, r, p = self._crown()
        zb, zt = self._band(p)
        V, Q, n = [], [], 0
        turns, S = 9, 72
        H_ = zt-zb+.10
        for i in range(turns):                                       # overlapping bands wound around the head
            q = i/(turns-1)
            rad = 1.14+.13*np.sin(np.pi*min(q*1.25, 1))-.62*max(0, q-.52)**1.15
            tilt = .15*(1-.5*q)*(-1 if i % 2 else 1)
            for j in range(S):
                a = j/S*2*np.pi
                nrm = np.array([np.cos(a), np.sin(a), 0])
                e = nrm*[r[0]*rad, r[1]*rad, 0]
                back = -.26*np.sin(a)*(1-q)                           # lower at the nape
                z = zb+.10+q*H_+tilt*np.cos(a+i*1.3)*.6+back
                for t in np.linspace(-1, 1, 7):
                    bulge = .15*np.sqrt(max(0, 1-t*t*.92))
                    w = .020*np.sin(t*8+3*np.sin(a*2+i)+i)+.012*np.sin(a*23+t*5+i)
                    V.append(np.array([c[0], c[1], z+t*.20])+e+nrm*(bulge+w))
            for j in range(S):
                for t in range(6):
                    a0, a1 = n+j*7+t, n+((j+1) % S)*7+t
                    Q.append((a0, a1, a1+1, a0+1))
            n += S*7
        m = cloth(col, 1.4)
        self.add("turban", np.array(V), np.array(Q), m, .0)
        g = np.linspace(0, np.pi/2, 9)                               # crown of the head
        top = [(c[0]+r[0]*1.02*np.cos(a)*np.cos(e), c[1]+r[1]*1.02*np.sin(a)*np.cos(e), zb+H_*.55+(H_*.52)*np.sin(e)) for e in g for a in np.linspace(0, 2*np.pi, 41)[:-1]]
        self.add("turbantop", top, [(i*40+j, i*40+(j+1) % 40, (i+1)*40+(j+1) % 40, (i+1)*40+j) for i in range(8) for j in range(40)], m, 0)

    def cap(self, col):
        from world_kit import lathe
        c, r, p = self._crown()
        m = pbr.material("denim_fabric_03", 1.2, .5, tint=tuple(3.4*k for k in col), sat=0, bright=1.2, rough=.85)
        zb, zt = self._band(p)
        z, k_ = zb+.06, (zt-zb+.14)/.76
        o = lathe([(1.03, 0), (1.05, .34*k_), (1.27, .60*k_), (1.24, .74*k_), (.9, .95*k_), (0, k_)], (c[0], c[1]+.06, z), m, 64)
        o.scale = (r[0]*1.03, r[1]*1.03, 1)
        o.rotation_euler.x = -.10
        b = lathe([(1.055, .02), (1.065, .02), (1.065, .16), (1.055, .16)], (c[0], c[1]+.06, z), pbr.material("metal_plate", .5, .4, tint=(.95, .66, .28), bright=1.7, sat=.2, rough=.25, Metallic=1.0), 64)
        b.scale, b.rotation_euler.x = (r[0]*1.03, r[1]*1.03, 1), -.10
        a = np.linspace(-1.0, 1.0, 25)
        v = [(c[0]+r[0]*(1.05+k*.42*np.cos(t)**.7)*np.sin(t), c[1]-r[1]*(1.05+k*.42*np.cos(t)**.7)*np.cos(t), z+.05-.20*k*np.cos(t)+.10*np.cos(t)) for k in (0, .5, 1) for t in a]
        self.add("visor", v, [(i*25+j, i*25+j+1, (i+1)*25+j+1, (i+1)*25+j) for i in range(2) for j in range(24)], __import__("mesh").mat("visor", (.010, .010, .012), .15), .03)

    def sidecap(self, col):
        c, r, p = self._crown()
        m = pbr.material("denim_fabric_03", 1.2, .5, tint=tuple(3.4*k for k in col), sat=0, bright=1.2, rough=.85)
        zb, zt = self._band(p)
        z0 = zb+.05
        a = np.linspace(0, 2*np.pi, 49)[:-1]
        V = []
        for k in np.linspace(0, 1, 9):
            for t in a:
                x_, y_ = r[0]*1.06*np.cos(t)*(1-k**2.2)**.5, r[1]*1.08*np.sin(t)*(1-.18*k)
                V.append((c[0]+.18+x_, c[1]+y_, z0+.10*np.cos(t)-.16*np.sin(t)*(1-k)+k*(zt-zb+.22)+.12*np.abs(np.sin(t))*k))
        self.add("sidecap", V, [(i*48+j, i*48+(j+1) % 48, (i+1)*48+(j+1) % 48, (i+1)*48+j) for i in range(8) for j in range(48)], m, .04)


# ------------------------------------------------------------------ sprites
def run(name, preview=None, samples=26):
    import bpy, stage, lightrig, takes
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    from PIL import Image
    q = CAST[name]
    W, H_ = q["size"]
    if preview:
        W, H_, samples = W//2, H_//2, 10
    s = stage.reset(W, H_, samples, transparent=True, bounces=2)
    c = s.cycles
    c.use_light_tree, c.adaptive_threshold = False, .05
    t0 = time.time()
    for who, pose, x, y, turn in q["people"]:
        p = Person(who, pose)
        p.root.location, p.root.rotation_euler.z = (x, y, -p.floor), np.radians(turn)
        print(" ", who, "dressed", round(time.time()-t0), "s", flush=True)
    bpy.context.view_layer.update()
    dist, h = 62.0, 14.5 if not q.get("seated") else 11.5
    look = Vector((0, 0, 8.6 if not q.get("seated") else 4.8))
    cam = stage.camera((dist*.02, -dist, h), look, 100)
    for _ in range(4):                                               # fit the lens to the people
        bpy.context.view_layer.update()
        uv = []
        for o in s.objects:
            if o.type == "MESH" and len(o.data.vertices):
                co = np.empty(len(o.data.vertices)*3, np.float32)
                o.data.vertices.foreach_get("co", co)
                co = co.reshape(-1, 3)[::17]
                mw = np.array(o.matrix_world)
                co = co @ mw[:3, :3].T+mw[:3, 3]
                uv += [world_to_camera_view(s, cam, Vector(a))[:2] for a in co[::3]]
        uv = np.array(uv)
        lo, hi = uv.min(0), uv.max(0)
        a = W/H_
        cam.data.shift_x += ((lo+hi)[0]/2-.5)*a
        cam.data.shift_y += (lo+hi)[1]/2-.5
        cam.data.lens *= .95/max(hi-lo)
    bpy.context.view_layer.update()
    lightrig.setup((0, 0, look.z+1), 0, dist=40.0, scale=.74)
    if preview:
        lightrig.render(os.path.join(preview, name+".png"))
        return
    os.makedirs(OUT, exist_ok=True)
    tmp = tempfile.mkdtemp()
    png, exr = os.path.join(tmp, "a.png"), os.path.join(tmp, "a.exr")
    lightrig.render(png, exr)
    im = Image.open(png).convert("RGBA")
    im.save(os.path.join(OUT, name+".webp"), quality=90, method=5)
    takes.light_map(exr, np.asarray(im), os.path.join(OUT, name+"_light.webp"))
    g = world_to_camera_view(s, cam, Vector((0, -.4, 0)))
    a, b = (world_to_camera_view(s, cam, Vector((0, 0, z))) for z in (0, 10))
    meta(name, dict(foot=[round(g.x*W, 1), round((1-g.y)*H_, 1)], px_per_m=round(abs(b.y-a.y)*H_, 1), dist=3.4))
    print(name, "done", round(time.time()-t0), "s", flush=True)


def meta(name, d):
    p = os.path.join(OUT, "cast.json")
    j = json.load(open(p)) if os.path.exists(p) else {}
    j[name] = d
    json.dump(j, open(p, "w"), indent=1, sort_keys=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    pv = None
    if "--preview" in a:
        i = a.index("--preview")
        pv = a[i+1]
        a = a[:i]+a[i+2:]
        os.makedirs(pv, exist_ok=True)
    for n in a or [k for k in CAST if not os.path.exists(os.path.join(OUT, k+".webp"))]:
        run(n, pv)
