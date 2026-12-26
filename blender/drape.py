"""Real cloth: a flat rectangular blanket is wrapped around the posed body by simulated hands, then left to settle.
Because it starts as a flat sheet, the woven checks follow every fold the way they do in life."""
import numpy as np


def collider(v, f, voxel=.16, grow=.03):
    """Smooth closed stand-in for the body, so fingers and creases cannot snag the cloth."""
    import bpy
    from mesh import make_mesh
    o = make_mesh("body_col", v, f, None)
    m = o.modifiers.new("r", "REMESH")
    m.mode, m.voxel_size = "VOXEL", voxel
    s = o.modifiers.new("s", "SMOOTH")
    s.factor, s.iterations = .5, 4
    d = o.modifiers.new("d", "DISPLACE")
    d.strength, d.mid_level = grow, 0
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
    bpy.data.objects.remove(o)
    o = bpy.data.objects.new("body_col", me)
    bpy.context.scene.collection.objects.link(o)
    return o


def as_collider(o, friction=12, thick=.05):
    o.modifiers.new("col", "COLLISION")
    c = o.collision
    c.thickness_outer, c.thickness_inner, c.cloth_friction, c.damping = thick, .3, friction, .6
    return o


def sheet(width, height, step):
    """Flat grid: returns uv-like coordinates (u across, v down) and faces."""
    nu, nv = int(round(width/step))+1, int(round(height/step))+1
    u, w = np.linspace(-width/2, width/2, nu), np.linspace(0, height, nv)
    U, V = np.meshgrid(u, w, indexing="ij")
    i = np.arange((nu-1)*nv).reshape(nu-1, nv)[:, :-1].ravel()
    return np.stack([U.ravel(), V.ravel()], 1), np.c_[i, i+nv, i+nv+1, i+1], (nu, nv)


def path(keys, t):
    """Smooth interpolation of (time, x, y, z) keys."""
    k = np.array(keys, float)
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(k[:, 0], k[:, 1:])(np.clip(t, k[0, 0], k[-1, 0]))


def simulate(verts, faces, pins, rest=None, frames=80, quality=7, mass=.30, bend=3.0, stiff=18, damp=6, gravity=-28, selfcol=True, gap=.05, start=None):
    """pins: [(vertex ids, weight, fn(frame) -> offset or None)]. Returns final positions."""
    import bpy
    from mesh import make_mesh
    sc = bpy.context.scene
    sc.gravity = (0, 0, gravity)
    o = make_mesh("cloth", verts, faces, None)
    pg = o.vertex_groups.new(name="pin")
    for n, (ids, w, fn) in enumerate(pins):
        for i, x in zip(ids, np.broadcast_to(w, len(ids))):
            pg.add([int(i)], float(x), "REPLACE")
        if fn is None:
            continue
        g = o.vertex_groups.new(name=f"g{n}")
        g.add([int(i) for i in ids], 1.0, "REPLACE")
        e = bpy.data.objects.new(f"grip{n}", None)
        sc.collection.objects.link(e)
        c0 = np.asarray(verts)[ids].mean(0)
        for f in range(1, frames+1):
            p, r = fn(f)
            e.location, e.rotation_euler = c0+p, r
            e.keyframe_insert("location", frame=f), e.keyframe_insert("rotation_euler", frame=f)
        sc.frame_set(1)
        h = o.modifiers.new(f"h{n}", "HOOK")
        h.object, h.vertex_group = e, f"g{n}"
        from mathutils import Matrix
        h.matrix_inverse = Matrix.Translation([-q for q in c0])
        h.center = c0
    m = o.modifiers.new("cloth", "CLOTH")
    c = m.settings
    c.quality, c.mass, c.air_damping = quality, mass, 1.5
    c.tension_stiffness = c.compression_stiffness = c.shear_stiffness = stiff
    c.bending_stiffness, c.bending_damping = bend, .6
    c.tension_damping = c.compression_damping = c.shear_damping = damp
    c.vertex_group_mass, c.pin_stiffness = "pin", 1.0
    if rest is not None:
        o.shape_key_add(name="Basis")
        k = o.shape_key_add(name="rest")
        k.data.foreach_set("co", np.asarray(rest, np.float32).ravel())
        k.value = 0
        c.rest_shape_key = k
    q = m.collision_settings
    q.collision_quality, q.distance_min = 3, gap
    q.use_self_collision, q.self_distance_min, q.self_friction = selfcol, gap*.9, 8
    m.point_cache.frame_start, m.point_cache.frame_end = 1, frames
    for f in range(1, frames+1):
        sc.frame_set(f)
    dg = bpy.context.evaluated_depsgraph_get()
    me = o.evaluated_get(dg).data
    out = np.empty(len(me.vertices)*3, np.float32)
    me.vertices.foreach_get("co", out)
    bpy.data.objects.remove(o)
    sc.frame_set(1)
    return out.reshape(-1, 3).astype(float)


def wrap(neck, floor, style="shoulder", step=.22, width=23.0, height=14.0, log=print):
    """Put the blanket on. neck = (x, y, z) at the base of the neck; floor = height of the seat or ground."""
    import time
    UV, F, (nu, nv) = sheet(width, height, step)
    u, w = UV.T
    nx, ny, nz = neck
    top = nz+.42
    # start: sheet stands behind the back, bowed a little around the sides; what is too long lies on the floor behind
    drop = max(.5, top-floor-.25)
    back = ny+2.0
    a = u/9.0
    R = 9.0
    X = np.stack([nx+R*np.sin(a), back-R*(1-np.cos(a))*.55, np.full_like(u, top)], 1)
    z = np.minimum(w, drop)
    X[:, 2] -= z
    X[:, 1] += np.maximum(0, w-drop)
    X[:, 1] += .02*np.sin(u*1.7)
    grid = np.arange(nu*nv).reshape(nu, nv)
    ucol = np.linspace(-width/2, width/2, nu)

    def patch(uc, r=.55, rows=3):
        return grid[np.abs(ucol-uc) < r][:, :rows].ravel()
    neckpin = grid[np.abs(ucol) < .9][:, :2].ravel()
    gR, gL = patch(-5.6), patch(5.6)                       # hand grips on the upper edge (his right / his left)
    cR, cL = X[gR].mean(0), X[gL].mean(0)
    N = 120
    k = lambda pts, c: (lambda f: (path(pts, f)-c, (0, 0, 0)))
    P = np.array([nx, ny, nz])
    at = lambda t, x, y, z_: (t, *(P+[x, y, z_]))
    if style == "shoulder":                                # left end thrown over the right shoulder, as in the reference
        right = [(1, *cR), at(22, -4.6, -.6, .5), at(44, -2.0, -2.9, -.6), at(62, .7, -2.55, -1.9), at(N, 1.0, -2.35, -2.3)]
        left = [(1, *cL), at(22, 4.8, .2, .6), at(48, 4.4, -2.4, -.1), at(72, .8, -3.4, -.45), at(90, -1.7, -2.3, .20), at(104, -2.45, -.3, .10), at(N, -2.0, 1.0, -.85)]
    else:                                                  # open front: both edges hang from the shoulders, right hand free
        right = [(1, *cR), at(22, -4.7, -.2, .6), at(48, -3.3, -1.5, -.9), at(N, -2.35, -1.55, -2.35)]
        left = [(1, *cL), at(22, 4.7, -.4, .6), at(48, 2.4, -2.9, -.5), at(70, -.1, -2.75, -1.55), at(N, -1.05, -2.45, -2.20)]
    neckpath = [(1, *X[neckpin].mean(0)), at(26, 0, .95, .62), at(N, 0, .82, .50)]
    flat = np.stack([u, np.zeros_like(u), -w], 1)
    t0 = time.time()
    x1 = simulate(X, F, [(neckpin, .92, k(neckpath, X[neckpin].mean(0))), (gR, 1.0, k(right, cR)), (gL, 1.0, k(left, cL))], rest=flat, frames=N)
    log(f"  wrapped in {time.time()-t0:.0f}s")
    # let go of the hands and settle
    hold = [(neckpin, .75, None), (gL, .45, None)]
    if style != "shoulder":
        hold.append((gR, .45, None))
    x2 = simulate(x1, F, hold, rest=flat, frames=45)
    log(f"  settled in {time.time()-t0:.0f}s")
    return x2, F, UV, (x1,)
