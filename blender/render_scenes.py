"""Render background plates (+ depth for true parallax) and cut-out sprites.

    python blender/render_scenes.py all | <name> [...] [--preview DIR]
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, numpy as np
from PIL import Image
import stage
from world_kit import *
from stage import area, camera

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")
WARM, COOL = (1, .72, .42), (.60, .74, 1.0)


def grass(color=(.045, .085, .016), c2=(.13, .15, .035), name="grass"):
    return noise_mat(name, color, c2, 1.3, .95, 1.0, bscale=22)


def tufts(n, area_, m, avoid=None, size=.28, seed=0, h=lambda x, y: 0*x):
    rng = np.random.default_rng(seed)
    x = rng.uniform(area_[0], area_[1], n)
    y = rng.uniform(area_[2], area_[3], n)
    if avoid is not None:
        k = ~avoid(x, y)
        x, y = x[k], y[k]
    z = h(x, y)
    n = len(x)
    a = rng.uniform(0, 6.28, n)
    L = size*rng.uniform(.5, 1.4, n)
    p = np.c_[x, y, z]
    side = np.c_[np.cos(a), np.sin(a), 0*a]*.018
    tip = p+np.c_[rng.normal(size=(n, 2))*.4*L[:, None], L]
    v = np.stack([p-side, p+side, tip], 1).reshape(-1, 3)
    o = make_mesh("tufts", v, np.arange(3*n).reshape(-1, 3), m, smooth=False)
    set_vcol(o, np.repeat(np.repeat(rng.uniform(.6, 1.7, n)[:, None], 3, 0), 3, 1))
    return o


def mountain_range(y, h, color, seed, hz, width=260, snow=None, base=-2, amount=.9, hs=60, he=420, forest=None):
    m = noise_mat("mt%d" % seed, tuple(c*.62 for c in color), tuple(c*1.9 for c in color), .10, .95, .5, bscale=1.2)
    if forest is None:
        forest = snow is None and color[1] > color[0]*1.6 and color[1] > .035
    if forest:                                            # tree crowns: clumped cells darken and light the slope
        nt = m.node_tree
        L, N = nt.links.new, nt.nodes.new
        ge, vo, rp, mx, bp = N("ShaderNodeNewGeometry"), N("ShaderNodeTexVoronoi"), N("ShaderNodeValToRGB"), N("ShaderNodeMix"), N("ShaderNodeBump")
        mp = N("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (1, 1, .55)       # taller than wide, like deodars
        vo.inputs["Scale"].default_value = 26.0/h
        L(ge.outputs["Position"], mp.inputs[0]), L(mp.outputs[0], vo.inputs["Vector"]), L(vo.outputs["Distance"], rp.inputs[0])
        rp.color_ramp.elements[0].color, rp.color_ramp.elements[1].color = (1.7, 1.7, 1.45, 1), (.22, .26, .26, 1)
        rp.color_ramp.elements[1].position = .62
        mx.data_type, mx.blend_type = "RGBA", "MULTIPLY"
        mx.inputs["Factor"].default_value = .85
        bs = nt.nodes["Principled BSDF"]
        L(bs.inputs["Base Color"].links[0].from_socket, mx.inputs["A"]), L(rp.outputs[0], mx.inputs["B"]), L(mx.outputs["Result"], bs.inputs["Base Color"])
        bp.invert, bp.inputs["Strength"].default_value, bp.inputs["Distance"].default_value = True, 1.0, h*.05
        L(vo.outputs["Distance"], bp.inputs["Height"]), L(bs.inputs["Normal"].links[0].from_socket, bp.inputs["Normal"]), L(bp.outputs[0], bs.inputs["Normal"])
    if snow:
        nt = m.node_tree
        g, sp, mr = nt.nodes.new("ShaderNodeNewGeometry"), nt.nodes.new("ShaderNodeSeparateXYZ"), nt.nodes.new("ShaderNodeMapRange")
        nz, ad = nt.nodes.new("ShaderNodeTexNoise"), nt.nodes.new("ShaderNodeMath")
        nz.inputs["Scale"].default_value, nz.inputs["Detail"].default_value = .15, 9
        ad.operation = "MULTIPLY_ADD"
        ad.inputs[1].default_value = 34
        mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = snow+12, snow+20
        x = nt.nodes.new("ShaderNodeMix")
        x.data_type = "RGBA"
        L = nt.links.new
        bc = nt.nodes["Principled BSDF"].inputs["Base Color"]
        L(bc.links[0].from_socket, x.inputs["A"])
        x.inputs["B"].default_value = (.85, .88, .95, 1)
        L(g.outputs["Position"], sp.inputs[0]), L(g.outputs["Position"], nz.inputs["Vector"])
        L(nz.outputs[0], ad.inputs[0]), L(sp.outputs["Z"], ad.inputs[2])
        L(ad.outputs[0], mr.inputs["Value"]), L(mr.outputs[0], x.inputs["Factor"]), L(x.outputs["Result"], bc)
    haze(m, hz, hs, he, amount)
    n1, n2 = 620, 130
    X, V = np.meshgrid(np.linspace(-width, width, n1), np.linspace(0, 1, n2), indexing="ij")
    wx = X/95+seed*3.1+.35*vnoise(X/40+seed, V*3, seed+1, 3)
    ridge = 1-np.abs(2*vnoise(wx, V*1.5+seed, seed, 4, .45)-1)
    detail = vnoise(X/17+seed, V*7+seed, seed+2, 6, .55)
    r = np.clip(.72*ridge**1.5+.30*vnoise(X/150+seed*2, V*.8, seed+4, 2)+.20*(detail-.5), 0, 1.3)
    Z = base+h*np.sin(np.pi*np.clip(V, 0, 1))**.9*(r*1.15+.05)
    v = np.stack([X, y+V*h*2.2, Z], -1).reshape(-1, 3)
    i = np.arange((n1-1)*n2).reshape(n1-1, n2)[:, :-1].ravel()
    return make_mesh("range", v, np.c_[i, i+n2, i+n2+1, i+1], m)


def pines(pts, seed=0, hz=None, color=(.018, .065, .030), scale=(.7, 1.3), h=7):
    base = [pine(seed+i, h, color) for i in range(3)]
    for b in base:
        b.location = (0, -500, -100)
        if hz:
            haze(b.data.materials[0], *hz)
    rng = np.random.default_rng(seed)
    scatter(base, pts, rng.uniform(*scale, len(pts)), seed, .02)


# ------------------------------------------------------------------ scenes
def ashram():
    """Simple ashram room at dawn: lime wall, window light, garlands, diyas."""
    stage.world((.20, .24, .34), .5)
    wall = noise_mat("wall", (.44, .27, .14), (.58, .39, .22), .8, .9, .35, bscale=9)
    floor = noise_mat("floor", (.20, .085, .045), (.30, .14, .075), 1.5, .38, .15)
    wood = noise_mat("wd", (.075, .030, .014), (.16, .070, .030), 3, .5, .3)
    gold = mat("gold", (.85, .50, .14), .25, Metallic=1.0)
    ground(9, floor, n=4)
    box((0, 4.1, 6), (16, .3, 16), wall, 0)
    for x in (-3.6, 3.6):                                   # carved pillars
        lathe([(.62, 0), (.62, .35), (.46, .5), (.40, .7), (.36, 2.6), (.42, 4.2), (.60, 4.6), (.72, 4.9), (.72, 5.3)], (x, 3.2, 0), wood, 40, 10, .05)
    box((0, 3.2, 5.5), (9.5, .7, .55), wood, .06)
    box((0, 3.1, 5.95), (9.8, .9, .22), wood, .05)
    # arched niche with lamp glow
    g = Grid((-1.6, -.4, -.3), (1.6, .4, 3.6), .035)
    a = np.minimum(np.maximum(np.abs(g.x)-1.12, np.maximum(g.z-1.9, -g.z)), np.maximum(np.sqrt(g.x**2+(g.z-1.9)**2)-1.12, 1.85-g.z))
    fr = np.maximum(np.maximum(a-.22, -a), np.abs(g.y)-.14)
    n = make_mesh("arch", *g.mesh(fr), gold)
    n.location = (0, 3.92, 1.75)
    niche = noise_mat("niche", (.40, .055, .018), (.50, .08, .025), 2, .8, .2)
    p = make_mesh("nb", *g.mesh(np.maximum(a, np.abs(g.y)-.02)), niche)
    p.location = (0, 3.93, 1.75)
    # radiant sun medallion behind Baba's head
    sunm = mat("sunm", (.95, .55, .12), .3, Metallic=.9)
    for i in range(24):
        t = i/24*6.283
        q = make_mesh("ray", [(-.05, 0, .62), (.05, 0, .62), (0, 0, .98 if i % 2 else .84)], [(0, 1, 2)], sunm)
        q.location, q.rotation_euler = (0, 3.86, 3.45), (0, t, 0)
    ring = lathe([(.50, -.03), (.60, -.03), (.60, .03), (.50, .03), (.50, -.03)], (0, 3.86, 3.45), sunm, 60, rx=np.pi/2)
    m1, m2 = mat("mg1", (.95, .27, .005), .8), mat("mg2", (.95, .52, .01), .8)
    pts = []
    for s in range(4):
        for q in np.linspace(0, 1, 26):
            pts.append((-3.4+(s+q)*1.7, 2.78, 5.25-.75*(1-(2*q-1)**2)))
    for x in (-3.4, -1.7, 1.7, 3.4):
        pts += [(x, 2.74, 5.2-.155*k) for k in range(9 if abs(x) < 2 else 15)]
    beads(pts[::2], .10, m1), beads(pts[1::2], .10, m2)
    for x in (-2.75, -2.25, 2.25, 2.75, -3.3, 3.3):
        diya((x, 2.3+.25*np.sin(x*3), 0), .20, 16)
    for sx in (-1, 1):                                      # tall brass lamp stands
        lathe([(.42, 0), (.40, .08), (.10, .2), (.07, .6), (.13, .72), (.06, .85), (.06, 1.75), (.12, 1.85), (.32, 2.0), (.34, 2.06), (0, 2.02)], (sx*2.95, 1.7, 0), gold, 32)
        diya((sx*2.95, 1.7, 2.0), .17, 22)
    area((-5.5, -1.5, 6.2), (0.6, 3.5, 2.2), 1.2, 520, (1, .74, .44))
    area((0, -6, 4.5), (0, 3, 2), 5, 170, (.75, .82, 1))
    area((0, 3.0, 5.0), (0, 4.0, 3), 1.5, 40, (1, .6, .25))
    camera((0, -7.6, 2.75), (0, 3, 2.62), 33)


def himalaya():
    """Snow peaks at sunrise above a sea of mist, flat rock ledge in front."""
    sky((.045, .15, .52), (1.25, .36, .07), 1.0, sun=(-.10, 1, .17), glow=(1.6, .75, .18), clouds=.75, ccol=(1.5, .62, .34), cseed=2.0)
    sun((-.45, .55, .30), 3.4, (1, .62, .34), 3)
    area((3, -12, 9), (0, 0, 0), 8, 1500, (.62, .74, 1))
    H = (1.0, .40, .14)
    mountain_range(330, 118, (.12, .13, .19), 3, (1.0, .42, .22), 420, snow=34, hs=200, he=1100, amount=.55)
    mountain_range(170, 48, (.045, .065, .10), 5, H, 300, hs=90, he=420, amount=.75)
    mountain_range(85, 20, (.025, .055, .060), 8, H, 200, base=-9, hs=30, he=320, amount=.7)
    ground(420, haze(mat("valley", (.30, .16, .10), .9), H, 10, 200, .95), n=4, z=-9.5, center=(0, 430))
    lg = noise_mat("ledge", (.10, .075, .055), (.25, .19, .14), .9, .95, 1.0, bscale=5)
    h = lambda x, y: .35*(vnoise(x/2.5+9, y/2.5+9, 4)-.5)-np.maximum(0, y-5.0)**2*.8-np.maximum(0, np.abs(x)-7)**2*.1
    ground(13, lg, h, 220, center=(0, 0))
    gr = leaf_mat((.12, .15, .03), "tuft")
    tufts(9000, (-7, 7, -5, 5.4), gr, lambda x, y: vnoise(x/1.6+3, y/1.6+3, 7) < .50, .22, 1, h)
    rng = np.random.default_rng(4)
    pts = [(s*rng.uniform(5.2, 11), rng.uniform(7.5, 24), rng.uniform(-7.0, -3.5)) for s in (-1, 1) for _ in range(12)]
    pines(pts, 2, (H, 14, 90, .85), scale=(.9, 1.7))
    camera((0, -9.5, 2.9), (0, 10, 3.5), 34)


def temple_scene():
    """Hill temple in the Kumaon valley by a stream and deodars, late afternoon."""
    sky((.13, .32, .68), (.80, .72, .60), .95, sun=(-.7, .5, .45), glow=(.8, .55, .3), clouds=.85, cseed=5.2)
    sun((-.62, -.55, .52), 4.0, (1, .80, .56), 1.5)
    H = (.60, .62, .62)
    mountain_range(70, 46, (.020, .060, .026), 11, H, 190, base=-2, hs=30, he=260)
    mountain_range(34, 17, (.022, .070, .022), 13, H, 90, base=-1, hs=20, he=230)
    path = noise_mat("path", (.30, .235, .17), (.44, .36, .27), 1.6, .85, .6, bscale=8)
    h = lambda x, y: .10*(vnoise(x/3+5, y/3+5, 6)-.5)+.35*smoothstep(5, 9, np.abs(x))
    ground(34, grass(), h, 260, center=(0, 14))
    box((0, .5, .05), (5.6, 23, .16), path, .05)
    for i in range(9):
        for s in (-1, 1):
            box((s*2.95, -8+i*2.1, .28), (.35, 1.7, .42), mat("curb", (.70, .12, .03) if i % 2 else (.80, .74, .62), .7), .05)
    temple((0, 15.5, 0), 1.0)
    temple((-7.8, 20, 0), .62, wall=(.75, .62, .45), trim=(.80, .30, .04))
    temple((7.8, 20, 0), .62, wall=(.75, .62, .45), trim=(.80, .30, .04))
    rng = np.random.default_rng(2)
    pts = [(s*rng.uniform(6.8, 21), rng.uniform(9, 36), 0.2+rng.uniform(0, .4)) for s in (-1, 1) for _ in range(26)]
    pines(pts, 5, (H, 25, 160, .85), scale=(1.1, 2.2))
    tufts(22000, (-9, 9, -8, 12), leaf_mat((.09, .17, .03), "tuft"), lambda x, y: np.abs(x) < 3.2, .22, 1, h)
    for s in (-1, 1):
        for k in range(26):
            x, y = s*rng.uniform(3.4, 5.6), rng.uniform(-5, 9)
        c = np.c_[s*rng.uniform(3.5, 5.4, 34), rng.uniform(-6, 9, 34), rng.uniform(.25, .6, 34)]
        leaf_cloud(c, np.full(34, .34), leaf_mat((.05, .13, .02)), 90, .10, 3)
        beads(c[rng.integers(0, 34, 90)]+rng.normal(size=(90, 3))*[.3, .3, .12]+[0, -.1, .22], .075, mat("mg", (.95, .32, .005), .8))
    camera((0, -9.5, 2.6), (0, 14, 5.6), 33)


def railway():
    """Village railway line beside an old neem tree. The train is a separate sprite."""
    sky((.09, .30, .78), (.98, .74, .44), 1.0, sun=(.6, .8, .35), glow=(.8, .55, .3), clouds=.8, ccol=(1.1, .98, .85), cseed=8.1)
    sun((-.50, -.60, .55), 4.2, (1, .84, .62), 1.2)
    H = (.80, .72, .58)
    h = lambda x, y: .12*(vnoise(x/3+5, y/3+5, 6)-.5)
    g = noise_mat("dry", (.20, .125, .060), (.34, .235, .115), 1.1, .95, .9, bscale=14, c3=(.16, .15, .045))
    haze(g, H, 40, 260, .9)
    ground(120, g, h, 200, center=(0, 100))
    ground(14, noise_mat("dryn", (.20, .125, .060), (.34, .235, .115), 1.1, .95, .9, bscale=14, c3=(.16, .15, .045)), h, 220, z=.015)
    track(8.0)
    big_tree((-5.4, 3.6, 0), 10.5, 5.6, (.085, .19, .030), 4, per=1700)
    rng = np.random.default_rng(6)
    for i in range(11):
        x = -34+i*7+rng.uniform(-2, 2)
        o, l = big_tree((x, 44+rng.uniform(-6, 14), 0), 8, 4.6, (.05, .12, .02), 10+i % 3, per=260, lsize=.32) if i < 3 else (None, None)
        if o is None:
            for q in bases:
                n = link(bpy.data.objects.new("t", q.data))
                n.location, n.rotation_euler.z, n.scale = (x, 40+rng.uniform(-4, 18), 0), rng.uniform(0, 6), (rng.uniform(.8, 1.3),)*3
        else:
            bases = (o, l)
            for q in bases:
                haze(q.data.materials[0], H, 25, 150, .85)
    mud, th = noise_mat("mud", (.42, .25, .13), (.52, .33, .18), 1.5, .95, .4), noise_mat("thatch", (.30, .19, .075), (.46, .32, .14), 5, .95, 1.0, bscale=20)
    for x, y, s in ((9, 25, 1.0), (14.5, 29, 1.2), (3.5, 31, .9)):
        box((x, y, 1.3*s), (4.2*s, 3.4*s, 2.6*s), mud, .1)
        c = lathe([(3.4*s, 2.3*s), (3.3*s, 2.5*s), (0, 4.6*s)], (x, y, 0), th, 4)
        c.rotation_euler.z = np.pi/4
        box((x-.3, y-1.72*s, .95*s), (.9*s, .1, 1.7*s), mat("door", (.06, .03, .015), .8), .02)
    for x in (-16, -4, 8, 20):                               # telegraph poles
        cyl((x, 12.5, 0), (x, 12.5, 6.6), .11, mat("pole", (.12, .075, .045), .9))
        box((x, 12.5, 6.1), (1.7, .1, .12), mat("pole", (.12, .075, .045), .9), .01)
    for dx in (-.7, .7):
        cyl((-60, 12.5, 6.2), (60, 12.5, 6.2), .015, mat("wire", (.03, .03, .03), .5)).location.x += dx
    # station name board (blank face; Hindi lettering is composited later if wanted)
    tufts(26000, (-9, 9, -7, 5.8), leaf_mat((.24, .20, .055), "tuft"), lambda x, y: vnoise(x/2+3, y/2+3, 7) < .52, .20, 1, h)
    camera((0, -9.5, 2.7), (0, 9, 3.3), 34)


def kitchen():
    """Bhandara kitchen: giant kadhai on a wood fire, steel tins, baskets of puri."""
    stage.world((.10, .10, .16), .5)
    br = noise_mat("brick", (.20, .085, .045), (.33, .16, .085), 1.4, .95, .8, bscale=6)
    ground(10, noise_mat("fl", (.17, .10, .060), (.27, .175, .11), 1.3, .85, .4), n=4)
    box((0, 6.2, 8), (18, .4, 18), br, 0)
    for x in (-5.5, 5.5):
        box((x, 5.2, 3.5), (.8, .8, 8), noise_mat("p", (.40, .27, .16), (.52, .36, .22), 2, .9, .4), .05)
    for z in (6.4,):
        for x in np.arange(-6, 7, 1.5):
            cyl((x, -4, z), (x, 6, z+.5), .13, noise_mat("beam", (.09, .045, .02), (.15, .08, .04), 3, .8, .4))
    mudm = noise_mat("chulha", (.30, .17, .09), (.40, .24, .13), 2, .95, .5)
    iron = mat("iron", (.035, .032, .030), .38, Metallic=.8)
    steel = mat("steel", (.72, .70, .66), .24, Metallic=1.0)
    brass = mat("brass", (.80, .48, .16), .22, Metallic=1.0)
    g = Grid((-2.4, -1.9, -.1), (2.4, 1.9, 1.5), .05)
    d = np.maximum(np.sqrt(g.x**2+g.y**2)-1.9+.15*g.z, g.z-1.25)
    d = np.maximum(d, -(np.sqrt(g.x**2+g.y**2)-1.45))
    d = np.maximum(d, -np.maximum(np.sqrt(g.x**2+(g.z-.25)**2)-.68, g.y))
    c = make_mesh("chulha", *g.mesh(d), mudm)
    c.location = (0, 2.1, 0)
    k = [(0, .62), (.9, .72), (1.5, 1.08), (1.86, 1.62), (1.98, 1.66), (1.96, 1.72), (1.82, 1.68), (1.45, 1.14), (.85, .80), (0, .70)]
    lathe(k, (0, 2.1, .25), iron, 72)
    ghee = mat("ghee", (.80, .42, .045), .06, Transmission_Weight=.25)
    add_bump(ghee, 3.5, .35, 3, .05)
    lathe([(0, 1.45), (1.70, 1.45)], (0, 2.1, .25), ghee, 72)
    puri = noise_mat("puri", (.78, .38, .075), (.90, .56, .16), 5, .55, .5, bscale=9)
    rng = np.random.default_rng(3)
    disc = lathe([(0, -.05), (.20, -.03), (.25, 0), (.20, .06), (0, .10)], (0, -99, 0), puri, 24)

    def pile(cx, cy, z0, r, n):
        for i in range(n):
            q = i/n
            a, rr = rng.uniform(0, 6.28), r*(1-q)**.6*rng.uniform(0, 1)**.5
            o = link(bpy.data.objects.new("pu", disc.data))
            o.location, o.rotation_euler = (cx+rr*np.cos(a), cy+rr*np.sin(a), z0+q*r*.75), (rng.normal()*.3, rng.normal()*.3, 0)
    for i in range(13):
        a = i*2.4
        o = link(bpy.data.objects.new("pu", disc.data))
        o.location = (1.25*np.cos(a)*(i/13)**.5, 2.1+1.25*np.sin(a)*(i/13)**.5, 1.74)
    bask = noise_mat("bask", (.35, .20, .075), (.52, .33, .14), 9, .9, 1.0, bscale=30)
    for x, y in ((-3.15, .5), (3.2, 1.0)):
        lathe([(0, .02), (.75, .02), (1.0, .55), (1.05, .55), (.8, 0)], (x, y, 0), bask, 40, 20, .02)
        pile(x, y, .42, .92, 130)
    for i, (x, y, z) in enumerate(((-4.3, 4.7, 0), (-3.3, 4.9, 0), (-3.8, 4.8, 1.32), (3.6, 4.9, 0), (4.6, 4.7, 0), (4.1, 4.85, 1.32), (-2.3, 5.1, 0))):
        box((x, y, z+.65), (.92, .92, 1.28), steel, .05, rng.normal()*.12)        # ghee canisters
        cyl((x, y, z+1.28), (x, y, z+1.36), .2, brass, 24)
    for x, y, s in ((2.35, -.2, .62), (-2.0, -.6, .5), (1.4, -.9, .36)):
        lathe([(0, 0), (.55, .02), (.95, .4), (1, .75), (.7, 1.15), (.55, 1.25), (.72, 1.4), (.70, 1.42), (.5, 1.27)], (x, y, 0), brass, 48).scale = (s,)*3
    for i in range(9):                                       # burning wood
        a = rng.uniform(-.9, .9)
        cyl((a*1.0, .1+rng.uniform(-.5, .2), .10+rng.uniform(0, .2)), (a*.3, 2.0, .28+rng.uniform(0, .2)), .085, noise_mat("log", (.07, .035, .018), (.14, .08, .045), 5, .95, .8), 12)
    em = emit("coals", (1, .20, .02), 9)
    for i in range(50):
        o = rock_base(em) if i == 0 else link(bpy.data.objects.new("c", o0.data))
        if i == 0:
            o0 = o
        o.location, o.scale = (rng.normal()*.45, 1.5+rng.normal()*.45, .1), (rng.uniform(.04, .10),)*3
    point((0, .75, .45), 170, (1, .36, .08), .3)
    point((0, 2.0, .6), 200, (1, .36, .08), .3)
    area((-5, -5, 6), (0, 3, 1.5), 2.0, 520, (1, .80, .58))
    area((5, -4, 5), (0, 4, 2), 3, 180, (.62, .75, 1))
    area((0, 1.5, 6), (0, 5, 2), 2, 110, (1, .65, .35))
    camera((0, -7.8, 3.7), (0, 3, 2.35), 32)


def rock_base(m):
    return rock(1, m, .16)


def river():
    """Mountain stream with boulders and deodars."""
    sky((.18, .40, .72), (.86, .82, .70), .9, sun=(.5, .8, .4), glow=(.7, .55, .35), clouds=.85, cseed=3.3)
    sun((.55, .35, .60), 3.6, (1, .84, .62), 1.5)
    area((-6, -12, 9), (0, 0, 0), 8, 1300, (.75, .84, 1))
    H = (.66, .70, .66)
    mountain_range(75, 50, (.020, .058, .028), 21, H, 190, hs=30, he=240)
    mountain_range(36, 20, (.022, .072, .024), 23, H, 90, hs=20, he=210)
    cx = lambda y: 1.2*np.sin(y/7.0)
    bed = lambda x, y: 1.35*smoothstep(2.1, 4.6, np.abs(x-cx(y)))+.30*(vnoise(x/1.7+5, y/1.7+5, 6)-.5)-.35+.04*np.maximum(0, y-6)
    g = noise_mat("bank", (.045, .085, .018), (.14, .14, .045), .8, .95, .9, bscale=16, c3=(.17, .12, .07))
    ground(26, g, bed, 320, center=(0, 14))
    water(26, .10, (0, 14), height=lambda x, y: .04*np.maximum(0, y-6))
    rk = noise_mat("rk", (.15, .14, .125), (.38, .36, .32), 1.6, .8, .8, bscale=6)
    base = [rock(i, rk) for i in range(4)]
    for b in base:
        b.location = (0, -300, 0)
    rng = np.random.default_rng(9)
    pts, sc = [], []
    for i in range(120):
        y = rng.uniform(-6, 30)
        s = rng.choice((-1, 1))
        x = cx(y)+s*(2.3+abs(rng.normal())*1.1)
        if i % 7 == 0:
            x = cx(y)+rng.uniform(-1.7, 1.7)
        pts.append((x, y, .10+.05*max(0, y-6)+.1)), sc.append(rng.uniform(.18, .85) if i % 7 else rng.uniform(.18, .42))
    scatter(base, pts, sc, 3, .5)
    p = [(s*rng.uniform(5.2, 17), rng.uniform(3, 36), .9) for s in (-1, 1) for _ in range(30)]
    pines(p, 8, (H, 20, 130, .85), scale=(.9, 1.9))
    tufts(26000, (-9, 9, -7, 16), leaf_mat((.10, .19, .03), "tuft"), lambda x, y: np.abs(x-cx(y)) < 3.5, .26, 1, bed)
    camera((0, -9.5, 2.9), (0, 10, 2.9), 34)


def hut():
    """Village courtyard at night: mud hut, charpai, lantern and stars."""
    sky((.010, .018, .060), (.050, .075, .165), 1.0, stars=True)
    sun((-.5, .35, .62), .75, (.55, .70, 1.0), 1)
    area((-7, -8, 9), (0, 3, 1), 6, 260, (.45, .60, 1))
    h = lambda x, y: .10*(vnoise(x/2+5, y/2+5, 6)-.5)
    ground(34, noise_mat("yard", (.13, .080, .045), (.22, .145, .085), 1.1, .95, .7, bscale=10), h, 200, center=(0, 18))
    mud = noise_mat("mud", (.34, .19, .10), (.45, .27, .15), 1.5, .95, .45)
    th = noise_mat("thatch", (.20, .125, .05), (.36, .24, .10), 5, .95, 1.0, bscale=20)
    box((0, 6.5, 1.75), (8.2, 4.6, 3.5), mud, .12)
    box((0, 4.1, .22), (9.0, 1.2, .44), mud, .1)
    c = lathe([(6.9, 3.0), (6.7, 3.35), (.3, 6.4), (0, 6.4)], (0, 6.5, 0), th, 4)
    c.rotation_euler.z, c.scale = np.pi/4, (1.0, .72, 1)
    c.data.polygons.foreach_set("use_smooth", np.zeros(len(c.data.polygons), bool))
    glow = emit("inside", (1, .46, .13), 2.6)
    box((0, 4.21, 1.55), (1.5, .06, 2.4), glow, 0)
    wd = noise_mat("wd", (.075, .035, .016), (.15, .075, .035), 3, .7, .4)
    for x in (-.82, .82):
        box((x, 4.17, 1.6), (.17, .16, 2.6), wd, .02)
    box((0, 4.17, 2.85), (1.95, .18, .18), wd, .02)
    for x in (-2.7, 2.7):
        box((x, 4.21, 2.05), (.95, .05, .85), glow, 0)
        for d in (-.25, 0, .25):
            box((x+d, 4.17, 2.05), (.05, .05, .9), wd, 0)
    white = mat("alpana", (.80, .72, .60), .9)
    for x in np.arange(-3.9, 4, .32):                        # painted folk border
        if abs(x) > 1.05:
            make_mesh("tri", [(x-.13, 4.17, .62), (x+.13, 4.17, .62), (x, 4.17, .92)], [(0, 1, 2)], white)
    lantern((-1.45, 3.65, .45), .42, 65)
    lantern((3.0, 2.2, 0), .5, 65)
    point((0, 3.3, 1.7), 110, (1, .5, .2), .4)
    big_tree((6.4, 9.5, 0), 11, 5.5, (.030, .060, .020), 5, per=900, lsize=.22)
    big_tree((-9.5, 14, 0), 10, 5.5, (.020, .045, .018), 7, per=500, lsize=.28)
    for x, y in ((-3.6, 2.4), (-3.1, 1.9)):                  # water pots
        lathe([(0, 0), (.35, .02), (.62, .4), (.55, .8), (.28, 1.0), (.36, 1.15), (.33, 1.15), (.25, 1.0)], (x, y, 0), mat("clay", (.36, .13, .055), .75), 40).scale = (.8,)*3
    camera((0, -9.0, 2.5), (0, 6, 3.5), 34)


def banyan():
    """Satsang ground under a great tree with prayer threads and lamps, golden hour."""
    sky((.10, .24, .55), (1.2, .52, .15), 1.0, sun=(.25, 1, .22), glow=(1.5, .75, .22), clouds=.7, ccol=(1.5, .70, .40), cseed=6.6)
    sun((.45, .60, .42), 4.6, (1, .66, .36), 2)
    area((-5, -11, 7), (0, 0, 1), 6, 1100, (1, .86, .72))
    H = (1.1, .52, .18)
    h = lambda x, y: .12*(vnoise(x/3+5, y/3+5, 6)-.5)
    g = noise_mat("gr", (.075, .090, .022), (.22, .165, .070), 1.0, .95, .9, bscale=14, c3=(.15, .125, .045))
    ground(40, haze(g, H, 30, 130, .85), h, 260, center=(0, 22))
    big_tree((0, 7.4, .5), 12.5, 7.6, (.095, .18, .028), 12, per=2300, lsize=.17)
    st = noise_mat("st", (.36, .27, .19), (.52, .42, .31), 1.5, .85, .5)
    lathe([(4.2, 0), (4.2, .75), (4.05, .85), (0, .85)], (0, 7.4, 0), st, 64)
    lathe([(4.24, .30), (4.24, .44), (4.2, .44)], (0, 7.4, 0), mat("rd", (.55, .05, .015), .7), 64)
    red = mat("mauli", (.70, .03, .015), .8)
    for i in range(7):
        lathe([(.70, 0), (.735, .05), (.70, .10)], (0.10, 7.4, 2.1+i*.12), red, 40)
    rng = np.random.default_rng(5)
    for i in range(17):                                      # diyas around the platform
        a = np.pi+np.pi*(i+.5)/17
        diya((4.0*np.cos(a), 7.4+4.0*np.sin(a), .85), .15, 5)
    for i in range(16):                                      # aerial roots
        a, r = rng.uniform(0, 6.28), rng.uniform(1.8, 5.5)
        x, y = r*np.cos(a), 7.4+r*np.sin(a)
        cyl((x, y, rng.uniform(2.6, 4.5)), (x+.1, y, 8.5), .022, mat("root", (.14, .085, .05), .9), 8)
    for i, x in enumerate((-19, -13, 14, 20)):
        o, l = big_tree((x, 34+i*2, 0), 9, 5, (.06, .11, .02), 20+i, per=260, lsize=.34)
        for q in (o, l):
            haze(q.data.materials[0], H, 20, 75, .85)
    tufts(16000, (-9, 9, -7, 14), leaf_mat((.17, .19, .04), "tuft"), lambda x, y: (x**2+(y-7.4)**2 < 19) | (vnoise(x/2+3, y/2+3, 7) < .5), .20, 1, h)
    camera((0, -8.6, 2.6), (0, 8, 3.7), 32)


def diyas():
    """Sea of lamps on dark water steps: used for reflective, emotional lines."""
    sky((.006, .010, .035), (.055, .040, .085), 1.0, stars=True)
    water(60, 0, (0, 40), (.004, .010, .022), .35, 1.4, .10, n=4)
    st = noise_mat("ghat", (.12, .085, .065), (.22, .165, .125), 1.4, .7, .5)
    for i in range(4):
        box((0, -4.6+i*1.1, .62-i*.20), (18, 1.1, .30), st, .04)
    rng = np.random.default_rng(8)
    for i in range(4):
        for x in np.arange(-4.6, 4.7, .92):
            diya((x+rng.normal()*.07+.4*(i % 2), -4.6+i*1.1, .77-i*.20), .20, 5)
    pts = [(rng.uniform(-13, 13), rng.uniform(1.5, 38)) for _ in range(120)]
    base = diya((0, -200, 0), .22, 0)
    fl = bpy.data.objects[-1] if False else [o for o in bpy.data.objects if o.name.startswith("lathe")][-1]
    leaf = mat("leafcup", (.05, .10, .02), .6)
    for x, y in pts:
        for src, dz in ((base, .03), (fl, .03+.42*.22)):
            o = link(bpy.data.objects.new("d", src.data))
            o.location, o.scale = (x, y, dz), src.scale
    for i in range(14):
        point((rng.uniform(-9, 9), 3+i*2.1, .9), 28, (1, .45, .14), .3)
    H = (.040, .035, .080)
    mountain_range(75, 26, (.006, .010, .022), 31, H, 190, hs=30, he=240)
    area((0, -9, 6), (0, 0, 0), 5, 60, (.5, .6, 1))
    camera((0, -9.4, 3.3), (0, 9, 2.7), 34, dof=8.5, fstop=.9)


def stream_rocks(cx, wdt, n, y0, y1, zf, seed=9, small=(.18, .85), mid=.4):
    rk = noise_mat("rk", (.17, .155, .135), (.42, .39, .34), 1.6, .8, .8, bscale=6)
    base = [rock(i, rk) for i in range(5)]
    for b in base:
        b.location = (0, -300, 0)
    rng = np.random.default_rng(seed)
    pts, sc = [], []
    for i in range(n):
        y = rng.uniform(y0, y1)
        s_ = rng.choice((-1, 1))
        inn = rng.random() < mid*.35
        x = cx(y)+(rng.uniform(-wdt*.8, wdt*.8) if inn else s_*(wdt+abs(rng.normal())*1.0))
        q = rng.uniform(*small)*(.55 if inn else 1)
        pts.append((x, y, zf(y)+q*.12)), sc.append(q)
    scatter(base, pts, sc, seed, .5)


def kainchi():
    """The real place: hill stream full of boulders below the orange shrine on its retaining wall."""
    sky((.12, .32, .70), (.84, .80, .70), .95, sun=(-.6, .6, .5), glow=(.8, .6, .35), clouds=.8, cseed=11.)
    sun((-.55, -.35, .62), 3.9, (1, .84, .62), 1.5)
    area((6, -12, 9), (0, 0, 0), 8, 900, (.75, .84, 1))
    H = (.62, .68, .64)
    mountain_range(62, 48, (.024, .065, .024), 41, H, 190, base=-2, hs=30, he=240)
    mountain_range(33, 22, (.028, .080, .024), 43, H, 90, base=-1, hs=22, he=220)
    cx = lambda y: -.9+1.1*np.sin(y/6.0)
    zf = lambda y: .05*np.maximum(0, y-3)
    bed = lambda x, y: 1.5*smoothstep(1.9, 4.6, np.abs(x-cx(y)))+.30*(vnoise(x/1.7+5, y/1.7+5, 6)-.5)-.35+zf(y)
    ground(26, noise_mat("bank", (.05, .10, .02), (.15, .15, .05), .8, .95, .9, bscale=16, c3=(.17, .13, .08)), bed, 300, center=(0, 14))
    water(26, .10, (0, 14), (.055, .115, .085), .75, 2.6, .06, lambda x, y: zf(y))
    stream_rocks(cx, 1.9, 190, -7, 28, lambda y: .06+zf(y), 12, (.16, .75), .8)
    wall = noise_mat("rwall", (.36, .35, .33), (.52, .50, .46), 1.3, .9, .6, bscale=5)
    box((5.9, 15, 2.1), (5.2, 17, 4.6), wall, .05)
    box((3.35, 15, 4.55), (.22, 17, .30), mat("rail", (.70, .15, .03), .7), .03)
    temple((6.4, 17.5, 4.2), .62)
    lathe([(1.4, 0), (1.4, 1.6), (1.55, 1.7), (1.3, 1.8), (.9, 3.0), (.25, 4.0), (0, 4.6)], (10.4, 13.5, 4.3), mat("sh2", (.62, .06, .05), .6), 40, 12, .05)
    tufts(26000, (-9, 9, -7, 18), leaf_mat((.11, .21, .03), "tuft"), lambda x, y: np.abs(x-cx(y)) < 2.9, .28, 1, bed)
    rng = np.random.default_rng(3)
    c = np.c_[rng.uniform(2.6, 3.5, 40), rng.uniform(-1, 20, 40), rng.uniform(1.2, 2.6, 40)]
    leaf_cloud(c, rng.uniform(.4, .9, 40), leaf_mat((.055, .14, .025)), 420, .11, 4)
    big_tree((-6.6, 8, .8), 9.5, 5.0, (.055, .15, .025), 31, per=1100, lsize=.17)
    pines([(rng.uniform(-18, -6), rng.uniform(16, 34), 1.2) for _ in range(20)]+[(rng.uniform(11, 22), rng.uniform(12, 34), 3) for _ in range(16)], 8, (H, 20, 130, .85), scale=(.9, 1.8))
    pines([(rng.uniform(-30, 26), rng.uniform(36, 48), rng.uniform(2, 9)) for _ in range(110)], 18, (H, 24, 150, .8), scale=(.7, 1.3))
    camera((-.6, -9.0, 2.5), (1.0, 10, 3.6), 32)


def rapids():
    """Low, close view over clear rushing water and wet stones."""
    sky((.16, .38, .74), (.95, .84, .62), .95, sun=(.2, 1, .30), glow=(1.3, .85, .45), clouds=.7, cseed=4.)
    sun((.25, .80, .42), 4.6, (1, .78, .50), 1.5)
    area((-5, -10, 6), (0, 0, 0), 6, 520, (.75, .84, 1))
    H = (.86, .74, .54)
    mountain_range(60, 34, (.030, .070, .028), 51, H, 170, base=-3, hs=16, he=170)
    cx = lambda y: .8*np.sin(y/5.0)
    zf = lambda y: .07*np.maximum(0, y-2)
    bed = lambda x, y: 1.3*smoothstep(3.0, 6.0, np.abs(x-cx(y)))+.35*(vnoise(x/1.3+5, y/1.3+5, 6)-.5)-.30+zf(y)
    ground(24, noise_mat("bank", (.05, .09, .02), (.16, .15, .05), .8, .95, .9, bscale=16), bed, 300, center=(0, 14))
    water(24, .06, (0, 14), (.040, .110, .100), 1.0, 3.2, .05, lambda x, y: zf(y)+.05*(vnoise(x*1.2, y*1.2, 3)-.5), 260)
    stream_rocks(cx, 2.6, 230, -7.2, 24, lambda y: .03+zf(y), 21, (.14, .72), 1.6)
    tufts(16000, (-10, 10, -5, 18), leaf_mat((.12, .22, .03), "tuft"), lambda x, y: np.abs(x-cx(y)) < 4.2, .34, 1, bed)
    rng = np.random.default_rng(3)
    pines([(s_*rng.uniform(5.5, 16), rng.uniform(9, 34), 1.2) for s_ in (-1, 1) for _ in range(22)], 8, (H, 12, 90, .88), scale=(.9, 1.8))
    camera((.3, -9.2, 1.15), (0, 8, 1.75), 30, dof=6.5, fstop=1.1)


def ocean():
    """Open sea at sunrise from a beach. Swell and foam are animated in the compositor."""
    sky((.05, .16, .46), (1.25, .46, .14), 1.0, sun=(.05, 1, .085), glow=(1.9, .95, .30), clouds=.85, ccol=(1.5, .66, .42), cseed=7.7)
    sun((.05, 1, .14), 3.2, (1, .66, .36), 2)
    area((0, -14, 9), (0, 0, 0), 9, 900, (.70, .78, 1))
    shore = lambda x: -2.4+.55*np.sin(x*.5)+.3*np.sin(x*1.3+1)
    sand = noise_mat("sand", (.36, .235, .135), (.50, .345, .21), 1.6, .75, .35, bscale=26)
    ground(16, sand, lambda x, y: -.085*(y-shore(x))+.03*(vnoise(x*2, y*2, 5)-.5), 220, center=(0, 0))
    swell = lambda x, y: (.20*np.sin(y*.62+.9*np.sin(x*.10)+.5*np.sin(x*.27))+.10*np.sin(y*1.35+x*.22+1.)+.05*np.sin(y*2.6-x*.5))*smoothstep(-2.5, 4, y)*smoothstep(90, 20, y)
    water(46, 0, (0, 43), (.008, .075, .090), .55, 1.6, .06, swell, 520)
    water(1500, -.02, (0, 1585), (.008, .060, .085), .8, .5, .10, n=4)
    rk = noise_mat("rk", (.045, .040, .038), (.12, .105, .095), 1.6, .6, .8, bscale=6)
    for i, (x, y, q) in enumerate(((-5.2, 3.0, 1.7), (-6.4, 5.4, 2.4), (5.6, 1.6, 1.2), (-4.2, 1.2, .8))):
        o = rock(i, rk)
        o.location, o.scale = (x, y, .1), (q,)*3
    camera((0, -9.5, 2.3), (0, 14, 2.75), 32)


def pond():
    """Still lotus pond with ghat steps and a small shrine reflected in it."""
    sky((.14, .30, .62), (1.05, .74, .52), .95, sun=(-.4, 1, .28), glow=(1.2, .75, .45), clouds=.75, ccol=(1.2, .90, .78), cseed=9.)
    sun((-.5, .30, .60), 3.6, (1, .78, .54), 2)
    area((5, -12, 8), (0, 0, 0), 8, 800, (.80, .86, 1))
    H = (.90, .72, .56)
    mountain_range(80, 24, (.030, .062, .036), 71, H, 190, base=-3, hs=20, he=200)
    ground(40, noise_mat("gr", (.045, .095, .02), (.14, .16, .04), .9, .95, .9, bscale=14), lambda x, y: -.6+1.0*smoothstep(8.5, 10.5, np.sqrt((x/1.25)**2+(y-5)**2))+.1*vnoise(x/2, y/2, 3), 300, center=(0, 14))
    water(18, 0, (0, 5), (.010, .040, .034), .10, 1.6, .03)
    st = noise_mat("st", (.36, .27, .19), (.52, .42, .31), 1.5, .85, .5)
    for i in range(5):
        box((0, 13.4+i*.65, .10+i*.28), (8.6, .75, .32), st, .04)
    temple((0, 21, 1.35), .62)
    rng = np.random.default_rng(6)
    pads, k = [], 0
    while len(pads) < 150 and k < 4000:
        k += 1
        x, y = rng.uniform(-9, 9), rng.uniform(-6, 12)
        q = rng.uniform(.28, .62)
        if abs(x) < 1.3+.12*(y+6) and rng.random() < .93 or np.hypot(x/1.25, y-5) > 8.6 or y < -4.5 and abs(x) < 3.2:
            continue
        if all((x-a)**2+(y-b)**2 > ((q+c)*.86)**2 for a, b, _, c in pads):
            pads.append((x, y, .02, q))
    lily_pads(pads, noise_mat("pad", (.030, .10, .025), (.075, .19, .045), 3, .35, .2))
    for i, (x, y, _, q) in enumerate(pads):
        if i % 4 == 0:
            lotus((x+.1, y, .06), rng.uniform(.26, .42), (.80, .20, .38) if i % 8 else (.86, .70, .70))
    big_tree((-9.6, 13, .4), 10, 5.4, (.055, .14, .025), 33, per=1100, lsize=.17)
    big_tree((9.8, 15, .4), 9.4, 5.2, (.060, .15, .025), 35, per=1000, lsize=.17)
    tufts(12000, (-14, 14, 11, 20), leaf_mat((.10, .20, .03), "tuft"), lambda x, y: np.abs(x) < 4.6, .5, 1, lambda x, y: 0*x+.4)
    camera((0, -9.3, 2.35), (0, 12, 2.5), 32)


def ghat():
    """Broad Ganga ghat at dusk with boats and floating lamps."""
    sky((.035, .055, .19), (.95, .36, .18), 1.0, sun=(-.3, 1, .06), glow=(1.3, .55, .25), clouds=.8, ccol=(.95, .36, .30), cseed=13.)
    sun((-.3, 1, .22), 1.6, (1, .55, .32), 3)
    area((0, -13, 8), (0, 0, 0), 8, 420, (.62, .70, 1))
    water(90, 0, (0, 84), (.010, .030, .050), .5, 1.1, .06)
    st = noise_mat("ghat", (.26, .17, .12), (.42, .30, .22), 1.4, .75, .5)
    for i in range(6):
        box((0, -7.2+i*.95, 1.05-i*.21), (26, .98, .30), st, .04)
    H = (.75, .30, .22)
    mountain_range(210, 30, (.012, .014, .030), 81, H, 420, base=-6, hs=60, he=600, amount=.85)
    rng = np.random.default_rng(4)
    bl = noise_mat("bld", (.20, .11, .07), (.36, .22, .14), .6, .9, .3)
    gl = emit("win", (1, .48, .14), 5)
    for i in range(13):                                    # far bank: temples and houses
        x, w_, h_ = -46+i*7.6+rng.uniform(-1.5, 1.5), rng.uniform(4, 7), rng.uniform(3, 7)
        box((x, 66, h_/2), (w_, 4, h_), haze(noise_mat("bd%d" % i, (.16, .085, .055), (.28, .17, .11), .6, .9, .3), H, 20, 150, .75), .05)
        for k in range(4):
            box((x-w_*.3+k*w_*.2, 63.9, h_*.55), (.35, .1, .7), gl, 0)
        if i % 3 == 1:
            temple((x+3.5, 62, 0), .62)
    boat((-2.9, 4.6, .16), 1.15, .35), boat((3.9, 9.5, .16), 1.25, -.5), boat((-6.5, 16, .16), 1.3, .1)
    lantern((-3.3, 4.6, .3), .3, 25)
    for i in range(3):
        for x in np.arange(-4.4, 4.5, 1.05):
            if rng.random() < .75:
                diya((x+rng.normal()*.15, -5.4+i*1.0, .87-i*.21), .19, 5)
    leaf = mat("leafcup", (.05, .10, .02), .6)
    base = diya((0, -300, 0), .22, 0)
    fl = [o for o in bpy.data.objects if o.name.startswith("lathe")][-1]
    for _ in range(80):
        x, y = rng.uniform(-14, 14), rng.uniform(-.5, 34)
        for src, dz in ((base, .03), (fl, .03+.42*.22)):
            o = link(bpy.data.objects.new("d", src.data))
            o.location, o.scale = (x, y, dz), src.scale
    for i in range(9):
        point((rng.uniform(-8, 8), 2+i*2.6, .9), 30, (1, .46, .15), .3)
    camera((0, -11.2, 3.2), (0, 12, 2.6), 33)


def waterfall():
    """Forest waterfall dropping into a pool."""
    sky((.20, .42, .74), (.80, .84, .76), .9, sun=(.4, 1, .7), glow=(.8, .75, .5), clouds=.5, cseed=1.)
    sun((.35, -.25, .85), 3.4, (1, .90, .70), 1.5)
    area((-6, -11, 9), (0, 4, 3), 8, 1100, (.80, .90, 1))
    H = (.62, .74, .68)
    cliff = noise_mat("cliff", (.055, .060, .045), (.20, .19, .15), .9, .8, 1.0, bscale=4, c3=(.05, .10, .035))
    n = 240
    X, Z = np.meshgrid(np.linspace(-17, 17, n), np.linspace(-1, 17, n), indexing="ij")
    gap = np.exp(-((X-.3*np.sin(Z*.8))/1.25)**2)
    Y = 11+.05*X**2*-1*(np.abs(X) > 3)+1.6*gap-2.6*(vnoise(X/2.6+3, Z/3.4+1, 3, 6, .55)-.5)-1.5*(np.floor(Z*.45+.5*vnoise(X/3, Z/9, 4))%2)*.35-.02*(17-Z)*2
    v = np.stack([X, Y, Z], -1).reshape(-1, 3)
    i = np.arange((n-1)*n).reshape(n-1, n)[:, :-1].ravel()
    make_mesh("cliff", v, np.c_[i, i+n, i+n+1, i+1], cliff)
    fall = mat("fall", (.75, .85, .88), .25, Transmission_Weight=.15)
    add_bump(fall, 5, .6, 6, .1)
    X2, Z2 = np.meshgrid(np.linspace(-1.05, 1.05, 60), np.linspace(-.1, 14.5, 140), indexing="ij")
    XX = X2*(1.05+.12*np.sin(Z2*1.7)+.75*np.clip((5-Z2)/5, 0, 1))+.07*np.sin(Z2*1.1)+.05*np.sin(Z2*2.7)
    YY = 9.9+.55*np.sin(Z2*.25)-.30*np.cos(X2*1.4)-.05*np.sin(X2*31+np.sin(Z2)*2)-.05*np.sin(X2*17-Z2*.6)+.06*(Z2-7)
    v = np.stack([XX, YY, Z2], -1).reshape(-1, 3)
    i = np.arange(59*140).reshape(59, 140)[:, :-1].ravel()
    make_mesh("WATERFALL", v, np.c_[i, i+140, i+141, i+1], fall)
    cx = lambda y: .2*np.sin(y/3)
    bed = lambda x, y: 1.5*smoothstep(3.4, 6.2, np.abs(x-cx(y)))+.3*(vnoise(x/1.6, y/1.6, 6)-.5)-.4
    ground(17, noise_mat("bank", (.035, .075, .018), (.11, .12, .04), .8, .95, .9, bscale=16), bed, 260, center=(0, 4))
    water(16, .06, (0, 3), (.030, .125, .115), .7, 2.4, .05)
    stream_rocks(cx, 3.2, 170, -7, 9.5, lambda y: .05, 31, (.2, 1.0), 1.1)
    tufts(22000, (-11, 11, -7, 9), leaf_mat((.075, .18, .03), "tuft"), lambda x, y: np.abs(x-cx(y)) < 4.4, .38, 1, bed)
    rng = np.random.default_rng(8)
    c = np.c_[rng.choice((-1, 1), 60)*rng.uniform(3.4, 12, 60), rng.uniform(7.0, 9.4, 60), rng.uniform(1, 13, 60)]
    leaf_cloud(c, rng.uniform(.5, 1.3, 60), leaf_mat((.045, .13, .025)), 620, .13, 5)
    camera((0, -9.4, 2.5), (0, 8, 5.0), 30)


def veranda():
    """Ashram veranda from the old photographs: lime-washed wall, blue-green door, red pillars, morning sun."""
    sky((.20, .42, .78), (.98, .86, .66), 1.0, sun=(-.8, -.3, .5))
    sun((-.62, -.55, .50), 4.2, (1, .80, .55), 1.5)
    area((3, -8, 5), (0, 3, 2), 6, 260, (.80, .88, 1))
    lime = noise_mat("lime", (.62, .56, .46), (.80, .75, .66), .7, .92, .30, bscale=8)
    fl = noise_mat("flr", (.30, .15, .10), (.40, .22, .15), 1.0, .5, .15)
    ground(10, fl, n=4)
    box((0, 4.6, 5), (18, .3, 12), lime, 0)
    box((0, 4.42, .55), (18, .06, 1.1), mat("dado", (.42, .075, .04), .8), 0)
    dr = noise_mat("door", (.050, .155, .150), (.095, .235, .215), 2.0, .65, .4, bscale=9)
    fr = noise_mat("frame", (.10, .05, .025), (.19, .10, .05), 3, .7, .4)
    for x in (-.52, .52):
        box((x, 4.40, 2.0), (.98, .08, 3.9), dr, .02)
        for z in (.85, 2.0, 3.15):
            box((x, 4.34, z), (.66, .05, .82), dr, .05)
    for x in (-1.12, 1.12):
        box((x, 4.38, 2.05), (.18, .18, 4.1), fr, .02)
    box((0, 4.38, 4.1), (2.45, .18, .2), fr, .02)
    for wx in (-4.0, 4.0):                                  # barred windows
        box((wx, 4.42, 2.7), (1.7, .06, 1.9), mat("dk", (.02, .018, .02), .8), 0)
        for q in np.linspace(-.68, .68, 6):
            cyl((wx+q, 4.36, 1.75), (wx+q, 4.36, 3.65), .025, mat("bar", (.05, .10, .10), .5), 8)
        for z in (1.72, 3.68):
            box((wx, 4.36, z), (1.95, .16, .14), fr, .02)
        for q in (-.92, .92):
            box((wx+q, 4.36, 2.7), (.14, .16, 2.1), fr, .02)
    red = noise_mat("pil", (.34, .055, .030), (.46, .085, .045), 1.4, .6, .2)
    for x in (-3.0, 3.0):
        lathe([(.50, 0), (.50, .3), (.38, .42), (.33, .6), (.30, 4.6), (.36, 4.75), (.52, 4.95), (.52, 5.2)], (x, 1.2, 0), red, 36)
    box((0, 1.2, 5.45), (18, .7, .5), lime, .04)
    m1, m2 = mat("mg1", (.95, .27, .005), .8), mat("mg2", (.95, .52, .01), .8)
    pts = [(-3+6*q, 1.0, 5.15-.55*(1-(2*q-1)**2)) for q in np.linspace(0, 1, 64)]+[(x, .82, 5.1-.15*k) for x in (-3.0, 3.0) for k in range(9)]
    beads(pts[::2], .085, m1), beads(pts[1::2], .085, m2)
    pot = mat("clay", (.36, .13, .055), .75)
    for x in (-2.35, 2.35):                                 # tulsi pots
        lathe([(.30, 0), (.42, .5), (.46, .55), (.40, .55), (.36, .48), (0, .46)], (x, 3.7, 0), pot, 32)
        leaf_cloud([(x, 3.7, .95), (x+.12, 3.7, 1.25), (x-.12, 3.6, 1.15)], [.34, .24, .26], leaf_mat((.055, .16, .035)), 700, .055, 4)
    camera((0, -7.8, 2.75), (0, 3, 2.65), 33)


def gate():
    """Stone gateway of the dham with the orange shrine and pine hills behind."""
    sky((.13, .34, .72), (.88, .80, .66), .95, sun=(-.7, .5, .5), glow=(.8, .55, .3), clouds=.85, cseed=15.)
    sun((-.60, -.50, .58), 4.2, (1, .82, .58), 1.5)
    H = (.62, .66, .64)
    mountain_range(70, 44, (.022, .062, .026), 91, H, 190, base=-2, hs=30, he=250)
    mountain_range(38, 20, (.024, .074, .024), 93, H, 90, base=-1, hs=22, he=230)
    pv = noise_mat("pave", (.33, .28, .235), (.46, .40, .34), 1.2, .8, .4, bscale=7)
    ground(40, pv, lambda x, y: 0*x, 8, center=(0, 14))
    stone_gate((0, 4.5, 0), 1.0)
    wl = noise_mat("wl", (.55, .52, .47), (.70, .66, .60), 1.2, .9, .4)
    for s_ in (-1, 1):
        box((s_*8.2, 4.7, 1.6), (9.4, .5, 3.2), wl, .05)
    temple((0, 19, 0), .92)
    temple((-7.5, 23, 0), .6), temple((7.5, 23, 0), .6)
    gold = mat("gold", (.85, .50, .12), .22, Metallic=1.0)
    for i, x in enumerate((-1.5, -.9, -.3, .3, .9, 1.5)):       # temple bells under the lintel
        cyl((x, 4.5, 4.45), (x, 4.5, 4.0), .012, gold, 6)
        lathe([(0, .30), (.06, .29), (.10, .2), (.13, .06), (.17, 0), (.15, 0), (0, .05)], (x, 4.5, 3.7), gold, 24)
    rng = np.random.default_rng(2)
    pines([(s_*rng.uniform(8, 22), rng.uniform(12, 38), .2) for s_ in (-1, 1) for _ in range(26)], 5, (H, 25, 160, .85), scale=(1.1, 2.1))
    c = np.c_[rng.choice((-1, 1), 44)*rng.uniform(3.9, 8, 44), rng.uniform(3.2, 4.1, 44), rng.uniform(.3, .8, 44)]
    leaf_cloud(c, np.full(44, .40), leaf_mat((.05, .13, .02)), 300, .08, 3)
    beads(c[rng.integers(0, 44, 160)]+rng.normal(size=(160, 3))*[.3, .25, .15]+[0, -.25, .15], .06, mat("mg", (.95, .32, .005), .8))
    camera((0, -9.2, 2.3), (0, 12, 4.2), 32)


def warfront():
    """Burma front at night: jungle silhouettes, sandbags, distant flashes (added in the compositor)."""
    sky((.012, .018, .040), (.20, .085, .045), 1.0, stars=True, sun=(.3, 1, .02), glow=(.55, .20, .07), clouds=.7, ccol=(.12, .07, .06), cseed=17.)
    sun((-.5, .3, .6), .45, (.55, .68, 1), 1)
    area((-6, -9, 8), (0, 2, 1), 6, 130, (.45, .58, 1))
    area((4, 16, 3), (0, 0, 1), 5, 700, (1, .42, .14))
    h = lambda x, y: .5*(vnoise(x/2.4+5, y/2.4+5, 6)-.5)-.7*np.exp(-((y+1.2)/1.1)**2)
    ground(34, noise_mat("mudw", (.050, .036, .026), (.11, .080, .055), 1.1, .85, .9, bscale=9), h, 260, center=(0, 18))
    H = (.17, .075, .045)
    mountain_range(70, 20, (.006, .010, .009), 101, H, 190, base=-2, hs=20, he=220)
    bag = noise_mat("bag", (.15, .115, .075), (.24, .19, .125), 3, .95, .7, bscale=30)
    g = Grid((-.75, -.45, -.3), (.75, .45, .3), .05)
    v, f = g.mesh(g.ellipsoid((0, 0, 0), (.58, .31, .19))+.02*np.sin(9*g.x))
    base = make_mesh("bagm", v, f, bag)
    base.location = (0, -300, 0)
    rng = np.random.default_rng(2)
    for lay in range(4):
        for k in range(17):
            o = link(bpy.data.objects.new("b", base.data))
            o.location = (-8.4+k*1.04+(.5 if lay % 2 else 0)+rng.normal()*.05, .3+rng.normal()*.05, .10+lay*.31)
            o.rotation_euler = (0, rng.normal()*.05, rng.normal()*.09)
    wd = noise_mat("wdw", (.030, .020, .013), (.065, .042, .027), 3, .9, .5)
    for x in np.arange(-9, 10, 2.6):                         # wire and stakes
        cyl((x, 5.2, -.2), (x+rng.normal()*.2, 5.2, 1.7), .06, wd, 8)
    for z in (.6, 1.05, 1.5):
        for x in np.arange(-9, 9, .32):
            cyl((x, 5.2+.05*np.sin(x*7), z+.05*np.sin(x*3)), (x+.33, 5.2+.05*np.sin(x*7+2), z+.05*np.sin(x*3+1)), .010, wd, 5)
    for i, x in enumerate((-9, -5.5, 6.2, 10)):
        cyl((x, 11+i, 0), (x+.6, 11+i, 6+i*.5), .22, wd, 12, .12)
        c = [(x+.6+np.cos(a)*1.3, 11+i+np.sin(a)*1.3, 6.2+i*.5) for a in np.linspace(0, 6.28, 9)[:-1]]
        leaf_cloud(c, [.8]*8, leaf_mat((.010, .020, .008)), 420, .28, i)
    camera((0, -8.8, 2.2), (0, 8, 2.6), 32)


def village():
    """Village lane by day: mud houses, well, cow-dust light."""
    sky((.12, .32, .74), (1.0, .78, .50), 1.0, sun=(.6, .8, .35), glow=(.9, .6, .3), clouds=.8, ccol=(1.1, .96, .84), cseed=19.)
    sun((-.55, -.45, .55), 4.2, (1, .82, .56), 1.5)
    H = (.88, .74, .54)
    h = lambda x, y: .10*(vnoise(x/3+5, y/3+5, 6)-.5)
    ground(60, haze(noise_mat("dry", (.24, .15, .08), (.38, .26, .14), 1.1, .95, .8, bscale=12), H, 30, 170, .85), h, 260, center=(0, 40))
    mud, th = noise_mat("mud", (.42, .25, .13), (.54, .35, .20), 1.5, .95, .45), noise_mat("thatch", (.30, .19, .075), (.48, .34, .15), 5, .95, 1.0, bscale=20)
    white = mat("alp", (.82, .76, .66), .9)
    for x, y, s_, rz in ((-5.4, 6.5, 1.0, .35), (5.6, 8.0, 1.05, -.35), (-6.4, 15, 1.1, .2), (6.8, 17, 1.0, -.2), (-1.5, 24, .9, 0)):
        box((x, y, 1.3*s_), (4.2*s_, 3.4*s_, 2.6*s_), mud, .12, rz)
        c = lathe([(3.5*s_, 2.35*s_), (3.35*s_, 2.55*s_), (.2, 4.4*s_), (0, 4.4*s_)], (x, y, 0), th, 4)
        c.rotation_euler.z = np.pi/4+rz
        n_ = np.array([np.sin(rz), -np.cos(rz)])*1.73*s_
        box((x+n_[0], y+n_[1], .95*s_), (.9*s_, .1, 1.8*s_), mat("door", (.055, .13, .14), .7), .02, rz)
        for q in np.arange(-1.8, 1.81, .30):
            if abs(q) > .6:
                p_ = np.array([np.cos(rz), np.sin(rz)])*q*s_+n_*1.004
                make_mesh("tri", [(x+p_[0]-.11, y+p_[1]-.03, .42), (x+p_[0]+.11, y+p_[1]-.03, .42), (x+p_[0], y+p_[1]-.03, .70)], [(0, 1, 2)], white)
    st = noise_mat("st", (.34, .27, .20), (.50, .41, .32), 1.5, .85, .6)
    lathe([(1.0, 0), (1.0, .85), (1.08, .9), (1.08, 1.0), (.78, 1.0), (.78, .3), (0, .3)], (3.0, 3.6, 0), st, 40)
    wd = noise_mat("wd", (.09, .045, .02), (.17, .09, .045), 3, .7, .4)
    for q in (-1.0, 1.0):
        cyl((3+q, 3.6, 0), (3+q, 3.6, 2.6), .08, wd, 10)
    cyl((1.9, 3.6, 2.5), (4.1, 3.6, 2.5), .08, wd, 10)
    lathe([(0, 0), (.30, .02), (.42, .35), (.36, .55), (.22, .66), (.28, .74)], (1.55, 2.6, 0), mat("clay", (.40, .15, .06), .75), 32)
    big_tree((-10.5, 11, 0), 10, 5.4, (.07, .17, .028), 37, per=1000, lsize=.17)
    big_tree((11, 24, 0), 10, 5.4, (.06, .15, .028), 39, per=600, lsize=.22)
    tufts(9000, (-10, 10, -7, 12), leaf_mat((.20, .20, .05), "tuft"), lambda x, y: (np.abs(x) < 3.6) | (vnoise(x/2+3, y/2+3, 7) < .5), .18, 1, h)
    camera((0, -9.4, 2.6), (0, 12, 3.2), 33)


SCENES = dict(ashram=ashram, himalaya=himalaya, temple=temple_scene, railway=railway, kitchen=kitchen,
              river=river, hut=hut, banyan=banyan, diyas=diyas,
              kainchi=kainchi, rapids=rapids, ocean=ocean, pond=pond, ghat=ghat, waterfall=waterfall, veranda=veranda,
              gate=gate, warfront=warfront, village=village)


# ------------------------------------------------------------------ cut-out sprites
def lights_neutral():
    stage.world((.55, .62, .80), .40)
    area((-7, -10, 9), (0, 0, 2), 4, 1700, (1, .86, .70))
    area((8, -6, 4), (0, 0, 2), 6, 420, (.72, .82, 1))
    area((5, 8, 8), (0, 0, 2), 3, 1500, (1, .74, .45))


def sp_ticket():
    lights_neutral()
    person((.030, .040, .095), "man", seated=False, legs=True, cap=(.025, .030, .07)).rotation_euler.z = .5
    camera((0, -22, 3.6), (0, 0, 2.95), 72)


def sp_couple():
    lights_neutral()
    a = person((.68, .63, .53), "elder", namaste=True, turban=(.70, .16, .02), shawl=(.20, .10, .05))
    a.location, a.rotation_euler.z = (-1.30, 0, 0), .42
    b = person((.42, .030, .045), "oldwoman", namaste=True, pallu=True)
    b.location, b.rotation_euler.z = (1.35, .1, 0), .25
    camera((0, -20, 3.2), (0, 0, 1.75), 100)


def sp_villagers():
    lights_neutral()
    for x, y, robe, look, tb, pl, sh, rz in ((-3.0, .2, (.66, .60, .48), "elder", (.72, .26, .02), False, (.25, .12, .06), .5), (-.95, .9, (.05, .20, .12), "woman", None, True, None, .3),
                                             (1.05, 0, (.70, .66, .58), "man", (.50, .03, .03), False, None, .1), (3.0, .7, (.60, .20, .02), "woman", None, True, None, -.1)):
        p = person(robe, look, turban=tb, seated=False, namaste=True, pallu=pl, shawl=sh)
        p.location, p.rotation_euler.z = (x, y, 0), rz
    camera((0, -24, 3.6), (0, 0, 2.9), 66)


def sp_cook():
    lights_neutral()
    p = person((.70, .66, .57), "youth", seated=False, turban=(.74, .69, .60), shawl=(.55, .08, .03))
    p.rotation_euler.z = -.4
    camera((0, -22, 3.6), (0, 0, 2.95), 72)


def sp_foreigner():
    lights_neutral()
    p = person((.74, .70, .62), "western", namaste=True, shawl=(.45, .20, .06))
    p.rotation_euler.z = -.45
    camera((0, -20, 3.2), (0, 0, 1.8), 108)


def sp_soldier():
    lights_neutral()
    p = person((.085, .092, .040), "youth", seated=False, legs=True, cap=(.080, .086, .038), namaste=True)
    p.rotation_euler.z = -.35
    camera((0, -22, 3.6), (0, 0, 2.95), 72)


def sp_devotees():
    """Backs of seated devotees: foreground layer that puts the viewer in the satsang."""
    stage.world((.40, .45, .62), .35)
    area((-6, 9, 7), (0, 0, 1), 4, 1700, (1, .76, .46))
    area((6, 8, 6), (0, 0, 1), 4, 900, (1, .80, .55))
    area((0, -10, 8), (0, 0, 1), 6, 420, (.8, .86, 1))
    for x, y, robe, look, tb, pl in ((-4.0, 0, (.50, .045, .03), "woman", None, True), (-1.75, -.5, (.72, .66, .54), "man", (.72, .28, .02), False),
                                     (1.75, -.4, (.60, .30, .03), "woman", None, True), (4.0, .1, (.66, .63, .57), "youth", None, False)):
        p = person(robe, look, turban=tb, pallu=pl)
        p.location, p.rotation_euler.z = (x, y, 0), np.pi+.10*x/4
    camera((0, -17, 3.4), (0, 0, 1.85), 62)


def sp_train():
    lights_neutral()
    sun((-.4, -.7, .55), 2.4, (1, .86, .66), 1.5)
    train(3, 0, 0, 0)
    camera((9.6, -70, 5.5), (9.6, 0, 2.05), 1)
    c = bpy.context.scene.camera.data
    c.type, c.ortho_scale, c.sensor_fit = "ORTHO", 33.5, "HORIZONTAL"


SPRITES = dict(ticket=(sp_ticket, 560, 1000), couple=(sp_couple, 1000, 760), villagers=(sp_villagers, 1200, 960), cook=(sp_cook, 560, 1000),
               foreigner=(sp_foreigner, 760, 800), soldier=(sp_soldier, 560, 1000), devotees=(sp_devotees, 1400, 800), train=(sp_train, 3000, 560))


def water_mask(path):
    """White where animated water is visible: R = flat water, G = falling water."""
    s = bpy.context.scene
    if not any(o.name.startswith("WATER") for o in s.objects):
        return
    M = {}
    for k, c in (("n", (0, 0, 0)), ("w", (1, 0, 0)), ("f", (0, 1, 0))):
        m = bpy.data.materials.new("mask"+k)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        e, o = nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeOutputMaterial")
        e.inputs[0].default_value = (*c, 1)
        nt.links.new(e.outputs[0], o.inputs[0])
        M[k] = m
    bpy.context.view_layer.material_override = None
    for ob in s.objects:
        if ob.type == "MESH":
            m = M["f" if ob.name.startswith("WATERFALL") else "w" if ob.name.startswith("WATER") else "n"]
            ob.data.materials.clear()
            ob.data.materials.append(m)
    s.render.resolution_percentage = 50
    stage.render(path+".png")
    s.render.resolution_percentage = 100
    Image.open(path+".png").convert("RGB").save(path)
    os.remove(path+".png")


def autofit(W, H, fill=.95):
    """Zoom and shift the lens so the sprite fills its canvas."""
    from bpy_extras.object_utils import world_to_camera_view
    s, cam = bpy.context.scene, bpy.context.scene.camera
    for _ in range(3):
        bpy.context.view_layer.update()
        q = []
        for o in s.objects:
            if o.type == "MESH" and o.data.vertices:
                q += [world_to_camera_view(s, cam, o.matrix_world @ v.co)[:2] for v in list(o.data.vertices)[::25]]
        q = np.array(q)
        lo, hi = q.min(0), q.max(0)
        d, a = cam.data, W/H
        d.shift_x += ((lo+hi)[0]/2-.5)*(a if a < 1 else 1)*(1 if a < 1 else a)
        d.shift_y += ((lo+hi)[1]/2-.5)
        d.lens *= fill/max(hi-lo)


def depth_pass(path):
    """8-bit normalised inverse depth, used by the compositor for parallax."""
    s = bpy.context.scene
    vl = bpy.context.view_layer
    m = bpy.data.materials.new("depth")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    c, d, e, o = (nt.nodes.new(k) for k in ("ShaderNodeCameraData", "ShaderNodeMath", "ShaderNodeEmission", "ShaderNodeOutputMaterial"))
    d.operation, d.inputs[0].default_value = "DIVIDE", 5.0          # 1.0 at 5 m, ->0 at infinity
    nt.links.new(c.outputs["View Z Depth"], d.inputs[1])
    nt.links.new(d.outputs[0], e.inputs[0])
    nt.links.new(e.outputs[0], o.inputs[0])
    vl.material_override = m
    s.world.node_tree.nodes.clear()
    s.cycles.samples, s.cycles.use_denoising = 6, False
    s.view_settings.view_transform = "Raw"
    s.view_settings.look = "None"
    cam = s.camera.data
    cam.dof.use_dof = False
    s.render.resolution_percentage = 50
    stage.render(path+".png")
    s.render.resolution_percentage = 100
    Image.open(path+".png").convert("L").save(path)
    os.remove(path+".png")


if __name__ == "__main__":
    args = sys.argv[1:]
    prev = None
    if "--preview" in args:
        i = args.index("--preview")
        prev = args[i+1]
        args = args[:i]
    names = list(SCENES)+list(SPRITES) if args == ["all"] else args
    for n in names:
        t = time.time()
        if n in SCENES:
            W, H = (360, 640) if prev else (1188, 2112)
            stage.reset(W, H, 14 if prev else 24, bounces=4)
            SCENES[n]()
            tag = f"bg_{n}"
        else:
            fn, W, H = SPRITES[n]
            if prev:
                W, H = W//2, H//2
            stage.reset(W, H, 14 if prev else 32, transparent=True)
            fn()
            tag = f"sp_{n}"
        d = prev or os.path.join(ASSETS, "scenes" if n in SCENES else "sprites")
        os.makedirs(d, exist_ok=True)
        tmp = os.path.join(d, f"_{tag}_{os.getpid()}.png")
        if n in SPRITES and n != "train":
            autofit(W, H)
        t1 = time.time()
        stage.render(tmp)
        im = Image.open(tmp)
        if n in SCENES:
            im.convert("RGB").save(f"{d}/{n}.jpg", quality=93)
            if not prev:
                depth_pass(f"{d}/{n}_depth.png")
                water_mask(f"{d}/{n}_water.png")
        else:
            im.save(f"{d}/{n}.webp", quality=92, method=6)
        os.remove(tmp)
        print(f"DONE {n}: build {t1-t:.0f}s render {time.time()-t1:.0f}s", flush=True)
