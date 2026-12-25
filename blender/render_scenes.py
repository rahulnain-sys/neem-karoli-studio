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


def mountain_range(y, h, color, seed, hz, width=260, snow=None, base=-2, amount=.9, hs=60, he=420):
    m = noise_mat("mt%d" % seed, color, tuple(c*1.7 for c in color), .16, .95, .8, bscale=1.2)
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
    n1, n2 = 420, 90
    X, V = np.meshgrid(np.linspace(-width, width, n1), np.linspace(0, 1, n2), indexing="ij")
    r = 1-np.abs(2*vnoise(X/62+seed*3.1, V*2.3+seed, seed, 6, .52)-1)
    Z = base+h*np.sin(np.pi*np.clip(V, 0, 1))**.8*(r**2.1*1.25+.12)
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
    sky((.045, .15, .52), (1.25, .36, .07), 1.0, sun=(-.10, 1, .17), glow=(1.6, .75, .18))
    sun((-.45, .55, .30), 3.4, (1, .62, .34), 3)
    area((3, -12, 9), (0, 0, 0), 8, 1500, (.62, .74, 1))
    H = (1.0, .40, .14)
    mountain_range(330, 118, (.12, .13, .19), 3, (1.0, .42, .22), 420, snow=34, hs=200, he=1100, amount=.55)
    mountain_range(170, 48, (.045, .065, .10), 5, H, 300, hs=90, he=420, amount=.75)
    mountain_range(85, 20, (.025, .055, .060), 8, H, 200, base=-9, hs=30, he=320, amount=.7)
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
    sky((.13, .32, .68), (.80, .72, .60), .95, sun=(-.7, .5, .45), glow=(.8, .55, .3))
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
    sky((.09, .30, .78), (.98, .74, .44), 1.0, sun=(.6, .8, .35), glow=(.8, .55, .3))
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
    sky((.18, .40, .72), (.86, .82, .70), .9, sun=(.5, .8, .4), glow=(.7, .55, .35))
    sun((.55, .35, .60), 3.6, (1, .84, .62), 1.5)
    area((-6, -12, 9), (0, 0, 0), 8, 1300, (.75, .84, 1))
    H = (.66, .70, .66)
    mountain_range(75, 50, (.020, .058, .028), 21, H, 190, hs=30, he=240)
    mountain_range(36, 20, (.022, .072, .024), 23, H, 90, hs=20, he=210)
    cx = lambda y: 1.2*np.sin(y/7.0)
    bed = lambda x, y: 1.35*smoothstep(2.1, 4.6, np.abs(x-cx(y)))+.30*(vnoise(x/1.7+5, y/1.7+5, 6)-.5)-.35+.04*np.maximum(0, y-6)
    g = noise_mat("bank", (.045, .085, .018), (.14, .14, .045), .8, .95, .9, bscale=16, c3=(.17, .12, .07))
    ground(26, g, bed, 320, center=(0, 14))
    w = mat("water", (.030, .115, .115), .05)
    w.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = .9
    add_bump(w, 2.0, .55, 6, .10)
    ground(26, w, lambda x, y: .04*np.maximum(0, y-6), 60, z=.10, center=(0, 14))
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
    sky((.10, .24, .55), (1.2, .52, .15), 1.0, sun=(.25, 1, .22), glow=(1.5, .75, .22))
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
    w = mat("water", (.004, .010, .022), .10)
    w.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = .9
    add_bump(w, 1.4, .35, 4, .10)
    ground(60, w, n=4, center=(0, 40))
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


SCENES = dict(ashram=ashram, himalaya=himalaya, temple=temple_scene, railway=railway, kitchen=kitchen,
              river=river, hut=hut, banyan=banyan, diyas=diyas)


# ------------------------------------------------------------------ cut-out sprites
def lights_neutral():
    stage.world((.55, .62, .80), .40)
    area((-7, -10, 9), (0, 0, 2), 4, 1700, (1, .86, .70))
    area((8, -6, 4), (0, 0, 2), 6, 420, (.72, .82, 1))
    area((5, 8, 8), (0, 0, 2), 3, 1500, (1, .74, .45))


def sp_ticket():
    lights_neutral()
    person((.035, .045, .10), kind="man", seated=False, legs=True, cap=(.03, .035, .08), skin=(.36, .19, .10)).rotation_euler.z = .5
    camera((0, -22, 3.6), (0, 0, 2.95), 72)


def sp_couple():
    lights_neutral()
    a = person((.72, .66, .55), kind="old", hairc=(.70, .68, .64), namaste=True, turban=(.75, .18, .02))
    a.location, a.rotation_euler.z = (-1.35, 0, 0), .42
    b = person((.50, .035, .05), kind="woman", hairc=(.45, .43, .41), namaste=True)
    b.location, b.rotation_euler.z = (1.45, .1, 0), .30
    camera((0, -20, 3.2), (0, 0, 1.75), 100)


def sp_villagers():
    lights_neutral()
    for x, y, robe, kind, tb, r in ((-3.1, .2, (.70, .62, .48), "old", (.80, .30, .02), .5), (-.9, .9, (.12, .20, .10), "woman", None, .3),
                                    (1.1, 0, (.75, .70, .62), "man", (.55, .03, .03), .1), (3.1, .7, (.60, .22, .02), "woman", None, -.1)):
        p = person(robe, kind=kind, turban=tb, seated=False, namaste=True, hairc=(.6, .58, .55) if kind == "old" else (.02, .015, .012))
        p.location, p.rotation_euler.z = (x, y, 0), r
    camera((0, -24, 3.6), (0, 0, 2.9), 66)


def sp_cook():
    lights_neutral()
    p = person((.75, .70, .60), kind="man", seated=False, turban=(.78, .72, .62))
    p.rotation_euler.z = -.4
    camera((0, -22, 3.6), (0, 0, 2.95), 72)


def sp_foreigner():
    lights_neutral()
    p = person((.78, .74, .66), kind="man", skin=(.62, .36, .26), hairc=(.16, .085, .035), namaste=True)
    p.rotation_euler.z = -.45
    camera((0, -20, 3.2), (0, 0, 1.8), 108)


def sp_soldier():
    lights_neutral()
    p = person((.10, .105, .045), kind="man", seated=False, legs=True, cap=(.10, .105, .045), namaste=True)
    p.rotation_euler.z = -.35
    camera((0, -22, 3.6), (0, 0, 2.95), 72)


def sp_devotees():
    """Backs of seated devotees: foreground layer that puts the viewer in the satsang."""
    stage.world((.40, .45, .62), .35)
    area((-6, 9, 7), (0, 0, 1), 4, 1700, (1, .76, .46))
    area((6, 8, 6), (0, 0, 1), 4, 900, (1, .80, .55))
    area((0, -10, 8), (0, 0, 1), 6, 260, (.7, .8, 1))
    for x, y, robe, kind, tb in ((-4.0, 0, (.55, .05, .03), "woman", None), (-1.75, -.5, (.78, .70, .56), "man", (.80, .32, .02)),
                                 (1.75, -.4, (.62, .30, .02), "woman", None), (4.0, .1, (.70, .66, .60), "old", None)):
        p = person(robe, kind=kind, turban=tb, hairc=(.6, .58, .55) if kind == "old" else (.02, .015, .012))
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


def autofit(W, H, fill=.95):
    """Zoom and shift the lens so the sprite fills its canvas."""
    from bpy_extras.object_utils import world_to_camera_view
    s, cam = bpy.context.scene, bpy.context.scene.camera
    for _ in range(3):
        bpy.context.view_layer.update()
        q = []
        for o in s.objects:
            if o.type == "MESH":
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
            stage.reset(W, H, 14 if prev else 32, bounces=4)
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
        else:
            im.save(f"{d}/{n}.webp", quality=92, method=6)
        os.remove(tmp)
        print(f"DONE {n}: build {t1-t:.0f}s render {time.time()-t1:.0f}s", flush=True)
