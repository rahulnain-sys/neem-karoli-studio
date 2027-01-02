"""Cultural sets (temple, ashram, kitchen, village, ghat...) built in 3D with real-world surfaces and placed inside
photographic surroundings. Cameras live in library/sets.yaml, so every set can be shot from many sides.

    python blender/sets.py                      every view that is missing
    python blender/sets.py dham rasoi.b         only these
    python blender/sets.py --preview DIR ...    quick small pictures
"""
import sys, os, time, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "library")]
import numpy as np, cv2, yaml
import bpy
import stage, panos, pbr
from stage import area
from world_kit import *

ROOT = os.path.dirname(HERE)
P = pbr.material
WATER, FALL, LEAF = 1, 2, 3
WARM, COOL = (1, .72, .42), (.62, .76, 1.0)


# ------------------------------------------------------------------ surroundings
def tone_inverse():
    lut = np.load(os.path.join(ROOT, "assets", "tone.npy")).astype(np.float64)
    ex = -10+15*(np.arange(len(lut))+.5)/len(lut)
    lut = np.maximum.accumulate(lut+np.arange(len(lut))*1e-7)
    return (2.0**np.interp(np.arange(256)/255, lut, ex)).astype(np.float32)


def surround(name, yaw=0.0, strength=1.0, sun=None, sun_color=(1, .93, .82), sun_power=4.0, night=False):
    """Light the set with a panorama (seen by the camera as a crisp photograph behind the 3D). yaw = panorama heading at +y."""
    im = panos.pano(name)
    small = cv2.resize(im, (1024, 512), interpolation=cv2.INTER_AREA)
    lin = tone_inverse()[small][..., ::-1]
    lin = np.minimum(lin, 6.0)
    lin = np.roll(lin, -int(round(yaw/360*1024)), 1)
    a = np.concatenate([lin[::-1], np.ones((512, 1024, 1), np.float32)], -1)
    I = bpy.data.images.new("env", 1024, 512, float_buffer=True)
    I.colorspace_settings.name = "Linear Rec.709"
    I.pixels.foreach_set(a.astype(np.float32).ravel())
    nt = bpy.context.scene.world.node_tree
    e, b = nt.nodes.new("ShaderNodeTexEnvironment"), nt.nodes["Background"]
    e.image = I
    m, t = nt.nodes.new("ShaderNodeMapping"), nt.nodes.new("ShaderNodeTexCoord")
    m.inputs["Rotation"].default_value = (0, 0, np.pi/2)            # panorama centre looks along +y
    nt.links.new(t.outputs["Generated"], m.inputs[0]), nt.links.new(m.outputs[0], e.inputs[0])
    nt.links.new(e.outputs[0], b.inputs[0])
    b.inputs[1].default_value = strength*(.35 if night else 1.0)
    L = panos.light(im, yaw)
    az, el = (L["sun_az"], max(L["sun_el"], 8)) if sun is None else sun
    if sun_power:
        ra, re_ = np.radians(az), np.radians(el)
        globals()["sun"]((np.sin(ra)*np.cos(re_), np.cos(ra)*np.cos(re_), np.sin(re_)), sun_power, sun_color, 1.2)
    S = bpy.context.scene
    S["pano"], S["yaw"] = name, float(yaw)
    S["sun_az"], S["sun_el"], S["sunny"] = float(az), float(el), float(sun_power > .5)
    S["night"] = bool(night)


def reskin(table):
    """Swap the kit's plain materials for photographed ones, by name prefix."""
    for o in bpy.context.scene.objects:
        if o.type != "MESH":
            continue
        for s in o.material_slots:
            if s.material:
                for k, m in table.items():
                    if s.material.name.split(".")[0] == k:
                        s.material = m


def tag(o, idx):
    o.pass_index = idx
    return o


def soil(size, m, amp=.05, n=160, center=(0, 14), h=None, scale=2.2):
    f = h or (lambda x, y: 0*x)
    return ground(size, m, lambda x, y: f(x, y)+amp*(vnoise(x/scale+7, y/scale+7, 5)-.5), n, center=center)


def grasses(n, box_, color=(.10, .16, .035), avoid=None, size=.16, seed=0, h=lambda x, y: 0*x, dry=.4):
    """Clumps of curved grass blades."""
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(box_[0], box_[1], n), rng.uniform(box_[2], box_[3], n)
    k = vnoise(x/1.3+3, y/1.3+3, 8, 4) > rng.uniform(.30, .62, n)
    if avoid is not None:
        k &= ~avoid(x, y)
    x, y = x[k], y[k]
    B = 9
    x, y = np.repeat(x, B)+rng.normal(size=len(x)*B)*.035, np.repeat(y, B)+rng.normal(size=len(y)*B)*.035
    n = len(x)
    L, a = size*rng.uniform(.45, 1.35, n), rng.uniform(0, 6.28, n)
    lean = rng.uniform(.15, .75, n)*L
    w = .0035+.003*rng.random(n)
    p = np.c_[x, y, h(x, y)-.01]
    s = np.c_[-np.sin(a), np.cos(a), 0*a]*w[:, None]
    d = np.c_[np.cos(a), np.sin(a), 0*a]
    mid, tip = p+d*lean[:, None]*.35+np.c_[0*a, 0*a, L*.62], p+d*lean[:, None]+np.c_[0*a, 0*a, L]
    v = np.stack([p-s, p+s, mid+s*.8, mid-s*.8, tip], 1).reshape(-1, 3)
    i = np.arange(n)[:, None]*5
    f = np.concatenate([i+[0, 1, 2], i+[0, 2, 3], i+[3, 2, 4]])
    m = mat("blade", color, .8, Subsurface_Weight=.0)
    use_vcol(m)
    o = make_mesh("grass", v, f, m, smooth=False)
    c = np.array(color)*rng.uniform(.55, 1.5, (n, 1))
    yl = rng.random(n) < dry
    c[yl] = np.array([.26, .20, .075])*rng.uniform(.5, 1.3, (yl.sum(), 1))
    set_vcol(o, np.repeat(c, 5, 0))
    return tag(o, LEAF)


def pebbles(n, box_, m, size=(.02, .09), seed=1, h=lambda x, y: 0*x, avoid=None):
    rng = np.random.default_rng(seed)
    base = [rock(i, m, .16) for i in range(4)]
    for b in base:
        b.location = (0, -300, 0)
    x, y = rng.uniform(box_[0], box_[1], n), rng.uniform(box_[2], box_[3], n)
    if avoid is not None:
        k = ~avoid(x, y)
        x, y = x[k], y[k]
    s = size[0]+(size[1]-size[0])*rng.random(len(x))**3
    scatter(base, np.c_[x, y, h(x, y)+s*.15], s, seed, .6)


def temple_skin(wall=(.96, .86, .66), trim=(1.0, .34, .10)):
    return {"twall": P("plastered_wall_04", 2.6, 1.0, tint=wall, bright=1.25, sat=.5, dirt=.22), "ttrim": P("red_plaster_weathered", 2.4, 1.0, tint=trim, bright=1.5, sat=1.05, dirt=.15),
            "tdark": mat("tdark2", (.012, .007, .004), .9), "gold": P("metal_plate", 1.2, .5, tint=(.95, .60, .20), bright=1.6, sat=.2, rough=.28, Metallic=1.0),
            "flag": P("rough_linen", .8, .6, tint=(1.0, .30, .03), bright=1.4, sat=.3)}


def sign(text, loc, size, ink=(120, 22, 10), paper=(240, 226, 196), rz=0.0, px=900):
    """Painted Devanagari lettering on a board. size = (width, height) in metres."""
    from PIL import Image, ImageDraw, ImageFont
    w, h = px, int(px*size[1]/size[0])
    im = Image.new("RGB", (w, h), paper)
    d = ImageDraw.Draw(im)
    rows = text.split("\n")
    f = ImageFont.truetype(os.path.join(ROOT, "assets", "fonts", "YatraOne-Regular.ttf"), int(h*.62/len(rows)**.92), layout_engine=ImageFont.Layout.RAQM)
    for i, row in enumerate(rows):
        x0, y0, x1, y1 = d.textbbox((0, 0), row, font=f)
        d.text(((w-x1-x0)/2, h*(i+.5)/len(rows)-(y1+y0)/2), row, font=f, fill=ink)
    a = np.asarray(im).astype(np.float32)/255
    n = cv2.resize(np.random.default_rng(2).random((h//18+1, w//18+1)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    a = np.clip(a*(.80+.30*n[..., None]), 0, 1)                      # sun-faded paint
    I = bpy.data.images.new("sign", w, h)
    I.pixels.foreach_set(np.concatenate([a[::-1], np.ones((h, w, 1), np.float32)], -1).ravel())
    m = mat("sign", rough=.85)
    nt = m.node_tree
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = I
    nt.links.new(t.outputs[0], nt.nodes["Principled BSDF"].inputs["Base Color"])
    o = make_mesh("sign", [(-size[0]/2, 0, -size[1]/2), (size[0]/2, 0, -size[1]/2), (size[0]/2, 0, size[1]/2), (-size[0]/2, 0, size[1]/2)], [(0, 1, 2, 3)], m, smooth=False)
    l = o.data.uv_layers.new(name="UV")
    l.data.foreach_set("uv", [0, 0, 1, 0, 1, 1, 0, 1])
    o.location, o.rotation_euler.z = loc, rz
    return o


def curve(p, n=6):
    """Rounder profile for turned metal, clay and flames."""
    from scipy.interpolate import splprep, splev
    p = np.array(p, float)
    tck, u = splprep(p.T, s=0, k=2)
    q = np.stack(splev(np.linspace(0, 1, len(p)*n), tck), 1)
    q[:, 0] = np.maximum(q[:, 0], 0)
    q[0], q[-1] = p[0], p[-1]
    return q


def brass(size=.6, rough=.34):
    return P("rusty_metal_04", size, .25, tint=(1.0, .66, .26), bright=1.9, sat=.15, rough=rough, Metallic=.62)


def bell(loc, s=1.0, chain=1.2):
    b = brass(.7, .30)
    lathe(curve([(0, .30), (.05, .295), (.10, .26), (.125, .18), (.14, .08), (.185, .01)]), loc, b, 72).scale = (s,)*3
    lathe([(.185, .01), (.192, -.004), (.175, -.004), (.150, .03), (.12, .10), (0, .12)], loc, b, 72).scale = (s,)*3
    lathe(curve([(0, -.06), (.03, -.05), (.035, -.02), (.01, .02), (.01, .10)]), loc, b, 32).scale = (s,)*3
    for i in range(int(chain/.05)):
        r = lathe([(.018, -.004), (.024, 0), (.018, .004), (.014, 0), (.018, -.004)], (loc[0], loc[1], loc[2]+.32*s+i*.045), b, 14, rx=np.pi/2)
        r.rotation_euler.z, r.scale = (np.pi/2 if i % 2 else 0), (1, 1.5, 1)


def garland(a, b, sag=.35, r=.05, n=46):
    a, b = np.array(a, float), np.array(b, float)
    q = np.linspace(0, 1, n)[:, None]
    p = a+(b-a)*q
    p[:, 2] -= sag*(1-(2*q[:, 0]-1)**2)
    m1, m2 = mat("mg1", (.80, .19, .004), .75), mat("mg2", (.80, .40, .008), .75)
    beads(p[::2], r, m1), beads(p[1::2], r, m2)


def strand(p, L, r=.05):
    k = np.arange(0, L, r*1.7)
    q = np.c_[np.full(len(k), p[0]), np.full(len(k), p[1]), p[2]-k]
    beads(q[::2], r, mat("mg1", (.80, .19, .004), .75)), beads(q[1::2], r, mat("mg2", (.80, .40, .008), .75))


def lamp(loc, s=.075, light=1.0):
    """Clay diya with oil, wick and flame, true size (about 8 cm)."""
    c = P("clay_plaster", .3, 1.0, tint=(.75, .30, .14), bright=1.1)
    lathe([(0, 0), (.45, .02), (.85, .30), (1.0, .52), (.9, .52), (.75, .34), (0, .25)], loc, c, 36).scale = (s,)*3
    lathe([(0, .40), (.80, .40)], loc, mat("oil", (.30, .13, .02), .05), 24).scale = (s,)*3
    f = lathe(curve([(0, 0), (.13, .16), (.19, .42), (.12, .88), (.035, 1.32), (0, 1.55)]), (loc[0], loc[1]-.30*s, loc[2]+.42*s), emit("flame", (1, .36, .05), 4.5), 24)
    f.scale = (s*.85,)*3
    if light:
        point((loc[0], loc[1]-.4*s, loc[2]+2.0*s), light, (1, .50, .18), .03)


def pot(loc, s=.35, kind="brass"):
    m = brass(s*2.2) if kind == "brass" else P("clay_plaster", .7, 1.0, tint=(.72, .30, .15), bright=1.15) if kind == "clay" else P("metal_plate", .8, .4, bright=1.8, sat=0, rough=.25, Metallic=1.0)
    lathe(np.concatenate([curve([(0, 0), (.40, .01), (.78, .25), (.98, .62), (.92, .98), (.62, 1.28), (.50, 1.40), (.54, 1.52), (.70, 1.62)]), [(.70, 1.655), (.66, 1.66), (.47, 1.50), (.42, 1.38)]]), loc, m, 72).scale = (s,)*3


def door(x, y, z0=0, w=1.3, h=2.25, tint=(.35, .75, .78), rz=0.0, wall=.18, open_=0.0):
    """Panelled wooden double door with frame, studs and threshold."""
    wd, fr = P("blue_painted_planks", 1.6, 1.0, tint=tint, bright=1.0, dirt=.35), P("dark_wood", 1.4, 1.0, bright=.9)
    R = lambda px, py: (x+px*np.cos(rz)-py*np.sin(rz), y+px*np.sin(rz)+py*np.cos(rz))
    for s in (-1, 1):
        cx, cy = R(s*w/4, 0)
        box((cx, cy, z0+h/2), (w/2-.012, .05, h), wd, .008, rz)
        for k in range(3):
            px, py = R(s*w/4, -.032)
            box((px, py, z0+h*(.17+.33*k)), (w/2-.17, .022, h*.25), wd, .012, rz)
        px, py = R(s*(w/2+.06), -.03)
        box((px, py, z0+h/2), (.12, .16, h+.1), fr, .012, rz)
    px, py = R(0, -.03)
    box((px, py, z0+h+.07), (w+.34, .18, .14), fr, .012, rz)
    box((px, py, z0+.02), (w+.34, .24, .06), fr, .012, rz)
    ir = P("rusty_metal_02", .5, .6, bright=.7, Metallic=.8)
    for s in (-1, 1):
        cx, cy = R(s*.09, -.06)
        lathe([(.045, -.008), (.057, 0), (.045, .008), (.036, 0), (.045, -.008)], (cx, cy, z0+h*.5), ir, 24, rx=np.pi/2)


# ------------------------------------------------------------------ the sets
def dham():
    """The orange-and-cream hill temple in its courtyard, wooded mountain behind."""
    surround("montorfano", -8, 1.15, sun=(-118, 34), sun_color=(1, .86, .66), sun_power=4.2)
    _court()


def dham_sanjh():
    """The same courtyard after sunset: lamps along the path, on every step and in the porch."""
    surround("kiara_1_dawn", -22, .62, sun=(52, 12), sun_color=(1, .62, .50), sun_power=.55)
    _court()
    rng = np.random.default_rng(8)
    jit = lambda: rng.normal()*.035
    for s in (-1, 1):
        for i, y in enumerate(np.arange(-3.4, 10.2, .74)):
            lamp((s*2.55+jit(), y+jit(), 0), .085, 1.5 if i % 2 else 0)
        for k, (y, z) in enumerate(((10.92, .345), (11.27, .695), (11.62, 1.045))):       # the three steps, the way up left free
            for i, x in enumerate(np.arange(1.25, 4.1, .52)):
                lamp((s*x+jit(), y+jit(), z), .085, 1.3 if (i+k) % 2 else 0)
    area((0, -8, 9), (0, 12, 1), 10, 1500, (1, .82, .60))                                  # takes the violet out of the stone
    point((0, 12.3, 3.6), 46, (1, .55, .22), .12)
    point((0, 13.4, 1.7), 22, (1, .50, .18), .10)


def _court():
    pv = P("stone_tiles_02", 3.2, 1.2, bright=1.15, dirt=.25)
    ground(26, pv, n=4, center=(0, 14))
    soil(90, P("sparse_grass", 5, 1.0, bright=.9), .3, 120, (0, 116), scale=9)
    temple((0, 15.5, 0), 1.0), temple((-9.2, 20, 0), .60), temple((9.4, 21, 0), .60)
    reskin(temple_skin())
    red, cream = P("red_plaster_weathered", 2.0, 1.0, tint=(1, .30, .10), bright=1.5), P("plastered_wall_04", 2.0, 1.0, tint=(.98, .92, .80), bright=1.3, sat=.4, dirt=.25)
    for s in (-1, 1):                                                  # low courtyard walls, banded as at Kainchi
        box((s*11.5, 12, .55), (.45, 30, 1.1), cream, .04)
        box((s*11.5, 12, 1.16), (.60, 30, .14), red, .03)
        for y in np.arange(-2, 27, 4.0):
            lathe([(.30, 0), (.30, 1.3), (.36, 1.34), (.20, 1.55), (.24, 1.62), (0, 1.95)], (s*11.5, y, 0), cream, 28)
        for i in range(9):                                             # clipped plants in tulsi pots along the path
            y = -3+i*1.7
            lathe([(.20, 0), (.27, .36), (.30, .40), (.26, .40), (.22, .33), (0, .32)], (s*3.6, y, 0), P("clay_plaster", .8, 1, tint=(.80, .34, .17)), 30)
            tag(leaf_cloud([(s*3.6, y, .62), (s*3.6+.07, y, .84), (s*3.6-.07, y-.05, .78)], [.21, .15, .16], leaf_mat((.045, .13, .03)), 420, .045, i), LEAF)
    for i, x in enumerate(np.linspace(-10.5, 10.5, 34)):               # pennants strung to the tower
        m = P("rough_linen", .5, .6, tint=((1, .30, .03), (1, .72, .08), (.85, .05, .04))[i % 3], bright=1.4, sat=.3)
        z = 7.4-.0*x+(-abs(x)/10.5)*3.6-.35*np.sin(np.pi*(i % 12)/11)
        make_mesh("pennant", [(x-.17, 9.5+.2*abs(x), z), (x+.17, 9.5+.2*abs(x), z), (x+.03*np.sin(i), 9.4+.2*abs(x), z-.42)], [(0, 1, 2)], m)
    for x in (-1.0, 0, 1.0):
        bell((x, 11.9, 3.9), 1.3, .55)
    garland((-2.4, 11.3, 4.5), (2.4, 11.3, 4.5), .5, .07, 60)


def dwar():
    """Stone gateway hung with bells, the shrine beyond."""
    surround("immenstadter_horn", 12, 1.1, sun=(-60, 38), sun_color=(1, .90, .74), sun_power=4.0)
    ground(24, P("grey_stone_path", 3.0, 1.2, bright=1.1, dirt=.2), n=4, center=(0, 14))
    soil(90, P("sparse_grass", 5, 1.0), .3, 100, (0, 116), scale=9)
    stone_gate((0, 4.5, 0), 1.0)
    sign("॥ जय श्री राम ॥", (0, 3.845, 4.725), (4.2, .35), px=1400)
    wl = P("stacked_stone_wall", 2.4, 1.3, bright=1.1)
    for s in (-1, 1):
        box((s*8.4, 4.8, 1.3), (9.4, .6, 2.6), wl, .06)
        box((s*8.4, 4.8, 2.68), (9.5, .8, .18), P("rock_wall_08", 2, 1), .04)
    temple((0, 20, 0), .92)
    reskin({**temple_skin(), **{k: P("large_sandstone_blocks_01", 2.6, 1.3, bright=1.1, sat=.8) for k in ("gst", "gate", "stone", "stg", "sg")}})
    for i, x in enumerate((-1.5, -.9, -.3, .3, .9, 1.5)):
        bell((x, 4.2, 3.35), 1.15, .75)
    garland((-1.9, 3.75, 4.1), (1.9, 3.75, 4.1), .45, .06, 54)
    for s in (-1, 1):
        strand((s*1.95, 3.75, 4.1), 1.3, .06)
        c = [(s*(3.4+.45*i), 3.7, .45+.12*(i % 2)) for i in range(9)]
        tag(leaf_cloud(c, [.42]*9, leaf_mat((.05, .14, .03)), 900, .055, 3+s), LEAF)


def kuti():
    """Baba's own simple room: lime plaster, a lamp niche, shuttered window, morning sun across the floor."""
    surround("meadow", 174, .55, sun=(-88, 26), sun_color=(1, .80, .55), sun_power=11)       # the garden outside the window
    wl, fl = P("plastered_wall_04", 2.6, 1.0, tint=(.99, .84, .62), bright=1.35, sat=.45, dirt=.22), P("terracotta_floor_tiles", 1.8, 1.0, bright=.95, dirt=.25)
    dado = P("red_plaster_weathered", 2.2, .8, tint=(.95, .38, .20), bright=1.1, dirt=.3)
    ground(6, fl, n=4, center=(0, 1.5))
    box((0, 4.1, 2), (9, .2, 4.4), wl, 0), box((-3.7, 0, 3.55), (.2, 9, 1.4), wl, 0), box((-3.7, 0, .45), (.2, 9, .9), wl, 0)
    box((-3.7, 2.85, 1.875), (.2, 2.4, 1.95), wl, 0), box((-3.7, -2.3, 1.875), (.2, 4.4, 1.95), wl, 0), box((3.7, 0, 2), (.2, 9, 4.4), wl, 0)
    box((0, 3.985, .42), (7.4, .04, .84), dado, 0), box((3.585, 0, .42), (.04, 8, .84), dado, 0)
    beam = P("medieval_wood", 1.8, 1.2, bright=.8)
    for y in np.arange(-3, 4.2, .85):
        box((0, y, 3.62), (.20, .16, 7.6), beam, .02).rotation_euler.y = np.pi/2          # built upright so the grain runs along it
    box((0, 0, 3.80), (8, 9, .08), P("old_planks_02", 2.0, 1.0, bright=.8), 0)
    # window on the left with bars and wooden frame
    fr = P("dark_wood", 1.2, 1.0)
    for z in (.92, 2.88):
        box((-3.62, .78, z), (.24, 1.95, .12), fr, .01)
    for y in (-.13, 1.68):
        box((-3.62, y, 1.9), (.24, .12, 2.0), fr, .01)
    for y in np.linspace(.1, 1.45, 6):
        cyl((-3.66, y, .95), (-3.66, y, 2.85), .013, P("rusty_metal_02", .4, .5, bright=.6, Metallic=.7), 10)
    # niche with lamp and a garlanded brass Om plate
    g = Grid((-.42, -.2, -.05), (.42, .2, .95), .012)
    a = np.minimum(np.maximum(np.abs(g.x)-.27, np.maximum(g.z-.50, -g.z)), np.maximum(np.sqrt(g.x**2+(g.z-.50)**2)-.27, .49-g.z))
    n_ = make_mesh("nicheframe", *g.mesh(np.maximum(np.maximum(a-.055, -a), np.abs(g.y)-.05)), P("dark_wood", .8, 1.0))
    n_.location = (1.55, 3.98, 1.25)
    b_ = make_mesh("nicheback", *g.mesh(np.maximum(a, np.abs(g.y)-.006)), mat("nb", (.10, .035, .015), .9))
    b_.location = (1.55, 3.985, 1.25)
    box((1.55, 3.93, 1.24), (.74, .16, .05), P("dark_wood", .8, 1.0), .01)
    lamp((1.55, 3.90, 1.27), .085, 3.5)
    gold = P("metal_plate", .7, .5, tint=(.95, .62, .24), bright=1.7, sat=.2, rough=.25, Metallic=1.0)
    lathe([(0, .02), (.30, .02), (.33, .05), (.36, .02), (.36, 0), (0, 0)], (-1.35, 3.985, 2.05), gold, 72, rx=np.pi/2)
    for i in range(24):
        t = i/24*6.2832
        q = make_mesh("ray", [(-.028, 0, .15), (.028, 0, .15), (0, 0, .27)], [(0, 1, 2)], P("red_plaster_weathered", 1, .3, tint=(1, .3, .1), bright=1.5))
        q.location, q.rotation_euler = (-1.35, 3.935, 2.05), (0, t, 0)
    garland((-1.80, 3.90, 2.55), (-.90, 3.90, 2.55), .92, .030, 52)
    # quiet belongings
    box((2.55, 3.55, .30), (1.1, .5, .6), P("dark_wood", 1.0, 1.0), .015)
    for i, (w, c) in enumerate(((.36, (.55, .08, .05)), (.33, (.10, .18, .32)), (.30, (.62, .45, .16)))):
        box((2.40, 3.52, .625+i*.052), (w, .26, .05), P("fabric_leather_01", .4, .6, tint=c, bright=1.4), .006, .1*i-.1)
    pot((2.92, 3.50, .60), .085, "brass")
    cyl((-3.25, 3.75, 0), (-3.40, 3.90, 1.35), .016, P("dark_wood", .6, 1), 12)            # walking stick in the corner
    area((-3.3, .8, 1.9), (0, .8, .6), 1.5, 230, (.80, .88, 1)), area((1.0, -4.2, 1.9), (0, 3, 1.7), 3.0, 1500, (1, .88, .74))


def baramda():
    """Ashram veranda with red pillars, teal doors and a sunlit courtyard."""
    surround("champagne_castle_1", 168, 1.0, sun=(-142, 40), sun_color=(1, .85, .64), sun_power=7.0)
    lime = P("plastered_wall_04", 2.8, 1.0, tint=(.99, .95, .86), bright=1.35, sat=.35, dirt=.28)
    red = P("red_plaster_weathered", 1.8, 1.0, tint=(.95, .30, .16), bright=1.25, dirt=.25)
    ground(11, P("concrete_floor_worn_001", 3.0, .8, tint=(1, .58, .40), bright=1.25, sat=.6, dirt=.2, rough=.75), lambda x, y: 0*x, 4, center=(0, 11.05))
    ground(30, P("red_laterite_soil_stones", 3.0, 1.2, rough=.95, bright=1.15), lambda x, y: 0*x-.42, 6, center=(0, -30))
    tag(grasses(5200, (-9, 9, -12, -2.2), (.10, .16, .035), None, .12, 5, lambda x, y: 0*x-.42, .35), LEAF)
    box((0, 3.6, 1.9), (22, .3, 3.8), lime, 0), box((0, 3.43, .45), (22, .03, .9), red, 0)
    for x in (-5.4, 0, 5.4):
        door(x, 3.42, 0, 1.35, 2.25)
        garland((x-.85, 3.28, 2.52), (x+.85, 3.28, 2.52), .20, .038, 40)
    fr = P("dark_wood", 1.2, 1.0)
    for x in (-2.7, 2.7):
        box((x, 3.42, 1.75), (1.15, .05, 1.25), mat("dk", (.012, .011, .012), .8), 0)
        for z in (1.10, 2.40):
            box((x, 3.38, z), (1.35, .14, .10), fr, .01)
        for q in (-.62, .62):
            box((x+q, 3.38, 1.75), (.10, .14, 1.4), fr, .01)
        for q in np.linspace(-.46, .46, 7):
            cyl((x+q, 3.40, 1.12), (x+q, 3.40, 2.38), .012, P("rusty_metal_02", .4, .5, bright=.7, Metallic=.7), 10)
    for x in np.arange(-10.8, 11, 2.7):
        if abs(x) > .1:
            lathe([(.24, 0), (.24, .16), (.17, .24), (.150, .34), (.135, 2.55), (.16, 2.66), (.24, 2.80), (.24, 3.0)], (x, .55, 0), red, 44)
    box((0, .55, 3.18), (22, .34, .36), lime, .02)
    box((0, 1.9, 3.42), (22, 3.6, .10), P("old_planks_02", 2.0, 1.0), 0)
    for x in np.arange(-10.5, 11, .75):
        box((x, 1.9, 3.31), (.10, 3.4, .14), P("medieval_wood", 1.6, 1.0, bright=.8), .01)
    for i in range(5):
        box((0, -.10-.36*i, -.05-.085*i), (22, .36, .09), P("stone_tiles_02", 2, 1, bright=1.1), .015)
    for x in (-1.5, 1.5, -4.0, 4.0):
        lathe([(.17, 0), (.24, .32), (.27, .36), (.23, .36), (.20, .30), (0, .29)], (x, 2.95, 0), P("clay_plaster", .8, 1, tint=(.80, .34, .17)), 32)
        tag(leaf_cloud([(x, 2.95, .62), (x+.06, 2.95, .86), (x-.07, 2.9, .78)], [.22, .15, .16], leaf_mat((.045, .14, .03)), 900, .034, int(x*3)+20), LEAF)
    area((0, -7, 3), (0, 3, 1.4), 6, 1100, (1, .92, .82)), area((0, 1.4, .3), (0, 2.6, 3), 6, 90, (1, .72, .50))


def rasoi():
    """Bhandara kitchen: a huge kadhai on a mud stove, brass, sacks, smoke-dark beams."""
    stage.world((.16, .18, .26), .35)
    br = P("medieval_red_brick", 2.4, 1.2, bright=.75, dirt=.4)
    ground(6, P("dirt_floor", 3.0, 1.0, bright=.95), n=4, center=(0, 1))
    box((0, 3.9, 2), (9, .3, 4.4), br, 0), box((-3.9, 0, 2), (.3, 9, 4.4), br, 0), box((3.9, 0, 2), (.3, 9, 4.4), br, 0)
    box((0, 0, 3.75), (8.2, 8.4, .08), P("corrugated_iron", 2.0, 1.0, bright=.5), 0)
    for y in np.arange(-3, 4, 1.0):
        cyl((-3.9, y, 3.55), (3.9, y, 3.55), .07, P("bark_brown_02", .8, 1.2, bright=.6), 14)
    mud = P("clay_plaster", 1.6, 1.4, tint=(.92, .72, .52), bright=.95, dirt=.35)
    g = Grid((-1.05, -.95, -.05), (1.05, .95, .75), .022)
    R_ = np.sqrt(g.x**2+g.y**2)
    d = np.maximum(R_-.84+.10*g.z, g.z-.56)
    d = np.maximum(d, -(R_-.62))
    d = np.maximum(d, -np.maximum(np.sqrt(g.x**2+(g.z-.12)**2)-.29, g.y))
    make_mesh("chulha", *g.mesh(d+.010*np.sin(9*g.x+3*g.z)*np.sin(8*g.y)), mud).location = (0, 1.35, 0)
    iron = P("rusty_metal_03", 1.0, .8, bright=.35, sat=.4, Metallic=.6)
    lathe([(0, .28), (.40, .33), (.66, .48), (.80, .70), (.86, .72), (.85, .75), (.785, .735), (.64, .51), (.38, .365), (0, .315)], (0, 1.35, .10), iron, 96)
    for s in (-1, 1):
        lathe([(.075, -.012), (.092, 0), (.075, .012), (.058, 0), (.075, -.012)], (s*.92, 1.35, .86), iron, 30, ry=np.pi/2)
    ghee = mat("ghee", (.62, .27, .018), .05, Transmission_Weight=.2)
    add_bump(ghee, 7, .35, 3, .02)
    lathe([(0, .62), (.735, .62)], (0, 1.35, .10), ghee, 80)
    pu = P("flour", .3, 1.0, tint=(.92, .52, .16), bright=1.0, sat=.6)
    rng = np.random.default_rng(3)
    disc = lathe([(0, -.012), (.060, -.010), (.072, 0), (.060, .020), (.03, .028), (0, .026)], (0, -99, 0), pu, 26)

    def puri(x, y, z, tilt=.25, s=1.0):
        o = link(bpy.data.objects.new("pu", disc.data))
        o.location, o.rotation_euler, o.scale = (x, y, z), (rng.normal()*tilt, rng.normal()*tilt, rng.uniform(0, 6)), (s*rng.uniform(.9, 1.1),)*3
    for i in range(26):
        a, r = i*2.4, .60*np.sqrt((i+.5)/26)
        puri(r*np.cos(a), 1.35+r*np.sin(a), .735, .06)
    bk = P("bamboo_wall_02", .5, 1.4, bright=1.0)
    for x, y in ((-1.62, .75), (1.68, .95)):
        lathe([(0, .01), (.30, .01), (.42, .24), (.45, .25), (.33, 0)], (x, y, 0), bk, 56, 26, .02)
        for i in range(150):
            q = i/150
            a, r = rng.uniform(0, 6.28), .36*(1-q)**.6*rng.uniform(0, 1)**.5
            puri(x+r*np.cos(a), y+r*np.sin(a), .20+q*.30)
    steel = P("metal_plate", .8, .5, bright=1.7, sat=0, rough=.30, Metallic=1.0)
    for x, y, z in ((-2.9, 3.35, 0), (-2.45, 3.4, 0), (-2.68, 3.38, .52), (2.5, 3.4, 0), (2.95, 3.35, 0), (2.72, 3.38, .52), (-2.0, 3.45, 0)):
        box((x, y, z+.25), (.36, .36, .50), steel, .02, rng.normal()*.1)
        cyl((x, y, z+.50), (x, y, z+.53), .075, P("metal_plate", .5, .4, tint=(.95, .62, .24), bright=1.6, sat=.2, rough=.25, Metallic=1.0), 28)
    jute = P("hessian_380", .8, 1.6, tint=(.90, .74, .52), bright=1.05)
    for x, y, s in ((3.15, 2.3, 1.0), (3.2, 1.55, .9), (2.75, 2.75, .95)):       # flour sacks
        g2 = Grid((-.42, -.36, -.05), (.42, .36, 1.0), .03)
        q = g2.ellipsoid((0, 0, .38), (.33, .27, .42))
        top = np.maximum(np.sqrt(g2.x**2+g2.y**2)-(.10+.5*np.maximum(g2.z-.80, 0)), np.abs(g2.z-.82)-.10)
        q = np.minimum(q, top)+.012*np.sin(13*g2.x+5*g2.z)*np.sin(11*g2.y)
        o = make_mesh("sack", *g2.mesh(np.maximum(q, -g2.z)), jute)
        o.location, o.scale, o.rotation_euler.z = (x, y, 0), (s,)*3, x
    for x, y, s, k in ((1.15, .15, .22, "brass"), (-1.05, -.05, .19, "brass"), (.80, -.25, .13, "steel"), (-1.9, 1.75, .30, "brass"), (2.05, 1.95, .27, "clay")):
        pot((x, y, 0), s, k)
    lad = P("metal_plate", .5, .5, tint=(.95, .66, .30), bright=1.5, sat=.2, rough=.25, Metallic=1.0)
    cyl((.35, 1.10, .82), (1.05, .60, 1.35), .012, lad, 12)
    log = P("bark_brown_01", .5, 1.4, bright=.8)
    for i in range(10):
        a = rng.uniform(-.28, .28)
        cyl((a*1.4, .30+rng.uniform(-.25, .1), .05+rng.uniform(0, .10)), (a*.4, 1.35, .12+rng.uniform(0, .08)), rng.uniform(.028, .045), log, 14)
    for i in range(16):
        cyl((-3.1+rng.uniform(-.25, .25), .9+rng.uniform(-.1, .1), .07+.075*(i//5)), (-3.1+rng.uniform(-.25, .25), 2.0+rng.uniform(-.1, .1), .07+.075*(i//5)), rng.uniform(.035, .055), log, 14)
    em = emit("coals", (1, .16, .015), 4)
    base = rock(1, em, .16)
    base.location = (0, -300, 0)
    scatter([base], np.c_[rng.normal(size=60)*.15, 1.18+rng.normal(size=60)*.16, .03+rng.random(60)*.04], rng.uniform(.012, .035, 60), 1, .5)
    for i in range(9):                                                  # tongues of flame
        x, h_ = rng.normal()*.13, rng.uniform(.16, .34)
        f = lathe(curve([(0, 0), (.22, .16), (.26, .32), (.15, .62), (.05, .88), (0, 1)]), (x, .98+rng.normal()*.08, .06), emit("fire", (1, .19, .014), 1.5), 14)
        f.scale, f.rotation_euler = (h_*.55, h_*.4, h_), (rng.normal()*.2, rng.normal()*.2, 0)
    point((0, .62, .25), 34, (1, .36, .08), .12), point((0, 1.3, .35), 30, (1, .36, .08), .15)
    area((-3.3, -2.8, 3.1), (0, 1.8, .5), 1.2, 520, (1, .80, .56)), area((3.0, -3.2, 2.6), (0, 2, .8), 2.0, 210, (.66, .78, 1)), area((0, 2.6, 3.3), (0, 3.7, 1.4), 1.6, 90, (1, .66, .36))
    area((0, -3.8, 1.6), (0, 1, .5), 3.0, 120, (1, .78, .56))


def lamplit(strength=1.0, z=-.25, size=.95):
    """A room glowing behind a doorway or window: bright near the lamp, falling off to dark corners."""
    m = bpy.data.materials.new("lamplit")
    m.use_nodes = True
    nt = m.node_tree
    N, L = nt.nodes.new, nt.links.new
    b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (.02, .008, .003, 1)
    tc, mp, g, c = N("ShaderNodeTexCoord"), N("ShaderNodeMapping"), N("ShaderNodeTexGradient"), N("ShaderNodeValToRGB")
    g.gradient_type = "SPHERICAL"
    mp.vector_type = "TEXTURE"
    mp.inputs["Location"].default_value, mp.inputs["Scale"].default_value = (.08, 0, z), (size*.8, 9, size*1.25)
    e = c.color_ramp.elements
    e[0].position, e[0].color = 0.0, (.050, .012, .003, 1)
    e[1].position, e[1].color = 1.0, (1.0, .50, .16, 1)
    q = e.new(.45)
    q.color = (.36, .115, .026, 1)
    L(tc.outputs["Object"], mp.inputs[0]), L(mp.outputs[0], g.inputs[0]), L(g.outputs[0], c.inputs[0]), L(c.outputs[0], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = strength
    return m


def mud_house(x, y, w=4.2, d=3.4, h=2.35, rz=0.0, tint=(.98, .80, .58), door_tint=(.40, .78, .78), glow=False):
    """Mud-plastered house with a thatched roof, painted border, wooden door and window."""
    mud = P("clay_plaster", 2.2, 1.5, tint=tint, bright=1.1, dirt=.25)
    th = P("reed_roof_03", 1.7, 1.8, bright=1.0)
    R = lambda px, py: (x+px*np.cos(rz)-py*np.sin(rz), y+px*np.sin(rz)+py*np.cos(rz))
    box((x, y, h/2), (w, d, h), mud, .10, rz)
    px, py = R(0, -d/2-.35)
    box((px, py, .16), (w+.5, .8, .32), mud, .08, rz)
    o = .55
    ridge = h+1.55
    lay = 5
    for i in range(lay):                                                # thatch in overlapping layers
        k0, k1 = i/lay, (i+1.35)/lay
        for s in (-1, 1):
            y0, y1 = s*(d/2+o)*(1-k0), s*(d/2+o)*(1-min(k1, 1))
            z0, z1 = h-.22+k0*(ridge-h+.22), h-.22+min(k1, 1)*(ridge-h+.22)
            n = 40
            X = np.linspace(-w/2-o, w/2+o, n)
            rg = .035*np.sin(X*17+i)+.025*np.sin(X*41+3*i)
            v = [(*R(a, y0+s*r*.6), z0+.10-.0*i+r) for a, r in zip(X, rg)]+[(*R(a, y1), z1+.10) for a in X]
            v += [(*R(a, y0+s*r*.6), z0-.02+r) for a, r in zip(X, rg)]
            f = [(j, j+1, n+j+1, n+j) for j in range(n-1)]+[(j, 2*n+j, 2*n+j+1, j+1) for j in range(n-1)]
            make_mesh("thatch", v, f, th, smooth=False)
    for s in (-1, 1):                                                   # gable ends
        v = [(*R(s*w/2, -d/2), h-.05), (*R(s*w/2, d/2), h-.05), (*R(s*w/2, 0), ridge-.12)]
        make_mesh("gable", v, [(0, 1, 2)], mud, smooth=False)
    cyl((*R(-w/2-o-.1, 0), ridge+.06), (*R(w/2+o+.1, 0), ridge+.06), .09, P("bark_brown_02", .8, 1), 14)
    fy = -d/2-.01
    dx, dy = R(0, fy)
    door(dx, dy, .32, .95, 1.75, door_tint, rz)
    for q in (-1.35, 1.35):
        wx, wy = R(q*w/4.2, fy-.01)
        box((wx, wy, 1.45), (.62, .04, .62), lamplit(1.0, -.15, .55) if glow else mat("dk", (.012, .011, .012), .9), 0, rz)
        fr = P("dark_wood", .8, 1)
        for e in (-.34, .34):
            a, b = R(q*w/4.2+e, fy-.03)
            box((a, b, 1.45), (.06, .08, .76), fr, .006, rz)
        for e in (-.36, .36):
            a, b = R(q*w/4.2, fy-.03)
            box((a, b, 1.45+e), (.76, .08, .06), fr, .006, rz)
        for e in (-.16, 0, .16):
            a, b = R(q*w/4.2+e, fy-.03)
            cyl((a, b, 1.14), (a, b, 1.76), .012, fr, 8)
    wh = mat("alpana", (.78, .72, .62), .95)
    for q in np.arange(-w/2+.18, w/2-.1, .22):                           # folk border painted in rice paste
        if abs(q) > .64:
            a = [R(q-.085, fy-.012), R(q+.085, fy-.012), R(q, fy-.012)]
            make_mesh("tri", [(*a[0], .46), (*a[1], .46), (*a[2], .66)], [(0, 1, 2)], wh, smooth=False)
            make_mesh("dot", [(*R(q+.11+.018*np.cos(t), fy-.012), .72+.018*np.sin(t)) for t in np.linspace(0, 6.28, 9)[:-1]], [tuple(range(8))], wh, smooth=False)


def charpai(x, y, rz=0.0):
    """Rope cot."""
    wd = P("bark_brown_01", .6, 1.0, bright=1.0)
    R = lambda px, py: (x+px*np.cos(rz)-py*np.sin(rz), y+px*np.sin(rz)+py*np.cos(rz))
    w, d, h = 1.85, .95, .42
    for a in (-1, 1):
        for b in (-1, 1):
            p = R(a*w/2, b*d/2)
            lathe([(.035, 0), (.045, .08), (.030, .2), (.045, .36), (.050, h+.08), (.03, h+.11), (0, h+.12)], (*p, 0), wd, 20)
    for b in (-1, 1):
        cyl((*R(-w/2, b*d/2), h), (*R(w/2, b*d/2), h), .032, wd, 14)
    for a in (-1, 1):
        cyl((*R(a*w/2, -d/2), h), (*R(a*w/2, d/2), h), .032, wd, 14)
    rp = P("hessian_230", .25, 1.0, tint=(.92, .80, .58), bright=1.3)
    for k in np.linspace(-.97, .97, 30):
        cyl((*R(k*w/2, -d/2), h), (*R(k*w/2, d/2), h-.0), .0085, rp, 6)
    for k in np.linspace(-.95, .95, 16):
        cyl((*R(-w/2, k*d/2), h+.012), (*R(w/2, k*d/2), h+.012), .0085, rp, 6)


def lalten(loc, s=1.0, power=18):
    """Hurricane lantern, about 32 cm tall."""
    m = P("rusty_metal_04", .4, .6, bright=.7, Metallic=.7)
    x, y, z = loc
    lathe([(0, 0), (.085, 0), (.09, .02), (.085, .055), (.05, .07), (.045, .085)], loc, m, 36).scale = (s,)*3
    lathe([(.045, .085), (.062, .13), (.060, .17), (.040, .21)], loc, mat("glass", (1, .95, .85), .03, Transmission_Weight=1.0, IOR=1.1), 36).scale = (s,)*3
    lathe([(.040, .21), (.05, .215), (.045, .25), (.02, .275), (0, .28)], loc, m, 30).scale = (s,)*3
    for q in (-1, 1):
        cyl((x+q*.085*s, y, z+.04*s), (x+q*.075*s, y, z+.25*s), .005*s, m, 8)
    pts = [(x+.075*s*np.cos(t), y, z+(.25+.09*np.sin(t))*s) for t in np.linspace(0, np.pi, 9)]
    for a, b in zip(pts, pts[1:]):
        cyl(a, b, .004*s, m, 6)
    f = lathe([(0, 0), (.014, .012), (.012, .03), (0, .055)], (x, y, z+.10*s), emit("flame", (1, .42, .08), 12), 14)
    f.scale = (s,)*3
    point((x, y-.02, z+.14*s), power, (1, .52, .20), .03)
    for o in [q for q in bpy.context.scene.objects if q.type == "LIGHT"]:
        o.visible_transmission = o.visible_glossy = False              # no white ball inside the glass


def gaon():
    """Village lane: mud houses, thatch, a brick well, cow-dust light."""
    surround("goegap_road", -78, 1.05, sun=(128, 24), sun_color=(1, .78, .50), sun_power=4.4)
    h = lambda x, y: .06*(vnoise(x/3+5, y/3+5, 6)-.5)
    soil(16, P("dry_ground_01", 3.2, 1.2, bright=1.05), .05, 160, (0, 8), h)
    soil(70, P("red_laterite_soil_stones", 6, 1.0, bright=1.0), .25, 100, (0, 92), scale=8)
    mud_house(-4.3, 5.4, rz=.38), mud_house(4.7, 7.0, 4.0, 3.2, 2.3, -.40, (.98, .72, .48), (.80, .42, .22)), mud_house(-4.8, 13.5, 3.8, 3.0, 2.2, .22, (.95, .84, .66)), mud_house(4.6, 16, 3.8, 3.0, 2.2, -.2)
    br = P("medieval_red_brick", 1.4, 1.3)
    lathe([(.86, 0), (.86, .62), (.92, .66), (.92, .74), (.66, .74), (.66, .1), (0, .1)], (1.95, 3.1, 0), br, 56)
    wd = P("bark_brown_01", .8, 1.0)
    for q in (-.88, .88):
        cyl((1.95+q, 3.1, 0), (1.95+q, 3.1, 1.95), .055, wd, 14)
    cyl((.95, 3.1, 1.86), (2.95, 3.1, 1.86), .055, wd, 14), cyl((1.95, 3.1, .95), (1.95, 3.1, 1.82), .010, P("hessian_230", .2, 1), 8)
    pot((1.95, 3.1, .62), .16, "brass"), pot((1.12, 2.1, 0), .19, "clay"), pot((1.48, 1.88, 0), .15, "clay"), pot((-2.55, 3.0, 0), .20, "clay")
    charpai(-1.55, 2.55, .25)
    grasses(5200, (-8, 8, -4, 12), (.12, .15, .035), lambda x, y: np.abs(x) < 2.3, .12, 2, h, .6)
    pebbles(420, (-5, 5, -4, 10), P("rock_05", .6, 1), (.008, .05), 3, h)


def kutir():
    """The same village home by night: lamplight in the doorway, stars above."""
    surround("dikhololo_night", 34, .75, sun=(-40, 42), sun_color=(.55, .70, 1), sun_power=.55, night=True)
    h = lambda x, y: .06*(vnoise(x/3+5, y/3+5, 6)-.5)
    soil(16, P("dry_ground_01", 3.2, 1.2, bright=.95), .05, 160, (0, 8), h)
    soil(60, P("dry_ground_01", 6, 1.0, bright=.8), .2, 90, (0, 82), scale=8)
    mud_house(0, 4.6, 5.0, 3.6, 2.4, 0, glow=True)
    box((0, 2.72, 1.18), (.93, .03, 1.72), lamplit(1.35), 0)
    lalten((-1.35, 2.25, .32), 1.15, 42), lalten((1.95, 1.4, 0), 1.2, 40)
    point((0, 1.9, 1.2), 90, (1, .52, .22), .25)
    area((-4.5, -4.5, 4.5), (0, 2.5, 1), 4, 120, (.50, .66, 1))
    charpai(-2.7, 1.2, .3), pot((2.5, 2.3, 0), .20, "clay"), pot((2.85, 2.05, 0), .15, "clay")
    grasses(4200, (-9, 9, -4, 9), (.05, .07, .02), lambda x, y: np.abs(x) < 2.6, .13, 2, h, .5)


def kutir_andar():
    """Inside the old couple's hut at night: cot, lantern, clay walls."""
    stage.world((.20, .28, .48), .10)
    mud = P("clay_plaster", 2.0, 1.6, tint=(.98, .78, .56), bright=1.05, dirt=.30)
    ground(5, P("dirt_floor", 2.6, 1.0, bright=1.0), n=4, center=(0, 1))
    box((0, 2.9, 1.5), (7, .25, 3.2), mud, .03), box((-2.7, 0, 1.5), (.25, 7, 3.2), mud, .03), box((2.7, 0, 1.5), (.25, 7, 3.2), mud, .03)
    for x in np.arange(-2.4, 2.6, .62):
        cyl((x, -3, 2.55), (x, 3, 2.75), .05, P("bark_brown_02", .8, 1.2, bright=.8), 14)
    box((0, 0, 2.86), (6, 7, .10), P("reed_roof_04", 1.5, 1.4, bright=.8), 0)
    charpai(-.75, 1.85, 0)
    lalten((1.12, 2.02, .42), 1.1, 44)
    box((1.12, 2.02, .21), (.46, .40, .42), P("old_planks_02", 1.0, 1.0), .01)
    pot((1.95, 2.35, 0), .22, "clay"), pot((1.72, 1.95, 0), .15, "clay"), pot((1.95, 2.35, .36), .12, "brass")
    for k, z in enumerate((1.55, 1.95)):                                 # shelf with vessels
        box((-1.75, 2.66, z), (1.15, .24, .035), P("old_planks_02", .8, 1.0), .006)
        for i in range(4):
            pot((-2.15+i*.26, 2.66, z+.02), .055+.012*((i+k) % 3), ("brass", "steel", "clay")[(i+k) % 3])
    lamp((.35, 2.66, 1.52), .06, 7), box((.35, 2.68, 1.49), (.30, .16, .04), P("dark_wood", .5, 1), .005)
    box((1.75, 2.76, 1.72), (.62, .04, .62), emit("moonwin", (.10, .19, .46), .55), 0)
    for e in (-.16, 0, .16):
        cyl((1.75+e, 2.70, 1.41), (1.75+e, 2.70, 2.03), .012, P("dark_wood", .5, 1), 8)
    area((1.9, 2.2, 2.4), (-.6, 1.2, .3), .7, 60, (.45, .62, 1)), area((1.6, -2.7, 1.9), (0, 2, .8), 1.8, 110, (1, .70, .42)), area((-2.2, -1.5, 2.3), (0, 2.4, 1), 1.2, 34, (.50, .64, 1))


def ghat():
    """Broad stone river steps at sunrise, boats and floating lamps."""
    surround("lakeside_sunrise", 18, 1.0, sun=(34, 9), sun_color=(1, .60, .30), sun_power=3.0)
    _ghat(True)


def ghat_raat():
    """The same steps after dusk, alive with lamps."""
    surround("lakeside_night", -20, .9, sun=(-30, 30), sun_color=(.55, .70, 1), sun_power=.35, night=False)
    _ghat(False)


def _ghat(day):
    bpy.context.scene["mirror"] = 1.0
    tag(water(60, 0, (0, 57), (.010, .028, .034), .30, 1.0, .05, n=6), WATER)
    st = P("large_sandstone_blocks_01", 2.4, 1.4, tint=(1, .86, .74), bright=.95, dirt=.35)
    for i in range(9):
        box((0, -3.4+i*.46, 1.02-i*.145), (26, .48, .16), st, .02)
    box((0, -8.2, .95), (26, 9.2, .30), st, .02)
    rng = np.random.default_rng(4)
    for s in (-1, 1):                                                    # small shrine pavilions on the steps
        x = s*6.2
        box((x, 1.2, .35), (2.6, 2.6, 1.3), st, .03)
        for a in (-.95, .95):
            for b in (-.95, .95):
                lathe([(.16, 0), (.16, .12), (.10, .2), (.095, 1.55), (.17, 1.75), (.17, 1.85)], (x+a, 1.2+b, 1.0), st, 28)
        box((x, 1.2, 2.93), (2.5, 2.5, .18), st, .03)
        lathe([(1.05, 0), (1.10, .12), (.98, .55), (.62, .98), (.22, 1.22), (.26, 1.30), (.08, 1.42), (.10, 1.52), (0, 1.75)], (x, 1.2, 3.0), P("red_plaster_weathered", 1.6, 1, tint=(1, .32, .10), bright=1.4), 56, 16, .04)
    for x, y, s, r in ((-2.6, 5.2, 1.0, .35), (3.6, 8.6, 1.1, -.5), (-5.6, 13, 1.1, .15), (6.8, 18, 1.1, .4)):
        boat((x, y, .10), s, r)
    reskin({k: P("old_planks_02", 1.6, 1.2, tint=(.85, .62, .45), bright=.8, dirt=.3) for k in ("boat", "wood", "bt", "hull", "plank")})
    for i in range(4 if day else 7):
        for x in np.arange(-4.6, 4.7, .52 if not day else .95):
            if rng.random() < (.55 if day else .85):
                lamp((x+rng.normal()*.10, -3.38+i*.46, 1.10-i*.145), .075, .9)
    leafc = P("leafy_grass", .3, .5, tint=(.5, .8, .3))
    for _ in range(40 if day else 130):
        x, y = rng.uniform(-9, 9), 1.2+abs(rng.normal())*(8 if day else 11)
        lathe([(0, 0), (.09, .005), (.13, .035), (.12, .035), (0, .012)], (x, y, .01), leafc, 14)
        f = lathe([(0, 0), (.15, .20), (.20, .42), (.13, .82), (0, 1.4)], (x, y, .035), emit("flame", (1, .36, .05), 4.5), 10)
        f.scale = (.055,)*3
    for i in range(6 if day else 14):
        point((rng.uniform(-6, 6), 2+i*1.4, .35), 3.5, (1, .46, .15), .1)
    if not day:
        area((0, -9, 4), (0, 0, .5), 4, 26, (.60, .72, 1))


def kamal_talab():
    """Lotus pond before a small white-and-saffron shrine."""
    surround("champagne_castle_1", -100, 1.0, sun=(-104, 32), sun_color=(1, .80, .54), sun_power=6.5)
    tag(water(20, 0, (0, 10), (.010, .034, .026), .06, 1.6, .03, n=6), WATER)
    edge = lambda x, y: -.55+.95*smoothstep(6.3, 7.3, np.sqrt((x/1.15)**2+(y-5.5)**2))
    soil(40, P("sparse_grass", 3.5, 1.0, bright=.95), .06, 240, (0, 30), edge)
    tag(grasses(2600, (-7, 7, -5.5, -1.2), (.07, .13, .03), lambda x, y: (edge(x, y) < .22) | np.any([np.hypot(x-a, y-b) < 1.9 for a, b in [(0, -4.4), (-2.2, -0.9), (2.6, -2.2)]], 0), .085, 9, edge, .35), LEAF)
    st = P("stone_tiles_02", 2.0, 1.1, bright=1.1, dirt=.2)
    for i in range(5):
        box((0, 11.4+i*.42, .02+i*.16), (6.4, .46, .18), st, .02)
    temple((0, 17.4, .70), .48), reskin(temple_skin((.99, .96, .90)))
    rng = np.random.default_rng(6)
    pads, k = [], 0
    while len(pads) < 230 and k < 9000:
        k += 1
        x, y, q = rng.uniform(-7, 7), rng.uniform(-2.2, 11), rng.uniform(.14, .34)
        if np.hypot(x/1.15, y-5.5) > 6.0 or (abs(x) < .5+.09*(y+3) and rng.random() < .9):
            continue
        if all((x-a)**2+(y-b)**2 > ((q+c)*.86)**2 for a, b, _, c in pads):
            pads.append((x, y, .015, q))
    tag(lily_pads(pads, noise_mat("pad", (.030, .10, .025), (.075, .19, .045), 6, .35, .25)), 0)
    for i, (x, y, _, q) in enumerate(pads):
        if i % 5 == 0:
            lotus((x+.05, y, .05), rng.uniform(.13, .20), (.80, .16, .34) if i % 10 else (.88, .66, .68))
    grasses(9000, (-9, 9, 9, 20), (.09, .17, .03), lambda x, y: (np.abs(x) < 3.5) | (np.hypot(x/1.15, y-5.5) < 6.8), .30, 1, lambda x, y: 0*x+.38, .25)


def morcha():
    """Burma front at night: sandbag trench, stakes and wire, a burning horizon."""
    surround("dikhololo_night", -96, .55, sun=(20, 12), sun_color=(1, .45, .16), sun_power=.5, night=True)
    h = lambda x, y: .22*(vnoise(x/2.2+5, y/2.2+5, 6)-.5)-.75*np.exp(-((y+.6)/.8)**2)
    soil(18, P("brown_mud_02", 3.0, 1.6, bright=.75), .05, 260, (0, 8), h)
    soil(60, P("brown_mud_02", 7, 1.0, bright=.6), .4, 90, (0, 85), scale=7)
    bag = P("hessian_380", .5, 1.8, tint=(.80, .68, .48), bright=.85, dirt=.4)
    g = Grid((-.42, -.26, -.16), (.42, .26, .16), .025)
    base = make_mesh("bag", *g.mesh(g.ellipsoid((0, 0, 0), (.34, .185, .105))+.012*np.sin(15*g.x)), bag)
    base.location = (0, -300, 0)
    rng = np.random.default_rng(2)
    for lay in range(6):
        for k in range(22):
            o = link(bpy.data.objects.new("b", base.data))
            o.location = (-6.5+k*.61+(.30 if lay % 2 else 0)+rng.normal()*.03, .55+rng.normal()*.03, .02+lay*.18)
            o.rotation_euler = (rng.normal()*.05, rng.normal()*.06, rng.normal()*.09)
    wd = P("bark_brown_01", .6, 1.2, bright=.6)
    for x in np.arange(-7, 8, 1.7):
        cyl((x, 3.6, -.2), (x+rng.normal()*.15, 3.6, 1.15), .04, wd, 10)
    ir = P("rusty_metal_02", .3, .5, bright=.6, Metallic=.6)
    for z in (.45, .75, 1.05):
        pts = [(x, 3.6+.03*np.sin(x*7), z+.04*np.sin(x*3+z)) for x in np.arange(-7, 7.2, .2)]
        for a, b in zip(pts, pts[1:]):
            cyl(a, b, .006, ir, 5)
    for i in range(6):
        cyl((-2.2+rng.normal()*.2, -.55, -.4+i*.0), (-2.2, .35, .75), .02, wd, 8) if i == 0 else None
    box((2.1, -.25, -.45), (.75, .45, .40), P("green_rough_planks", .8, 1.0, bright=.7), .015), lalten((2.1, -.25, -.25), 1.0, 30)
    area((3, 12, 2.4), (0, 0, .8), 7, 2600, (1, .40, .12)), area((-5, -5.5, 4.5), (0, 1, .4), 4, 260, (.50, .66, 1)), area((4.5, -4.5, 2.2), (0, 1, .3), 2.5, 90, (1, .52, .24))
    for i in range(8):
        x, y = rng.uniform(-9, 9), rng.uniform(9, 15)
        for j in range(5):
            f = lathe(curve([(0, 0), (.22, .16), (.26, .32), (.15, .62), (0, 1)]), (x+rng.normal()*.3, y, 0), emit("fire", (1, .19, .014), 1.5), 12)
            q = rng.uniform(.3, .9)
            f.scale = (q*.6, q*.4, q)


def rail_dibba():
    """Third-class railway carriage of the 1930s: slatted benches, open windows, green and cream paint."""
    surround("lonely_road_afternoon", -92, 1.0, sun=(-70, 26), sun_color=(1, .84, .60), sun_power=4.2)
    gr = P("green_rough_planks", 1.6, .8, tint=(.75, .92, .78), bright=1.05, dirt=.2)
    cr = P("painted_worn_brick" if False else "beige_wall_001", 2.0, .4, tint=(.98, .90, .72), bright=1.1, dirt=.2)
    wd, sl = P("dark_wood", 1.2, .9), P("brown_planks_03", 1.2, .9, bright=1.05)
    box((0, 1.5, -.04), (2.9, 9, .08), P("old_planks_02", 1.4, 1.0, bright=.9), 0)
    for s in (-1, 1):
        box((s*1.45, 1.5, .42), (.08, 9, .84), gr, 0), box((s*1.45, 1.5, 1.98), (.08, 9, .42), cr, 0)
        for y in np.arange(-2.6, 6.2, .98):
            box((s*1.45, y, 1.30), (.09, .26, 1.0), gr, .008)
        box((s*1.40, 1.5, .87), (.14, 9, .05), wd, .008)
        for y in np.arange(-2.1, 6.0, .98):                              # window bars
            for z in (1.02, 1.17, 1.32, 1.47, 1.62):
                cyl((s*1.45, y-.38, z), (s*1.45, y+.38, z), .009, P("rusty_metal_02", .4, .5, bright=.8, Metallic=.7), 8)
    a = np.linspace(-1, 1, 25)
    v = [(1.49*x, y, 2.18+.34*(1-x*x)) for y in (-3, 6) for x in a]
    make_mesh("roof", v, [(i, i+1, 26+i, 25+i) for i in range(24)], cr)
    for y in np.arange(-2.6, 6, .98):
        for i in range(24):
            cyl((1.47*a[i], y, 2.14+.34*(1-a[i]**2)), (1.47*a[i+1], y, 2.14+.34*(1-a[i+1]**2)), .022, wd, 8)
    for y, f in ((.55, 1), (2.25, -1), (4.0, 1), (5.6, -1)):              # facing benches, both sides of the aisle
        for s in (-1, 1):
            x = s*.90
            for k in range(6):
                box((x, y-f*(.05+.075*k)+.2*f, .44), (.98, .062, .03), sl, .006)
            for k in range(7):
                box((x, y+f*.24, .56+.085*k), (.98, .03, .062), sl, .006)
            for e in (-.46, .46):
                box((x+e, y+.02*f, .22), (.05, .44, .44), wd, .008), box((x+e, y+f*.25, .62), (.05, .05, 1.16), wd, .008)
            box((x, y+f*.10, 1.86), (.98, .42, .03), sl, .006)               # luggage rack
    for x, y, z, c, s in ((-.95, 2.2, 1.88, (.45, .16, .08), (.55, .34, .20)), (.88, 4.05, 1.88, (.20, .24, .16), (.5, .32, .22)), (.95, .5, 1.88, (.62, .48, .30), (.45, .30, .18))):
        box((x, y, z+s[2]/2), s, P("fabric_leather_01", .6, .8, tint=c, bright=1.4), .02)
    cyl((0, 1.6, 2.50), (0, 1.6, 2.32), .02, wd, 8), lathe([(.05, 0), (.10, .03), (.06, .10), (0, .11)], (0, 1.6, 2.24), emit("bulb", (1, .82, .55), 3), 20)
    area((0, -2.8, 1.9), (0, 2, .8), 1.2, 190, (1, .92, .80)), area((0, 1.5, 2.4), (0, 2.2, 0), 2.2, 60, (1, .90, .76)), area((0, 5.4, 1.9), (0, 2, 1), 1.2, 60, (.86, .92, 1))


def station():
    """Small country platform: iron-pillared shed, bench, clock, luggage, rails running off."""
    surround("bloem_train_track_cloudy", 22, 1.1, sun=(-120, 40), sun_color=(1, .92, .80), sun_power=2.6)
    ground(40, P("gravel_ground_01", 3, 1.2, bright=.95), lambda x, y: 0*x-.95, 6, center=(0, 30))
    pl = P("concrete_floor_worn_001", 3.2, 1.0, bright=1.0, dirt=.25)
    box((-7.2, 18, -.48), (16, 50, .96), pl, .03), box((.72, 18, -.02), (.30, 50, .06), P("red_plaster_weathered", 1.5, .6, tint=(1, .9, .8), bright=1.7, sat=.1), .01)
    wd, ir = P("dark_wood", 1.4, 1.0), P("green_metal_rust", 1.6, .8, bright=.8)
    for y in np.arange(2.0, 30, 4.2):
        lathe([(.16, 0), (.16, .22), (.085, .34), (.075, 2.75), (.12, 2.9), (.12, 3.0)], (-1.35, y, 0), ir, 28)
        cyl((-1.35, y, 2.95), (.55, y, 3.35), .035, ir, 10), cyl((-1.35, y, 2.95), (-3.5, y, 3.35), .035, ir, 10), cyl((-1.35, y, 2.4), (-.35, y, 3.12), .022, ir, 8)
    make_mesh("shed", [(.95, 0, 3.30), (.95, 32, 3.30), (-1.6, 0, 3.75), (-1.6, 32, 3.75), (-4.6, 0, 3.35), (-4.6, 32, 3.35)], [(0, 1, 3, 2), (2, 3, 5, 4)], P("corrugated_iron_02", 2.2, 1.2, bright=.9), smooth=False)
    wl = P("large_red_bricks", 2.0, 1.1, bright=.9)
    box((-5.0, 16, 1.8), (.4, 32, 3.6), wl, 0)
    for y in (4.2, 9.2, 14.2):
        door(-4.78, y, 0, 1.2, 2.2, (.62, .82, .60), rz=np.pi/2)
    for y in (3.4, 8.2):
        for k in range(6):
            box((-3.95+.075*k, y, .45), (.06, 1.7, .035), wd, .006)
        for k in range(5):
            box((-4.12, y, .58+.095*k), (.03, 1.7, .07), wd, .006)
        for e in (-.75, .75):
            box((-3.80, y+e, .22), (.44, .06, .44), ir, .01)
    for x, y, z, s, c in ((-1.95, 1.6, 0, (.62, .40, .42), (.40, .15, .08)), (-2.0, 1.62, .42, (.50, .34, .22), (.22, .26, .18)), (-2.6, 1.8, 0, (.46, .34, .30), (.60, .46, .28))):
        box((x, y, z+s[2]/2), s, P("fabric_leather_01", .6, .8, tint=c, bright=1.4), .02, .15)
    lathe([(0, .05), (.24, .05), (.26, .03), (.27, 0), (.25, -.03), (0, -.03)], (-1.35, 5.95, 2.45), wd, 48, rx=np.pi/2)
    lathe([(0, 0), (.22, 0)], (-1.35, 5.89, 2.45), mat("dial", (.82, .78, .66), .5), 48, rx=np.pi/2)
    for a, L in ((.9, .13), (-1.2, .18)):
        cyl((-1.35, 5.88, 2.45), (-1.35+L*np.sin(a), 5.88, 2.45+L*np.cos(a)), .007, mat("hand", (.01, .01, .01), .5), 6)
    area((-1.6, -5, 1.6), (-2.2, 6, 2.0), 3.5, 620, (1, .95, .88)), area((-2.0, 8, .4), (-2.2, 8, 3.5), 6, 340, (1, .92, .84))
    st, sp, gv = P("rusty_metal_02", .6, .5, bright=.9, Metallic=.8), P("medieval_wood", 1.2, 1.2, bright=.7), P("gravel_ground_01", 2, 1.5)
    box((2.9, 20, -.86), (2.7, 60, .22), gv, .08)
    for dx in (-.55, .55):
        box((2.9+dx, 20, -.58), (.07, 60, .13), st, .01)
    for y in np.arange(-8, 46, .62):
        box((2.9, y, -.72), (1.75, .22, .12), sp, .015)


# ------------------------------------------------------------------ insert shots: things that carry the story
def table(m=None, wall=None, key=(-1.1, -.7, 1.3), power=26, color=(1, .84, .62), fill=5):
    stage.world((.40, .48, .66), .10)
    ground(3, m or P("dark_wood", .9, 1.0), n=4)
    if wall:
        box((0, 1.6, 1.0), (6, .1, 3), wall, 0)
    area(key, (0, 0, .05), .5, power, color), area((1.4, -.9, .8), (0, 0, .1), 1.0, fill, (.70, .82, 1)), area((.4, 1.2, 1.0), (0, 0, .1), .5, power*.5, (1, .80, .55))


def v_mala():
    """Prayer beads on an open holy book."""
    table(P("rough_linen", .5, 1.0, tint=(1.0, .42, .10), bright=1.2, sat=.4))
    pg = P("beige_wall_001", .6, .3, tint=(.98, .90, .72), bright=1.25)
    for s in (-1, 1):
        n = 24
        x = np.linspace(0, .21, n)
        z = .030+.012*np.sin(np.pi*np.clip(x/.12, 0, 1))-.004*x/.21
        v = [(s*a, y, b) for y in (-.15, .15) for a, b in zip(x, z)]
        make_mesh("page", v, [(i, i+1, n+i+1, n+i) for i in range(n-1)], pg)
        box((s*.107, 0, .013), (.214, .302, .024), P("beige_wall_001", .1, .4, tint=(.90, .80, .60)), .002)
        ink = mat("ink", (.030, .018, .012), .8)
        rng = np.random.default_rng(3+s)
        for r in range(13):                                                # rows of script, suggested rather than legible
            y = .118-r*.0185
            a = .028
            while a < .185:
                w = rng.uniform(.010, .030)
                zz = lambda q: np.interp(q, x, z)+.0006
                make_mesh("w", [(s*a, y, zz(a)), (s*min(a+w, .19), y, zz(min(a+w, .19))), (s*min(a+w, .19), y-.0012, zz(min(a+w, .19))), (s*a, y-.0012, zz(a))], [(0, 1, 2, 3)], ink, smooth=False)
                for k in np.arange(a+.002, min(a+w, .188), .0042):
                    h_ = rng.uniform(.004, .008)
                    make_mesh("w", [(s*k, y, zz(k)), (s*(k+.0011), y, zz(k)), (s*(k+.0011), y-h_, zz(k)), (s*k, y-h_, zz(k))], [(0, 1, 2, 3)], ink, smooth=False)
                a += w+rng.uniform(.004, .008)
    t = np.linspace(0, 2*np.pi, 55)[:-1]
    p = np.c_[.095+.115*np.cos(t)+.02*np.cos(3*t), -.075+.085*np.sin(t)+.012*np.sin(2*t+1), np.full(54, .052)]
    p[:, 2] = np.where(p[:, 1] < -.152, .0075, .050)
    rud = P("bark_brown_01", .05, 1.4, tint=(.85, .42, .25), bright=.9)
    g = Grid((-1.2,)*3, (1.2,)*3, .13)
    v, f = g.mesh(g.sphere((0, 0, 0), .92)+.12*np.sin(7*g.x)*np.sin(7*g.y)*np.sin(7*g.z))
    V = (v[None]*.0062+p[:, None]).reshape(-1, 3)
    make_mesh("rudraksha", V, (f[None]+np.arange(54)[:, None, None]*len(v)).reshape(-1, 3), rud)
    beads(np.array([[-.21, .17, .015], [-.185, .19, .015], [-.235, .185, .015]]), .016, mat("mg1", (.80, .19, .004), .75))


def v_diya():
    """One lamp in the dark."""
    stage.world((.05, .07, .14), .15)
    ground(3, P("large_sandstone_blocks_01", .9, 1.3, bright=.8, dirt=.3), n=4)
    lamp((0, 0, 0), .055, 1.5)
    rng = np.random.default_rng(1)
    for i in range(11):
        lamp((rng.uniform(-.9, .9), .45+i*.17, 0), .05, .5)
    beads(np.c_[rng.uniform(-.35, .35, 26), rng.uniform(-.16, .25, 26), np.full(26, .010)], .011, mat("mg2", (.80, .40, .008), .75))
    area((.5, 1.0, .8), (0, 0, 0), .4, .8, (.5, .66, 1))


def v_ghanti():
    """Temple bells against the hills."""
    surround("pizzo_pernice", 20, 1.0, sun=(-50, 32), sun_color=(1, .86, .62), sun_power=3.4)
    box((0, .1, 3.02), (4, .22, .24), P("dark_wood", 1.0, 1.0), .02)
    for x, z, s in ((0, 1.62, 1.75), (-.62, 1.95, 1.2), (.60, 1.86, 1.3), (-1.15, 1.75, 1.35), (1.15, 2.05, 1.1)):
        bell((x, .1, z), s, 2.9-z-.3*s)
    garland((-1.9, -.05, 2.92), (1.9, -.05, 2.92), .28, .04, 90)


def v_ghee():
    """Brass pot and ladle beside glowing ghee lamps: the river-water miracle."""
    table(P("dirt_floor", 1.4, 1.0), P("medieval_red_brick", 1.4, 1.2, bright=.6), (-1.2, -.8, 1.2), 22, (1, .74, .45), 2)
    for o in bpy.context.scene.objects:                                  # the back light would mirror as white glare in the ghee
        if o.type == "LIGHT" and o.location.y > 1:
            o.visible_glossy = False
    pot((-.06, .10, 0), .16, "brass")
    lathe([(0, .235), (.082, .235)], (-.06, .10, 0), mat("gheetop", (.78, .42, .05), .06), 40)
    b = brass(.4)
    lathe([(0, 0), (.055, .004), (.105, .030), (.128, .066), (.132, .066), (.108, .024), (0, -.004)], (.23, -.10, .006), b, 48)
    lathe([(0, .045), (.112, .045)], (.23, -.10, .006), mat("gheetop", (.78, .42, .05), .06), 40)
    cyl((-.02, .06, .235), (.17, -.16, .44), .006, b, 12)
    for x, y in ((-.30, -.12), (.02, -.24), (.42, .10)):
        lamp((x, y, 0), .042, .7)


def v_chitthi():
    """A letter beside a lantern."""
    table(P("old_planks_02", .9, 1.0, bright=.9), P("clay_plaster", 1.6, 1.4, tint=(.98, .78, .56), dirt=.3), (-.9, -.6, .9), 13, (1, .72, .42), 4)
    pp = P("beige_wall_001", .5, .4, tint=(.96, .86, .66), bright=1.2, dirt=.25)
    n = 22
    X, Y = np.meshgrid(np.linspace(-.105, .105, n), np.linspace(-.15, .15, n), indexing="ij")
    Z = .004+.010*np.abs(np.sin(Y*21))*(np.abs(X)/.105)**2+.004*(np.abs(Y) < .006)
    v = np.stack([X, Y, Z], -1).reshape(-1, 3)
    i = np.arange((n-1)*n).reshape(n-1, n)[:, :-1].ravel()
    o = make_mesh("letter", v, np.c_[i, i+n, i+n+1, i+1], pp)
    o.location, o.rotation_euler.z = (.03, -.08, 0), .16
    ink = mat("ink", (.020, .024, .085), .7)
    rng = np.random.default_rng(5)
    for r in range(14):
        y, a = .125-r*.0175, -.088
        while a < .070+.02*rng.random():
            w = rng.uniform(.008, .022)
            q = [(a, y), (a+w, y+rng.normal()*.0006), (a+w, y-.0012), (a, y-.0012)]
            for k in np.arange(a+.001, a+w, .0036):
                h_ = rng.uniform(.003, .007)
                m = make_mesh("w", [(k, y, .0155), (k+.0009, y, .0155), (k+.0009+rng.normal()*.001, y-h_, .0155), (k+rng.normal()*.001, y-h_, .0155)], [(0, 1, 2, 3)], ink, smooth=False)
                m.location, m.rotation_euler.z = (.03, -.08, 0), .16
            m = make_mesh("w", [(*p, .0155) for p in q], [(0, 1, 2, 3)], ink, smooth=False)
            m.location, m.rotation_euler.z = (.03, -.08, 0), .16
            a += w+.005
    lalten((-.20, .16, 0), .8, 5)
    cyl((.17, -.16, .006), (.21, .02, .006), .004, P("dark_wood", .2, 1), 10)


def v_prasad():
    """Leaf plate of puri, sabzi and a malpua: the bhandara meal."""
    table(P("terracotta_floor_tiles", .9, 1.0), None, (-1.0, -.6, 1.3), 24, (1, .88, .68), 6)
    lf = noise_mat("pattal", (.030, .075, .014), (.085, .150, .030), 14, .42, .25, bscale=60)
    r = np.linspace(0, 1, 12)
    a = np.linspace(0, 2*np.pi, 73)[:-1]
    v = [(q*.17*(1+.05*np.cos(9*t)*q), 0, 0) for q in r for t in a]
    v = [(q*.17*(1+.03*np.cos(8*t)*q)*np.cos(t), q*.17*(1+.03*np.cos(8*t)*q)*np.sin(t), .004+.030*q**4+.0022*np.abs(np.sin(8*t))*q) for q in r for t in a]
    make_mesh("pattal", v, [(i*72+j, i*72+(j+1) % 72, (i+1)*72+(j+1) % 72, (i+1)*72+j) for i in range(11) for j in range(72)], lf)
    pu = P("flour", .12, 1.2, tint=(.92, .52, .16), bright=1.0, sat=.6)
    rng = np.random.default_rng(2)
    for i in range(6):
        o = lathe([(0, -.004), (.050, -.003), (.058, .002), (.050, .012), (.02, .016), (0, .015)], (-.055+rng.normal()*.010, .035+rng.normal()*.010, .012+i*.012), pu, 40)
        o.rotation_euler = (rng.normal()*.10, rng.normal()*.10, 0)
    mp = P("flour", .1, 1.6, tint=(.72, .32, .08), bright=.9, sat=.7)
    for i in range(3):
        lathe([(0, 0), (.040, 0), (.044, .004), (.036, .010), (0, .009)], (.070, .060-.03*i, .010+i*.007), mp, 40)
    cu = mat("curry", (.42, .13, .012), .18)
    add_bump(cu, 30, .8, 4, .004)
    lathe([(0, .020), (.035, .017), (.050, .006), (.052, 0)], (.045, -.075, .006), cu, 40)
    for i in range(16):
        o = rock(i % 4, mat("aloo", (.70, .42, .07), .35), .12)
        o.location, o.scale = (.045+rng.normal()*.020, -.075+rng.normal()*.020, .024), (rng.uniform(.007, .012),)*3
    pot((-.24, .20, 0), .075, "steel"), lamp((.26, .20, 0), .04, .6)


def v_kambal():
    """The folded plaid blanket on a cot in lamplight."""
    import outfit
    table(P("dirt_floor", 1.4, 1.0), P("clay_plaster", 1.6, 1.5, tint=(.98, .78, .56), bright=.9, dirt=.35), (-1.3, -.9, 1.5), 40, (1, .74, .45), 7)
    charpai(0, .35, 0)
    m = outfit.wool_material(23.0, 14.0)
    rng = np.random.default_rng(5)
    for k in range(5):
        w, d, t = .62-.012*k, .44-.010*k, .040
        nx, ny = 60, 44
        X, Y = np.meshgrid(np.linspace(-w/2, w/2, nx), np.linspace(-d/2, d/2, ny), indexing="ij")
        ex, ey = np.clip((np.abs(X)-w/2+.03)/.03, 0, 1), np.clip((np.abs(Y)-d/2+.03)/.03, 0, 1)
        Z = t*(1-.5*np.maximum(ex, ey)**2.5)+.006*(vnoise(X*9+k, Y*9, 3)-.5)
        v = np.stack([X, Y, Z], -1).reshape(-1, 3)
        i = np.arange((nx-1)*ny).reshape(nx-1, ny)[:, :-1].ravel()
        o = make_mesh("fold", v, np.c_[i, i+ny, i+ny+1, i+1], m)
        l = o.data.uv_layers.new(name="UV")
        li = np.empty(len(o.data.loops), np.int32)
        o.data.loops.foreach_get("vertex_index", li)
        uv = np.stack([.30+.02*k+X.ravel()*10/23, .35+.03*k+Y.ravel()*10/14], 1)[li]
        l.data.foreach_set("uv", uv.astype(np.float32).ravel())
        s = o.modifiers.new("s", "SOLIDIFY")
        s.thickness = .036
        o.location, o.rotation_euler.z = (.02+rng.normal()*.006, .35+rng.normal()*.006, .44+k*.041), rng.normal()*.015
    lalten((.70, .75, .0), 1.2, 7)


def v_khadau():
    """Wooden sandals on a doorstep with flowers."""
    table(P("stone_tiles_02", 1.0, 1.1, bright=1.05), P("plastered_wall_04", 1.4, 1.0, tint=(.98, .86, .66), bright=1.2, dirt=.3), (-1.4, -.5, 1.0), 30, (1, .80, .54), 5)
    wd = P("dark_wood", .4, 1.0, bright=1.15)
    for s in (-1, 1):
        g = Grid((-.07, -.15, -.01), (.07, .15, .06), .003)
        w = .036+.012*np.cos((g.y-.05)*14)
        d = np.maximum(np.maximum(np.abs(g.x)-w, np.abs(g.y)-.125), np.abs(g.z-.040)-.010)
        d = np.minimum(d, np.maximum(np.maximum(np.abs(g.x)-.036, np.abs(g.y-.075)-.010), np.abs(g.z-.020)-.022))
        d = np.minimum(d, np.maximum(np.maximum(np.abs(g.x)-.034, np.abs(g.y+.085)-.010), np.abs(g.z-.020)-.022))
        o = make_mesh("khadau", *g.mesh(d), wd)
        o.location, o.rotation_euler.z = (s*.075, 0, 0), -s*.08
        lathe([(0, 0), (.0075, 0), (.0055, .030), (.013, .036), (.014, .044), (0, .050)], (s*.075-s*.004, .068, .050), wd, 28)
    rng = np.random.default_rng(4)
    beads(np.c_[rng.uniform(-.28, .28, 34), rng.uniform(-.20, .22, 34), np.full(34, .013)], .014, mat("mg2", (.80, .40, .008), .75))
    beads(np.c_[rng.uniform(-.28, .28, 22), rng.uniform(-.20, .22, 22), np.full(22, .013)], .014, mat("mg1", (.80, .19, .004), .75))
    lamp((-.24, .16, 0), .045, .6)


def v_ticket():
    """A railway ticket and coins on a wooden bench."""
    table(P("dark_wood", .30, .5, bright=1.2), None, (-.5, -.4, .6), 16, (1, .86, .64), 6)
    cd = P("beige_wall_001", .3, .3, tint=(.90, .74, .46), bright=1.15, dirt=.2)
    for i, (x, y, r) in enumerate(((0, 0, .20), (.055, .040, -.28))):
        box((x, y, .0022+.0026*i), (.066, .036, .0020), cd, .0004, r)
        o = sign("रेल टिकट\nप्रथम श्रेणी\nसंख्या ०१९४%d" % (2+i), (x, y, .0034+.0026*i), (.058, .030), (58, 26, 16), (226, 196, 138), r)
        o.rotation_euler = (-np.pi/2, 0, r)
    cp = P("metal_plate", .1, .6, tint=(.82, .46, .24), bright=1.3, sat=.3, rough=.35, Metallic=1.0)
    for x, y, z in ((-.070, .034, 0), (-.052, .010, .0024), (-.080, .000, 0), (.090, -.030, 0)):
        lathe([(0, 0), (.0125, 0), (.0128, .0010), (.0125, .0022), (.0112, .0019), (0, .0019)], (x, y, z), cp, 48)


SETS = {k: v for k, v in list(globals().items()) if callable(v) and k in (
    "dham dham_sanjh dwar kuti baramda rasoi gaon kutir kutir_andar ghat ghat_raat kamal_talab morcha rail_dibba station "
    "v_mala v_diya v_ghanti v_ghee v_chitthi v_prasad v_kambal v_khadau v_ticket").split()}


# ------------------------------------------------------------------ shooting
def mirror(rgb, ren, sky, water, horizon, amount):
    """Reflect the photographed sky in 3D water, rippled by the waves of the render itself."""
    H, W = water.shape
    k = W/1188
    lum = ren.mean(2)
    m = cv2.GaussianBlur(water, (0, 0), 26*k)+1e-3
    ripple = np.clip(lum/(cv2.GaussianBlur(lum*water, (0, 0), 26*k)/m+1e-3)-1, -.65, .9)*water
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    d = np.maximum(Y-horizon, 0)
    src = cv2.GaussianBlur(sky, (0, 0), 3*k, sigmaY=16*k)
    img = cv2.remap(src, X, np.maximum(horizon-d-2-ripple*(20*k+.35*d), 0).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    img = img*(.90+.42*ripple)[..., None]*np.array((.97, .95, .94), np.float32)
    w = cv2.GaussianBlur(water, (0, 0), .8)*np.clip(.92*np.exp(-d/(.17*H))+.16, 0, .95)*amount
    return rgb*(1-w[..., None])+img*w[..., None]


def shoot(name, view, q, preview=None, samples=13):
    """Render one camera of the current set and store it as a plate."""
    import OpenEXR
    s = bpy.context.scene
    W, H = (297, 528) if preview else (panos.W, panos.H)
    r = s.render
    r.resolution_x, r.resolution_y = W, H
    r.film_transparent = True
    s.cycles.samples = 14 if preview else samples
    s.cycles.adaptive_threshold, s.cycles.use_light_tree = .07, False
    vl = bpy.context.view_layer
    vl.use_pass_z = vl.use_pass_object_index = True
    cam, look = np.array(q["cam"], float), np.array(q["look"], float)
    lens = q.get("lens", 26)
    c = stage.camera(cam, look, lens, dof=q.get("dof"), fstop=q.get("fstop", 2.0))
    outdoors = "pano" in s
    c.data.clip_start = .01
    tmp = tempfile.mkdtemp()
    png, exr = os.path.join(tmp, "a.png"), os.path.join(tmp, "a.exr")
    bpy.ops.render.render()
    im = bpy.data.images["Render Result"]
    f = r.image_settings
    f.file_format, f.color_mode, f.color_depth = "PNG", "RGBA", "8"
    im.save_render(png, scene=s)
    d = look-cam
    yaw, pitch = np.degrees(np.arctan2(d[0], d[1])), np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1])))
    fpx = lens/36*H
    hfov = 2*np.degrees(np.arctan(W/2/fpx))
    a = cv2.imread(png, cv2.IMREAD_UNCHANGED).astype(np.float32)/255
    al = a[..., 3:]
    if "pano" in s:
        bg = panos.cut(panos.pano(s["pano"]), s["yaw"]+yaw, pitch, hfov, W, H).astype(np.float32)/255
        if s["night"]:
            bg = bg*.85
        if q.get("dof"):
            bg = cv2.GaussianBlur(bg, (0, 0), q.get("bg_blur", 9)*W/1188)
    else:
        bg = np.zeros_like(a[..., :3])
    f.media_type = "MULTI_LAYER_IMAGE"
    f.file_format, f.color_depth = "OPEN_EXR_MULTILAYER", "32"
    im.save_render(exr, scene=s)
    f.media_type = "IMAGE"
    f.file_format, f.color_mode, f.color_depth = "PNG", "RGBA", "8"
    ch = {}
    with OpenEXR.File(exr) as e:
        for p in e.parts:
            for k, v in p.channels.items():
                ch[k] = np.asarray(v.pixels)
    z = next(v for k, v in ch.items() if "Depth" in k or k.endswith(".Z") or "Z." in k)
    ix = next(v for k, v in ch.items() if "Index" in k)
    z, ix = z.reshape(H, W, -1)[..., 0], ix.reshape(H, W, -1)[..., 0]
    if outdoors:
        rows = np.arange(H, dtype=np.float32)[:, None]
        p = np.radians(pitch)
        height = cam[2]+z*(np.sin(p)-(rows-H/2)/fpx*np.cos(p))                            # metres above the ground at every pixel
        t = np.clip((z-22)/22, 0, 1)
        land = (np.abs(height) < .5) & (z < 1e4) & (ix < .5)
        al = al*(1-(t*t*(3-2*t)*cv2.GaussianBlur(land.astype(np.float32), (0, 0), 1.2))[..., None])
    rgb = a[..., :3]*al+bg*(1-al)
    if outdoors and s.get("mirror"):
        rgb = mirror(rgb, a[..., :3], bg, ((ix > .5) & (ix < 2.5)).astype(np.float32), H/2+fpx*np.tan(np.radians(pitch)), s["mirror"])
    if preview:
        cv2.imwrite(os.path.join(preview, f"{name}.{view}.jpg"), (np.clip(rgb, 0, 1)*255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])
        return
    inv = np.where((z > .01) & (z < 900), 1/np.maximum(z, .5), 0)
    solid = al[..., 0]
    water, leaf, sky = ((ix > .5) & (ix < 2.5)).astype(np.float32), (np.abs(ix-3) < .5).astype(np.float32)*.6, np.zeros((H, W), np.float32)
    if "pano" in s and (solid < .5).mean() > .02:
        rel, M = panos.understand((bg*255).astype(np.uint8))
        k = 1-solid
        sky = panos.refine(M["sky"], (bg*255).astype(np.uint8), 10, 4e-4)*k
        leaf = np.maximum(leaf, np.clip(M["leaf"]-M["sky"], 0, 1)*k*.6)
        far = np.clip((rel-rel.min())/(np.ptp(rel)+1e-6), 0, 1)*.02
        inv = inv*(solid > .5)+far*(solid <= .5)*(1-M["sky"])
    L = dict(sun_az=0, sun_el=30, sun=0, sky=[.2]*3, ground=[.15]*3)
    if "pano" in s:
        L = panos.light(panos.pano(s["pano"]), s["yaw"]+yaw)
        L.update(sun_az=round(float((s["sun_az"]-yaw+180) % 360-180), 1), sun_el=round(float(s["sun_el"]), 1), sun=.95 if s["sunny"] else 0)
    base = os.path.join(ROOT, "assets", "plates", f"{name}.{view}")
    panos.write(base, (np.clip(rgb, 0, 1)*255+.5).astype(np.uint8), inv, np.stack([water, sky, leaf], -1),
                dict(f=round(float(fpx), 1), pitch=round(float(pitch), 2), eye=round(float(cam[2]-q.get("floor", 0)), 3), light=L, kind="set"))


def main(a):
    pv = None
    if "--preview" in a:
        i = a.index("--preview")
        pv = a[i+1]
        a = a[:i]+a[i+2:]
        os.makedirs(pv, exist_ok=True)
    Y = yaml.safe_load(open(os.path.join(ROOT, "library", "sets.yaml"), encoding="utf-8"))
    want = a or list(Y)
    for n in Y:
        vs = [v for v in Y[n]["views"] if (n in want or f"{n}.{v}" in want) and (pv or a or not os.path.exists(os.path.join(ROOT, "assets", "plates", f"{n}.{v}.json")))]
        if not vs:
            continue
        t = time.time()
        stage.reset(100, 100, 24, bounces=3)
        SETS[n]()
        t1 = time.time()
        for v in vs:
            shoot(n, v, Y[n]["views"][v], pv)
            print(f"{n}.{v} done {time.time()-t1:.0f}s (built in {t1-t:.0f}s)", flush=True)
            t1 = time.time()


if __name__ == "__main__":
    main(sys.argv[1:])
