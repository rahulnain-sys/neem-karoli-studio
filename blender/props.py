"""Large moving props rendered as re-lightable sprites: the 1920s steam engine, seen from the track.

    python blender/props.py [--preview DIR]
"""
import sys, os, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pbr
from sets import curve, brass
from world_kit import *

P = pbr.material


def engine():
    """Metre units; buffers at y = 0, rails at z = 0, the train runs back along +y."""
    K = P("rusty_metal_03", 1.4, .5, bright=.42, sat=.35, rough=.42, Metallic=.45)
    K2 = P("rusty_metal_03", .8, .5, bright=.28, sat=.3, rough=.5, Metallic=.4)
    R = P("red_plaster_weathered", 1.6, .4, tint=(.95, .10, .05), bright=.85, rough=.45, dirt=.35)
    B, S = brass(.8, .26), P("metal_plate", .8, .4, bright=1.4, sat=0, rough=.30, Metallic=.7)
    zc, r = 2.25, .84
    lathe(curve([(r, 0), (r+.01, .4), (r, 2), (r+.03, 5), (r+.03, 7.2)], 3), (0, .75, zc), K, 96, rx=-np.pi/2)
    for y in (.80, 2.0, 3.6, 5.2, 6.8):                                                  # boiler bands
        lathe([(r+.012, -.035), (r+.030, -.03), (r+.030, .03), (r+.012, .035)], (0, y, zc), K2, 96, rx=-np.pi/2)
    lathe([(r+.02, 0), (r+.045, .02), (r+.045, .08), (r-.06, .10), (0, .10)], (0, .72, zc), K2, 96, rx=np.pi/2)
    lathe(curve([(0, .20), (.25, .19), (.50, .13), (.66, .04), (.69, 0)]), (0, .64, zc), K, 96, rx=np.pi/2)      # smokebox door
    lathe([(.69, 0), (.72, .02), (.735, 0)], (0, .64, zc), S, 96, rx=np.pi/2)
    for z in (-.30, .30):
        box((.06, .46, zc+z), (1.15, .035, .075), K2, .012)
    for a in np.linspace(0, 2*np.pi, 25)[:-1]:
        lathe([(0, .02), (.014, .014), (.018, 0)], (.79*np.cos(a), .61, zc+.79*np.sin(a)), K2, 10, rx=np.pi/2)
    cyl((0, .46, zc), (0, .30, zc), .03, S, 16)
    for a in (.6, 2.3):
        cyl((0, .33, zc), (.24*np.cos(a), .33, zc+.24*np.sin(a)), .016, S, 10)
    lathe(curve([(.27, 0), (.21, .10), (.185, .55), (.20, .80), (.30, .90)]), (0, 1.35, zc+r-.10), K, 56)                # chimney
    lathe([(.30, .90), (.325, .93), (.325, 1.0), (.27, 1.0), (.18, .85), (.16, .2)], (0, 1.35, zc+r-.10), B, 56)
    lathe(curve([(.42, 0), (.40, .25), (.33, .45), (.18, .57), (0, .60)]), (0, 3.6, zc+r-.12), B, 56)
    lathe(curve([(.34, 0), (.33, .2), (.20, .36), (0, .40)]), (0, 5.2, zc+r-.10), K, 48)
    box((0, .95, 3.56), (.05, .05, .05), K2, .01)
    lathe(curve([(.17, 0), (.19, .06), (.19, .28), (.12, .36), (0, .38)]), (0, .98, zc+r+.06), K2, 40, rx=-np.pi/2)                                    # head lamp
    lathe([(0, .012), (.15, .008), (.165, 0)], (0, .975, zc+r+.06), emit("lampglass", (1, .80, .48), 2.2), 40, rx=np.pi/2)
    lathe([(.165, 0), (.19, .015), (.20, 0)], (0, .972, zc+r+.06), B, 40, rx=np.pi/2)
    box((0, 2.0, 1.28), (2.55, 3.8, .06), K2, .01), box((0, .32, 1.22), (2.62, .60, .06), K2, .01)                    # running plate
    box((0, .06, 1.02), (2.62, .10, .46), R, .012)                                                               # buffer beam
    for x in (-.88, .88):
        lathe([(.15, 0), (.15, .04), (.09, .06), (.085, .30), (.05, .32)], (x, 0, 1.05), K2, 40, rx=np.pi/2)
        lathe(curve([(0, .055), (.12, .05), (.215, .02), (.225, 0), (.20, -.015), (.05, -.02)]), (x, -.36, 1.05), S, 56, rx=np.pi/2)
        lathe(curve([(.085, 0), (.09, .05), (.085, .16), (.045, .22)]), (x*1.18, .30, 1.27), K2, 28)                                         # tail lamps
        lathe([(0, .01), (.05, .005), (.055, 0)], (x*1.18, .205, 1.36), emit("lampglass", (1, .80, .48), 2.2), 24, rx=np.pi/2)
    for i in range(5):                                                                                                # coupling chain
        o = lathe([(.030, -.012), (.045, 0), (.030, .012), (.017, 0), (.030, -.012)], (0, -.10-.02*i, .98-.085*i), S, 18, rx=np.pi/2)
        o.rotation_euler.z, o.scale = (np.pi/2 if i % 2 else 0), (1, 1.6, 1)
    box((0, -.06, 1.02), (.16, .16, .20), K2, .02)
    for x in (-1.02, 1.02):                                                                                            # cylinders and motion
        lathe([(0, 0), (.30, 0), (.33, .03), (.33, 1.10), (.30, 1.13), (0, 1.13)], (x, .55, .82), K, 48, rx=-np.pi/2)
        lathe([(0, .05), (.10, .05), (.13, 0)], (x, .55, .82), S, 32, rx=np.pi/2)
        box((x, 1.1, 1.18), (.42, 1.0, .20), K2, .03)
        cyl((x, 1.6, .82), (x, 4.6, .72), .045, S, 14)
        for y, rr in ((.95, .46), (2.6, .78), (4.35, .78), (6.1, .78)):
            lathe([(rr-.10, -.05), (rr, -.05), (rr+.03, .03), (rr-.02, .06), (rr-.10, .06), (rr-.10, -.05)], (x*.74, y, rr), S, 64, ry=np.pi/2)
            lathe([(0, .05), (.14, .05), (.16, 0), (.14, -.05)], (x*.74, y, rr), R, 28, ry=np.pi/2)
            for k in range(12):
                a = k/12*2*np.pi
                cyl((x*.74, y+.12*np.cos(a), rr+.12*np.sin(a)), (x*.74, y+(rr-.10)*np.cos(a), rr+(rr-.10)*np.sin(a)), .024, R, 8)
        cyl((x*1.12, .5, 1.60), (x*1.12, 7, 1.78), .018, B, 10)                                                              # hand rail
    for x in (-.62, .62):                                                                                              # guard irons
        box((x, .10, .52), (.09, .06, .78), K2, .01)
    box((0, 8.4, 2.35), (2.75, 1.9, 2.15), K, .05)                                                                       # cab
    for x in (-.92, .92):
        box((x, 7.42, 2.85), (.55, .05, .62), emit("cabglow", (1, .52, .20), .8), 0), box((x, 7.40, 3.19), (.66, .07, .06), B, .01)
    a = np.linspace(-1, 1, 25)
    make_mesh("cabroof", [(1.50*x, y, 3.42+.24*(1-x*x)) for y in (7.0, 9.6) for x in a], [(i, i+1, 26+i, 25+i) for i in range(24)], K2)
    M, C = P("green_rough_planks", 1.6, .6, tint=(1.0, .28, .22), bright=.7, sat=.35), P("beige_wall_001", 2, .4, tint=(.95, .84, .62), bright=1.05)
    for k in range(3):                                                                                                    # coaches
        y0 = 11.5+k*10.5
        box((0, y0+5, 1.75), (2.95, 10, 1.25), M, .04), box((0, y0+5, 2.85), (2.95, 10, 1.0), C, .04)
        make_mesh("croof", [(1.58*x, y, 3.36+.34*(1-x*x)) for y in (y0, y0+10) for x in a], [(i, i+1, 26+i, 25+i) for i in range(24)], K2)
        for s in (-1, 1):
            for y in np.arange(y0+.8, y0+9.6, 1.1):
                box((s*1.485, y, 2.85), (.03, .72, .62), mat("cwin", (.02, .025, .03), .15), .01)


def run(preview=None):
    import bpy, stage, lightrig, takes, people
    from PIL import Image
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    W, H = (330, 420) if preview else (1000, 1270)
    s = stage.reset(W, H, 12 if preview else 32, transparent=True, bounces=3)
    engine()
    d = 13.0
    cam = stage.camera((.55, -d, 1.6), (-.05, 0, 1.95), 36*d/4.55)
    lightrig.setup((0, 2, 2.0), 0, dist=11.0, scale=.62)
    png = os.path.join(preview or tempfile.mkdtemp(), "rail.png")
    exr = os.path.join(tempfile.mkdtemp(), "a.exr")
    lightrig.render(png, None if preview else exr)
    if preview:
        return
    im = Image.open(png).convert("RGBA")
    im.save(os.path.join(people.OUT, "rail.webp"), quality=90, method=5)
    takes.light_map(exr, np.asarray(im), os.path.join(people.OUT, "rail_light.webp"))
    g, t = (world_to_camera_view(s, cam, Vector((0, 0, z))) for z in (0, 1))
    c = world_to_camera_view(s, cam, Vector((0, 1.35, 4.1)))
    people.meta("rail", dict(foot=[round(g.x*W, 1), round((1-g.y)*H, 1)], px_per_m=round(abs(t.y-g.y)*H, 1), dist=15, still=True, scale=.72,
                             smoke=[round(c.x*W, 1), round((1-c.y)*H, 1)]))


if __name__ == "__main__":
    run(sys.argv[sys.argv.index("--preview")+1] if "--preview" in sys.argv else None)
