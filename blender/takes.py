"""Render the library of Baba performances ("takes").

    python blender/takes.py                   all takes that are not finished yet
    python blender/takes.py front left        only these
    python blender/takes.py --preview DIR     one quick still per take

A take is a seamless loop of N poses from one camera. For each pose we render the whole frame once (with its light
layers), then only small crops for every mouth shape and eyelid state. The video pipeline re-assembles and re-lights
them, so making a video needs no 3D rendering.
"""
import sys, os, json, time, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "takes")
C, M, F_ = (1000, 1240), (1080, 1240), (1280, 1000)
TAKES = {   # az: camera angle around him (minus = his right side), h: camera height, look: aim point, yaw/pitch: head
    # --- close: talking to the viewer
    "front": dict(pose="seated", style="shoulder", az=-8, dist=21.6, h=8.3, look=(0, -.6, 6.95), lens=165, size=C, yaw=2, talk=True, fuzz=60000, n=8),
    "left": dict(pose="seated", style="shoulder", az=-40, dist=21.6, h=8.1, look=(-.1, -.6, 6.95), lens=165, size=C, yaw=-20, talk=True, fuzz=60000),
    "right": dict(pose="seated", style="shoulder", az=38, dist=21.6, h=8.4, look=(.1, -.6, 6.95), lens=165, size=C, yaw=18, talk=True, fuzz=60000),
    "low": dict(pose="seated", style="shoulder", az=16, dist=23.0, h=4.3, look=(0, -.6, 6.75), lens=165, size=C, yaw=8, pitch=3, talk=True, fuzz=60000, n=6),
    "profile": dict(pose="seated", style="shoulder", az=-78, dist=22.5, h=7.9, look=(0, -.7, 6.95), lens=165, size=C, yaw=-8, gaze="ahead", talk=True, fuzz=60000, n=6),
    # --- half figure with gestures
    "bless": dict(pose="seated_bless", style="open", az=7, dist=31, h=8.4, look=(-.55, -1, 5.15), lens=112, size=M, yaw=3, talk=True),
    "teach": dict(pose="seated_teach", style="open", az=-24, dist=31, h=8.0, look=(-.45, -1, 5.25), lens=112, size=M, yaw=-12, talk=True, n=6),
    "namaste": dict(pose="seated_namaste", style="open", az=12, dist=31, h=7.6, look=(0, -1, 5.2), lens=112, size=M, yaw=5, talk=True, n=6),
    # --- whole figure on his seat
    "sit": dict(pose="seated", style="shoulder", az=4, dist=46, h=9.5, look=(0, -.6, 1.45), lens=95, size=F_, yaw=2, talk=True, seat=True, n=6),
    "sit_bless": dict(pose="seated_bless", style="open", az=-20, dist=46, h=9.0, look=(-.4, -.6, 1.45), lens=95, size=F_, yaw=-8, talk=True, seat=True, n=6),
    "sit_left": dict(pose="seated", style="shoulder", az=-54, dist=46, h=9.8, look=(0, -.4, 1.45), lens=95, size=F_, yaw=-6, gaze="ahead", seat=True, n=6),
    "sit_right": dict(pose="seated", style="shoulder", az=58, dist=46, h=10.5, look=(0, -.4, 1.45), lens=95, size=F_, yaw=8, gaze="ahead", seat=True, n=6),
    "sit_back": dict(pose="seated", style="shoulder", az=164, dist=46, h=11.0, look=(0, 0, 1.45), lens=95, size=F_, yaw=-10, gaze="ahead", seat=True, n=4, faceless=True),
    # --- on his feet
    "stand": dict(pose="stand", style="shoulder", az=-14, dist=60, h=7.6, look=(0, 0, 0), lens=100, size=(620, 1240), yaw=-6, talk=True, n=6),
    "stand_side": dict(pose="stand", style="shoulder", az=-72, dist=60, h=7.4, look=(0, 0, 0), lens=100, size=(620, 1240), yaw=-6, gaze="ahead", n=4),
    "stand_back": dict(pose="stand", style="shoulder", az=162, dist=60, h=8.0, look=(0, 0, 0), lens=100, size=(620, 1240), yaw=0, gaze="ahead", n=4, faceless=True),
    "stand_bless": dict(pose="stand_bless", style="open", az=14, dist=60, h=7.6, look=(-.3, 0, 0), lens=100, size=(760, 1240), yaw=6, talk=True, n=6),
}
MOUTHS = ["smile", "a1", "a2", "a3", "e1", "e2", "o1", "o2", "f"]
LIDS = ["half", "closed", "up"]


def camera(T):
    a = np.radians(T["az"])
    x, y, _ = T["look"]
    return (x+T["dist"]*np.sin(a), y-T["dist"]*np.cos(a), T["h"])


def motion(T, p):
    """Head turn and breathing for loop phase p."""
    w = 2*np.pi*p
    s = .75 if T.get("talk") else 1.0
    return (T.get("pitch", 0)+1.5*s*np.sin(2*w+.7), 1.5*s*np.sin(w+1.1), T.get("yaw", 0)+3.0*s*np.sin(w)), np.sin(2*w)


def pixel(T, p):
    """Where a point in space lands in this take's picture (plain pinhole camera, no Blender needed)."""
    c, l = np.array(camera(T), float), np.array(T["look"], float)
    f = (l-c)/np.linalg.norm(l-c)
    x = np.cross(f, [0, 0, 1])
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    d = np.asarray(p, float)-c
    W, H = T["size"]
    k = T["lens"]/36*H/(d @ f)
    return [round(float(W/2+(d @ x)*k), 1), round(float(H/2-(d @ y)*k), 1)]


def legs(T, floor, cy=.4, w=18.0, d=13.5):
    """The takht's feet on the ground, in order around the bed."""
    z = floor-.03-4.2
    return [pixel(T, (sx*(w/2-.35), cy+sy*(d/2-.35), z)) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def head_box(fig, cam, W, H, x, y0, y1, z0, z1, pad=.02):
    """Pixel box around a head-space box in the current pose."""
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    bpy.context.view_layer.update()
    h = fig.head
    P = [world_to_camera_view(bpy.context.scene, cam, Vector(h.R @ (np.array([a, c, e])-h.pivot)+h.pivot))
         for a in (-x, x) for c in (y0, y1) for e in (z0, z1)]
    u, v = [p.x for p in P], [p.y for p in P]
    f = lambda q, n: int(np.clip(round(q*n), 0, n))
    return [f(min(u)-pad, W), f(1-max(v)-pad, H), f(max(u)+pad, W), f(1-min(v)+pad, H)]


def run(name, preview=None, samples=18):
    import bpy, hero, figure, stage, lightrig, seats
    from PIL import Image
    T = TAKES[name]
    W, H = T["size"]
    if preview:
        W, H, samples = W//3, H//3, 10
    out = os.path.join(OUT, name)
    s = stage.reset(W, H, samples, transparent=True, bounces=2)
    c = s.cycles
    c.diffuse_bounces = c.glossy_bounces = c.transmission_bounces = 1
    c.use_light_tree, c.adaptive_threshold = False, .05
    k = 1.0 if T["dist"] < 28 else .75 if T["dist"] < 40 else .5
    fig = figure.Figure(T["pose"], T["style"], density=.85*k, fuzz=0 if preview else T.get("fuzz", 0))
    cpos = camera(T)
    cam = stage.camera(cpos, T["look"], T["lens"])
    lightrig.setup((0, -.7, T["look"][2]+(2.5 if T.get("seat") else 0)), T["az"], dist=24.0 if T["dist"] < 28 else 32.0, scale=.74)
    tmp = tempfile.mkdtemp()
    png, exr = os.path.join(tmp, "a.png"), os.path.join(tmp, "a.exr")

    def pose(p, face):
        turn, br = motion(T, p)
        gz = (0, 0)
        if T.get("gaze") != "ahead":
            fig.head.set(face, turn, only=())
            gz = fig.head.look_at(cpos)
            drift = (1.2*np.sin(2*np.pi*p*3+1), .8*np.sin(2*np.pi*p*2))
            gz = (gz[0]+drift[0]*.4, gz[1]+drift[1]*.4)
        fig.head.set(face, turn, gz)
        return turn, gz
    if preview:
        pose(.1, hero.face("a1" if T.get("talk") else "rest"))
        lightrig.render(os.path.join(preview, name+".png"))
        if T.get("seat"):
            seat_layer(fig, "takht", os.path.join(preview, name+"_takht.png"))
        return
    os.makedirs(out, exist_ok=True)
    n = T.get("n", 6)
    mouths, lids = (MOUTHS if T.get("talk") else ["smile"]), LIDS
    if T.get("faceless"):
        mouths, lids = [], []
    f_px = T["lens"]/36*H
    dz = (T["h"]-T["look"][2])/T["dist"]
    floor = fig.floor
    meta = dict(size=[W, H], n=n, mouths=["rest"]+mouths, lids=lids, f=round(f_px, 1), dist=T["dist"], cam_h=round((T["h"]-floor)/10, 3),
                tilt=round(float(np.degrees(np.arctan(dz))), 2), az=T["az"], talk=bool(T.get("talk")), unit=.1)
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    bpy.context.view_layer.update()
    g = world_to_camera_view(s, cam, Vector((0, -1.0 if T["pose"].startswith("seated") else -.3, floor)))
    meta["foot"] = [round(g.x*W, 1), round((1-g.y)*H, 1)]
    u1, u0 = (world_to_camera_view(s, cam, Vector((0, -.6, z))) for z in (8.0, 7.0))
    meta["px_per_m"] = round(abs(u1.y-u0.y)*H*10, 1)
    save = lambda im, p, q=88: im.save(p, quality=q, method=5)
    if T.get("seat"):
        meta["seats"], meta["legs"] = {}, legs(T, floor)
        for sk, (_, sh) in seats.SEATS.items():
            p = os.path.join(out, f"seat_{sk}")
            if not os.path.exists(p+".webp"):
                pose(0, hero.face())
                seat_layer(fig, sk, png, exr)
                im = Image.open(png).convert("RGBA")
                save(im, p+".webp")
                light_map(exr, np.asarray(im), p+"_light.webp")
            meta["seats"][sk] = sh/10
    for i in range(n):
        base = f"{out}/p{i:02d}"
        full = i % 2 == 0                             # expressions for every second pose; the player warps them to the others
        last = base+(f"_{(mouths+lids)[-1]}.webp" if mouths+lids and full else "_light.webp")
        if os.path.exists(last):
            continue
        t0 = time.time()
        ph = i/n
        turn, gz = pose(ph, hero.face())
        fig.breathe(motion(T, ph)[1])
        lightrig.render(png, exr)
        im = Image.open(png).convert("RGBA")
        save(im, base+".webp")
        light_map(exr, np.asarray(im), base+"_light.webp")
        mb = head_box(fig, cam, W, H, .78, -1.66, -.55, 6.38, 7.57)         # up to the cheeks, which rise with a smile
        eb = head_box(fig, cam, W, H, .72, -1.52, -.95, 7.57, 8.16)
        json.dump(dict(mouth=mb, eyes=eb), open(base+".json", "w"))
        for t in mouths if full else []:
            fig.head.set(hero.face(t), turn, gz, only=("beard", "moust", "stubble"))
            lightrig.render(png, box=mb, size=(W, H))
            save(Image.open(png).convert("RGBA"), f"{base}_{t}.webp", 90)
        fig.head.set(hero.face(), turn, gz)
        for t in lids if full else []:
            fig.head.set(hero.face(brow=1.0) if t == "up" else hero.face(lids=hero.LIDS[t]), turn, gz, only=("brow_r", "brow_l"))
            lightrig.render(png, box=eb, size=(W, H))
            save(Image.open(png).convert("RGBA"), f"{base}_{t}.webp", 90)
        print(f"{name} pose {i+1}/{n}  {time.time()-t0:.0f}s", flush=True)
    json.dump(meta, open(f"{out}/take.json", "w"))
    print(name, "done", flush=True)


def seat_layer(fig, kind, png, exr=None):
    """The seat on its own, with Baba's shadow on it and his silhouette cut out."""
    import bpy, seats, lightrig
    hidden = [o for o in bpy.context.scene.objects if o.type in ("MESH", "CURVES")]
    fn, _ = seats.SEATS[kind]
    objs = fn(fig.floor-.03)
    for o in hidden:
        o.is_holdout = True
    lightrig.render(png, exr)
    for o in hidden:
        o.is_holdout = False
    for o in objs:
        bpy.data.objects.remove(o)


def light_map(exr, rgba, path):
    """Half-size picture of the light shares: keyL, keyR, rimL over rimR, fill (all x4 for the faint rims)."""
    import lightrig, cv2
    from PIL import Image
    F = lightrig.fractions(exr, rgba)
    h, w = F.shape[:2]
    F = cv2.resize(F.astype(np.float32), (w//2, h//2), interpolation=cv2.INTER_AREA)
    top, bot = F[..., [0, 1, 3]], F[..., [4, 2, 2]]
    im = np.clip(np.vstack([top, bot]), 0, 1)
    Image.fromarray((np.sqrt(im)*255+.5).astype(np.uint8)).save(path, quality=88, method=5)


if __name__ == "__main__":
    a = sys.argv[1:]
    pv = None
    if "--preview" in a:
        i = a.index("--preview")
        pv = a[i+1]
        a = a[:i]+a[i+2:]
        os.makedirs(pv, exist_ok=True)
    for nm in a or TAKES:
        if pv or not os.path.exists(os.path.join(OUT, nm, "take.json")):
            run(nm, pv)
