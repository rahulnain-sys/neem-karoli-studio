"""Render the reusable character library ("takes").

    python blender/render_character.py close|close_r|mid|wide|side|stand|back [--resume]

Each take = N head/body poses of a seamless loop. For every pose we render the full
frame once, then only small crops for each mouth shape and blink state. The daily
video pipeline re-assembles these, so no 3D rendering is needed to make a video.
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from PIL import Image
import stage, baba

TAKES = {   # pose = what the hands do; every "mouths" take can speak
    "close": dict(size=(900, 1000), pose="rest", cam=(-1.9, -11.0, 0.20), look=(-0.05, 0, -0.60), lens=86, mouths=True, n=16),
    "close_r": dict(size=(900, 1000), pose="rest", cam=(4.4, -10.0, 0.30), look=(0.05, 0, -0.60), lens=86, mouths=True, n=16),
    "mid": dict(size=(1000, 1000), pose="teach", cam=(0.8, -14.0, 0.40), look=(-0.05, -0.2, -1.42), lens=82, mouths=True, n=12),
    "wide": dict(size=(1100, 1000), pose="bless", cam=(1.2, -18.0, 1.1), look=(0, -0.3, -2.28), lens=76, mouths=True, n=12),
    "side": dict(size=(1000, 900), pose="rest", cam=(9.6, -13.4, 1.0), look=(0.1, -0.3, -2.35), lens=68, mouths=False, n=8),
    "stand": dict(size=(560, 1100), pose="stand", cam=(5.0, -19.0, -1.0), look=(0, 0, -3.15), lens=80, mouths=False, n=6),
    "back": dict(size=(560, 1100), pose="stand", cam=(-4.0, 19.0, -1.0), look=(0, 0, -3.15), lens=80, mouths=False, n=6, faceless=True),
}
name = sys.argv[1]
T = TAKES[name]
out = os.path.join(os.path.dirname(__file__), "..", "assets", "takes", name)
os.makedirs(out, exist_ok=True)
tmp = os.path.join(out, f"_tmp_{os.getpid()}.png")
W, H = T["size"]
s = stage.reset(W, H, 16, transparent=True)
b = baba.Baba(0.015, 0.9, pose=T["pose"])
stage.portrait_lights()
cam = stage.camera(T["cam"], T["look"], T["lens"])


def region(x, y0, y1, z0, z1):
    """Pixel box around a head-space box in the current pose."""
    bpy.context.view_layer.update()
    P = [world_to_camera_view(s, cam, b.head.matrix_world @ Vector((a, c, e)))
         for a in (-x, x) for c in (y0, y1) for e in (z0, z1)]
    u, v = [p.x for p in P], [p.y for p in P]
    return [int(max(0, min(u))*W), int(max(0, 1-max(v))*H), int(np.ceil(min(1, max(u))*W)), int(np.ceil(min(1, 1-min(v))*H))]


def shot(path, box=None):
    r = s.render
    r.use_border = r.use_crop_to_border = box is not None
    if box:
        x0, y0, x1, y1 = box
        r.border_min_x, r.border_max_x = x0/W, x1/W
        r.border_min_y, r.border_max_y = 1-y1/H, 1-y0/H
    stage.render(tmp)
    im = Image.open(tmp).convert("RGBA")
    if box:
        im = im.resize((box[2]-box[0], box[3]-box[1])) if im.size != (box[2]-box[0], box[3]-box[1]) else im
    im.save(path, quality=90, method=5)


meta_path = os.path.join(out, "take.json")
mouths = list(baba.MOUTHS) if T["mouths"] else ["rest", "smile"]
if T.get("faceless"):
    mouths = ["rest"]
meta = dict(size=[W, H], n=T["n"], mouths=mouths, blinks=[] if T.get("faceless") else ["half", "closed", "up"])
part, parts = 0, 1
if "--part" in sys.argv:
    part, parts = map(int, sys.argv[sys.argv.index("--part")+1].split("/"))
for i in range(part, T["n"], parts):
    t0 = time.time()
    ph = i/T["n"]
    b.animate(ph)
    look = b.look_at(T["cam"]) if T["mouths"] else (0, 0)       # speaks to the viewer; in story shots looks ahead
    b.set_eyes(0, look=look, squint=0.20+0.08*np.sin(2*np.pi*ph))
    b.set_mouth("rest")
    mb = region(.66, -1.05, -0.1, -1.20, -.12)
    eb = region(.62, -0.98, -0.5, -0.11, .60)
    json.dump(dict(mouth=mb, eyes=eb), open(f"{out}/p{i:02d}.json", "w"))
    last = f"{out}/p{i:02d}_{mouths[-1]}.webp" if len(mouths) > 1 else f"{out}/p{i:02d}.webp"
    if "--patch-ears" in sys.argv:                 # refresh only the ears of an existing take
        path = f"{out}/p{i:02d}.webp"
        base = Image.open(path).convert("RGBA")
        for sd in (-1, 1):
            bpy.context.view_layer.update()
            P = [world_to_camera_view(s, cam, b.head.matrix_world @ Vector((sd*a, c, e))) for a in (.70, .98) for c in (-.24, .34) for e in (-.47, .40)]
            u, v = [p.x for p in P], [p.y for p in P]
            cb = [int(max(0, min(u))*W), int(max(0, 1-max(v))*H), int(min(1, max(u))*W), int(min(1, 1-min(v))*H)]
            shot(tmp+".webp", cb)
            new = np.asarray(Image.open(tmp+".webp").convert("RGBA")).astype(float)
            h, w = new.shape[:2]
            ey, ex = np.minimum(np.arange(h), np.arange(h)[::-1]), np.minimum(np.arange(w), np.arange(w)[::-1])
            k = np.clip(np.minimum.outer(ey, ex)/7, 0, 1)[..., None]
            a = np.asarray(base.crop(cb)).astype(float)
            aa, na = a[..., 3:]/255, new[..., 3:]/255       # mix premultiplied so the silhouette stays clean
            al = aa*(1-k)+na*k
            rgb = (a[..., :3]*aa*(1-k)+new[..., :3]*na*k)/np.maximum(al, 1e-4)
            base.paste(Image.fromarray((np.concatenate([rgb, al*255], -1)+.5).clip(0, 255).astype(np.uint8)), cb[:2])
        base.save(path, quality=93, method=5)
        os.remove(tmp+".webp")
        print(f"[{name}] ears {i+1}", flush=True)
        continue
    if "--resume" in sys.argv and os.path.exists(last):
        continue                                   # pick up an interrupted render
    shot(f"{out}/p{i:02d}.webp")
    if not T.get("faceless"):
        for k, q in (("half", 0.55), ("closed", 1.0)):
            b.set_eyes(q, look=look, squint=0.2)
            shot(f"{out}/p{i:02d}_{k}.webp", eb)
        b.set_eyes(0, look=look, squint=0.05)
        b.set_brow(1)
        shot(f"{out}/p{i:02d}_up.webp", eb)
        b.set_brow(0)
        b.set_eyes(0, look=look, squint=0.2)
    for m in mouths[1:]:
        b.set_mouth(m)
        shot(f"{out}/p{i:02d}_{m}.webp", mb)
    print(f"[{name}] pose {i+1}/{T['n']} {time.time()-t0:.1f}s", flush=True)
json.dump(meta, open(meta_path, "w"))
if os.path.exists(tmp):
    os.remove(tmp)
