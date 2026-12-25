"""Render the reusable character library ("takes").

    python blender/render_character.py close|mid|side [--resume | --preview DIR]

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

TAKES = {
    "close": dict(size=(900, 1000), cam=(-1.5, -10.5, 0.10), look=(-0.14, 0, -1.02), lens=86, mouths=True, n=24),
    "mid": dict(size=(1000, 1000), cam=(1.0, -17.5, 1.1), look=(0, -0.2, -2.18), lens=80, mouths=True, n=24),
    "side": dict(size=(900, 900), cam=(9.8, -13.2, 1.2), look=(0.0, -0.2, -2.25), lens=72, mouths=False, n=24),
}
name = sys.argv[1]
preview = "--preview" in sys.argv
T = TAKES[name]
out = os.path.join(os.path.dirname(__file__), "..", "assets", "takes", name)
os.makedirs(out, exist_ok=True)
tmp = os.path.join(out, f"_tmp_{os.getpid()}.png")
W, H = T["size"]
s = stage.reset(W, H, 14 if preview else 16, transparent=True)
b = baba.Baba(0.015, 1.0)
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


if preview:
    for i, m in ((0, "rest"), ):
        t = time.time()
        b.animate(0.1), b.set_eyes(0, squint=.3), b.set_mouth("smile")
        shot(os.path.join(sys.argv[-1], f"take_{name}.webp"))
        t2 = time.time()
        b.animate(0.12)
        shot(os.path.join(sys.argv[-1], f"take_{name}.webp"))
        t3 = time.time()
        b.set_mouth("a2")
        shot(os.path.join(sys.argv[-1], f"take_{name}_m.webp"), region(.68, -1.0, -0.1, -1.2, -.24))
        print("TIMES first", t2-t, "pose", t3-t2, "mouth", time.time()-t3)
    os.remove(tmp)
    sys.exit()

meta_path = os.path.join(out, "take.json")
mouths = list(baba.MOUTHS) if T["mouths"] else ["rest", "smile"]
meta = dict(size=[W, H], n=T["n"], mouths=mouths, blinks=["half", "closed"], poses=[None]*T["n"])
part, parts = 0, 1
if "--part" in sys.argv:
    part, parts = map(int, sys.argv[sys.argv.index("--part")+1].split("/"))
for i in range(part, T["n"], parts):
    t0 = time.time()
    ph = i/T["n"]
    b.animate(ph)
    b.set_eyes(0, look=(1.5*np.sin(2*np.pi*ph*2), 0), squint=0.30+0.1*np.sin(2*np.pi*ph))
    b.set_mouth("rest")
    mb = region(.68, -1.0, -0.1, -1.2, -.24)
    eb = region(.56, -0.95, -0.6, -0.10, .31)
    info = dict(mouth=mb, eyes=eb)
    json.dump(info, open(f"{out}/p{i:02d}.json", "w"))
    last = f"{out}/p{i:02d}_{mouths[-1]}.webp"
    if "--patch-chest" in sys.argv:                # refresh only the collar/chest area of an existing take
        cb = region(.80, -1.05, -.2, -1.95, -1.17)
        shot(tmp+".webp", cb)
        base, new = Image.open(f"{out}/p{i:02d}.webp").convert("RGBA"), Image.open(tmp+".webp").convert("RGBA")
        w, h = new.size
        e = np.minimum(np.minimum.outer(np.arange(h), np.full(w, 9e9)), np.minimum.outer(np.full(h, 9e9), np.minimum(np.arange(w), np.arange(w)[::-1])))
        e = np.minimum(e, np.arange(h)[::-1][:, None])
        a = np.asarray(base.crop(cb)).astype(float)
        k = np.clip(e/10, 0, 1)[..., None]
        base.paste(Image.fromarray((a*(1-k)+np.asarray(new)*k+.5).astype(np.uint8)), cb[:2])
        base.save(f"{out}/p{i:02d}.webp", quality=93, method=5)
        os.remove(tmp+".webp")
        print(f"[{name}] patched {i+1}", flush=True)
        continue
    if "--resume" in sys.argv and os.path.exists(last):
        continue                                   # pick up an interrupted render
    shot(f"{out}/p{i:02d}.webp")
    for k, q in (("half", 0.55), ("closed", 1.0)):
        b.set_eyes(q, squint=0.3)
        shot(f"{out}/p{i:02d}_{k}.webp", eb)
    b.set_eyes(0, squint=0.3)
    for m in mouths[1:]:
        b.set_mouth(m)
        shot(f"{out}/p{i:02d}_{m}.webp", mb)
    print(f"[{name}] pose {i+1}/{T['n']} {time.time()-t0:.1f}s", flush=True)
json.dump(meta, open(meta_path, "w"))
if os.path.exists(tmp):
    os.remove(tmp)
