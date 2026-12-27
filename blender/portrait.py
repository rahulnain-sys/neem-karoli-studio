"""Validation portraits: the character in fixed views, same light, neutral grey background.

    python blender/portrait.py OUT_DIR [view ...] [--draft]

Views: front, left34 (head turned to his left), profile (his right side), neutral, smile, and back, right34 for completeness.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

VIEWS = {   # camera angle around him, expression
    "front": (0, {}), "left34": (-38, {}), "profile": (-88, {}), "neutral": (0, dict(smile=-.50, brow_in=-.25, brow_up=-.04)), "smile": (0, dict(smile=.52, stretch=.14, squint=.14)),
    "right34": (38, {}), "back": (180, {}),
}
LIGHT = dict(keyL=1.55, keyR=.38, fill=.95, rimL=.55, rimR=.75)            # one soft main light from the upper left, like open shade


def main(a):
    import bpy, cv2
    import figure, hero, lightrig, stage
    draft = "--draft" in a
    a = [q for q in a if q != "--draft"]
    out, views = a[0], a[1:] or list(VIEWS)[:5]
    os.makedirs(out, exist_ok=True)
    W, H = (500, 600) if draft else (1100, 1320)
    s = stage.reset(W, H, 14 if draft else 40, transparent=True, bounces=3)
    s.cycles.use_light_tree = False
    fig = figure.Figure("seated", "shoulder", density=.8 if draft else 1.0, fuzz=0 if draft else 60000)
    aim = np.array([0, -.62, 7.15])
    for v in views:
        az, extra = VIEWS[v]
        for o in [o for o in bpy.context.scene.objects if o.type == "LIGHT"]:
            bpy.data.objects.remove(o)
        lightrig.setup((0, -.7, 7.2), az, scale=.74)
        for o in [o for o in bpy.context.scene.objects if o.type == "LIGHT"]:
            o.data.energy *= LIGHT[o.lightgroup]
        r = np.radians(az)
        cam = aim+[24*np.sin(r), -24*np.cos(r), .5]
        if s.camera:
            bpy.data.objects.remove(s.camera)
        stage.camera(cam, aim, 190)
        e = hero.face(**extra)
        gaze = np.array(fig.head.look_at(cam))*(1 if abs(az) < 20 else .45 if abs(az) < 60 else 0)
        fig.head.set(e, (0, 0, 0), gaze)
        p = os.path.join(out, v+".png")
        lightrig.render(p)
        q = cv2.imread(p, cv2.IMREAD_UNCHANGED).astype(np.float32)
        k = q[..., 3:]/255
        y = np.linspace(1.06, .86, q.shape[0])[:, None, None]
        cv2.imwrite(p, np.clip(q[..., :3]*k+np.array([138, 140, 142])*y*(1-k), 0, 255).astype(np.uint8))
        print(v, "done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
