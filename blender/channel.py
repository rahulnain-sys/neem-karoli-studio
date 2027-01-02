"""Pictures for the channel page (YouTube, Facebook): profile picture, banner and video watermark, saved in channel/.

    python blender/channel.py            render the layers (about 6 minutes on 4 cores), then put the pictures together
    python blender/channel.py --words    only put them together again, after changing TITLE or LINE below
    python blender/channel.py --draft    a quick small version in .cache/channel/draft, to try a new light or camera

The banner is 2560x1440. Televisions show all of it, computers a band of 2560x423 in the middle, phones only the middle
1546x423 of that band, so the words and Baba's face stay inside SAFE.
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, ROOT)
import cv2
import numpy as np

TITLE, LINE = "नीम करौली बाबा", "सबसे प्रेम करो, सबकी सेवा करो"
OUT, LAYERS = os.path.join(ROOT, "channel"), os.path.join(ROOT, ".cache", "channel")
W, H = 2560, 1440
SAFE = (507, 508, 2053, 932)                                                 # x0, y0, x1, y1
KIND = dict(stretch=.08, squint=-.08, brow_up=.16, brow_down=-.08)           # soft brows, open eyes
GLOW = dict(keyL=(1.66, 1.44, 1.18), keyR=(.96, .82, .69), fill=(1.30, 1.18, 1.08), rimL=(2.6, 1.80, .90), rimR=(2.6, 1.80, .90))
DUSK = dict(keyL=(1.30, 1.10, .95), keyR=(1.36, 1.08, .82), fill=(1.06, .97, 1.02), rimL=(1.1, .82, .74), rimR=(3.0, 1.90, 1.00))
SPAN, AIM_Z, CROWN = 7.0, 5.45, 8.76                                         # height of the half figure's picture, its centre, top of his head
smooth = lambda t: np.clip(t, 0, 1)**2*(3-2*np.clip(t, 0, 1))


# ------------------------------------------------------------------ layers
def figures(k=1.0):
    """Baba on a transparent background: a close portrait, and a half figure turned towards the words."""
    import bpy, figure, hero, lightrig, stage
    s = stage.reset(64, 64, 16, transparent=True, bounces=3)
    s.cycles.use_light_tree = False
    fig = figure.Figure("seated", "shoulder", density=1.0 if k == 1 else .8, fuzz=60000 if k == 1 else 0)

    def shot(name, size, samples, az, aim, span, turn, light, smile, dist, up, spark):
        s.render.resolution_x, s.render.resolution_y, s.cycles.samples = int(size[0]*k), int(size[1]*k), samples if k == 1 else 14
        for o in [o for o in bpy.context.scene.objects if o.type == "LIGHT"]:
            bpy.data.objects.remove(o)
        lightrig.setup((0, -.7, 7.2), az, scale=.74)
        for o in [o for o in bpy.context.scene.objects if o.type == "LIGHT"]:
            c = np.array(light[o.lightgroup])
            o.data.energy *= c.max()
            o.data.color = tuple(c/c.max())
        a, e = np.radians(az+spark[0]), np.radians(spark[1])                 # a small lamp near the camera puts a spark in his eyes
        t = np.array([0, -.7, 7.2])
        q = stage.area(t+22*np.array([np.sin(a)*np.cos(e), -np.cos(a)*np.cos(e), np.sin(e)]), t, 2.6, spark[2], (1, .93, .84))
        q.lightgroup = "fill"
        aim, r = np.array(aim), np.radians(az)
        cam = aim+[dist*np.sin(r), -dist*np.cos(r), up]
        if s.camera:
            bpy.data.objects.remove(s.camera)
        stage.camera(cam, aim, 36*dist/span)
        f = hero.face(smile=smile, **KIND)
        fig.head.set(f, turn, only=())
        fig.head.set(f, turn, fig.head.look_at(cam))
        lightrig.render(os.path.join(LAYERS, name+".png"))
        print(name, "done", flush=True)
    shot("portrait", (1600, 1600), 44, -7, (0, -.62, 7.15), 3.75, (0, 2, 1), GLOW, .22, 24.0, .9, (-9, 4, 1700))
    shot("half", (1690, 1300), 34, 24, (0, -.8, AIM_Z), SPAN, (0, 0, 12), DUSK, .24, 34.0, .9, (-10, 5, 1300))


def temple(k=1.0):
    """The courtyard at dusk as a wide picture, with a mask of its sky."""
    import bpy, tempfile, OpenEXR
    import sets, stage
    stage.reset(64, 64, 24, bounces=3)
    sets.SETS["dham_sanjh"]()
    s, r = bpy.context.scene, bpy.context.scene.render
    far = len(s.objects)
    sets.ground(70, sets.P("stone_tiles_02", 3.2, 1.2, bright=1.15, dirt=.25), n=4, center=(0, 14))      # no edge of the courtyard in view
    for o in list(s.objects)[far:]:
        o.location.z -= .02
    for o in list(s.objects):                                                # clear sky behind the words
        if o.name.startswith("temple") and o.location.x > 9:
            o.location.x = 5.45
        if o.name.startswith("pennant") and o.data.vertices[0].co.x > 3:
            o.hide_render = True
    w, h = int(W*k), int(H*k)
    r.resolution_x, r.resolution_y, r.film_transparent = w, h, True
    s.cycles.samples, s.cycles.adaptive_threshold, s.cycles.use_light_tree = 24 if k == 1 else 12, .07, False
    bpy.context.view_layer.use_pass_z = True
    cam, look, lens = np.array([3, -13, 1.6]), np.array([14.55, 3.33, 5.7]), 29
    stage.camera(cam, look, lens).data.clip_start = .01
    tmp = tempfile.mkdtemp()
    png, exr = os.path.join(tmp, "a.png"), os.path.join(tmp, "a.exr")
    bpy.ops.render.render()
    im, f = bpy.data.images["Render Result"], r.image_settings
    f.file_format, f.color_mode, f.color_depth = "PNG", "RGBA", "8"
    im.save_render(png, scene=s)
    f.media_type = "MULTI_LAYER_IMAGE"
    f.file_format, f.color_depth = "OPEN_EXR_MULTILAYER", "32"
    im.save_render(exr, scene=s)
    d = look-cam
    yaw, pitch, fpx = np.degrees(np.arctan2(d[0], d[1])), np.arctan2(d[2], np.hypot(d[0], d[1])), lens/36*h
    a = cv2.imread(png, cv2.IMREAD_UNCHANGED).astype(np.float32)/255
    bg = sets.panos.cut(sets.panos.pano(s["pano"]), s["yaw"]+yaw, np.degrees(pitch), 2*np.degrees(np.arctan(w/2/fpx)), w, h).astype(np.float32)/255
    with OpenEXR.File(exr) as e:
        z = next(np.asarray(c.pixels) for p in e.parts for n, c in p.channels.items() if "Depth" in n or n.endswith(".Z") or "Z." in n)
    z = z.reshape(h, w, -1)[..., 0]
    rows = np.arange(h, dtype=np.float32)[:, None]
    up = cam[2]+z*(np.sin(pitch)-(rows-h/2)/fpx*np.cos(pitch))               # metres above the ground: the paving melts into the photographed valley
    land = ((np.abs(up) < .5) & (z < 1e4)).astype(np.float32)
    al = a[..., 3:]*(1-(smooth((z-22)/22)*cv2.GaussianBlur(land, (0, 0), 1.2))[..., None])
    cv2.imwrite(os.path.join(LAYERS, "temple.png"), (np.clip(a[..., :3]*al+bg*(1-al), 0, 1)*255+.5).astype(np.uint8))
    cv2.imwrite(os.path.join(LAYERS, "sky.png"), (z > 1e4).astype(np.uint8)*255)
    print("temple done", flush=True)


# ------------------------------------------------------------------ pictures
def layer(name):
    return cv2.imread(os.path.join(LAYERS, name+".png"), cv2.IMREAD_UNCHANGED).astype(np.float32)/255


def halo(n, cx=.5, cy=.385):
    """Saffron light behind his head, darkening to maroon, with soft rays (BGR, 0..1)."""
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)/n
    d, a = np.hypot(x-cx, y-cy), np.arctan2(y-cy, x-cx)
    mix = lambda c, to, w: c+(np.array(to)/255-c)*w[..., None]
    c = mix(np.zeros((n, n, 3))+np.array([40, 158, 252])/255, [20, 12, 104], smooth(d/.72))
    c = mix(c, [112, 220, 255], np.exp(-(d/.31)**2)*.86)
    rays = sum(w*np.cos(m*a+p) for m, p, w in ((11, .4, .32), (17, 1.9, .28), (29, .7, .22), (41, 2.6, .18)))
    return mix(c, [120, 205, 255], np.clip(rays*.5+.5, 0, 1)**2.2*np.exp(-((d-.34)/.20)**2)*.26)


def profile():
    a = layer("portrait")
    n, k = a.shape[0], a[..., 3:]
    f = np.clip(a[..., :3], 0, 1)**.90                                       # a little warmth and life in the middle tones
    g = f.mean(-1, keepdims=True)
    f = np.clip(g+(f-g)*1.07, 0, 1)*[.985, 1.0, 1.015]
    rim = np.clip((1-cv2.GaussianBlur(k, (0, 0), n*.010)[..., None])*2, 0, 1)*k
    f = f+(1-f)*rim*.16*np.array([.35, .72, 1.0])                            # the glow wraps round his outline
    q = f*k+halo(n)*(1-k)+np.random.default_rng(1).normal(0, .003, (n, n))[..., None]
    return (np.clip(q, 0, 1)*255+.5).astype(np.uint8)


def words(img, s, kind, px, cx, cy, fill, edge, line, blur):
    """Centred words with a dark outline and a soft shadow; they must stay inside the part that every screen shows."""
    from PIL import Image, ImageDraw, ImageFilter
    from studio import text
    f = text.font(kind, px)
    top, low = Image.new("RGBA", (W, H)), Image.new("RGBA", (W, H))
    x0, y0, x1, y1 = f.getbbox(s)
    x, y = cx-(x0+x1)/2, cy-(y0+y1)/2
    if x+x0 < SAFE[0]+20 or x+x1 > SAFE[2]-20 or y+y0 < SAFE[1]+10 or y+y1 > SAFE[3]-10:
        raise SystemExit(f"{s!r} is too long: phones would cut it off. Shorten it or use a smaller size.")
    dark = (20, 4, 0, 225)
    ImageDraw.Draw(low).text((x, y+6), s, font=f, fill=dark, stroke_width=int(line*2.6), stroke_fill=dark)
    ImageDraw.Draw(top).text((x, y), s, font=f, fill=fill, stroke_width=line, stroke_fill=edge)
    a = np.asarray(Image.alpha_composite(low.filter(ImageFilter.GaussianBlur(blur)), top)).astype(np.float32)/255
    return img*(1-a[..., 3:])+a[..., [2, 1, 0]]*a[..., 3:]


def banner(unit=141.0, cx=1812.0, crown=528.0):
    """unit: pixels per tenth of a metre; cx, crown: where his head is."""
    from studio import text
    b = cv2.resize(layer("temple"), (W, H), interpolation=cv2.INTER_CUBIC)
    sky = cv2.GaussianBlur(cv2.resize(layer("sky"), (W, H)), (0, 0), 1.5)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    w = smooth((np.hypot((x-2150)*.80, (y-985)*1.25)-260)/1150)*sky          # a later evening, away from the sunset
    b = b*(1-w[..., None])+np.clip(b, 0, 1)**1.35*np.array([.66, .42, .44])*w[..., None]
    b *= 1-.34*(smooth((y-1010)/430)*(1-sky))[..., None]*np.array([.75, 1, 1])
    b = cv2.GaussianBlur(b, (0, 0), 1.5)
    d = np.hypot(x-cx, y-crown-1.15*unit)/unit
    g = np.exp(-(d/2.6)**2)*.46+np.exp(-(d/1.5)**2)*.36                      # light behind his head
    b = 1-(1-np.clip(b, 0, 1))*(1-g[..., None]*np.array([.24, .64, 1.0]))
    a = layer("half")
    h = int(round(SPAN*unit))
    a = np.dstack([np.clip(a[..., :3], 0, 1)**.90*a[..., 3:], a[..., 3]])
    a = cv2.resize(a, (int(round(h*a.shape[1]/a.shape[0])), h), interpolation=cv2.INTER_AREA)
    t, l = int(round(crown-(AIM_Z+SPAN/2-CROWN)*unit)), int(round(cx-a.shape[1]/2))
    if t+h < H:
        raise SystemExit("the half figure does not reach the bottom of the banner; use a larger unit")
    a = a[:H-t, :W-l]
    b[t:, l:l+a.shape[1]] = b[t:, l:l+a.shape[1]]*(1-a[..., 3:])+a[..., :3]
    b = words(b, TITLE, "title", 134, 1112, 660, text.GOLD+(255,), (92, 18, 4, 255), 6, 11)
    b = words(b, LINE, "bold", 60, 1112, 812, text.CREAM+(255,), (60, 16, 6, 255), 4, 9)
    b += np.random.default_rng(2).normal(0, .0035, (H, W))[..., None]
    return (np.clip(b, 0, 1)*255+.5).astype(np.uint8)


def watermark(p, n=300):
    """The profile picture as a round badge with a golden ring, transparent outside."""
    m = n*4
    a = cv2.resize(p, (m, m), interpolation=cv2.INTER_AREA)
    y, x = np.mgrid[0:m, 0:m]
    d = np.hypot(x-m/2+.5, y-m/2+.5)/m
    a[(d > .462) & (d < .497)] = (64, 190, 250)
    return cv2.resize(np.dstack([a, ((d < .497)*255).astype(np.uint8)]), (n, n), interpolation=cv2.INTER_AREA)


def main(a):
    global OUT, LAYERS
    t = time.time()
    if "--draft" in a:
        OUT = LAYERS = os.path.join(LAYERS, "draft")
    os.makedirs(OUT, exist_ok=True), os.makedirs(LAYERS, exist_ok=True)
    if "--words" not in a:
        k = .25 if "--draft" in a else 1.0
        figures(k), temple(k)
    p = profile()
    cv2.imwrite(os.path.join(OUT, "profile.jpg"), p, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(os.path.join(OUT, "banner.jpg"), banner(), [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(os.path.join(OUT, "watermark.png"), watermark(p))
    print("%s: profile.jpg, banner.jpg, watermark.png  (%.0f s)" % (os.path.relpath(OUT, ROOT), time.time()-t))


if __name__ == "__main__":
    main(sys.argv[1:])
