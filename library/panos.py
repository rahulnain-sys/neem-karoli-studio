"""Photographic locations. Perspective views are cut from Poly Haven panoramas (CC0) at any heading,
then get metric depth, moving-water / sky / foliage masks and a light description for the character.

    python library/panos.py fetch            download the panoramas named in locations.yaml (Poly Haven, CC0)
    python library/panos.py build [id ...]   cut the plates into assets/plates
"""
import os, sys, json, urllib.request
import numpy as np, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, ".cache", "3d", "pano")
MODELS = os.path.join(ROOT, ".cache", "models")
W, H = 1188, 2112
EYE = 1.6                       # height of the panorama camera above the ground, metres


def pano(name):
    return cv2.imread(os.path.join(SRC, name+".jpg"))


def rays(yaw, pitch, hfov, w=W, h=H):
    """Unit view rays (x right, y forward, z up) and the focal length in pixels."""
    f = w/2/np.tan(np.radians(hfov)/2)
    x, y = np.meshgrid(np.arange(w)-(w-1)/2, (h-1)/2-np.arange(h))
    d = np.stack([x, np.full_like(x, f), y], -1).astype(np.float32)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    p, a = np.radians(pitch), np.radians(yaw)
    Y, Z = d[..., 1]*np.cos(p)-d[..., 2]*np.sin(p), d[..., 1]*np.sin(p)+d[..., 2]*np.cos(p)
    return np.stack([d[..., 0]*np.cos(a)+Y*np.sin(a), Y*np.cos(a)-d[..., 0]*np.sin(a), Z], -1), f


def cut(im, yaw, pitch=0, hfov=50, w=W, h=H):
    """Perspective view; yaw 0 = middle of the panorama, positive = to the right."""
    d, f = rays(yaw, pitch, hfov, w, h)
    ph, pw = im.shape[:2]
    u = (np.arctan2(d[..., 0], d[..., 1])/(2*np.pi)+.5)*pw-.5
    v = (.5-np.arcsin(np.clip(d[..., 2], -1, 1))/np.pi)*ph-.5
    k = pw/360*hfov/w
    if k > 1.3:                                        # avoid shimmer when shrinking
        im = cv2.GaussianBlur(im, (0, 0), .45*k)
    return cv2.remap(im, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LANCZOS4 if k < 1.3 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


# ------------------------------------------------------------------ understanding the picture
_m = {}
ADE = dict(sky=[2], water=[21, 26, 60, 109, 113, 128], leaf=[4, 9, 17, 66, 72], ground=[3, 6, 9, 11, 13, 29, 46, 52, 91, 94])


def _nets():
    if not _m:
        import torch, warnings
        warnings.filterwarnings("ignore")
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation, UperNetForSemanticSegmentation
        torch.set_num_threads(int(os.environ.get("THREADS", os.cpu_count() or 4)))
        d, u = os.path.join(MODELS, "depth"), os.path.join(MODELS, "upernet")
        _m.update(torch=torch, dp=AutoImageProcessor.from_pretrained(d), d=AutoModelForDepthEstimation.from_pretrained(d).eval(),
                  sp=AutoImageProcessor.from_pretrained(u), s=UperNetForSemanticSegmentation.from_pretrained(u).eval())
    return _m


def understand(im):
    """-> relative inverse depth, {sky, water, leaf, ground} soft masks at (h, w) of the picture"""
    n = _nets()
    torch, h, w = n["torch"], *im.shape[:2]
    rgb = cv2.cvtColor(cv2.resize(im, (w//2, h//2), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    with torch.no_grad():
        x = n["dp"](images=rgb, return_tensors="pt", size=dict(height=770, width=434), keep_aspect_ratio=False)
        d = n["d"](**x).predicted_depth[0].float().numpy()
        x = n["sp"](images=rgb, return_tensors="pt", size=dict(shortest_edge=512) if False else dict(height=912, width=512))
        p = n["s"](**x).logits[0].softmax(0).numpy()
    up = lambda q: cv2.resize(q.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    return up(d), {k: np.clip(up(p[c].sum(0)), 0, 1) for k, c in ADE.items()}


def refine(mask, im, r=24, eps=2e-3):
    """Edge-aware clean-up (guided filter), so masks follow leaves, rocks and shorelines."""
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)/255
    b = lambda q: cv2.boxFilter(q, -1, (2*r+1, 2*r+1))
    mg, mp = b(g), b(mask)
    a = (b(g*mask)-mg*mp)/(b(g*g)-mg*mg+eps)
    c = mp-a*mg
    return np.clip(b(a)*g+b(c), 0, 1)


def metric(rel, ground, pitch, f, sky):
    """Turn relative inverse depth into 1/metres using the known camera height over flat ground."""
    h, w = rel.shape
    y = (h-1)/2-np.arange(h)[:, None]*1.0
    p = np.radians(pitch)
    down = -(f*np.sin(p)+y*np.cos(p))/np.sqrt(f*f+y*y)                 # sine of the angle below the horizon
    true = np.broadcast_to(np.maximum(down, 0)/EYE, rel.shape)
    k = (ground > .6) & (true > .04) & (np.arange(h)[:, None] < h*.97)
    if k.sum() > 4000:
        x, t = rel[k], true[k]
        i = np.random.default_rng(0).choice(len(x), 4000)
        x, t = x[i], t[i]
        w_ = np.ones(len(x))
        for _ in range(12):                                             # robust straight-line fit
            A = np.stack([x, np.ones_like(x)], 1)*w_[:, None]
            s, o = np.linalg.lstsq(A, t*w_, rcond=None)[0]
            w_ = 1/np.sqrt(1e-3+np.abs(s*x+o-t))
        if s > 0:
            return np.clip(s*rel+o, 0, 1.2)*(1-sky)
    lo, hi = np.percentile(rel, 2), np.percentile(rel, 99.5)
    return np.clip((rel-lo)/(hi-lo), 0, 1)*.55*(1-sky)


def light(im, yaw):
    """Where the sun is relative to the view, and the colour of key and fill, from the whole panorama."""
    s = cv2.resize(im, (720, 360), interpolation=cv2.INTER_AREA).astype(np.float32)/255
    lin = s**2.2
    L = lin.mean(2)
    el = 90-np.arange(360)*.5
    up = cv2.GaussianBlur(L, (0, 0), 4)
    up[el < 0] = 0
    v, u = np.unravel_index(up.argmax(), up.shape)
    cosw = np.cos(np.radians(el))[:, None]
    sky = (lin[:180]*cosw[:180, :, None]).sum((0, 1))/(cosw[:180].sum()*720)
    gnd = (lin[180:]*cosw[180:, :, None]).sum((0, 1))/(cosw[180:].sum()*720)
    contrast = float(np.clip((up.max()-np.median(up[:180]))/(up.max()+1e-4), 0, 1))
    az = (u/720*360-180-yaw+180) % 360-180
    return dict(sun_az=round(float(az), 1), sun_el=round(float(el[v]), 1), sun=round(contrast, 2),
                sky=[round(float(c), 4) for c in sky], ground=[round(float(c), 4) for c in gnd])


def build(only=None, out=None):
    import yaml
    out = out or os.path.join(ROOT, "assets", "plates")
    os.makedirs(out, exist_ok=True)
    L = yaml.safe_load(open(os.path.join(ROOT, "library", "locations.yaml"), encoding="utf-8"))
    for lid, q in L.items():
        if only and lid not in only:
            continue
        im = None
        for v, (yaw, pitch, fov) in q["views"].items():
            b = os.path.join(out, f"{lid}.{v}")
            if os.path.exists(b+".json") and not only:
                continue
            if im is None:
                im = pano(q["pano"])
                if "wb" in q:                                                  # undo a colour cast: gains for red, green, blue
                    im = np.clip(im*np.array(q["wb"][::-1], np.float32), 0, 255).astype(np.uint8)
            p = cut(im, yaw, pitch, fov)
            f = W/2/np.tan(np.radians(fov)/2)
            rel, M = understand(p)
            sky = refine(M["sky"], p, 10, 4e-4)
            wat = refine(M["water"], p, 14, 8e-4)*(1-sky)
            leaf = np.clip(refine(M["leaf"], p, 20)-wat-sky, 0, 1)
            z = metric(rel, np.maximum(M["ground"], M["water"]), pitch, f, np.clip(sky*1.4-.2, 0, 1))
            write(b, p, z, np.stack([wat, sky, leaf], -1), dict(f=round(float(f), 1), pitch=pitch, eye=EYE, light=light(im, yaw), kind="photo"))
            print(lid, v, "water %.2f sky %.2f leaf %.2f" % (wat.mean(), sky.mean(), leaf.mean()), flush=True)


def write(b, rgb, z, masks, meta):
    """plate = picture (.webp) + third-size maps (.maps.webp: water/sky/leaf above, root of 1/metres below) + .json"""
    cv2.imwrite(b+".webp", rgb, [cv2.IMWRITE_WEBP_QUALITY, 80])
    s = (W//3, H//3)
    small = lambda q: cv2.resize(q.astype(np.float32), s, interpolation=cv2.INTER_AREA)
    d = small(np.sqrt(np.clip(z, 0, 1)))                                # square root keeps precision far away
    maps(b, np.dstack([small(masks[..., 0]), small(masks[..., 1]), small(masks[..., 2])]), d)
    json.dump(meta, open(b+".json", "w"))


def maps(b, m, d):
    im = np.vstack([m, np.dstack([d]*3)])
    cv2.imwrite(b+".maps.webp", (np.clip(im, 0, 1)*255+.5).astype(np.uint8), [cv2.IMWRITE_WEBP_QUALITY, 86])


def fetch():
    import yaml
    L = yaml.safe_load(open(os.path.join(ROOT, "library", "locations.yaml"), encoding="utf-8"))
    os.makedirs(SRC, exist_ok=True)
    for n in sorted({q["pano"] for q in L.values()}):
        p = os.path.join(SRC, n+".jpg")
        if not os.path.exists(p):
            urllib.request.urlretrieve(f"https://huggingface.co/datasets/Azily/polyhaven_outdoor/resolve/main/{n}_8k.png", p+".part")
            os.replace(p+".part", p)
            print("fetched", n, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["fetch"]:
        fetch()
    else:
        build(a[1:] or None)
