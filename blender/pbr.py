"""Real-world surface materials from Poly Haven (CC0, 1K), fetched on first use and projected without UVs."""
import os, json, time, functools, urllib.request, urllib.error
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, ".cache", "3d", "pbr")
REPO = "hanshuo123i/polyhaven-textures-1k"


def fetch(url, path):
    """Polite download: waits and retries when the server asks for a pause."""
    for k in range(7):
        try:
            urllib.request.urlretrieve(url, path+".part")
            os.replace(path+".part", path)
            return
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503) or k == 6:
                raise
            time.sleep(4*2**k)


def files(name):
    """{'diff': path, 'rough': path, 'disp': path} for a material listed in library/materials.json"""
    d = os.path.join(DIR, name)
    out = {}
    for k, f in INDEX()[name].items():
        p = os.path.join(d, k+os.path.splitext(f)[1])
        if not os.path.exists(p):
            os.makedirs(d, exist_ok=True)
            fetch(f"https://huggingface.co/datasets/{REPO}/resolve/main/{name}/{f}", p)
        out[k] = p
    return out


@functools.lru_cache(1)
def INDEX():
    with open(os.path.join(ROOT, "library", "materials.json")) as f:
        return json.load(f)


def material(name, size=10.0, bump=1.0, tint=None, sat=1.0, bright=1.0, rough=None, blend=.25, uv=False, rot=0.0, key=None, dirt=0.0, **principled):
    """size = scene units covered by one texture tile. Box projection in object space, or the mesh's own UVs."""
    import bpy
    key = key or f"{name}|{size}|{tint}|{bright}|{sat}|{rot}|{uv}|{rough}|{dirt}|{sorted(principled.items())}"
    if key in bpy.data.materials:
        return bpy.data.materials[key]
    F = files(name)
    m = bpy.data.materials.new(key)
    m.use_nodes = True
    nt = m.node_tree
    N, L = nt.nodes.new, nt.links.new
    b = nt.nodes["Principled BSDF"]
    for k, v in principled.items():
        s = b.inputs[k.replace("_", " ")]
        s.default_value = (*v, 1) if np.ndim(v) and len(v) == 3 else v
    tc, mp = N("ShaderNodeTexCoord"), N("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1/size,)*3
    mp.inputs["Rotation"].default_value = (0, 0, np.radians(rot))
    L(tc.outputs["UV" if uv else "Object"], mp.inputs[0])

    def tex(k, color):
        t = N("ShaderNodeTexImage")
        t.image = bpy.data.images.load(F[k], check_existing=True)
        t.image.colorspace_settings.name = "sRGB" if color else "Non-Color"
        if not uv:
            t.projection, t.projection_blend = "BOX", blend
        L(mp.outputs[0], t.inputs[0])
        return t
    c = tex("diff", True).outputs["Color"]
    if tint is not None or sat != 1 or bright != 1:
        h = N("ShaderNodeHueSaturation")
        h.inputs["Saturation"].default_value, h.inputs["Value"].default_value = sat, bright
        L(c, h.inputs["Color"])
        c = h.outputs[0]
        if tint is not None:                                       # multiply: painted or dyed surfaces keep their grain
            x = N("ShaderNodeMix")
            x.data_type, x.blend_type = "RGBA", "MULTIPLY"
            x.inputs[0].default_value = 1.0
            L(c, x.inputs[6])
            x.inputs[7].default_value = (*tint, 1)
            c = x.outputs[2]
    if dirt:                                                       # large soft stains and grime near the ground
        n = N("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = .9/size*4, 8
        L(tc.outputs["Object"], n.inputs["Vector"])
        r = N("ShaderNodeMapRange")
        r.inputs[1].default_value, r.inputs[2].default_value, r.inputs[3].default_value, r.inputs[4].default_value = .35, .75, 1.0, 1-dirt
        L(n.outputs[0], r.inputs[0])
        x = N("ShaderNodeMix")
        x.data_type, x.blend_type = "RGBA", "MULTIPLY"
        x.inputs[0].default_value = 1.0
        L(c, x.inputs[6]), L(r.outputs[0], x.inputs[7])
        c = x.outputs[2]
    L(c, b.inputs["Base Color"])
    if rough is not None:
        b.inputs["Roughness"].default_value = rough
    elif "rough" in F:
        L(tex("rough", False).outputs["Color"], b.inputs["Roughness"])
    if bump and "disp" in F:
        k = N("ShaderNodeBump")
        k.inputs["Strength"].default_value, k.inputs["Distance"].default_value = min(1, .8*bump), .012*size*bump
        L(tex("disp", False).outputs["Color"], k.inputs["Height"])
        L(k.outputs[0], b.inputs["Normal"])
    return m
