"""Neutral studio rig whose five lights are saved separately, so the compositor can re-light a finished render
to match any location: sun from the left, from behind, moonlight, firelight..."""
import os
import numpy as np

GROUPS = ("keyL", "keyR", "fill", "rimL", "rimR")
LUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "tone.npy")


def setup(target, az, dist=24.0, scale=1.0):
    """az = compass angle of the camera around the target (0 = in front of the figure, positive = figure's left)."""
    import bpy, stage
    s = bpy.context.scene
    vl = bpy.context.view_layer
    for g in GROUPS:
        if g not in vl.lightgroups:
            vl.lightgroups.add(name=g)
    t = np.asarray(target, float)

    def at(a, el, d):
        a, el = np.radians(az+a), np.radians(el)
        return t+d*np.array([np.sin(a)*np.cos(el), -np.cos(a)*np.cos(el), np.sin(el)])
    stage.world((1, 1, 1), .34*scale)
    s.world.lightgroup = "fill"
    k = (dist/24.0)**2*scale
    for g, a, el, size, p in (("keyL", -48, 40, 5.0, 4300), ("keyR", 48, 40, 5.0, 4300), ("fill", 6, 14, 15.0, 900),
                              ("rimL", -146, 36, 6.0, 7500), ("rimR", 146, 36, 6.0, 7500)):
        o = stage.area(at(a, el, dist), t, size*dist/24.0, p*k, (1, 1, 1))
        o.lightgroup = g


def render(path_png, exr=None, box=None, size=None):
    """Display-referred RGBA picture; with `exr`, also the linear light-group passes."""
    import bpy
    s = bpy.context.scene
    r = s.render
    W, H = size or (r.resolution_x, r.resolution_y)
    r.use_border = r.use_crop_to_border = box is not None
    if box:
        x0, y0, x1, y1 = box
        r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = x0/W, x1/W, 1-y1/H, 1-y0/H
    bpy.ops.render.render()
    im = bpy.data.images["Render Result"]
    f = r.image_settings
    f.file_format, f.color_mode, f.color_depth = "PNG", "RGBA", "8"
    im.save_render(path_png, scene=s)
    if exr:
        f.media_type = "MULTI_LAYER_IMAGE"
        f.file_format, f.color_depth = "OPEN_EXR_MULTILAYER", "16"
        im.save_render(exr, scene=s)
        f.media_type = "IMAGE"
        f.file_format, f.color_mode, f.color_depth = "PNG", "RGBA", "8"


def fractions(exr, guide):
    """Share of the light at every pixel that came from each group: (h, w, 5), smooth, sums to one."""
    import OpenEXR, cv2
    c = {}
    with OpenEXR.File(exr) as f:
        for part in f.parts:
            for k, ch in part.channels.items():
                c[k] = ch.pixels
    out = []
    for g in GROUPS:
        ks = [k for k in c if f"_{g}" in k and "Combined" in k]
        a = [c[k] for k in ks]
        if len(ks) == 1:
            a = np.asarray(a[0], np.float32)
        else:
            a = np.stack([np.asarray(q, np.float32) for q, k in zip(a, ks) if k.rsplit(".", 1)[-1] in "RGB"], -1)
        out.append(a[..., :3].mean(-1))
    L = np.maximum(np.stack(out, -1), 0)
    L = np.nan_to_num(L)
    al = guide[..., 3].astype(np.float32)/255
    w = al[..., None]
    b = lambda q, s_: cv2.GaussianBlur(q.astype(np.float32), (0, 0), s_)
    L = np.minimum(L, np.percentile(L[al > .5], 99.5) if (al > .5).any() else 1)
    N, Z = b(L*w, 2.2), b(L.sum(-1, keepdims=True)*w, 2.2)
    if Z.ndim == 2:
        Z = Z[..., None]
    F = N/np.maximum(Z, 1e-5)
    return np.where(Z > 1e-4, F, .2)


def tone_table():
    """Display value for each scene brightness (grey), 2^-10 .. 2^5: the inverse lets the compositor work in linear light."""
    import bpy, stage, tempfile
    s = stage.reset(256, 4, 1)
    s.cycles.use_denoising = False
    from mesh import make_mesh
    m = bpy.data.materials.new("ramp")
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    e, o = nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeOutputMaterial")
    a = nt.nodes.new("ShaderNodeAttribute")
    a.attribute_name = "v"
    nt.links.new(a.outputs["Fac"], e.inputs["Strength"])
    nt.links.new(e.outputs[0], o.inputs[0])
    X = np.linspace(-1, 1, 1025)
    V = np.array([[x, 0, z] for x in X for z in (-.1, .1)])
    ob = make_mesh("ramp", V, np.array([[2*i, 2*i+2, 2*i+3, 2*i+1] for i in range(1024)]), m)
    at = ob.data.attributes.new("v", "FLOAT", "POINT")
    at.data.foreach_set("value", np.repeat(2.0**(-10+15*(X+1)/2), 2).astype(np.float32))
    c = stage.camera((0, -5, 0), (0, 0, 0))
    c.data.type, c.data.ortho_scale, c.data.sensor_fit = "ORTHO", 2.0, "HORIZONTAL"
    p = os.path.join(tempfile.mkdtemp(), "r.png")
    s.render.image_settings.color_depth = "16"
    stage.render(p)
    import cv2
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    return im[1, :, 1].astype(np.float32)/65535


if __name__ == "__main__":
    t = tone_table()
    np.save(LUT, t)
    print(t[::16].round(3))
