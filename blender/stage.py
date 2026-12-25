"""Shared Cycles set-up."""
import bpy, numpy as np, os
from mathutils import Vector


def reset(w, h, samples=32, transparent=False, bounces=4):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    c = s.cycles
    c.samples, c.use_denoising, c.denoiser = samples, True, "OPENIMAGEDENOISE"
    c.use_adaptive_sampling, c.adaptive_threshold = True, 0.03
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces = bounces, 2, 2
    c.transmission_bounces, c.transparent_max_bounces, c.volume_bounces = 2, 6, 0
    c.caustics_reflective = c.caustics_refractive = False
    c.sample_clamp_indirect = 4
    s.render.use_persistent_data = True
    s.render.resolution_x, s.render.resolution_y = w, h
    s.render.film_transparent = transparent
    s.render.image_settings.file_format = "PNG"
    s.render.image_settings.color_mode = "RGBA" if transparent else "RGB"
    s.view_settings.view_transform = "AgX"
    s.view_settings.look = "AgX - Medium High Contrast"
    s.world = bpy.data.worlds.new("w")
    s.world.use_nodes = True
    try:                                     # use a GPU when there is one
        p = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA", "METAL", "HIP", "ONEAPI"):
            try:
                p.compute_device_type = kind
                p.get_devices()
                if any(d.type == kind for d in p.devices):
                    for d in p.devices:
                        d.use = True
                    c.device = "GPU"
                    break
            except Exception:
                continue
    except Exception:
        pass
    return s


def world(color, strength=1.0):
    b = bpy.context.scene.world.node_tree.nodes["Background"]
    b.inputs[0].default_value = (*color, 1)
    b.inputs[1].default_value = strength


def area(loc, target, size, power, color):
    l = bpy.data.lights.new("area", "AREA")
    l.size, l.energy, l.color = size, power, color
    o = bpy.data.objects.new("area", l)
    o.location = loc
    o.rotation_euler = (Vector(target)-Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(o)
    return o


def camera(loc, target, lens=50, dof=None, fstop=2.8):
    c = bpy.data.cameras.new("cam")
    c.lens = lens
    c.sensor_fit = "VERTICAL"
    c.sensor_height = 36
    c.clip_end = 5000
    o = bpy.data.objects.new("cam", c)
    o.location = loc
    o.rotation_euler = (Vector(target)-Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    if dof:
        c.dof.use_dof, c.dof.focus_distance, c.dof.aperture_fstop = True, dof, fstop
    bpy.context.scene.collection.objects.link(o)
    bpy.context.scene.camera = o
    return o


def render(path):
    bpy.context.scene.render.filepath = os.path.abspath(path)
    bpy.ops.render.render(write_still=True)


def portrait_lights():
    world((0.55, 0.62, 0.80), 0.35)
    area((-3.6, -5.0, 3.6), (0, 0, 0), 2.6, 420, (1.0, 0.86, 0.70))
    area((4.5, -3.4, 0.8), (0, 0, 0), 4.0, 110, (0.72, 0.82, 1.0))
    area((3.0, 4.2, 3.4), (0, 0, 0.2), 1.6, 620, (1.0, 0.72, 0.42))
    area((-3.6, 3.8, 2.4), (0, 0, 0.2), 1.6, 330, (1.0, 0.76, 0.50))
