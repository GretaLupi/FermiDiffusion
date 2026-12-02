"""Blender schematic of the planar junction of the Elk calculation:
monolayer 1H-NbSe2, a tip plane above it (injection) and an exit plane below.

Run:  blender -b -P junction.py -- out.png
Distances in Angstrom, as in the calculation: a = 3.44, Se at +-1.68 from the
Nb plane, both planes 3.5 from the outer Se layers.
"""
import sys
import math
import bpy
from mathutils import Vector

out = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else "junction.png"

A = 3.44
ZSE = 1.68
D = 3.5
ZT, ZE = ZSE + D, -(ZSE + D)
R = 8.5  # radius of the round patch of the layer

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def material(name, color, rough=0.35, alpha=1.0, emission=0.0, metallic=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metallic
    if alpha < 1:
        b.inputs["Alpha"].default_value = alpha
        m.blend_method = "BLEND" if hasattr(m, "blend_method") else None
    if emission > 0:
        b.inputs["Emission Color"].default_value = (*color, 1)
        b.inputs["Emission Strength"].default_value = emission
    return m


nb_mat = material("Nb", (0.25, 0.42, 0.78), rough=0.3)
se_mat = material("Se", (0.95, 0.72, 0.18), rough=0.3)
bond_mat = material("bond", (0.55, 0.55, 0.58), rough=0.5)
tip_mat = material("tip", (0.20, 0.50, 0.90), rough=0.2, alpha=0.30)
exit_mat = material("exit", (0.90, 0.35, 0.25), rough=0.2, alpha=0.30)
arrow_mat = material("arrow", (0.85, 0.15, 0.2), rough=0.4, emission=0.6)

a1 = Vector((A, 0, 0))
a2 = Vector((A / 2, A * math.sqrt(3) / 2, 0))


def sphere(p, r, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=p, segments=32, ring_count=16)
    o = bpy.context.object
    bpy.ops.object.shade_smooth()
    o.data.materials.append(mat)


def cylinder(p, q, r, mat):
    d = q - p
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=d.length, location=(p + q) / 2, vertices=16)
    o = bpy.context.object
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = d.to_track_quat("Z", "Y")
    bpy.ops.object.shade_smooth()
    o.data.materials.append(mat)
    return o


nb_sites, se_cols = [], []
for i in range(-6, 7):
    for j in range(-6, 7):
        p = i * a1 + j * a2
        if p.length < R:
            nb_sites.append(p)
        q = p + (a1 + a2) / 3  # Se column of the trigonal prism (1H)
        if q.length < R:
            se_cols.append(q)

for p in nb_sites:
    sphere(p, 0.62, nb_mat)
for q in se_cols:
    for z in (ZSE, -ZSE):
        sphere(q + Vector((0, 0, z)), 0.5, se_mat)
for p in nb_sites:
    for q in se_cols:
        if (p - q).length < A / math.sqrt(3) + 0.05:
            for z in (ZSE, -ZSE):
                cylinder(p, q + Vector((0, 0, z)), 0.11, bond_mat)

# the two planes, slightly larger than the patch
for z, mat in ((ZT, tip_mat), (ZE, exit_mat)):
    bpy.ops.mesh.primitive_plane_add(size=2 * R + 3, location=(0, 0, z))
    bpy.context.object.data.materials.append(mat)
    bpy.ops.mesh.primitive_plane_add(size=2 * R + 3, location=(0, 0, z))
    o = bpy.context.object
    o.data.materials.append(material("edge", mat.diffuse_color[:3], rough=0.5))
    mod = o.modifiers.new("wire", "WIREFRAME")
    mod.thickness = 0.08

# arrow of the current, from the tip plane through the layer to the exit plane
x0 = Vector((R + 2.3, 0, 0))
cylinder(x0 + Vector((0, 0, ZT)), x0 + Vector((0, 0, ZE + 1.0)), 0.16, arrow_mat)
bpy.ops.mesh.primitive_cone_add(radius1=0.45, depth=1.0, location=x0 + Vector((0, 0, ZE + 0.5)))
c = bpy.context.object
c.rotation_euler = (math.pi, 0, 0)
c.data.materials.append(arrow_mat)

# camera and light
cam = bpy.data.cameras.new("cam")
cam.type = "ORTHO"
cam.ortho_scale = 24
co = bpy.data.objects.new("cam", cam)
scene.collection.objects.link(co)
co.location = (30, -36, 8)
co.rotation_euler = (Vector((0.6, 0, 0)) - co.location).to_track_quat("-Z", "Y").to_euler()
scene.camera = co

for loc, energy in (((10, -10, 20), 4.0), ((-15, -5, 8), 1.5)):
    ld = bpy.data.lights.new("sun", "SUN")
    ld.energy = energy
    lo = bpy.data.objects.new("sun", ld)
    scene.collection.objects.link(lo)
    lo.location = loc
    lo.rotation_euler = (-Vector(loc)).to_track_quat("-Z", "Y").to_euler()

world = bpy.data.worlds.new("w")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.6
scene.world = world

scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 64
scene.render.film_transparent = True
scene.render.resolution_x = 1400
scene.render.resolution_y = 1100
scene.view_settings.view_transform = "Standard"
scene.render.filepath = out
bpy.ops.render.render(write_still=True)
print("written", out)
