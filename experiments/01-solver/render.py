import bpy, sys, json, time, mathutils as mu
take, ci, f0, f1 = sys.argv[-4:]; ci, f0, f1 = int(ci), int(f0), int(f1)
bpy.ops.wm.read_factory_settings(use_empty=True); s = bpy.context.scene; s.render.fps = 30
bpy.ops.import_scene.gltf(filepath=f"out/render/{take}.glb")
Y = mu.Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))
c = json.load(open("out/render/cams.json"))[ci]; Rm = mu.Matrix(c["R"]); cd = bpy.data.cameras.new("c"); co = bpy.data.objects.new("c", cd); s.collection.objects.link(co)
cd.sensor_width = 36; cd.lens = c["f"]/1920*36; M = (Y@Rm.transposed()@mu.Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1)))).to_4x4(); M.translation = Y@mu.Vector(c["c"]); co.matrix_world = M; s.camera = co
bpy.ops.mesh.primitive_plane_add(size=14); fl = bpy.context.object; m = bpy.data.materials.new("f"); m.diffuse_color = (.35, .3, .26, 1); fl.data.materials.append(m)
import os
if os.environ.get("SKIN"):
    for x in bpy.data.materials:
        if x is not m: x.diffuse_color = (.62, .38, .27, 1)
s.render.engine = "BLENDER_WORKBENCH"; sh = s.display.shading; sh.light = "STUDIO"; sh.color_type = "MATERIAL"; sh.show_shadows = True; sh.show_cavity = True
s.world = bpy.data.worlds.new("w"); s.world.color = (.6, .62, .65)
s.render.resolution_x, s.render.resolution_y = 1280, 720; s.render.image_settings.file_format = "JPEG"; s.render.image_settings.quality = 92
print("ACTION", [tuple(a.frame_range) for a in bpy.data.actions], [o.name for o in s.objects])
t = time.time()
for f in range(f0, f1):
    s.frame_set(f+OFF if (OFF := int(round(bpy.data.actions[0].frame_range[0]))) else f); s.render.filepath = f"//../../out/render/x" if False else bpy.path.abspath(f"{__import__('os').getcwd()}/out/render/{take}_{ci}/{f:04d}.jpg"); bpy.ops.render.render(write_still=True)
print("RENDERED", f1-f0, round(time.time()-t, 1))
