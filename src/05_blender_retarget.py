import bpy

# --- CONFIGURATION ---
BVH_FILE = "data/animations/output_motion.bvh"
TARGET_ARMATURE = "CharacterArmature"

# Map BVH joints to Mixamo bones
# Order must match skeleton declared in BVH and Mixamo
bvh_to_mixamo_map = {
    "Hips":          "mixamorig:Hips",
    "LeftHip":       "mixamorig:LeftUpLeg",
    "LeftKnee":      "mixamorig:LeftLeg",
    "LeftAnkle":     "mixamorig:LeftFoot",
    "Spine":         "mixamorig:Spine",
    "Chest":         "mixamorig:Spine1",
    "Neck":          "mixamorig:Neck",
    "Head":          "mixamorig:Head",
    "LeftShoulder":  "mixamorig:LeftArm",
    "LeftElbow":     "mixamorig:LeftForeArm",
    "LeftWrist":     "mixamorig:LeftHand",
    "RightHip":      "mixamorig:RightUpLeg",
    "RightKnee":     "mixamorig:RightLeg",
    "RightAnkle":    "mixamorig:RightFoot",
    "RightShoulder": "mixamorig:RightArm",
    "RightElbow":    "mixamorig:RightForeArm",
    "RightWrist":    "mixamorig:RightHand",
}

# --- 1. Import BVH to Blender (temporary armature) ---
# Remove any pre-existing imported BVH
for obj in bpy.data.objects:
    if obj.type == 'ARMATURE' and obj.name.startswith("Armature"):
        bpy.data.objects.remove(obj, do_unlink=True)

# Import BVH as a temporary armature
bpy.ops.import_anim.bvh(
    filepath=BVH_FILE,
    axis_forward='-Z', # BVH/Blender compatible
    axis_up='Y',
    global_scale=1.0,
    frame_start=1,
    use_fps_scale=True,
    update_scene_fps=True,
    update_scene_duration=True
)

# The newly imported armature will be named "Armature" (or similar)
src_armature = [obj for obj in bpy.data.objects if obj.type == 'ARMATURE' and obj.name.startswith("Armature")][0]
tgt_armature = bpy.data.objects[TARGET_ARMATURE]

# --- 2. Ensure both armatures are in rest pose and visible ---
bpy.ops.object.select_all(action='DESELECT')
src_armature.select_set(True)
tgt_armature.select_set(True)
bpy.context.view_layer.objects.active = tgt_armature

# --- 3. Add Copy Transforms constraints from BVH to Mixamo for all mapped bones ---
for bvh_name, mixamo_name in bvh_to_mixamo_map.items():
    if mixamo_name not in tgt_armature.pose.bones:
        print(f"Warning: Target bone {mixamo_name} not found in {TARGET_ARMATURE}. Skipping.")
        continue
    if bvh_name not in src_armature.pose.bones:
        print(f"Warning: Source bone {bvh_name} not found in imported BVH. Skipping.")
        continue
    tgt_bone = tgt_armature.pose.bones[mixamo_name]
    # Remove previous 'Copy Transforms' constraints with same name
    for con in [c for c in tgt_bone.constraints if c.type == 'COPY_TRANSFORMS' and c.name == 'BVHRetarget']:
        tgt_bone.constraints.remove(con)
    # Add constraint
    copy_trans = tgt_bone.constraints.new(type='COPY_TRANSFORMS')
    copy_trans.name = 'BVHRetarget'
    copy_trans.target = src_armature
    copy_trans.subtarget = bvh_name
    # Set to quaternion space
    copy_trans.owner_space = 'POSE'
    copy_trans.target_space = 'POSE'

# --- 4. Bake Action (keyframes) onto Mixamo rig, then remove constraints and imported armature ---
bpy.ops.nla.bake(
    frame_start=bpy.context.scene.frame_start,
    frame_end=bpy.context.scene.frame_end,
    only_selected=False,
    visual_keying=True,
    clear_constraints=True,  # Remove constraints after baking
    use_current_action=True,
    bake_types={'POSE'}
)

# Delete source BVH armature
bpy.data.objects.remove(src_armature, do_unlink=True)

# --- 5. Finish ---
print("Retargeting complete: Animation baked onto", TARGET_ARMATURE)
