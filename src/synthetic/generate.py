import blenderproc as bproc
import bpy
import os
import numpy as np
from PIL import Image
from pathlib import Path
import cv2
import json

# ---------------- Config ----------------
NUM_VIEWS = 1              # skip if you already added this from the resume fix
CYCLETOTAL = 100
VAL_PERCENT = 10
TEST_PERCENT = 10
PLANE_SIZE = 4             # metres (was 2); wider FOV needs a bigger plane

# Intel RealSense D405, color stream at 1280x720
WIDTH, HEIGHT = 848, 480
D405_BASE_W = 1280
D405_F = 650.0             # px at 1280 wide (approx, from the ~87x58 deg FOV)
FOCAL_JITTER = 0.02        # +-2 %
PP_JITTER = 0.005          # principal point +-0.5 % of image width
USE_DISTORTION = True
DIST_K1 = (-0.02, 0.02)
DIST_K2 = (-0.01, 0.01)
DIST_P = (-5e-4, 5e-4)
PAD = int(np.ceil(0.035 * WIDTH)) if USE_DISTORTION else 0
CLIP_START, CLIP_END = 0.01, 2.0

bproc.init()

scene = bpy.context.scene

world = bpy.context.scene.world
world.use_nodes = True


# Cycles
scene.render.engine = "CYCLES"
scene.cycles.device = "GPU"
scene.cycles.samples = 32
scene.cycles.use_denoising = True

# Configure OptiX
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()

for device in prefs.devices:
    device.use = (device.type == "OPTIX")
    print(device.name, device.type, device.use)

scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"
scene.view_settings.exposure = 0.0
scene.view_settings.gamma = 1.0
scene.display_settings.display_device = "sRGB"

def r(bounds, outAsArray=False):
    if isinstance(bounds, tuple):
        return np.random.uniform(bounds[0], bounds[1])
    elif isinstance(bounds, dict):
        if outAsArray:
            return np.array([
                np.random.uniform(bounds['x'][0], bounds['x'][1]),
                np.random.uniform(bounds['y'][0], bounds['y'][1]),
                np.random.uniform(bounds['z'][0], bounds['z'][1])
            ])
        else:
            return [
                np.random.uniform(bounds['x'][0], bounds['x'][1]),
                np.random.uniform(bounds['y'][0], bounds['y'][1]),
                np.random.uniform(bounds['z'][0], bounds['z'][1])
            ]
    elif isinstance(bounds, list):
        return np.random.choice(bounds)
    elif isinstance(bounds, int):
        return np.random.randint(1,bounds+1)


def initialize_background():
    texture_folder = CURRENT_DIR/ "assets" / "backgrounds"

    texture_paths = list(texture_folder.glob("*"))

    # Create plane
    plane = bproc.object.create_primitive("PLANE", size=PLANE_SIZE)
    plane.set_location([0, 0, 0])

    # Create material
    material = bproc.material.create("BackgroundMaterial")

    # Load the first texture
    images = [
        bpy.data.images.load(str(path), check_existing=True)
        for path in texture_paths
    ]
    for img in images:
        img.use_fake_user = True

    material.set_principled_shader_value("Base Color", images[0])
    material.set_principled_shader_value("Roughness", 1.0)

    plane.replace_materials(material)

    # Find the image texture node so we can change its image later
    texture_node = next(
        node for node in material.blender_obj.node_tree.nodes
        if node.type == "TEX_IMAGE"
    )
    nodes = material.blender_obj.node_tree.nodes
    links = material.blender_obj.node_tree.links

    tex_coord = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")

    # Connect UV coordinates through the mapping node
    links.new(tex_coord.outputs["UV"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], texture_node.inputs["Vector"])

    # Enable texture repetition
    texture_node.extension = "REPEAT"

    # Repeat texture 4 times in each direction
    mapping.inputs["Scale"].default_value = (4, 4, 1)
    texture_node.name = "BG_Tex"
    mapping.name = "BG_Mapping"
    for img in images:
        img.use_fake_user = True

    image_names = [img.name for img in images]
    material_name = material.blender_obj.name
    return plane, image_names, material_name


def randomize_background(image_names, material_name):
    nodes = bpy.data.materials[material_name].node_tree.nodes
    tex = nodes["BG_Tex"]
    mp = nodes["BG_Mapping"]

    tex.image = bpy.data.images[image_names[np.random.randint(len(image_names))]]
    scale = np.random.uniform(2, 6) * PLANE_SIZE / 2   # keeps tile size constant
    mp.inputs["Scale"].default_value = (scale, scale, 1)
    mp.inputs["Location"].default_value = (np.random.uniform(0, 1), np.random.uniform(0, 1), 0)
    mp.inputs["Rotation"].default_value = (0, 0, np.random.uniform(0, 2 * np.pi))

screw_colors = [
    [0.65, 0.67, 0.70, 1],  # Stainless steel
    [0.45, 0.47, 0.50, 1],  # Dark steel
    [0.75, 0.65, 0.40, 1],  # Brass
    [0.15, 0.15, 0.17, 1],  # Black oxide
    [0.72, 0.73, 0.75, 1],  # Zinc plated
]


def initialize_objects(maxPerType=10):
    """Load every STL model from assets/objects and create a reusable pool."""

    target_folder = CURRENT_DIR / "assets" / "objects"

    # Find all STL files
    model_paths = sorted(target_folder.glob("*.stl"))

    if not model_paths:
        raise RuntimeError(f"No STL models found in {target_folder}")

    pool = []
    class_names = []

    for class_id, model_path in enumerate(model_paths):

        # Class name is filename without extension
        class_name = model_path.stem
        class_names.append(class_name)

        print(f"Loading class {class_id}: {class_name}")

        for _ in range(maxPerType):
            screw = bproc.loader.load_obj(str(model_path))[0]

            screw.set_scale([0.001] * 3)
            screw.set_cp("category_id", class_id + 1)

            mat = bproc.material.create(
                f"ScrewMaterial_{class_id}_{len(pool)}"
            )
            screw.replace_materials(mat)

            screw.hide(True)
            pool.append((screw, mat))

    return pool, class_names


def randomize_objects(pool, plane,
                      spawnBounds={'x': (-0.10, 0.10),
                                   'y': (-0.10, 0.10)},
                      spawnHeight=0.05,
                      heightStep=0.04,
                      maxScrewsPerScene=5):
    # Reset the pool. Only objects with rigid body enabled take part in the
    # simulation, so inactive screws can't iviewsviewsnterfere.
    for screw, _ in pool:
        if screw.has_rigidbody_enabled():
            screw.disable_rigidbody()
        screw.hide(True)

    # The physics helper may strip rigid body from the plane, so re-enable it
    if not plane.has_rigidbody_enabled():
        plane.enable_rigidbody(active=False, collision_shape="MESH", friction=0.8)

    count = np.random.randint(0, maxScrewsPerScene + 1)
    count = min(count, len(pool))
    chosen = np.random.choice(len(pool), size=count, replace=False)

    active = []
    for n, idx in enumerate(chosen):
        screw, mat = pool[idx]

        mat.set_principled_shader_value(
            "Base Color", screw_colors[np.random.randint(len(screw_colors))])
        mat.set_principled_shader_value("Metallic", r((0.3, 1.0)))
        mat.set_principled_shader_value("Roughness", r((0.1, 0.7)))

        # Random xy, full random 3D orientation, and a staggered height.
        # A 38 mm screw has a bounding radius under 0.02 m, so 0.04 m of
        # vertical spacing guarantees no initial interpenetration, which would
        # make the solver explode. Higher screws land on lower ones.
        x = np.random.uniform(*spawnBounds['x'])
        y = np.random.uniform(*spawnBounds['y'])
        z = spawnHeight + n * heightStep

        screw.hide(False)
        screw.set_location([x, y, z])
        screw.set_rotation_euler(bproc.sampler.uniformSO3())

        screw.enable_rigidbody(
            active=True,
            collision_shape="CONVEX_HULL",
            collision_margin=0.0005,   # default Bullet margins are huge at this scale
            mass=0.005,                # about 5 g
            friction=0.6,
            angular_damping=0.2,
            linear_damping=0.04
        )
        active.append(screw)

    if active:
        bproc.object.simulate_physics_and_fix_final_poses(
            min_simulation_time=1,
            max_simulation_time=4,
            check_object_interval=1,
            substeps_per_frame=10,
            solver_iters=10
        )

    # Remove rigid body again in case the helper left it on, and hide anything
    # that fell through the floor or rolled out of the workspace
    valid = []
    for screw in active:
        if screw.has_rigidbody_enabled():
            screw.disable_rigidbody()
        loc = screw.get_location()
        if loc[2] < -0.01 or abs(loc[0]) > 0.6 or abs(loc[1]) > 0.6:
            screw.hide(True)
            continue
        valid.append(screw)

    if len(valid) < len(active):
        print(f"Warning: {len(active) - len(valid)} screw(s) left the workspace")

    return valid


def randomize_intrinsics():
    s = WIDTH / D405_BASE_W
    f = D405_F * s * (1 + np.random.uniform(-FOCAL_JITTER, FOCAL_JITTER))
    cx = WIDTH / 2 + np.random.uniform(-PP_JITTER, PP_JITTER) * WIDTH
    cy = HEIGHT / 2 + np.random.uniform(-PP_JITTER, PP_JITTER) * WIDTH
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64)

    dist = np.zeros(5)  # OpenCV order: k1, k2, p1, p2, k3
    if USE_DISTORTION:
        dist[0] = np.random.uniform(*DIST_K1)
        dist[1] = np.random.uniform(*DIST_K2)
        dist[2:4] = np.random.uniform(*DIST_P, size=2)

    K_render = K.copy()
    K_render[0, 2] += PAD
    K_render[1, 2] += PAD
    w, h = WIDTH + 2 * PAD, HEIGHT + 2 * PAD
    bproc.camera.set_resolution(w, h)
    bproc.camera.set_intrinsics_from_K_matrix(
        K_render, image_width=w, image_height=h,
        clip_start=CLIP_START, clip_end=CLIP_END)
    return K, dist


def build_distortion_maps(K, dist):
    u, v = np.meshgrid(np.arange(WIDTH, dtype=np.float32),
                       np.arange(HEIGHT, dtype=np.float32))
    pts = np.stack([u.ravel(), v.ravel()], axis=-1).reshape(-1, 1, 2)
    # distorted output pixel -> ideal pinhole pixel, then shift into the padded render
    ideal = cv2.undistortPoints(pts, K, dist, P=K).reshape(HEIGHT, WIDTH, 2)
    return (ideal[..., 0] + PAD).astype(np.float32), (ideal[..., 1] + PAD).astype(np.float32)


def remap_nearest(seg, map_x, map_y):
    seg = np.squeeze(np.asarray(seg))
    xi = np.rint(map_x).astype(np.int32)
    yi = np.rint(map_y).astype(np.int32)
    h, w = seg.shape
    valid = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    out = np.zeros(map_x.shape, dtype=seg.dtype)
    out[valid] = seg[yi[valid], xi[valid]]
    return out


def apply_distortion(data, K, dist):
    if not USE_DISTORTION:
        return data
    map_x, map_y = build_distortion_maps(K, dist)
    data["colors"] = [
        cv2.remap(np.asarray(img), map_x, map_y, cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_REPLICATE)
        for img in data["colors"]
    ]
    for key in ("instance_segmaps", "class_segmaps"):
        data[key] = [remap_nearest(m, map_x, map_y) for m in data[key]]
    return data



def randomize_camera(numViewsPerScene=1, 
                     cameraBounds={'x':(-0.12,0.12),'y':(-0.12,0.12),'z':(0.1,0.40)}, 
                     targetBounds={'x':(-0.05,0.05), 'y':(-0.05,0.05), 'z':(0,0.02)}):
    bproc.utility.reset_keyframes()

    for i in range(0, numViewsPerScene):
        camera_location = r(cameraBounds, True)
        target_location = r(targetBounds, True)

        forward_vec = target_location - camera_location

        rotation = bproc.camera.rotation_from_forward_vec(forward_vec, inplane_rot=r((-np.pi, np.pi)))

        cam_pose = bproc.math.build_transformation_mat(
            camera_location,
            rotation
        )
        bproc.camera.add_camera_pose(cam_pose)

def initialize_lights(maxNumLightsPerScene = 4):
    lights = []

    for i in range(maxNumLightsPerScene):
        light = bproc.types.Light()
        light.set_type("POINT")
        light.set_energy(0)
        lights.append(light)

    return lights

def randomize_lighting(
    lights,
    lightTypes=["POINT", "AREA"],
    totalEnergyPerM2=(15, 40),     # total W per m^2 of distance, tune on the pilot
    sizeBounds=(0.05, 0.4),
    pointRadiusBounds=(0.01, 0.3),
    locationBounds={'x': (-2, 2), 'y': (-2, 2), 'z': (0.75, 2)},
    target=np.array([0.0, 0.0, 0.01]),
):
    activeNumLights = r(len(lights))
    total = r(totalEnergyPerM2)

    for i, light in enumerate(lights):
        if i < activeNumLights:
            lightType = r(lightTypes)
            light.set_type(lightType)

            loc = r(locationBounds, True)
            light.set_location(loc)

            d2 = float(np.sum((loc - target) ** 2))
            light.set_energy(total * d2 / activeNumLights)

            light.set_color([r((0.7, 1.0)) for _ in range(3)])

            if lightType == "AREA":
                light.blender_obj.data.shape = "DISK"
                light.blender_obj.data.size = r(sizeBounds)
            else:
                light.blender_obj.data.shadow_soft_size = r(pointRadiusBounds)
        else:
            light.set_energy(0)


def render():
    # Render normal RGB images
    # bproc.renderer.enable_segmentation_output(map_by=["instance","class"], default_values={"class": 0})
    data = bproc.renderer.render()

    return data


def random_motion_blur(img, max_len=9):
    length = np.random.randint(3, max_len + 1)
    angle = np.random.uniform(0, 180)

    kernel = np.zeros((length, length), dtype=np.float32)
    kernel[length // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, M, (length, length))
    kernel /= max(kernel.sum(), 1e-6)

    return cv2.filter2D(img, -1, kernel)


_dist_cache = {}
def vignette_dist(h, w):
    if (h, w) not in _dist_cache:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        _dist_cache[(h, w)] = np.sqrt(((xx - w/2)/(w/2))**2 + ((yy - h/2)/(h/2))**2) / np.sqrt(2)
    return _dist_cache[(h, w)]

def augment_rgb(img):
    """img: float32 RGB in [0, 1], shape (H, W, 3)."""
    h, w = img.shape[:2]

    # White balance / color cast: per-channel gain
    img = img * np.random.uniform(0.9, 1.1, size=3).astype(np.float32)

    # Exposure, contrast, gamma
    img = img * np.random.uniform(0.7, 1.3)
    mean = img.mean()
    img = (img - mean) * np.random.uniform(0.8, 1.2) + mean
    img = np.clip(img, 0, 1) ** np.random.uniform(0.8, 1.25)

    # Vignetting
    if np.random.rand() < 0.5:
        dist = vignette_dist(h, w)
        strength = np.random.uniform(0.05, 0.35)
        img = img * (1 - strength * dist ** 2)[..., None]

    # Chromatic aberration: shift red and blue by opposite sub-pixel amounts
    if np.random.rand() < 0.4:
        shift = np.random.uniform(0.3, 1.2)
        for ch, s in ((0, shift), (2, -shift)):
            M = np.float32([[1, 0, s], [0, 1, 0]])
            img[..., ch] = cv2.warpAffine(
                img[..., ch], M, (w, h), borderMode=cv2.BORDER_REFLECT
            )

    # Defocus or motion blur (never both)
    roll = np.random.rand()
    if roll < 0.4:
        sigma = np.random.uniform(0.3, 1.0)
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    elif roll < 0.6:
        img = random_motion_blur(img)

    # Sensor noise: signal-dependent shot noise plus constant read noise
    img = np.clip(img, 0, 1)

    shot = np.exp(np.random.uniform(np.log(5e-5), np.log(5e-4)))
    read = np.exp(np.random.uniform(np.log(0.001), np.log(0.005)))

    noise = np.random.normal(0, 1, img.shape).astype(np.float32)
    img = img + noise * np.sqrt(shot * img + read ** 2)

    img = (np.clip(img, 0, 1) * 255).astype(np.uint8)

    # JPEG compression artifacts
    if np.random.rand() < 0.6:
        quality = np.random.randint(70, 95)
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            img = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    return img


def postprocess(data):
    processed = []
    for image in data["colors"]:
        image = np.asarray(image)
        if image.dtype == np.uint8:
            image = image.astype(np.float32) / 255.0
        else:
            image = np.clip(image.astype(np.float32), 0, 1)
        processed.append(augment_rgb(image))

    data["colors"] = processed
    return data

def split_for(index):
    count  = (index % CYCLETOTAL) 
    if (count < VAL_PERCENT):
        return "val"
    elif (count > VAL_PERCENT) and (count < (VAL_PERCENT+TEST_PERCENT)):
        return "test"
    else:
        return "train"


def write_data_yaml(class_names):
    out = (CURRENT_DIR / "output").resolve()
    out.mkdir(parents=True, exist_ok=True)
    lines = [
        f"path: {json.dumps(str(out))}",
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    lines += [f"  {i}: {json.dumps(n)}" for i, n in enumerate(class_names)]
    (out / "data.yaml").write_text("\n".join(lines) + "\n")

def save(data, index, class_names):
    target_folder = CURRENT_DIR / "output"

    split = split_for(index)
    image_folder = target_folder / "images" / split
    label_folder = target_folder / "labels" / split
    debug_folder = target_folder / "debug"

    for folder in (image_folder, label_folder, debug_folder):
        folder.mkdir(parents=True, exist_ok=True)

    colors = data["colors"]
    instance_maps = data["instance_segmaps"]
    class_maps = data["class_segmaps"]

    for i, (image, instance_map, class_map) in enumerate(
        zip(colors, instance_maps, class_maps)
    ):
        height, width = image.shape[:2]

        image = np.asarray(image)
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = image * 255.0
            image = np.clip(image, 0, 255).astype(np.uint8)

        filename = f"view{i}_scene{index:04d}"

        Image.fromarray(image).save(image_folder / f"{filename}.png")

        annotations = generate_yolo_annotations(
            np.squeeze(instance_map),
            np.squeeze(class_map),
            width,
            height
        )

        with open(label_folder / f"{filename}.txt", "w") as f:
            f.write("\n".join(annotations))



def generate_yolo_annotations(instance_map, class_map, image_width, image_height,
                              min_pixels=30):
    annotations = []

    for instance_id in np.unique(instance_map):
        mask = instance_map == instance_id

        # Skip tiny, mostly occluded instances
        if mask.sum() < min_pixels:
            continue

        # Recover the class ID, ignoring background pixels
        class_pixels = class_map[mask]
        class_pixels = class_pixels[class_pixels > 0]
        if len(class_pixels) == 0:
            continue

        category_id = int(np.bincount(class_pixels.astype(np.int64)).argmax())
        class_id = category_id - 1

        # Visible pixel coordinates as (x, y); +0.5 moves to pixel centers
        ys, xs = np.where(mask)
        points = np.column_stack((xs, ys)).astype(np.float32) + 0.5

        # Smallest rotated rectangle around the visible pixels
        hull = cv2.convexHull(points)
        rect = cv2.minAreaRect(hull)
        corners = cv2.boxPoints(rect)  # 4x2 array, (x, y)

        # Normalize and clip to the image
        corners[:, 0] = np.clip(corners[:, 0] / image_width, 0, 1)
        corners[:, 1] = np.clip(corners[:, 1] / image_height, 0, 1)

        coords = " ".join(f"{v:.6f}" for v in corners.flatten())
        annotations.append(f"{class_id} {coords}")

    return annotations


def visualize_annotations(image, annotations, class_names):
    image = image.copy()
    height, width = image.shape[:2]

    for annotation in annotations:
        values = annotation.split()
        class_id = int(values[0])
        corners = np.array(values[1:], dtype=np.float32).reshape(4, 2)
        corners[:, 0] *= width
        corners[:, 1] *= height
        corners = corners.astype(np.int32)

        cv2.polylines(image, [corners], isClosed=True, color=(0, 255, 0), thickness=2)

        # Label at the topmost corner
        top = corners[np.argmin(corners[:, 1])]
        cv2.putText(
            image,
            class_names[class_id],
            (int(top[0]), int(top[1]) - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

    return image


def randomize_world():
    nt = bpy.context.scene.world.node_tree
    bg = nt.nodes["Background"]


    for link in list(nt.links):          # drop any previous Color link
        if link.to_socket == bg.inputs["Color"]:
            nt.links.remove(link)
    bg.inputs["Color"].default_value = (*np.random.uniform(0.2, 1.0, 3), 1)
    bg.inputs["Strength"].default_value = np.random.uniform(0.2, 2.0)

bproc.renderer.set_light_bounces(diffuse_bounces=3, glossy_bounces=4, max_bounces=8)

CURRENT_DIR = Path(__file__).resolve().parent
lights = initialize_lights()
backgroundPlane, image_names, bg_material = initialize_background()
backgroundPlane.enable_rigidbody(active=False, collision_shape="MESH", friction=0.8)
pool, class_names = initialize_objects(maxPerType=2)
write_data_yaml(class_names)

bproc.renderer.enable_segmentation_output(
    map_by=["instance", "class"],
    default_values={"category_id": 0}
)

START = int(os.environ.get("START", 0))
COUNT = int(os.environ.get("COUNT", 50))

for i in range(START, START + COUNT):
    last_label = (CURRENT_DIR / "output" / "labels" / split_for(i)
                  / f"view{NUM_VIEWS - 1}_scene{i:04d}.txt")
    if last_label.exists():
        continue

    np.random.seed(i)
    randomize_world()
    randomize_lighting(lights)
    randomize_background(image_names, bg_material)
    objects = randomize_objects(pool, backgroundPlane, maxScrewsPerScene=20)
    K, dist = randomize_intrinsics()
    randomize_camera(NUM_VIEWS)

    data = render()
    data = apply_distortion(data, K, dist)   # geometry first
    data = postprocess(data)                 # then photometric augmentation
    save(data, i, class_names)
    print(f"[done] scene {i}", flush=True)