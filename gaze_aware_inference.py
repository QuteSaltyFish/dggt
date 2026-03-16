"""
DGGT Gaze-Aware Inference: 6-camera nuScenes rendering with gaze-based
dynamic object editing.

Pipeline:
1. Load all 6 camera images per frame from preprocessed nuScenes data
2. Run DGGT forward pass → 3D Gaussians (static + dynamic)
3. Classify dynamic Gaussians by BEV gaze cone (in-gaze vs blind-spot)
4. Shift blind-spot dynamic Gaussians using Kalman filter estimates
5. Render GT and gaze-modified images from all 6 cameras
6. Output side-by-side comparison

Usage:
    python gaze_aware_inference.py \
        --data_dir data/nuscenes/processed_10Hz/mini \
        --scene 001 \
        --ckpt_path pretrained/model_latest_waymo.pt \
        --gaze_center 0 --gaze_fov 120 \
        --num_frames 8 \
        --output_dir output/gaze_aware
"""

import argparse
import json
import math
import os
import time

import imageio
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as TF

from dggt.models.vggt import VGGT
from dggt.utils.pose_enc import pose_encoding_to_extri_intri
from dggt.utils.geometry import unproject_depth_map_to_point_map
from dggt.utils.gs import concat_list, get_split_gs
from gsplat.rendering import rasterization


# --------------------------------------------------------------------------- #
# Gaze cone logic (BEV azimuth classification)
# --------------------------------------------------------------------------- #

def angle_in_arc(angle, arc_min, arc_max):
    """Check if angle lies in CCW arc [arc_min, arc_max]. Handles wraparound."""
    a = (angle + math.pi) % (2 * math.pi) - math.pi
    lo = (arc_min + math.pi) % (2 * math.pi) - math.pi
    hi = (arc_max + math.pi) % (2 * math.pi) - math.pi
    if lo <= hi:
        return (a >= lo) & (a <= hi)
    else:
        return (a >= lo) | (a <= hi)


def classify_points_by_gaze(
    points_world: torch.Tensor,
    ego_pose: np.ndarray,
    gaze_center_deg: float,
    gaze_fov_deg: float,
) -> torch.Tensor:
    """Classify 3D world points as in-gaze (True) or blind-spot (False).

    Args:
        points_world: (N, 3) world coordinates of Gaussian centers
        ego_pose: (4, 4) ego-to-world transform (lidar_pose)
        gaze_center_deg: Gaze center angle in degrees (0=forward, CCW positive)
        gaze_fov_deg: Gaze field of view in degrees

    Returns:
        Boolean tensor of shape (N,). True = in gaze cone.
    """
    # Transform world points to ego (BEV) frame
    ego_inv = np.linalg.inv(ego_pose)
    R = torch.tensor(ego_inv[:3, :3], dtype=torch.float32, device=points_world.device)
    t = torch.tensor(ego_inv[:3, 3], dtype=torch.float32, device=points_world.device)
    points_ego = points_world @ R.T + t  # (N, 3)

    # BEV azimuth: x=lateral, y=forward in ego frame
    # But nuScenes convention: x=forward in lidar frame
    # From the data, ego_pose is lidar-to-world, so ego frame x=forward
    azimuth = torch.atan2(points_ego[:, 1], points_ego[:, 0])  # (N,)

    half_fov = math.radians(gaze_fov_deg / 2.0)
    center = math.radians(gaze_center_deg)
    arc_min = center - half_fov
    arc_max = center + half_fov

    return angle_in_arc(azimuth, arc_min, arc_max)


# --------------------------------------------------------------------------- #
# Simple Kalman-like position shift for blind-spot objects
# --------------------------------------------------------------------------- #

class KalmanObjectTracker:
    """Constant-velocity Kalman filter tracking dynamic object centroid."""

    def __init__(self, process_noise: float = 0.1, obs_noise: float = 0.5):
        self.state = None       # [x, y, z, vx, vy, vz]
        self.P = np.eye(6) * 1.0
        self.Q = np.eye(6) * process_noise
        self.R = np.eye(3) * obs_noise

    def _predict_state(self, dt: float):
        F = np.eye(6)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        self.state = F @ self.state
        self.P = F @ self.P @ F.T + self.Q

    def update(self, centroid: np.ndarray, dt: float = 0.1):
        """Update Kalman state with observed centroid."""
        if self.state is None:
            self.state = np.concatenate([centroid, np.zeros(3)])
            return
        self._predict_state(dt)
        H = np.zeros((3, 6))
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        y = centroid - H @ self.state
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.state = self.state + K @ y
        self.P = (np.eye(6) - K @ H) @ self.P

    def predict_position(self, dt: float) -> np.ndarray:
        """Predict centroid position dt seconds ahead (read-only, no state update)."""
        if self.state is None:
            return None
        F = np.eye(6)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        return (F @ self.state)[:3]

    @property
    def velocity(self) -> np.ndarray:
        return self.state[3:6] if self.state is not None else np.zeros(3)


# --------------------------------------------------------------------------- #
# Instance-level data loading and tracking helpers
# --------------------------------------------------------------------------- #

def load_instance_data(scene_dir, frame_indices):
    """Load per-instance GT trajectories and ego poses from nuScenes GT data."""
    with open(os.path.join(scene_dir, "instances", "instances_info.json")) as f:
        instances_info = json.load(f)
    with open(os.path.join(scene_dir, "instances", "frame_instances.json")) as f:
        frame_instances = json.load(f)
    lidar_poses = []
    for fidx in frame_indices:
        pose_path = os.path.join(scene_dir, "lidar_pose", f"{fidx:03d}.txt")
        lidar_poses.append(np.loadtxt(pose_path).reshape(4, 4))
    return instances_info, frame_instances, lidar_poses


def load_fine_dynamic_masks(scene_dir, frame_indices, cam_ids, target_size=518):
    """Load fine_dynamic_masks (vehicle + human) per frame per camera.

    Returns list of (H, W) bool numpy arrays, same ordering as images list.
    """
    masks = []
    for fidx in frame_indices:
        for cid in cam_ids:
            combined = None
            for category in ("vehicle", "human"):
                mask_path = os.path.join(
                    scene_dir, "fine_dynamic_masks", category, f"{fidx:03d}_{cid}.png"
                )
                if not os.path.exists(mask_path):
                    continue
                img = Image.open(mask_path).convert("L")
                w, h = img.size
                new_w = target_size
                new_h = round(h * (new_w / w) / 14) * 14
                img = img.resize((new_w, new_h), Image.Resampling.NEAREST)
                arr = np.array(img)
                if new_h > target_size:
                    start_y = (new_h - target_size) // 2
                    arr = arr[start_y:start_y + target_size, :]
                cat_mask = arr > 127
                combined = cat_mask if combined is None else (combined | cat_mask)
            masks.append(combined)  # None if no mask file found
    return masks


def project_center_to_image(center_world, cam_extrinsic, fx, fy, cx, cy):
    """Project a 3D nuScenes world point to 2D image coords. Returns None if behind camera."""
    world_to_cam = np.linalg.inv(cam_extrinsic)
    p_cam = (world_to_cam @ np.array([*center_world, 1.0]))[:3]
    if p_cam[2] <= 0.1:
        return None
    u = fx * p_cam[0] / p_cam[2] + cx
    v = fy * p_cam[1] / p_cam[2] + cy
    return np.array([u, v], dtype=np.float32)


def compute_nusc_to_dggt_rotation(extrinsic_pred_0, extrinsic_nusc_0):
    """Estimate rotation from nuScenes world frame to DGGT world frame.

    Using camera 0 as the common reference:
      T_nusc_to_dggt = extrinsic_pred_0 @ inv(extrinsic_nusc_0)
    Only the rotation is used to transform shift vectors (translation offset
    between frames is not meaningful for shift deltas).
    """
    T = extrinsic_pred_0 @ np.linalg.inv(extrinsic_nusc_0)
    return T[:3, :3]


def track_instances_and_compute_shifts(
    instances_info, frame_instances, lidar_poses,
    frame_indices, gaze_center_deg, gaze_fov_deg,
):
    """Run per-instance Kalman tracking and return shift vectors in nuScenes world frame.

    For in-gaze instances: update Kalman with GT position, shift = 0.
    For blind-spot instances: predict position, shift = predicted - GT.

    Returns:
        instance_shifts: dict[(t, inst_id_str)] -> np.ndarray(3,) in nuScenes world frame
    """
    gaze_center_rad = math.radians(gaze_center_deg)
    gaze_half_fov = math.radians(gaze_fov_deg / 2.0)

    def _in_gaze(azimuth):
        a = (azimuth + math.pi) % (2 * math.pi) - math.pi
        lo = (gaze_center_rad - gaze_half_fov + math.pi) % (2 * math.pi) - math.pi
        hi = (gaze_center_rad + gaze_half_fov + math.pi) % (2 * math.pi) - math.pi
        return (lo <= a <= hi) if lo <= hi else (a >= lo or a <= hi)

    trackers = {}  # inst_id_str -> KalmanObjectTracker
    instance_shifts = {}  # (t, inst_id_str) -> shift np.ndarray(3,)

    for t, fidx in enumerate(frame_indices):
        ego_inv = np.linalg.inv(lidar_poses[t])
        for inst_id in frame_instances.get(str(fidx), []):
            istr = str(inst_id)
            if istr not in instances_info:
                continue
            annots = instances_info[istr]["frame_annotations"]
            try:
                lidx = annots["frame_idx"].index(fidx)
            except ValueError:
                continue
            obj_center = np.array(annots["obj_to_world"][lidx])[:3, 3]
            obj_ego = (ego_inv @ np.array([*obj_center, 1.0]))[:3]
            # nuScenes lidar: x=forward, y=left → atan2(y,x): 0=forward
            azimuth = math.atan2(obj_ego[1], obj_ego[0])
            in_gaze = _in_gaze(azimuth)

            if in_gaze:
                # Object visible: init tracker if new, otherwise update
                if istr not in trackers:
                    trackers[istr] = KalmanObjectTracker()
                trackers[istr].update(obj_center, dt=0.1)
                # Use Kalman-filtered position (smoothed), not raw GT
                filtered_pos = trackers[istr].state[:3]
                shift_world = filtered_pos - obj_center
            else:
                # Object in blind spot: only predict if previously seen
                if istr not in trackers:
                    # Never seen before — driver doesn't know it exists
                    shift_world = np.zeros(3)
                else:
                    predicted = trackers[istr].predict_position(dt=0.1)
                    shift_world = (predicted - obj_center) if predicted is not None else np.zeros(3)

            # Keep shift in nuScenes world frame; per-camera rotation applied later
            instance_shifts[(t, istr)] = shift_world

    return instance_shifts


# --------------------------------------------------------------------------- #
# Data loading helpers
# --------------------------------------------------------------------------- #

def load_images(scene_dir, frame_indices, cam_ids, target_size=518):
    """Load and preprocess images for DGGT.

    Returns: tensor of shape (S, C, H, W) where S = len(frame_indices) * len(cam_ids)
    """
    to_tensor = TF.ToTensor()
    images = []

    for fidx in frame_indices:
        for cid in cam_ids:
            img_path = os.path.join(scene_dir, "images", f"{fidx:03d}_{cid}.jpg")
            if not os.path.exists(img_path):
                img_path = os.path.join(scene_dir, "images", f"{fidx:03d}_{cid}.png")
            img = Image.open(img_path).convert("RGB")
            w, h = img.size

            new_w = target_size
            new_h = round(h * (new_w / w) / 14) * 14
            img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
            img_t = to_tensor(img)

            if new_h > target_size:
                start_y = (new_h - target_size) // 2
                img_t = img_t[:, start_y:start_y + target_size, :]

            images.append(img_t)

    return torch.stack(images)  # (S, C, H, W)


def load_sky_masks(scene_dir, frame_indices, cam_ids, target_size=518):
    """Load sky masks matching image preprocessing."""
    to_tensor = TF.ToTensor()
    masks = []

    for fidx in frame_indices:
        for cid in cam_ids:
            mask_path = os.path.join(scene_dir, "sky_masks", f"{fidx:03d}_{cid}.png")
            if not os.path.exists(mask_path):
                # No sky mask, create zeros (all foreground)
                masks.append(torch.zeros(3, target_size, target_size))
                continue
            img = Image.open(mask_path).convert("RGB")
            w, h = img.size
            new_w = target_size
            new_h = round(h * (new_w / w) / 14) * 14
            img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
            img_t = to_tensor(img)
            if new_h > target_size:
                start_y = (new_h - target_size) // 2
                img_t = img_t[:, start_y:start_y + target_size, :]
            masks.append(img_t)

    return torch.stack(masks)


def load_ego_poses(scene_dir, frame_indices):
    """Load lidar_pose (ego-to-world) for each frame."""
    poses = []
    for fidx in frame_indices:
        pose_path = os.path.join(scene_dir, "lidar_pose", f"{fidx:03d}.txt")
        pose = np.loadtxt(pose_path).reshape(4, 4)
        poses.append(pose)
    return poses


def load_extrinsics(scene_dir, frame_indices, cam_ids):
    """Load per-frame per-camera extrinsics (cam-to-world)."""
    extrinsics = []
    for fidx in frame_indices:
        for cid in cam_ids:
            ext_path = os.path.join(scene_dir, "extrinsics", f"{fidx:03d}_{cid}.txt")
            ext = np.loadtxt(ext_path).reshape(4, 4)
            extrinsics.append(ext)
    return extrinsics


def load_intrinsics(scene_dir, cam_ids):
    """Load per-camera intrinsics."""
    intrinsics = {}
    for cid in cam_ids:
        intr_path = os.path.join(scene_dir, "intrinsics", f"{cid}.txt")
        vals = np.loadtxt(intr_path)
        # Format: fx, fy, cx, cy, k1, k2, p1, p2, k3
        fx, fy, cx, cy = vals[0], vals[1], vals[2], vals[3]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        intrinsics[cid] = K
    return intrinsics


# --------------------------------------------------------------------------- #
# Alpha-t lifespan function (from inference.py)
# --------------------------------------------------------------------------- #

def alpha_t(t, t0, alpha, gamma0=1, gamma1=0.1):
    sigma = torch.log(torch.tensor(gamma1)).to(gamma0.device) / ((gamma0) ** 2 + 1e-6)
    conf = torch.exp(sigma * (t0 - t) ** 2)
    alpha_ = alpha * conf
    return alpha_.float()


# --------------------------------------------------------------------------- #
# Main pipeline
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(description="DGGT Gaze-Aware 6-Camera Inference")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--scene", type=str, default="001")
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--num_frames", type=int, default=4, help="Number of temporal frames")
    parser.add_argument("--start_frame", type=int, default=0)
    parser.add_argument("--gaze_center", type=float, default=0.0,
                        help="Gaze center angle in degrees (0=forward)")
    parser.add_argument("--gaze_fov", type=float, default=120.0,
                        help="Gaze FOV in degrees")
    parser.add_argument("--output_dir", type=str, default="output/gaze_aware")
    parser.add_argument("--num_cams", type=int, default=6,
                        help="Number of cameras (nuScenes=6)")
    parser.add_argument("--image_size", type=int, default=518,
                        help="Input image size (must be multiple of 14, e.g. 280, 322, 392, 518)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32
    os.makedirs(args.output_dir, exist_ok=True)

    scene_dir = os.path.join(args.data_dir, args.scene)
    cam_ids = list(range(args.num_cams))
    frame_indices = list(range(args.start_frame, args.start_frame + args.num_frames))

    print(f"Scene: {args.scene}, Frames: {frame_indices}, Cameras: {cam_ids}")
    print(f"Gaze: center={args.gaze_center}°, FOV={args.gaze_fov}°")

    # ---- Load model ----
    print("Loading DGGT model...")
    model = VGGT().to(device)
    checkpoint = torch.load(args.ckpt_path, map_location="cpu")
    model.load_state_dict(checkpoint, strict=True)
    model.eval()

    # ---- Load data ----
    print("Loading images and metadata...")
    images = load_images(scene_dir, frame_indices, cam_ids, target_size=args.image_size).to(device)
    sky_masks = load_sky_masks(scene_dir, frame_indices, cam_ids, target_size=args.image_size).to(device)
    ego_poses = load_ego_poses(scene_dir, frame_indices)
    cam_extrinsics_np = load_extrinsics(scene_dir, frame_indices, cam_ids)
    cam_intrinsics_np = load_intrinsics(scene_dir, cam_ids)
    fine_dyn_masks = load_fine_dynamic_masks(
        scene_dir, frame_indices, cam_ids, target_size=args.image_size
    )
    instances_info, frame_instances, lidar_poses = load_instance_data(scene_dir, frame_indices)

    S = images.shape[0]  # total views = num_frames * num_cams
    _, C, H, W = images.shape
    print(f"Loaded {S} images ({args.num_frames} frames × {args.num_cams} cams), "
          f"size {H}×{W}")

    # Add batch dim: (1, S, C, H, W)
    images_batch = images.unsqueeze(0)
    sky_mask_batch = sky_masks.unsqueeze(0).permute(0, 1, 3, 4, 2)  # (1, S, H, W, C)

    # Timestamps for temporal weighting
    timestamps_raw = np.array(frame_indices, dtype=np.float32)
    timestamps_raw = timestamps_raw - timestamps_raw[0]
    if timestamps_raw[-1] > 0:
        timestamps_raw = timestamps_raw / timestamps_raw[-1] * (args.num_frames / 4)
    # Repeat for each camera
    timestamps = np.repeat(timestamps_raw, args.num_cams)
    timestamps = torch.tensor(timestamps, dtype=torch.float32, device=device)

    bg_mask = (sky_mask_batch == 0).any(dim=-1)  # (1, S, H, W)

    # Mask out ego vehicle hood (bottom 15% of each camera image).
    # DGGT reconstructs the hood as road-level Gaussians, polluting the scene.
    hood_cutoff = int(H * 0.85)
    bg_mask[:, :, hood_cutoff:, :] = False

    # ---- Forward pass (per-camera to avoid cross-camera confusion) ----
    # DGGT was designed for single-camera temporal sequences. Running 6 cameras
    # together confuses the aggregator (it tries to match front↔rear views).
    # Per-camera passes: 6×O(T²) ≪ O((6T)²) in attention cost, and correct.
    T = args.num_frames
    print(f"Running DGGT forward pass per camera ({args.num_cams} cameras × {T} frames)...")
    t0_infer = time.time()

    # Allocate frame-major tensors: index = t * num_cams + c
    extrinsic = torch.zeros(S, 4, 4, device=device)
    intrinsic = torch.zeros(S, 3, 3, device=device)
    point_map = torch.zeros(1, S, H, W, 3, device=device)
    # gs_map / gs_conf / dy_map shapes need to be inferred from first camera
    gs_map = None
    gs_conf = None
    dy_map = torch.zeros(1, S, H, W, device=device)

    # Per-camera R_nusc_to_dggt (each camera run has its own coordinate frame)
    R_nusc_to_dggt_per_cam = {}

    for c in range(args.num_cams):
        # Views for camera c across temporal frames (frame-major order)
        cam_global_indices = [t * args.num_cams + c for t in range(T)]
        images_cam = images[cam_global_indices].unsqueeze(0)  # (1, T, C, H, W)

        with torch.no_grad(), torch.amp.autocast('cuda', dtype=dtype):
            pred_cam = model(images_cam)
            extr_pred, intr_pred = pose_encoding_to_extri_intri(
                pred_cam['pose_enc'], (H, W)
            )
            extr_cam = extr_pred[0]  # (T, 3, 4)
            bottom = torch.tensor([0, 0, 0, 1.0], device=device).view(1, 1, 4).expand(T, 1, 4)
            extr_cam = torch.cat([extr_cam, bottom], dim=1)  # (T, 4, 4)
            intr_cam = intr_pred[0]  # (T, 3, 3)

            depth_cam = pred_cam["depth"][0]
            pm_cam = unproject_depth_map_to_point_map(
                depth_cam, extr_pred[0], intr_pred[0]
            )[None, ...]
            pm_cam = torch.from_numpy(pm_cam).to(device).float()

            gs_map_cam = pred_cam["gs_map"]       # (1, T, H, W, ?)
            gs_conf_cam = pred_cam["gs_conf"]      # (1, T, H, W)
            dy_map_cam = pred_cam["dynamic_conf"].squeeze(-1)  # (1, T, H, W)

        # Scatter into frame-major tensors
        for t_local in range(T):
            gi = t_local * args.num_cams + c  # global view index
            extrinsic[gi] = extr_cam[t_local]
            intrinsic[gi] = intr_cam[t_local]
            point_map[0, gi] = pm_cam[0, t_local]
            dy_map[0, gi] = dy_map_cam[0, t_local]

        # Lazy-init gs_map / gs_conf with correct channel dims
        if gs_map is None:
            gs_ch = gs_map_cam.shape[-1] if gs_map_cam.dim() == 5 else 1
            gs_map = torch.zeros(1, S, H, W, gs_ch, device=device, dtype=gs_map_cam.dtype)
            gs_conf = torch.zeros(1, S, H, W, device=device, dtype=gs_conf_cam.dtype)
        for t_local in range(T):
            gi = t_local * args.num_cams + c
            gs_map[0, gi] = gs_map_cam[0, t_local]
            gs_conf[0, gi] = gs_conf_cam[0, t_local]

        # Per-camera nuScenes → DGGT rotation (for gaze shift transform)
        extr_pred_0 = extr_cam[0].cpu().numpy()
        extr_nusc_0 = cam_extrinsics_np[c]  # first temporal frame's camera c
        R_nusc_to_dggt_per_cam[c] = compute_nusc_to_dggt_rotation(extr_pred_0, extr_nusc_0)

        print(f"  Camera {c}: done")

    infer_time = time.time() - t0_infer
    print(f"Forward pass: {infer_time:.2f}s")

    # ---- Separate static/dynamic Gaussians (original approach for rendering quality) ----
    # Static: non-sky, likely-static by DGGT's dy_map. Keeps full road/building coverage.
    static_mask = bg_mask & (dy_map < 0.5)
    static_points = point_map[static_mask].reshape(-1, 3)
    gs_dynamic_vals = dy_map[static_mask].sigmoid()
    static_rgbs, static_opacity, static_scales, static_rotations = get_split_gs(
        gs_map, static_mask
    )
    static_opacity = static_opacity * (1 - gs_dynamic_vals)
    static_gs_conf = gs_conf[static_mask]
    # Record view index and camera ID for each static Gaussian.
    # When rendering camera c, we only use static from camera c (eliminates
    # cross-camera stacking caused by 6 independent per-camera depth estimates).
    view_idx_tensor = torch.nonzero(static_mask, as_tuple=False)[:, 1]  # 0..S-1
    static_cam_idx = view_idx_tensor % args.num_cams                     # 0..num_cams-1
    gs_timestamps = timestamps[view_idx_tensor]

    # Per-frame dynamic Gaussians: ALL non-sky pixels (original), but track which
    # are GT object pixels (fine_dyn_mask) for gaze-shift targeting.
    dynamic_points_list = []
    dynamic_rgbs_list = []
    dynamic_opacity_list = []
    dynamic_scales_list = []
    dynamic_rotations_list = []
    dynamic_pixel_rc_list = []   # (N, 2) row,col of ALL bg pixels per view
    dynamic_is_object_list = []  # (N,) bool: True = GT vehicle/human pixel

    for i in range(S):
        point_map_i = point_map[:, i]
        bg_mask_i = bg_mask[:, i]               # (1, H, W)

        dyn_point = point_map_i[bg_mask_i].reshape(-1, 3)
        dyn_rgb, dyn_opa, dyn_scl, dyn_rot = get_split_gs(gs_map[:, i], bg_mask_i)
        gs_dyn_i = dy_map[:, i][bg_mask_i].sigmoid()
        dyn_opa = dyn_opa * gs_dyn_i

        dynamic_points_list.append(dyn_point)
        dynamic_rgbs_list.append(dyn_rgb)
        dynamic_opacity_list.append(dyn_opa)
        dynamic_scales_list.append(dyn_scl)
        dynamic_rotations_list.append(dyn_rot)

        # Row/col of every bg pixel for this view
        rc = torch.nonzero(bg_mask_i[0], as_tuple=False)  # (N, 2) row, col
        dynamic_pixel_rc_list.append(rc)

        # Which of these bg pixels are GT dynamic objects (vehicle/human)?
        gt_mask_np = fine_dyn_masks[i]
        if gt_mask_np is not None:
            gt_mask_t = torch.from_numpy(gt_mask_np).to(device)
            is_obj = gt_mask_t[rc[:, 0], rc[:, 1]]  # (N,) bool
        else:
            is_obj = (dy_map[0, i][rc[:, 0], rc[:, 1]].sigmoid() > 0.5)
        dynamic_is_object_list.append(is_obj)

    # ---- Render GT images (no gaze modification) ----
    print("Rendering GT images...")
    gt_renders = []
    for idx in range(S):
        cam = idx % args.num_cams
        t0_val = timestamps[idx]
        # Only use static Gaussians from the same camera to avoid cross-camera stacking
        cam_sel = (static_cam_idx == cam)
        static_opacity_t = alpha_t(
            gs_timestamps[cam_sel], t0_val,
            static_opacity[cam_sel], gamma0=static_gs_conf[cam_sel]
        )
        world_points, rgbs, opacity, scales, rotation = concat_list(
            [static_points[cam_sel], static_rgbs[cam_sel], static_opacity_t,
             static_scales[cam_sel], static_rotations[cam_sel]],
            [dynamic_points_list[idx], dynamic_rgbs_list[idx], dynamic_opacity_list[idx],
             dynamic_scales_list[idx], dynamic_rotations_list[idx]]
        )
        renders, alphas, _ = rasterization(
            means=world_points, quats=rotation, scales=scales,
            opacities=opacity, colors=rgbs,
            viewmats=extrinsic[idx:idx + 1],
            Ks=intrinsic[idx:idx + 1],
            width=W, height=H, render_mode='RGB+ED',
        )
        gt_renders.append((renders, alphas))

    # Composite: use original input image as background where Gaussian coverage is low.
    # This avoids black bars from poor sky model / depth estimation on certain cameras.
    # images shape: (S, C, H, W) → need (S, H, W, C) for compositing
    input_bg = images.permute(0, 2, 3, 1)  # (S, H, W, 3)

    def composite_with_fallback(renders, alphas, bg, idx):
        """Composite rendered Gaussians onto background image.
        Falls back to input image where Gaussians render black but claim high alpha
        (garbage reconstruction from cameras DGGT handles poorly)."""
        renders_rgb = renders[..., :3]
        bg_slice = bg[idx:idx + 1]
        # Detect garbage: high alpha but near-black render where input has content
        render_lum = renders_rgb.mean(dim=-1, keepdim=True)
        bg_lum = bg_slice.mean(dim=-1, keepdim=True)
        garbage = (alphas > 0.3) & (render_lum < 0.05) & (bg_lum > 0.1)
        effective_alpha = torch.where(garbage, torch.zeros_like(alphas), alphas)
        return effective_alpha * renders_rgb + (1 - effective_alpha) * bg_slice

    gt_images = []
    for idx, (renders, alphas) in enumerate(gt_renders):
        composed = composite_with_fallback(renders, alphas, input_bg, idx)
        gt_images.append(composed[0].permute(2, 0, 1))  # (3, H, W)
    gt_images = torch.stack(gt_images)  # (S, 3, H, W)

    # ---- Instance-level Kalman tracking and gaze-aware editing ----
    print("Applying instance-level gaze-aware editing...")
    instance_shifts = track_instances_and_compute_shifts(
        instances_info, frame_instances, lidar_poses,
        frame_indices, args.gaze_center, args.gaze_fov,
    )
    print(f"  Tracked {len(instance_shifts)} (frame, instance) pairs")

    # Build per-camera-view gaze-modified points by applying per-instance shifts.
    # For each camera view, project each instance center to image space, then
    # assign each dynamic pixel to its nearest visible instance center.
    gaze_dynamic_points = []
    for i in range(S):
        t = i // args.num_cams
        cam = i % args.num_cams
        fidx = frame_indices[t]

        pts = dynamic_points_list[i].clone()  # (N, 3) DGGT world
        if pts.shape[0] == 0:
            gaze_dynamic_points.append(pts)
            continue

        pixel_rc = dynamic_pixel_rc_list[i]     # (N, 2) row, col — ALL bg pixels
        is_obj = dynamic_is_object_list[i]      # (N,) bool — only GT objects
        obj_indices = is_obj.nonzero(as_tuple=True)[0]  # indices into pts that are objects

        if obj_indices.numel() == 0:
            # No GT object pixels in this view; nothing to shift
            gaze_dynamic_points.append(pts)
            continue

        # Work only on the object-pixel subset
        obj_rc = pixel_rc[obj_indices]           # (M, 2)
        pixel_xy = obj_rc[:, [1, 0]].float()    # (M, 2) col, row → x, y

        # Collect instances present in this temporal frame that have a shift
        inst_ids = frame_instances.get(str(fidx), [])
        cam_ext = cam_extrinsics_np[i]   # cam-to-world (nuScenes)
        intr = cam_intrinsics_np[cam % args.num_cams]
        fx, fy, cx, cy = intr[0, 0], intr[1, 1], intr[0, 2], intr[1, 2]
        # Scale intrinsics to match the resized image
        orig_W = 1600  # nuScenes original image width
        scale = args.image_size / orig_W
        fx, fy, cx, cy = fx * scale, fy * scale, cx * scale, cy * scale

        inst_centers_2d = []   # list of (u, v) projected centers
        inst_shifts_dggt = []  # corresponding shifts in DGGT frame

        for inst_id in inst_ids:
            istr = str(inst_id)
            key = (t, istr)
            if key not in instance_shifts:
                continue
            annots = instances_info.get(istr, {}).get("frame_annotations", {})
            try:
                lidx = annots["frame_idx"].index(fidx)
            except (ValueError, KeyError):
                continue
            obj_center = np.array(annots["obj_to_world"][lidx])[:3, 3]
            uv = project_center_to_image(obj_center, cam_ext, fx, fy, cx, cy)
            if uv is None:
                continue
            inst_centers_2d.append(uv)
            # Rotate shift from nuScenes world → this camera's DGGT frame
            R_cam = R_nusc_to_dggt_per_cam[cam]
            inst_shifts_dggt.append(R_cam @ instance_shifts[key])

        if len(inst_centers_2d) == 0:
            # No tracked instances visible in this view; no shift
            gaze_dynamic_points.append(pts)
            continue

        # Assign each dynamic pixel to nearest projected instance center
        centers_t = torch.tensor(
            np.stack(inst_centers_2d), dtype=torch.float32, device=pts.device
        )  # (K, 2)
        shifts_t = torch.tensor(
            np.stack(inst_shifts_dggt), dtype=torch.float32, device=pts.device
        )  # (K, 3)

        # (M, 1, 2) - (1, K, 2) → (M, K) distances; assign each object pixel to nearest instance
        dists = torch.norm(pixel_xy.unsqueeze(1) - centers_t.unsqueeze(0), dim=-1)
        nearest = dists.argmin(dim=1)  # (M,)
        per_obj_shift = shifts_t[nearest]  # (M, 3)

        # Apply shift only to object pixels; road/building pixels untouched
        pts[obj_indices] = pts[obj_indices] + per_obj_shift
        gaze_dynamic_points.append(pts)

    # ---- Render gaze-modified images ----
    print("Rendering gaze-modified images...")
    gaze_renders = []
    for idx in range(S):
        cam = idx % args.num_cams
        t0_val = timestamps[idx]
        cam_sel = (static_cam_idx == cam)
        static_opacity_t = alpha_t(
            gs_timestamps[cam_sel], t0_val,
            static_opacity[cam_sel], gamma0=static_gs_conf[cam_sel]
        )
        world_points, rgbs, opacity, scales, rotation = concat_list(
            [static_points[cam_sel], static_rgbs[cam_sel], static_opacity_t,
             static_scales[cam_sel], static_rotations[cam_sel]],
            [gaze_dynamic_points[idx], dynamic_rgbs_list[idx], dynamic_opacity_list[idx],
             dynamic_scales_list[idx], dynamic_rotations_list[idx]]
        )
        renders, alphas, _ = rasterization(
            means=world_points, quats=rotation, scales=scales,
            opacities=opacity, colors=rgbs,
            viewmats=extrinsic[idx:idx + 1],
            Ks=intrinsic[idx:idx + 1],
            width=W, height=H, render_mode='RGB+ED',
        )
        gaze_renders.append((renders, alphas))

    gaze_images = []
    for idx, (renders, alphas) in enumerate(gaze_renders):
        composed = composite_with_fallback(renders, alphas, input_bg, idx)
        gaze_images.append(composed[0].permute(2, 0, 1))  # (3, H, W)
    gaze_images = torch.stack(gaze_images)  # (S, 3, H, W)

    # ---- Save outputs ----
    print("Saving outputs...")

    # Camera names for nuScenes
    cam_names = ["FRONT", "FRONT_RIGHT", "FRONT_LEFT", "BACK", "BACK_LEFT", "BACK_RIGHT"]
    if args.num_cams > len(cam_names):
        cam_names = [f"CAM_{i}" for i in range(args.num_cams)]

    # Per-frame comparison images
    frames_dir = os.path.join(args.output_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    comparison_frames = []
    for fidx_rel, fidx in enumerate(frame_indices):
        rows = []
        for cid in cam_ids:
            view_idx = fidx_rel * args.num_cams + cid
            gt_img = gt_images[view_idx].cpu().clamp(0, 1)
            gaze_img = gaze_images[view_idx].cpu().clamp(0, 1)
            orig_img = images[view_idx].cpu()

            # Stack: original | GT render | gaze render
            diff = (gt_img - gaze_img).abs().mean(dim=0, keepdim=True).expand(3, -1, -1)
            diff = diff / (diff.max() + 1e-8)  # Normalize for visibility

            row = torch.cat([orig_img, gt_img, gaze_img, diff], dim=2)
            rows.append(row)

        # Stack all cameras vertically
        grid = torch.cat(rows, dim=1)  # (3, num_cams*H, 4*W)
        comparison_frames.append(grid)

        # Save individual frame
        frame_path = os.path.join(frames_dir, f"frame_{fidx:03d}.png")
        TF.ToPILImage()(grid).save(frame_path)

    # Save video
    if len(comparison_frames) > 1:
        video_frames = [(f.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                        for f in comparison_frames]
        video_path = os.path.join(args.output_dir, "comparison.mp4")
        imageio.mimwrite(video_path, video_frames, fps=4, codec="libx264")
        print(f"Saved comparison video: {video_path}")

    # Per-camera comparison (6-panel for each frame)
    surround_dir = os.path.join(args.output_dir, "surround")
    os.makedirs(surround_dir, exist_ok=True)

    for fidx_rel, fidx in enumerate(frame_indices):
        # Create 2x3 grid of cameras
        cam_imgs_gt = []
        cam_imgs_gaze = []
        for cid in cam_ids:
            view_idx = fidx_rel * args.num_cams + cid
            cam_imgs_gt.append(gt_images[view_idx].cpu().clamp(0, 1))
            cam_imgs_gaze.append(gaze_images[view_idx].cpu().clamp(0, 1))

        # Arrange cameras: top row [FL, F, FR], bottom row [BL, B, BR]
        # nuScenes cam order: 0=FRONT, 1=FRONT_RIGHT, 2=FRONT_LEFT, 3=BACK, 4=BACK_LEFT, 5=BACK_RIGHT
        if args.num_cams == 6:
            top_order = [2, 0, 1]      # FRONT_LEFT, FRONT, FRONT_RIGHT
            bottom_order = [4, 3, 5]    # BACK_LEFT, BACK, BACK_RIGHT
        else:
            top_order = list(range(min(3, args.num_cams)))
            bottom_order = list(range(3, min(6, args.num_cams)))

        def make_grid(imgs, top_idx, bot_idx):
            top_row = torch.cat([imgs[i] for i in top_idx], dim=2)
            if bot_idx:
                bot_row = torch.cat([imgs[i] for i in bot_idx], dim=2)
                return torch.cat([top_row, bot_row], dim=1)
            return top_row

        gt_grid = make_grid(cam_imgs_gt, top_order, bottom_order)
        gaze_grid = make_grid(cam_imgs_gaze, top_order, bottom_order)

        # Side by side: GT | Gaze
        separator = torch.ones(3, gt_grid.shape[1], 4)  # White line
        surround = torch.cat([gt_grid, separator, gaze_grid], dim=2)

        surround_path = os.path.join(surround_dir, f"surround_{fidx:03d}.png")
        TF.ToPILImage()(surround.clamp(0, 1)).save(surround_path)

    # Metrics
    with torch.no_grad():
        gt_flat = gt_images.clamp(0, 1)
        gaze_flat = gaze_images.clamp(0, 1)
        mse = ((gt_flat - gaze_flat) ** 2).mean().item()
        psnr_diff = -10 * math.log10(mse + 1e-10) if mse > 0 else float('inf')

    # Count instances: in-gaze vs blind-spot (based on non-zero shifts)
    total_dynamic = sum(p.shape[0] for p in dynamic_points_list)
    total_inst = len(instance_shifts)
    blind_inst = sum(
        1 for v in instance_shifts.values() if np.linalg.norm(v) > 1e-6
    )
    in_gaze_inst = total_inst - blind_inst

    summary = {
        "scene": args.scene,
        "num_frames": args.num_frames,
        "num_cams": args.num_cams,
        "gaze_center_deg": args.gaze_center,
        "gaze_fov_deg": args.gaze_fov,
        "inference_time_s": infer_time,
        "total_dynamic_gaussians": total_dynamic,
        "total_instances_tracked": total_inst,
        "in_gaze_instances": in_gaze_inst,
        "blind_spot_instances": blind_inst,
        "blind_spot_ratio": blind_inst / max(total_inst, 1),
        "gt_vs_gaze_mse": mse,
        "gt_vs_gaze_psnr": psnr_diff,
    }

    summary_path = os.path.join(args.output_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== Results ===")
    print(f"Dynamic Gaussians: {total_dynamic:,}")
    print(f"Instances tracked: {total_inst}")
    print(f"  In-gaze: {in_gaze_inst} ({100 * in_gaze_inst / max(total_inst, 1):.1f}%)")
    print(f"  Blind-spot: {blind_inst} ({100 * blind_inst / max(total_inst, 1):.1f}%)")
    print(f"GT vs Gaze MSE: {mse:.6f}")
    print(f"GT vs Gaze PSNR: {psnr_diff:.2f} dB")
    print(f"Inference time: {infer_time:.2f}s")
    print(f"\nOutputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
