"""The RGB Matters grid label (gen_label.batch_get_grid_label) for all 256 frames
of a scene, with the frame-invariant work done once per scene.

WHY: graspnetAPI's loadGrasp(format="6d") rebuilds, for EVERY frame, each
object's (points x 300 views x 12 angles x 4 depths) grid, applies the friction
and collision masks and converts views/angles to rotation matrices - ~30 CPU-min
a scene at nice 19. Those masks and object-frame rotations do not depend on the
frame; only the object pose (annotation xml) and camera pose do. This module
computes them once and repeats the per-frame arithmetic of loadGrasp + the
label rule in the same order and dtypes (float32 grasp array), so the output is
the same set of label cells (verified byte-for-byte against the RealSense cache
by gen_label_cache.py --compare_cache).
"""

import os

import numpy as np
from graspnetAPI.utils.rotation import batch_viewpoint_params_to_matrix
from graspnetAPI.utils.utils import generate_views, get_obj_pose_list, transform_points
from graspnetAPI.utils.xmlhandler import xmlReader

from .gen_label import X_STEP, Y_STEP, get_view_angle_index
from .generate_anchor_matrix import NUM_ANGLES, NUM_VIEWS, generate_matrix
from .transformation import NUM_GRID_X, NUM_GRID_Y, batch_rgbdxyz_2_rgbxy_depth

NUM_API_VIEWS, NUM_API_ANGLES, NUM_API_DEPTHS = 300, 12, 4


class SceneLabeler:
    def __init__(self, root, scene_id, camera, grasp_labels, collision_labels, fric_coef_thresh=0.1):
        self.root, self.scene_id, self.camera = root, scene_id, camera
        self.grasp_labels = grasp_labels
        self.collision = collision_labels["scene_" + str(scene_id).zfill(4)]
        self.thresh = fric_coef_thresh
        self.camera_poses = np.load(os.path.join(root, "scenes", "scene_%04d" % scene_id, camera, "camera_poses.npy"))
        template = generate_views(NUM_API_VIEWS)[np.newaxis, :, np.newaxis, np.newaxis, :]
        self.template_views = np.tile(template, [1, 1, NUM_API_ANGLES, NUM_API_DEPTHS, 1])
        self.anchor_matrix = generate_matrix()
        self._obj = {}

    def _object_frame(self, i, obj_idx):
        key = (i, obj_idx)
        if key not in self._obj:
            sampled_points, offsets, fric_coefs = self.grasp_labels[obj_idx]
            num_points = sampled_points.shape[0]
            mask = (fric_coefs <= self.thresh) & (fric_coefs > 0) & ~self.collision[i]
            # = np.tile(...)[mask] of loadGrasp, gathered instead of tiled (same
            # values, same C order) - the tile is points x 14400 x 3 float64
            pi, vi, ai, di = np.nonzero(mask)
            target_points = sampled_points[pi]
            views = self.template_views[0, vi, ai, di]
            angles = offsets[:, :, :, :, 0][mask]
            self._obj[key] = (target_points, batch_viewpoint_params_to_matrix(-views, angles))
        return self._obj[key]

    def _towards_and_angles(self, Rs, chunk=200000):
        """view_rotation.get_towards_and_angles as one (1440 x 9) @ (9 x n) product:
        trace(inv(A) R) = sum_ij inv(A)_ij R_ji. That function materialises a
        (120, 12, n, 3, 3) array per frame. Summation order differs, so an argmax
        between two anchors tied to ~1e-15 can resolve differently (counted by
        --compare_cache against the RealSense cache)."""
        if not hasattr(self, "_inv_anchor"):
            self._inv_anchor = np.linalg.inv(self.anchor_matrix).reshape(-1, 9)  # (1440, 9)
        out = np.empty(len(Rs), dtype=np.int64)
        for s in range(0, len(Rs), chunk):
            Rt = Rs[s:s + chunk].transpose(0, 2, 1).reshape(-1, 9)
            out[s:s + chunk] = np.argmax(self._inv_anchor @ Rt.T, axis=0)
        return out // NUM_ANGLES, out % NUM_ANGLES

    def grid_label(self, ann_id):
        camera_pose = self.camera_poses[ann_id]
        reader = xmlReader(os.path.join(self.root, "scenes", "scene_%04d" % self.scene_id, self.camera,
                                        "annotations", "%04d.xml" % ann_id))
        obj_list, pose_list = get_obj_pose_list(camera_pose, reader.getposevectorlist())
        inv_cam = np.linalg.inv(camera_pose)
        rots, pts = [], []
        for i, (obj_idx, trans) in enumerate(zip(obj_list, pose_list)):
            target_points, Rs = self._object_frame(i, obj_idx)
            p = transform_points(transform_points(target_points, trans), inv_cam)
            R = np.matmul(inv_cam[np.newaxis, :3, :3], np.matmul(trans[np.newaxis, :3, :3], Rs))
            # loadGrasp packs everything into a float32 GraspGroup array
            rots.append(R.reshape((-1, 9)).astype(np.float32))
            pts.append(p.astype(np.float32))
        # ... and concatenates it onto GraspGroup's empty float64 array: float32
        # values, float64 dtype
        Rs = (np.concatenate(rots) if rots else np.zeros((0, 9), np.float32)).astype(np.float64).reshape((-1, 3, 3))
        points = (np.concatenate(pts) if pts else np.zeros((0, 3), np.float32)).astype(np.float64)
        # get_grasp_label (gen_label.py), unchanged
        views_index, angles_index = self._towards_and_angles(Rs)
        view_indexs = np.hstack([np.array([], dtype=np.float32), views_index])
        angle_indexs = np.hstack([np.array([], dtype=np.float32), angles_index])
        x, y, z = batch_rgbdxyz_2_rgbxy_depth(points=points, camera=self.camera)
        gridxs = np.hstack([np.array([], dtype=np.float32), x // X_STEP])
        gridys = np.hstack([np.array([], dtype=np.float32), y // Y_STEP])
        grasp_label = np.stack([gridxs, gridys, view_indexs, angle_indexs]).T
        mask = ((grasp_label[:, 0] >= 0) & (grasp_label[:, 0] < NUM_GRID_X)
                & (grasp_label[:, 1] >= 0) & (grasp_label[:, 1] < NUM_GRID_Y))
        grasp_label = grasp_label[mask].astype(np.uint32)
        # batch_get_grid_label (gen_label.py), unchanged
        grid = np.zeros(NUM_VIEWS * NUM_ANGLES * NUM_GRID_Y * NUM_GRID_X, dtype=bool)
        vai = get_view_angle_index(view_index=grasp_label[:, 2], angle_index=grasp_label[:, 3],
                                   num_views=NUM_VIEWS, num_angles=NUM_ANGLES).astype(np.uint32)
        grid[vai * NUM_GRID_X * NUM_GRID_Y + grasp_label[:, 1] * NUM_GRID_X + grasp_label[:, 0]] = True
        return grid.reshape((NUM_VIEWS * NUM_ANGLES, NUM_GRID_Y, NUM_GRID_X))
