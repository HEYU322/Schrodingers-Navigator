from mapping_utils.geometry import (
    get_pointcloud_from_depth,
    get_pointcloud_from_depth_mask,
    translate_to_world,
)
from mapping_utils.preprocess import preprocess_depth
from mapping_utils.transform import habitat_translation, habitat_rotation
from dream_utils.gaussian import (
    gs_from_array,
    gs_merge,
    gs_voxel_downsample,
    gs_select_by_height,
    gs_distance_torch,
    gs_2d_distance_torch,
    gs_to_o3d,
    project_frontier_gs,
    project_to_camera_gs
)
from shared_inference.backend import make_glee as GLEE_Percevior
from matplotlib import colormaps
from habitat_sim.utils.common import d3_40_colors_rgb
import open3d as o3d
import numpy as np
import quaternion
import torch
from dream_utils import DreamPipeline

INTEREST_OBJECTS = ["bed", "chair", "toilet", "potted_plant", "television_set", "sofa"]


class Instruct_Mapper:
    def __init__(self,
                 camera_intrinsic,
                 pcd_resolution=0.05,
                 grid_resolution=0.1,
                 grid_size=5,
                 floor_height=-0.8,
                 ceiling_height=0.8,
                 translation_func=habitat_translation,
                 rotation_func=habitat_rotation,
                 rotate_axis=[0,1,0],
                 device='cuda:0',
                 flashworld_device=None,
                 visualization="full"):
        from mapping_utils.favm_risk import validated_risk_config
        self._risk_config = validated_risk_config()
        self.device = device
        self.save_full_maps = visualization == "full"
        self.flashworld_device = flashworld_device or device
        self.camera_intrinsic = camera_intrinsic
        self.pcd_resolution = pcd_resolution
        self.grid_resolution = grid_resolution
        self.grid_size = grid_size
        self.floor_height = floor_height
        self.ceiling_height = ceiling_height
        self.translation_func = translation_func
        self.rotation_func = rotation_func
        self.rotate_axis = np.array(rotate_axis)
        self.object_percevior = GLEE_Percevior(device=device, visualize=visualization != "off")
        self.dream_pipeline = DreamPipeline(
            camera_intrinsic=self.camera_intrinsic,
            device=self.flashworld_device,
        )
        # self.pcd_device = o3d.core.Device(device.upper())
        self.dream_pipeline.risk_config = self._risk_config
        # Cached FlashWorld outputs and derived free-space hypotheses.
        self.flashworld_gs_sem = None
        self.flashworld_labels = None
        self.flashworld_class_to_id = None  # {name: id}
        self.future_free_gs = None
    
    def reset(self,position,rotation):
        self.update_iterations = 0
        self.map_epoch = getattr(self, "map_epoch", 0) + 1
        self.map_version = self.navigable_version = self.obstacle_version = 0
        self.initial_position = self.translation_func(position)
        self.current_position = self.translation_func(position) - self.initial_position
        self.current_rotation = self.rotation_func(rotation)
        # Reset Gaussian-splat maps.
        self.scene_gs = np.zeros((0,9), dtype=np.float32)
        self.navigable_gs = np.zeros((0,9), dtype=np.float32)
        self.obstacle_gs = np.zeros((0,9), dtype=np.float32)
        self.object_gs = np.zeros((0,9), dtype=np.float32)
        self.object_entities = []  # Object entities contain Gaussian-splat arrays.
        from navigation.target_verifier import reset as reset_target_verifier
        reset_target_verifier(self)
        self.trajectory_position = []
        # Clear previous world-model evidence.
        self.flashworld_gs_sem = None
        self.flashworld_labels = None
        self.flashworld_class_to_id = None
        self.future_free_gs = None
        self.future_geometry_metadata = None
        self._risk_evidence = None
        self._risk_generation_version = 0
        self.risk_diagnostics = None
    
    def update(self,rgb,depth,position,rotation):
        self.current_position = self.translation_func(position) - self.initial_position
        self.current_rotation = self.rotation_func(rotation)
        self.current_depth = preprocess_depth(depth)
        self.current_rgb = rgb
        self.trajectory_position.append(self.current_position)
        
        # Reconstruct Gaussian splats from the current RGB-D observation.
        if np.sum(self.current_depth) > 0:
            camera_points, camera_colors = get_pointcloud_from_depth(
                self.current_rgb, self.current_depth, self.camera_intrinsic
            )
            world_points = translate_to_world(
                camera_points, self.current_position, self.current_rotation
            )
            current_gs = gs_from_array(
                world_points, camera_colors,
                radius=self.pcd_resolution * 0.6,
                opacity=1.0,
                label=0
            )
            current_gs = gs_voxel_downsample(current_gs, voxel_size=self.pcd_resolution)
            self.current_gs = current_gs
        else:
            return
        
        # Attach segmented object geometry.
        classes, masks, confidences, visualization = self.object_percevior.perceive(self.current_rgb)
        self.segmentation = visualization[0]
        current_object_entities = self.get_object_entities(self.current_depth, classes, masks, confidences)
        self.object_entities = self.associate_object_entities(self.object_entities, current_object_entities)
        self.object_gs = self.update_object_gs()

        # Accumulate observed geometry and restrict it by height.
        self.scene_gs = gs_merge(self.scene_gs, self.current_gs)
        self.scene_gs = gs_voxel_downsample(self.scene_gs, voxel_size=self.pcd_resolution)
        self.scene_gs = gs_select_by_height(self.scene_gs, z_min=self.floor_height-0.2)
        self.useful_gs = gs_select_by_height(self.scene_gs, z_max=self.ceiling_height)
        
        # Estimate navigable Gaussian splats from observed surfaces.
        current_floor_mask = (self.current_gs[:,2] < self.floor_height)
        current_navigable_pts = self.current_gs[current_floor_mask][:,:3]   # (K,3)
        if current_navigable_pts.shape[0] > 0:
            standing_z = current_navigable_pts[:,2].mean()
            standing_position = np.array(
                [self.current_position[0], self.current_position[1], standing_z],
                dtype=np.float32
            )
            interp = np.linspace(
                np.ones_like(current_navigable_pts)*standing_position,
                current_navigable_pts,
                25
            ).reshape(-1,3)
            interp = interp[(interp[:,2] > self.floor_height-0.2) & (interp[:,2] < self.floor_height+0.2)]
            interp_color = np.ones_like(interp) * 0.4
            current_navigable_gs = gs_from_array(
                interp, interp_color, radius=self.grid_resolution*0.5, opacity=1.0, label=1
            )
            current_navigable_gs = gs_voxel_downsample(current_navigable_gs, voxel_size=self.grid_resolution)
            self.navigable_gs = gs_merge(self.navigable_gs, current_navigable_gs)
            self.navigable_gs = gs_voxel_downsample(self.navigable_gs, voxel_size=self.pcd_resolution)
        else:
            fallback = gs_select_by_height(self.useful_gs, z_max=self.floor_height)
            self.navigable_gs = gs_merge(self.navigable_gs, fallback)
            self.navigable_gs = gs_voxel_downsample(self.navigable_gs, voxel_size=self.pcd_resolution)

        self.obstacle_gs = gs_select_by_height(self.useful_gs, z_min=self.floor_height+0.1)

        traj_pos = np.array(self.trajectory_position, dtype=np.float32)
        traj_col = np.zeros((traj_pos.shape[0],3), dtype=np.float32)
        self.trajectory_gs = gs_from_array(traj_pos, traj_col, radius=0.03, opacity=1.0, label=2)
        
        frontier_xyz = project_frontier_gs(
            self.obstacle_gs,
            self.navigable_gs,
            obstacle_height=self.floor_height + 0.2,
            grid_resolution=self.grid_resolution
        )
        if frontier_xyz.shape[0] > 0:
            frontier_colors = np.tile(
                np.array([[255, 0, 0]], dtype=np.float32),
                (frontier_xyz.shape[0], 1)
            )
            frontier_gs = gs_from_array(
                frontier_xyz,
                frontier_colors,
                radius=self.grid_resolution * 0.6,
                opacity=1.0,
                label=99
            )
            self.frontier_gs = frontier_gs
        else:
            self.frontier_gs = np.zeros((0, 9), dtype=np.float32)
        self.update_iterations += 1
        self.map_version += 1
        self.navigable_version += 1
        self.obstacle_version += 1
        
    def _build_future_free_from_geometry(self,
                                         gs_world,
                                         z_band=0.2,
                                         dist_eps=0.15,
                                         device='cpu'):
        if gs_world is None or gs_world.shape[0] == 0:
            return None

        z = gs_world[:, 2]
        mask = (z > self.floor_height - z_band) & (z < self.floor_height + z_band)
        candidates = gs_world[mask]
        if candidates.shape[0] == 0:
            return None

        if self.navigable_gs is not None and self.navigable_gs.shape[0] > 0:
            dist = gs_distance_torch(
                candidates.astype(np.float32),
                self.navigable_gs.astype(np.float32),
                device=device
            )  # torch (K,)
            keep = (dist > dist_eps).cpu().numpy()
            candidates = candidates[keep]
            if candidates.shape[0] == 0:
                return None

        candidates = gs_voxel_downsample(
            candidates.astype(np.float32),
            voxel_size=self.grid_resolution
        )
        return candidates
        
    def update_dreamer(
        self,
        rgb,
        depth,
        quat=None,
        device='cpu',
        flashworld_video_dir=None,
        flashworld_video_prefix="flashworld",
        return_point_cloud=True,
    ):
        self._risk_evidence = None  # Failed generation must clear previous evidence.
        self.risk_diagnostics = {"reason": "generation_pending"}
        self._risk_generation_version = getattr(self, "_risk_generation_version", 0) + 1
        dream_result = self.dream_pipeline.imagine(
            position=self.current_position,
            rotation=self.current_rotation,
            percevior=self.object_percevior,
            rgb=rgb,
            depth=depth,
            flashworld_video_dir=flashworld_video_dir,
            flashworld_video_prefix=flashworld_video_prefix,
        )
        from dream_utils.metric_geometry import validate_metric_result
        self.future_geometry_metadata = validate_metric_result(
            dream_result, self.current_position, self.current_rotation)
        gs_merged = dream_result.gs
        sem_gs_merged = dream_result.semantic_gs
        merged_labels = dream_result.labels
        global_class_to_id = dream_result.class_to_id

        self.flashworld_gs_sem = sem_gs_merged.astype(np.float32)
        self.flashworld_labels = np.asarray(merged_labels, dtype=np.int32)
        self.flashworld_class_to_id = global_class_to_id

        self.future_free_gs = self._build_future_free_from_geometry(
            gs_world=gs_merged.astype(np.float32),
            z_band=0.2,
            dist_eps=0.15,
            device=device
        )

        from mapping_utils.favm_risk import build_metric_risk_evidence
        self._risk_evidence = build_metric_risk_evidence(dream_result, self)

        # Only needed for debug PLY export.
        if return_point_cloud:
            return dream_result.to_point_cloud()
        return None

    def _semantic_score_target_proximity(self,
                                         target_classes,
                                         lambda_sem=0.5,
                                         device='cpu'):
        if self.navigable_gs is None or self.navigable_gs.shape[0] == 0:
            return np.zeros((0,), dtype=np.float32)

        N = self.navigable_gs.shape[0]

        T_real = np.zeros((0, 9), dtype=np.float32)
        for ent in self.object_entities:
            if ent['class'] in target_classes:
                T_real = gs_merge(T_real, ent['gs'])
        if T_real.shape[0] == 0:
            d_real = torch.full((N,), 1e3, device=device)
        else:
            d_real = gs_distance_torch(
                self.navigable_gs.astype(np.float32),
                T_real.astype(np.float32),
                device=device
            )  # (N,)

        if (self.flashworld_gs_sem is None or
                self.flashworld_labels is None or
                self.flashworld_class_to_id is None):
            d_hyp = torch.full((N,), 1e3, device=device)
        else:
            labels_np = np.asarray(self.flashworld_labels, dtype=np.int32)
            target_ids = []
            for cls_name in target_classes:
                if cls_name in self.flashworld_class_to_id:
                    target_ids.append(self.flashworld_class_to_id[cls_name])
            if len(target_ids) == 0:
                d_hyp = torch.full((N,), 1e3, device=device)
            else:
                mask = np.isin(labels_np, np.asarray(target_ids, dtype=np.int32))
                if not np.any(mask):
                    d_hyp = torch.full((N,), 1e3, device=device)
                else:
                    T_hyp = self.flashworld_gs_sem[mask].astype(np.float32)
                    d_hyp = gs_distance_torch(
                        self.navigable_gs.astype(np.float32),
                        T_hyp,
                        device=device
                    )  # (N,)

        tau = 1.0
        p_real = torch.exp(-d_real / tau)
        p_hyp = lambda_sem * torch.exp(-d_hyp / tau)

        S_raw = p_real + p_hyp
        S_min = torch.min(S_raw)
        S_max = torch.max(S_raw)
        S_norm = (S_raw - S_min) / (S_max - S_min + 1e-6)

        return S_norm.detach().cpu().numpy().astype(np.float32)
    
    def _exploration_score_new_free(self,
                                    r_vis=0.5,
                                    device='cpu'):
        """

            \tilde{E}(g) = # { g' in F_new | ||x_{g'} - x_g||_2 <= r_vis }
        """
        if self.navigable_gs is None or self.navigable_gs.shape[0] == 0:
            return np.zeros((0,), dtype=np.float32)

        if self.future_free_gs is None or self.future_free_gs.shape[0] == 0:
            return np.zeros((self.navigable_gs.shape[0],), dtype=np.float32)

        nav_xyz = torch.from_numpy(
            self.navigable_gs[:, :3].astype(np.float32)
        ).to(device)          # (N,3)
        free_xyz = torch.from_numpy(
            self.future_free_gs[:, :3].astype(np.float32)
        ).to(device)          # (K,3)

        from mapping_utils.exploration import exploration_counts
        counts = exploration_counts(nav_xyz, free_xyz, r_vis)
        if torch.max(counts) < 1e-6:
            return np.zeros((self.navigable_gs.shape[0],), dtype=np.float32)

        E_raw = counts
        E_norm = (E_raw - torch.min(E_raw)) / (torch.max(E_raw) - torch.min(E_raw) + 1e-6)
        return E_norm.detach().cpu().numpy().astype(np.float32)

    def get_future_aware_value_map(self,
                                   target_classes,
                                   lambda_sem=0.5,
                                   r_vis=0.5,
                                   alpha_sem=1.0,
                                   alpha_exp=1.0,
                                   device='cpu'):
        """
        m_FA(g) = Norm(α_sem * S(g) + α_exp * E(g) - α_risk * R(g))
        """
        if self.navigable_gs is None or self.navigable_gs.shape[0] == 0:
            return np.zeros((0,), dtype=np.float32)

        S = self._semantic_score_target_proximity(
            target_classes=target_classes,
            lambda_sem=lambda_sem,
            device=device
        )
        E = self._exploration_score_new_free(
            r_vis=r_vis,
            device=device
        )

        m_fa = alpha_sem * S + alpha_exp * E
        from mapping_utils.favm_risk import apply_mapper_risk
        m_fa = apply_mapper_risk(self, m_fa)
        m_fa = m_fa.astype(np.float32)
        if m_fa.max() > m_fa.min():
            # Scale epsilon with the 2x S/E/R weights to preserve the former normalized map.
            m_fa = (m_fa - m_fa.min()) / (m_fa.max() - m_fa.min() + 2e-6)
        else:
            m_fa[:] = 0.0
        return m_fa



    
    def update_object_gs(self):
        merged = np.zeros((0,9), dtype=np.float32)
        for entity in self.object_entities:
            merged = gs_merge(merged, entity['gs'])
        return gs_voxel_downsample(merged, voxel_size=self.pcd_resolution)
    
    def get_object_entities(self, depth, classes, masks, confidences):
        from navigation.target_verifier import capture as capture_target_evidence
        entities = []
        exist_objects = np.unique([ent['class'] for ent in self.object_entities]).tolist()
        for cls, mask, score in zip(classes, masks, confidences):
            if depth[mask>0].min() < 1.0 and score < 0.5:
                continue
            if cls not in exist_objects:
                exist_objects.append(cls)
            camera_points = get_pointcloud_from_depth_mask(depth, mask, self.camera_intrinsic)
            world_points = translate_to_world(camera_points, self.current_position, self.current_rotation)
            point_colors = np.array([d3_40_colors_rgb[exist_objects.index(cls)%40]]*world_points.shape[0])
            object_gs = gs_from_array(
                world_points,
                point_colors,
                radius=self.pcd_resolution*0.6,
                opacity=1.0,
                label=INTEREST_OBJECTS.index(cls) if cls in INTEREST_OBJECTS else 0
            )
            object_gs = gs_voxel_downsample(object_gs, voxel_size=self.pcd_resolution)
            if object_gs.shape[0] < 10:
                continue
            entities.append({'class': cls, 'gs': object_gs, 'confidence': score})
            capture_target_evidence(self, entities[-1], mask)
        return entities
    
    def associate_object_entities(self, ref_entities, eval_entities):
        from navigation.target_verifier import associate as associate_target_evidence
        for entity in eval_entities:
            if len(ref_entities) == 0:
                ref_entities.append(entity)
                associate_target_evidence(self, entity, entity)
                continue
            overlap_score = []
            eval_gs = entity['gs']
            for ref_entity in ref_entities:
                if eval_gs.shape[0] == 0:
                    break
                cdist = gs_distance_torch(eval_gs, ref_entity['gs'])  # (Ne,)
                overlap_condition = (cdist < 0.1)
                nonoverlap_idx = np.where(~overlap_condition)[0]
                eval_gs = eval_gs[nonoverlap_idx]
                overlap_score.append( overlap_condition.sum() / (overlap_condition.shape[0]+1e-6) )
                
            if len(overlap_score) == 0:
                entity['gs'] = eval_gs
                ref_entities.append(entity)
                associate_target_evidence(self, entity, entity)
                continue
            max_overlap_score = np.max(overlap_score)
            arg_overlap_index = np.argmax(overlap_score)
            if max_overlap_score < 0.25:
                entity['gs'] = eval_gs
                ref_entities.append(entity)
                associate_target_evidence(self, entity, entity)
            else:
                argmax_entity = ref_entities[arg_overlap_index]
                argmax_entity['gs'] = gs_merge(argmax_entity['gs'], eval_gs)
                if argmax_entity['gs'].shape[0] < entity['gs'].shape[0] or entity['class'] in INTEREST_OBJECTS:
                    argmax_entity['class'] = entity['class']
                ref_entities[arg_overlap_index] = argmax_entity
                associate_target_evidence(self, entity, argmax_entity)
        from navigation.target_verifier import state as target_verifier_state
        side = target_verifier_state(self)
        if side is not None:
            side.pending.clear()
        return ref_entities
    
    def get_walkable_mask(self):
        """Physical clearance, independent of normalized obstacle quality scores."""
        from mapping_utils.walkability import walkable_distance
        if self.navigable_gs is None:
            return np.zeros((0,), dtype=bool)
        if self.obstacle_gs is None or self.obstacle_gs.shape[0] == 0:
            return np.ones((len(self.navigable_gs),), dtype=bool)
        dist = walkable_distance(self.navigable_gs, self.obstacle_gs)
        return (dist >= 0.25).cpu().numpy()

    def get_obstacle_affordance(self):
        try:
            dist = gs_distance_torch(self.navigable_gs, self.obstacle_gs)
            if dist is None:
                return np.zeros((self.navigable_gs.shape[0],), dtype=np.float32)
            aff = (dist - dist.min()) / (dist.max() - dist.min() + 1e-6)
            aff[dist < 0.25] = 0
            return aff.cpu().numpy()
        except (ValueError, TypeError):
            raise
    
    def get_trajectory_affordance(self):
        try:
            dist = gs_distance_torch(self.navigable_gs, self.trajectory_gs)
            if dist is None:
                return np.zeros((self.navigable_gs.shape[0],), dtype=np.float32)
            aff = (dist - dist.min()) / (dist.max() - dist.min() + 1e-6)
            return aff.cpu().numpy()
        except (ValueError, TypeError):
            raise
    
    def get_semantic_affordance(self,target_class,threshold=0.1,entities=None,point_indices=None):
        semantic_gs = np.zeros((0, 9), dtype=np.float32)
        for ent in (self.object_entities if entities is None else entities):
            if ent['class'] in target_class:
                points = ent['gs'] if point_indices is None else ent['gs'][point_indices[id(ent)]]
                semantic_gs = gs_merge(semantic_gs, points)
        try:
            dist = gs_2d_distance_torch(self.navigable_gs, semantic_gs)
            if dist is None:
                return np.zeros((self.navigable_gs.shape[0],), dtype=np.float32)
            aff = 1.0 - (dist - dist.min()) / (dist.max() - dist.min() + 1e-6)
            aff[dist > threshold] = 0
            return aff.cpu().numpy()
        except (ValueError, TypeError):
            raise
        
    def get_gpt4v_affordance(self, gpt4v_gs):
        try:
            if gpt4v_gs is None:
                return np.zeros((self.navigable_gs.shape[0],), dtype=np.float32)

            dist = gs_distance_torch(self.navigable_gs, gpt4v_gs)
            if dist is None:
                return np.zeros((self.navigable_gs.shape[0],), dtype=np.float32)

            aff = 1.0 - (dist - dist.min()) / (dist.max() - dist.min() + 1e-6)
            aff[dist > 0.1] = 0
            return aff.cpu().numpy()
        except (ValueError, TypeError):
            raise
    
    def get_action_affordance(self, action):
        if self.navigable_gs is None or self.navigable_gs.shape[0] == 0:
            return np.zeros((0,), dtype=np.float32)

        nav_xyz = self.navigable_gs[:, :3]
        width = int(self.camera_intrinsic[0][2] * 2)
        height = int(self.camera_intrinsic[1][2] * 2)

        def _filter_by_camera(extrinsic_R):
            px, pz, depth_vals = project_to_camera_gs(
                nav_xyz,
                self.camera_intrinsic,
                self.current_position,
                extrinsic_R
            )
            cond = (
                (px >= 0) & (px < width) &
                (pz >= 0) & (pz < height) &
                (depth_vals > 1.5) & (depth_vals < 2.5)
            )
            idx = np.where(cond)[0]
            if idx.shape[0] == 0:
                return None
            return self.navigable_gs[idx]

        if action == "Explore":
            if hasattr(self, "frontier_gs") and self.frontier_gs is not None and self.frontier_gs.shape[0] > 0:
                dist = gs_2d_distance_torch(self.navigable_gs, self.frontier_gs)
                if dist is None:
                    return np.zeros((self.navigable_gs.shape[0],), dtype=np.float32)
                aff = 1.0 - (dist - dist.min()) / (dist.max() - dist.min() + 1e-6)
                aff[dist > 0.2] = 0
                return aff.cpu().numpy()
            else:
                return np.ones((self.navigable_gs.shape[0],), dtype=np.float32) * 0.5

        if action == "Move_Forward":
            filtered = _filter_by_camera(self.current_rotation)
            if filtered is None:
                return np.zeros((self.navigable_gs.shape[0],), dtype=np.float32)
            dist = gs_distance_torch(self.navigable_gs, filtered)
            aff = 1.0 - (dist - dist.min()) / (dist.max() - dist.min() + 1e-6)
            aff[dist > 0.1] = 0
            return aff.cpu().numpy()

        if action == "Turn_Around":
            R = np.array([np.pi, np.pi, np.pi]) * self.rotate_axis
            turn_extrinsic = np.matmul(
                self.current_rotation,
                quaternion.as_rotation_matrix(quaternion.from_euler_angles(R))
            )
            filtered = _filter_by_camera(turn_extrinsic)
            if filtered is None:
                return np.zeros((self.navigable_gs.shape[0],), dtype=np.float32)
            dist = gs_distance_torch(self.navigable_gs, filtered)
            aff = 1.0 - (dist - dist.min()) / (dist.max() - dist.min() + 1e-6)
            aff[dist > 0.1] = 0
            return aff.cpu().numpy()

        if action == "Turn_Left":
            R = np.array([np.pi/2, np.pi/2, np.pi/2]) * self.rotate_axis
            turn_extrinsic = np.matmul(
                self.current_rotation,
                quaternion.as_rotation_matrix(quaternion.from_euler_angles(R))
            )
            filtered = _filter_by_camera(turn_extrinsic)
            if filtered is None:
                return np.zeros((self.navigable_gs.shape[0],), dtype=np.float32)
            dist = gs_distance_torch(self.navigable_gs, filtered)
            aff = 1.0 - (dist - dist.min()) / (dist.max() - dist.min() + 1e-6)
            aff[dist > 0.1] = 0
            return aff.cpu().numpy()

        if action == "Turn_Right":
            R = np.array([-np.pi/2, -np.pi/2, -np.pi/2]) * self.rotate_axis
            turn_extrinsic = np.matmul(
                self.current_rotation,
                quaternion.as_rotation_matrix(quaternion.from_euler_angles(R))
            )
            filtered = _filter_by_camera(turn_extrinsic)
            if filtered is None:
                return np.zeros((self.navigable_gs.shape[0],), dtype=np.float32)
            dist = gs_distance_torch(self.navigable_gs, filtered)
            aff = 1.0 - (dist - dist.min()) / (dist.max() - dist.min() + 1e-6)
            aff[dist > 0.1] = 0
            return aff.cpu().numpy()

        if action in ["Enter", "Exit"]:
            return self.get_semantic_affordance(
                ['doorway', 'door', 'entrance', 'exit']
            )

        return np.zeros((self.navigable_gs.shape[0],), dtype=np.float32)
    
    
    def get_objnav_affordance_map(self,action,target_class,gpt4v_gs,complete_flag=False,failure_mode=False,walkable_mask=None):
        from runtime.optimizations import validate_walkable
        if walkable_mask is not None:
            walkable_mask = validate_walkable(walkable_mask, self.navigable_gs)
        if failure_mode:
            walkable = self.get_walkable_mask() if walkable_mask is None else walkable_mask
            explore_aff = self.get_action_affordance('Explore')
            explore_aff = np.clip(explore_aff, 0.1, 1.0)
            explore_aff[~walkable] = 0
            return explore_aff, self.visualize_affordance(explore_aff)

        if complete_flag:
            from navigation.target_verifier import completion_entities
            eligible = completion_entities(self, target_class, walkable_mask=walkable_mask)
            from navigation.completion_geometry import completion_support
            support = {id(ent): completion_support(ent['gs'], self.pcd_resolution) for ent in eligible}
            point_indices = {key: value[0] for key, value in support.items()}
            sem_aff = (self.get_semantic_affordance([target_class], threshold=0.1, entities=eligible, point_indices=point_indices)
                       if any(len(indices) for indices in point_indices.values())
                       else np.zeros((len(self.navigable_gs),), dtype=np.float32))
            return sem_aff, self.visualize_affordance(sem_aff)

        walkable = self.get_walkable_mask() if walkable_mask is None else walkable_mask
        semantic_aff = self.get_semantic_affordance([target_class], threshold=1.5)
        action_aff = self.get_action_affordance(action)
        gpt4v_aff = self.get_gpt4v_affordance(gpt4v_gs)
        history_aff = self.get_trajectory_affordance()
        
        # Add the future-aware value map term.
        m_fa = self.get_future_aware_value_map(
            target_classes=[target_class],
            lambda_sem=0.5,
            r_vis=0.6,
            alpha_sem=1.0,
            alpha_exp=1.0,
            device=self.device
        )

        affordance = 0.2*semantic_aff + 0.2*action_aff + 0.2*gpt4v_aff + 0.2*history_aff + 0.2 * m_fa
        affordance = np.clip(affordance, 0.1, 1.0)
        affordance[~walkable] = 0

        return affordance, self.visualize_affordance(
            affordance / (affordance.max() + 1e-6)
        )

    def get_debug_affordance_map(self,action,target_class,gpt4v_gs):
        obstacle_affordance = self.get_obstacle_affordance()
        semantic_affordance = self.get_semantic_affordance([target_class],threshold=1.5)
        action_affordance = self.get_action_affordance(action)
        gpt4v_affordance = self.get_gpt4v_affordance(gpt4v_gs)
        history_affordance = self.get_trajectory_affordance()
        return self.visualize_affordance(semantic_affordance/(semantic_affordance.max()+1e-6)),\
               self.visualize_affordance(history_affordance/(history_affordance.max()+1e-6)),\
               self.visualize_affordance(action_affordance/(action_affordance.max()+1e-6)),\
               self.visualize_affordance(gpt4v_affordance/(gpt4v_affordance.max()+1e-6)),\
               self.visualize_affordance(obstacle_affordance/(obstacle_affordance.max()+1e-6))

    def visualize_affordance(self, affordance):
        if not self.save_full_maps:
            return None
        if self.navigable_gs.shape[0] == 0:
            return o3d.geometry.PointCloud()
        cmap = colormaps.get('jet')
        colors = cmap(affordance)[:, :3]
        # Build a point cloud only for optional visualization.
        pcd = gs_to_o3d(
            gs_from_array(self.navigable_gs[:, :3], colors, radius=0.03, opacity=1.0, label=0)
        )
        return pcd
    
    def get_appeared_objects(self):
        return [entity['class'] for entity in self.object_entities]

    def save_pointcloud_debug(self,path="./"):
        # scene
        if self.scene_gs.shape[0] > 0:
            o3d.io.write_point_cloud(path + "scene.ply", gs_to_o3d(self.scene_gs))
        if self.navigable_gs.shape[0] > 0:
            o3d.io.write_point_cloud(path + "navigable.ply", gs_to_o3d(self.navigable_gs))
        if self.obstacle_gs.shape[0] > 0:
            o3d.io.write_point_cloud(path + "obstacle.ply", gs_to_o3d(self.obstacle_gs))
        if self.object_gs.shape[0] > 0:
            o3d.io.write_point_cloud(path + "object.ply", gs_to_o3d(self.object_gs))
    
   
