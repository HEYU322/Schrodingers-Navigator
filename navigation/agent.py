import habitat
import numpy as np
import cv2
import json
import re
import open3d as o3d
from mapping_utils.path_planning import path_planning
from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower
from habitat_sim.errors import GreedyFollowerError
from navigation.mapper import Instruct_Mapper
from habitat.utils.visualizations.maps import colorize_draw_agent_and_fit_to_height
from llm_utils.nav_prompt import CHAINON_RESPONSE_FORMAT
from llm_utils.prompt_config import chainon_prompt, gpt4v_prompt, normalize_action, parse_direction
from llm_utils.gpt_request import gpt_response,gptv_response
from dream_utils.debug import dream_debug_print
from dream_utils.gaussian import (
    translate_point_to_grid_gs,
    translate_grid_to_point_gs,
    project_costmap_gs,
)
from runtime.output import worker_debug
from pathlib import Path
import os

class HM3D_Objnav_Agent:
    MAX_CONSECUTIVE_RECOVERY_FAILURES = 2

    def __init__(self, env: habitat.Env, mapper: Instruct_Mapper,
                 visualization: str = "off"):
        self.env = env
        self.mapper = mapper
        self.visualization = visualization
        self.save_visualizations = self.visualization != "off"
        self.save_full = self.visualization == "full"
        self.visualization_dir = None
        self.episode_samples = 0
        self.planner = ShortestPathFollower(
            env.sim, goal_radius=0.5, return_one_hot=False, stop_on_error=False,
        )
        
        self.imagination_interval = 50

    def translate_objnav(self,object_goal):
        if object_goal.lower() == 'plant':
            return "Find the <%s>."%"potted_plant"
        elif object_goal.lower() == "tv_monitor":
            return "Find the <%s>."%"television_set"
        else:
            return "Find the <%s>."%object_goal
    
    def reset_debug_probes(self):
        self.rgb_trajectory = []
        self.depth_trajectory = []
        self.topdown_trajectory = []
        self.segmentation_trajectory = []

        self.gpt_trajectory = []
        self.gptv_trajectory = []
        self.panoramic_trajectory = []
        # Current Gaussian splats collected during a panorama.
        self.temporary_gs = []
        self.temporary_images = []

        self.obstacle_affordance_trajectory = []
        self.semantic_affordance_trajectory = []
        self.history_affordance_trajectory = []
        self.action_affordance_trajectory = []
        self.gpt4v_affordance_trajectory = []
        self.affordance_trajectory = []

    def reset(self):
        self.episode_samples += 1
        self.episode_steps = 0
        self.last_recovery_turn = None
        self.recovery_failure_streak = 0
        self.recovery_waypoint = None
        self.plan_is_completion_target = False
        self.found_goal = False
        self.obs = self.env.reset()
        self.mapper.reset(self.env.sim.get_agent_state().sensor_states['rgb'].position,self.env.sim.get_agent_state().sensor_states['rgb'].rotation)
        self.instruct_goal = self.translate_objnav(self.env.current_episode.object_category)
        from navigation.target_verifier import state as target_verifier_state
        side = target_verifier_state(self.mapper)
        if side is not None:
            side.target_class = re.search(r"<([^>]+)>", self.instruct_goal).group(1)
        self.trajectory_summary = ""
        self.reset_debug_probes()     
       
    def rotate_panoramic(self,rotate_times = 12):
        # Accumulate observed Gaussian splats and RGB frames during a panorama.
        self.temporary_gs = []
        self.temporary_images = []
        for i in range(rotate_times):
            if self.env.episode_over:
                break
            self.update_trajectory()
            # Retain the Gaussian splats of the current view.
            self.temporary_gs.append(self.mapper.current_gs.copy())
            self.temporary_images.append(self.current_rgb)
            self.obs = self.env.step(3)
            
    def concat_panoramic(self,images):
        try:
            height,width = images[0].shape[0],images[0].shape[1]
        except:
            height,width = 480,640
        background_image = np.zeros((2*height + 3*10, 3*width + 4*10, 3),np.uint8)
        copy_images = np.array(images,dtype=np.uint8)
        for i in range(len(copy_images)):
            if i % 2 != 0:
                row = (i//6)
                col = ((i%6)//2)
                copy_images[i] = cv2.putText(copy_images[i],"Direction %d"%i,(100,100),cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 0, 0), 6, cv2.LINE_AA)
                background_image[10*(row+1)+row*height:10*(row+1)+row*height+height:,col*width + col * 10:col*width+col*10+width,:] = copy_images[i]
                
        return background_image
    
    def update_trajectory(self):
        self.episode_steps += 1
        self.metrics = self.env.get_metrics()
        self.current_rgb = cv2.cvtColor(self.obs['rgb'], cv2.COLOR_BGR2RGB)
        if self.save_visualizations:
            self.rgb_trajectory.append(self.current_rgb)
        if self.save_visualizations:
            self.depth_trajectory.append((self.obs['depth']/5.0 * 255.0).astype(np.uint8))
        
            topdown_image = cv2.cvtColor(colorize_draw_agent_and_fit_to_height(self.metrics['top_down_map'],1024),cv2.COLOR_BGR2RGB)
            topdown_image = cv2.putText(topdown_image,'Success:%.2f,SPL:%.2f,SoftSPL:%.2f,DTS:%.2f'%(self.metrics['success'],self.metrics['spl'],self.metrics['soft_spl'],self.metrics['distance_to_goal']),(0,100),cv2.FONT_HERSHEY_SIMPLEX,2,(0,0,0),2,cv2.LINE_AA)
            self.topdown_trajectory.append(topdown_image)
        
        self.position = self.env.sim.get_agent_state().sensor_states['rgb'].position
        self.rotation = self.env.sim.get_agent_state().sensor_states['rgb'].rotation

        # Update the Gaussian-splat mapper with the current RGB-D frame.
        from navigation.target_verifier import state as target_verifier_state
        side = target_verifier_state(self.mapper)
        if side is not None:
            side.step = self.episode_steps
        self.mapper.update(self.current_rgb, self.obs['depth'], self.position, self.rotation)
        if self.save_visualizations:
            self.segmentation_trajectory.append(self.mapper.segmentation)
        self.observed_objects = self.mapper.get_appeared_objects()
        
        # Video and 3D imagined-scene export are opt-in and scoped per episode.
        if self.episode_steps % self.imagination_interval == 0:
            video_dir = None
            if self.save_full:
                video_dir = self.visualization_dir / "world_model" / f"step_{self.episode_steps:04d}"
            dream_pc = self.mapper.update_dreamer(
                self.current_rgb,
                self.obs['depth'],
                flashworld_video_dir=video_dir,
                flashworld_video_prefix=f"step_{self.episode_steps:04d}",
                return_point_cloud=self.save_full,
            )
            dream_debug_print(f"[Imagination] updated scene at step {self.episode_steps}")
            if self.save_full and dream_pc is not None:
                video_dir.mkdir(parents=True, exist_ok=True)
                o3d.io.write_point_cloud(str(video_dir / "merged.ply"), dream_pc)

    def save_trajectory(self, directory):
        """Write episode-scoped videos; heavy 3D maps and LLM history require full mode."""
        if not self.save_visualizations:
            return
        import imageio
        output_dir = Path(directory)
        output_dir.mkdir(parents=True, exist_ok=True)

        videos = {
            "rgb.mp4": self.rgb_trajectory,
            "depth.mp4": self.depth_trajectory,
            "segmentation.mp4": self.segmentation_trajectory,
            "topdown.mp4": self.topdown_trajectory,
        }
        writers = {}
        try:
            for name in videos:
                writers[name] = imageio.get_writer(str(output_dir / name), fps=4)
            for frames in zip(*videos.values()):
                for name, frame in zip(videos, frames):
                    if name in ("rgb.mp4", "segmentation.mp4", "topdown.mp4"):
                        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    writers[name].append_data(frame)
        finally:
            for writer in writers.values():
                writer.close()

        if self.panoramic_trajectory:
            panoramas = output_dir / "panoramas"
            panoramas.mkdir(parents=True, exist_ok=True)
            for index, pano_img in enumerate(self.panoramic_trajectory):
                cv2.imwrite(str(panoramas / f"plan_{index:04d}.jpg"), pano_img)

        if not self.save_full:
            return
        maps = output_dir / "maps"
        maps.mkdir(parents=True, exist_ok=True)
        self.mapper.save_pointcloud_debug(str(maps) + os.sep)
        with (output_dir / "llm_plan_history.txt").open('w') as stream:
            stream.write("".join(self.gpt_trajectory))
        with (output_dir / "vlm_direction_history.txt").open('w') as stream:
            stream.write("".join(self.gptv_trajectory))
        for i, afford, saff, haff, caff, gaff, oaff in zip(
            range(len(self.affordance_trajectory)),
            self.affordance_trajectory, self.semantic_affordance_trajectory,
            self.history_affordance_trajectory, self.action_affordance_trajectory,
            self.gpt4v_affordance_trajectory, self.obstacle_affordance_trajectory,
        ):
            for key, cloud in (
                ("fused", afford), ("semantic", saff), ("history", haff),
                ("action", caff), ("vlm", gaff), ("obstacle", oaff),
            ):
                o3d.io.write_point_cloud(str(maps / f"{key}_plan_{i:04d}.ply"), cloud)

    def query_chainon(self):
        semantic_clue = {'observed object':self.observed_objects}
        query_content = "<Navigation Instruction>:{}, <Previous Plan>:{}, <Semantic Clue>:{}".format(self.instruct_goal,"{" + self.trajectory_summary + "}",semantic_clue)
        self.gpt_trajectory.append("Input:\n%s \n"%query_content)
        answer = None
        raw_answer = ""
        required_fields = {"Action", "Landmark", "Flag"}
        for i in range(10):
            try:
                raw_answer = gpt_response(
                    query_content, chainon_prompt(), CHAINON_RESPONSE_FORMAT
                )
                worker_debug("LLM Output Response: %s"%raw_answer)
                answer_text = raw_answer[raw_answer.index("{"):raw_answer.rindex("}")+1]
                answer = json.loads(answer_text)
                if isinstance(answer, dict) and required_fields.issubset(answer):
                    break
                raise ValueError("response is missing required navigation fields")
            except Exception as e:
                try:
                    def extract_text_field(key):
                        pattern = rf"(['\"]){key}\1\s*:\s*(['\"])(.*?)\2"
                        matches = list(re.finditer(pattern, raw_answer, re.DOTALL))
                        if not matches:
                            raise ValueError(f"missing {key}")
                        return matches[-1].group(3)

                    flag_pattern = r"(['\"])Flag\1\s*:\s*(?:(['\"])\s*(true|false|1|0)\s*\2|(true|false|1|0))"
                    flag_matches = list(re.finditer(flag_pattern, raw_answer, re.IGNORECASE))
                    if not flag_matches:
                        raise ValueError("missing Flag")
                    flag_value = (flag_matches[-1].group(3) or flag_matches[-1].group(4)).lower()
                    answer = {
                        'Action': extract_text_field('Action'),
                        'Landmark': extract_text_field('Landmark'),
                        'Flag': flag_value in {'true', '1'},
                    }
                    break
                except Exception:
                    print(f"⚠️ Retry {i+1}/10 failed (gpt_response): {type(e).__name__}")
                    continue
        if not isinstance(answer, dict) or not required_fields.issubset(answer):
            raise RuntimeError(
                "Failed to obtain a schema-valid navigation plan after 10 attempts."
            )
        answer['Action'] = normalize_action(answer['Action'])
        self.gpt_trajectory.append("\nLLM Answer:\n%s"%raw_answer)
        if self.trajectory_summary == "":
            self.trajectory_summary = self.trajectory_summary + str(answer['Action']) + '-' + str(answer['Landmark'])
        else:
            self.trajectory_summary = self.trajectory_summary + '-' + str(answer['Action']) + '-' + str(answer['Landmark'])
        return answer
    
    def query_gpt4v(self):
        images = self.temporary_images
        inference_image = self.concat_panoramic(images)
        text_content = "<Navigation Instruction>:{}\n <Sub Instruction>:{}".format(self.instruct_goal,self.trajectory_summary.split("-")[-2] + "-" + self.trajectory_summary.split("-")[-1])
        self.gptv_trajectory.append("\nInput:\n%s \n"%text_content)
        raw_answer = ""
        answer = None
        for i in range(10):
            try:
                raw_answer = gptv_response(text_content,inference_image,gpt4v_prompt())
                worker_debug("VLM Output Response: %s"%raw_answer)
                
                answer = parse_direction(raw_answer, len(images))
                if answer is not None:
                    break
            except Exception as e:
                print(f"[navigation] VLM_PARSE_FAILURE attempt={i + 1}: {type(e).__name__}")
                continue
        self.gptv_trajectory.append("VLM Answer:\n%s"%raw_answer)
        if self.save_visualizations:
            self.panoramic_trajectory.append(inference_image)
        if answer is None:
            print("[navigation] GPT4V_PARSE_FAILURE fallback=Explore")
            return -1
        return answer
    
    def make_plan(self, rotate=True, failed=False):
        # Confirmation belongs to this plan, never to a previous plan/episode.
        self.plan_is_completion_target = False
        self.found_goal = False
        if rotate:
            self.rotate_panoramic()
        self.plan_position = self.mapper.current_position.copy()
        from runtime.optimizations import PlanWalkable
        plan_walkable = PlanWalkable(self)
        no_map = self.mapper.navigable_gs is None or self.mapper.navigable_gs.shape[0] == 0
        point_walkable = (np.zeros(0, dtype=bool) if no_map
                          else plan_walkable.get_mask())
        if no_map or not np.any(point_walkable):
            # No physically valid target: do not manufacture a follower waypoint.
            self.affordance_map = np.ones((1,1), dtype=np.float32)
            self.colored_affordance_map = np.zeros((1,1,3), dtype=np.uint8)
            self.target_point = None
            self.path = []
            self.waypoint = None
            self.path_status = "PATH_EMPTY"
            self.found_goal = False
            reason = "no_navigable_map" if no_map else "no_walkable_candidate"
            print(f"[navigation] PATH_EMPTY reason={reason}")
            return
        self.chainon_answer = self.query_chainon()
        self.gpt4v_answer = self.query_gpt4v()
        # gpt4v -> gs
        if 0 <= self.gpt4v_answer < len(self.temporary_gs):
            self.gpt4v_gs = self.temporary_gs[self.gpt4v_answer]
        else:
            self.gpt4v_gs = np.zeros((0, 9), dtype=np.float32)

        # No valid direction: reuse the existing Explore failure-mode scoring.
        failed = failed or self.gpt4v_answer < 0
        complete_flag = self.chainon_answer['Flag']
        if isinstance(complete_flag, str):
            complete_flag = complete_flag.strip().lower() == 'true'

        # mapper fusion
        aff_arr, aff_pcd = self.mapper.get_objnav_affordance_map(
            self.chainon_answer['Action'],
            self.chainon_answer['Landmark'],
            self.gpt4v_gs,
            complete_flag,
            failure_mode=failed,
            walkable_mask=point_walkable
        )
        if self.save_full:
            sem_aff, his_aff, act_aff, gptv_aff, obs_aff = self.mapper.get_debug_affordance_map(
                self.chainon_answer['Action'],
                self.chainon_answer['Landmark'],
                self.gpt4v_gs
            )

        semantic_target_valid = (bool(complete_flag) and not failed and aff_arr.size > 0
                                 and np.isfinite(aff_arr).all() and aff_arr.max() > 0)
        if aff_arr.size == 0 or aff_arr.max() == 0:
            aff_arr, aff_pcd = self.mapper.get_objnav_affordance_map(
                self.chainon_answer['Action'],
                self.chainon_answer['Landmark'],
                self.gpt4v_gs,
                False,
                failure_mode=failed,
                walkable_mask=point_walkable
            )
            self.found_goal = False
            semantic_target_valid = False

        plan_walkable.validate()
        costmap, colored_costmap, walkable = project_costmap_gs(
            self.mapper.navigable_gs,
            aff_arr,
            self.mapper.grid_resolution,
            walkable_values=point_walkable
        )
        self.affordance_map = costmap
        self.colored_affordance_map = colored_costmap

        # Keep the original scores/order, filtering only physical point validity.
        valid_indices = np.flatnonzero(point_walkable)
        best_idx = int(valid_indices[np.argmax(aff_arr[valid_indices])])
        self.target_point = self.mapper.navigable_gs[best_idx, :3].copy()
        # A positive score on a blocked point must not confirm a zero-score target.
        self.plan_is_completion_target = bool(semantic_target_valid and aff_arr[best_idx] > 0)
        self.found_goal = self.plan_is_completion_target

        target_index = translate_point_to_grid_gs(
            self.mapper.navigable_gs,
            self.target_point,
            self.mapper.grid_resolution
        )
        start_index = translate_point_to_grid_gs(
            self.mapper.navigable_gs,
            self.mapper.current_position,
            self.mapper.grid_resolution
        )

        path = path_planning(self.affordance_map, start_index, target_index, walkable=walkable)
        if len(path) == 0:
            self.path = []
            # The sparse conservative raster is advisory to the existing navmesh
            # follower. Point validity above is independent of grid connectivity.
            self.path_status = "PATH_FALLBACK"
            print("[navigation] PATH_FALLBACK reason=astar_unreachable")
        else:
            self.path_status = "PATH_OK"
            worker_debug("[navigation] PATH_OK")
            path_grid_indices = np.array([[wp.y, wp.x, 0] for wp in path], dtype=np.float32)
            self.path = list(translate_grid_to_point_gs(
                self.mapper.navigable_gs,
                path_grid_indices,
                self.mapper.grid_resolution
            ))

        if len(self.path) == 0:
            self.waypoint = self.target_point.copy()
        elif len(self.path) < 5:
            self.waypoint = self.path[-1]
            self.waypoint[2] = self.mapper.current_position[2]
        else:
            self.waypoint = self.path[4]
            self.waypoint[2] = self.mapper.current_position[2]


        # Full 3D planning debug only; basic mode records videos.
        if self.save_full:
            self.affordance_trajectory.append(aff_pcd)
            self.obstacle_affordance_trajectory.append(obs_aff)
            self.semantic_affordance_trajectory.append(sem_aff)
            self.history_affordance_trajectory.append(his_aff)
            self.action_affordance_trajectory.append(act_aff)
            self.gpt4v_affordance_trajectory.append(gptv_aff)
    


    def _controller_action(self):
        if self.env.episode_over or self.path_status not in ("PATH_OK", "PATH_FALLBACK") or self.waypoint is None:
            return None
        while self.waypoint is not None:
            pid_waypoint = self.waypoint + self.mapper.initial_position
            pid_waypoint = np.array([pid_waypoint[0], self.env.sim.get_agent_state().position[1], pid_waypoint[1]])
            self.last_follower_goal = pid_waypoint.copy()
            try:
                act = self.planner.get_next_action(pid_waypoint)
            except GreedyFollowerError:
                self.controller_failed = True
                print("[navigation] CONTROLLER_FAILURE reason=greedy_follower_error")
                return None
            if act is None:
                self.controller_failed = True
                print("[navigation] CONTROLLER_FAILURE reason=no_action")
                return None
            if act != 0:
                # A changed goal is usable only after the controller accepts it.
                # Merely generating another unreachable/already-reached point
                # must not replenish the recovery budget.
                if (self.recovery_waypoint is not None
                        and np.linalg.norm(self.waypoint[:2] - self.recovery_waypoint[:2])
                        > max(self.mapper.grid_resolution, 1e-3)):
                    self._reset_recovery_progress("new_usable_waypoint")
                return act
            if (self.plan_is_completion_target and self.target_point is not None
                    and np.allclose(self.waypoint[:2], self.target_point[:2], atol=1e-6, rtol=0)):
                return act
            worker_debug("[navigation] FOLLOWER_WAYPOINT_REACHED")
            # STOP at an exploration waypoint is local progress, never task STOP.
            # Each iteration consumes the reached prefix, so this loop is finite.
            reached = next((i for i, point in enumerate(self.path)
                            if np.allclose(point[:2], self.waypoint[:2])), len(self.path))
            self.path = self.path[reached + 1:]
            if not self.path:
                if self.plan_is_completion_target:
                    # The grid endpoint may only approximate the semantic point.
                    # Ask the follower about that exact point before task STOP.
                    self.waypoint = self.target_point.copy()
                    continue
                self.waypoint = None
                return None
            self.waypoint = self.path[min(2, len(self.path) - 1)].copy()
            self.waypoint[2] = self.mapper.current_position[2]

    def _reset_recovery_progress(self, reason):
        if self.recovery_failure_streak:
            print(f"[navigation] RECOVERY_PROGRESS reason={reason} recovery_failure_streak=0")
        self.recovery_failure_streak = 0
        self.last_recovery_turn = None
        self.recovery_waypoint = None


    def step(self):
        if self.env.episode_over:
            return
        self.controller_failed = False
        if (self.last_recovery_turn is not None
                and np.linalg.norm(self.mapper.current_position[:2] - self.last_recovery_turn[:2]) > 1e-3):
            self._reset_recovery_progress("horizontal_displacement")
        if self.waypoint is not None:
            to_target_distance = np.linalg.norm(self.mapper.current_position - self.waypoint)
            if to_target_distance < 0.6 and len(self.path) > 0:
                self.path = self.path[min(5, len(self.path)-1):]
                self.waypoint = self.path[-1] if len(self.path) < 3 else self.path[2]
                self.waypoint[2] = self.mapper.current_position[2]

        act = self._controller_action()
        move_distance = np.linalg.norm(self.mapper.current_position - self.plan_position)
        explored = False
        if act is None or (move_distance > 3.0 and not self.found_goal):
            # A true follower error gets one existing Explore recovery, including
            # when a semantic goal was previously confirmed.
            explored = self.controller_failed
            self.make_plan(rotate=not explored and self.last_recovery_turn is None,
                           failed=explored)
            if self.env.episode_over:
                return
            act = self._controller_action()
        if act is None and not explored:
            self.make_plan(False, True)
            if self.env.episode_over:
                return
            act = self._controller_action()
        follower_action = act is not None
        if act is None:
            self.controller_failed = True
            self.recovery_failure_streak += 1
            if self.recovery_failure_streak > self.MAX_CONSECUTIVE_RECOVERY_FAILURES:
                print(f"[navigation] RECOVERY_EXHAUSTED reason=bounded_no_progress "
                      f"recovery_failure_streak={self.recovery_failure_streak}")
                return False
            # Keep the original anchor so sub-mm movements can accumulate.
            if self.last_recovery_turn is None:
                self.last_recovery_turn = self.mapper.current_position.copy()
            self.recovery_waypoint = (self.waypoint.copy() if self.waypoint is not None
                                      else self.target_point.copy() if self.target_point is not None else None)
            act = 3
            print(f"[navigation] RECOVERY_TURN reason=planning_or_controller_failure "
                  f"recovery_failure_streak={self.recovery_failure_streak}")
        else:
            worker_debug(f"[navigation] FOLLOWER_ACTION action={act} path_status={self.path_status}")
        if not self.env.episode_over:
            if act == 0:
                print("[navigation] TASK_STOP reason=confirmed_target")
            self.obs = self.env.step(act)
            if follower_action and act != 0:
                self._reset_recovery_progress("executed_follower_action")
            self.update_trajectory()
