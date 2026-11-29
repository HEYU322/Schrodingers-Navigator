import numpy as np
from pathfinding.core.diagonal_movement import DiagonalMovement
from pathfinding.core.grid import Grid
from pathfinding.finder.a_star import AStarFinder

def path_planning(costmap, start_index, goal_index, walkable):
    # Occupancy is independent of affordance: even zero cost must be walkable.
    walkable = np.asarray(walkable, dtype=bool) & np.isfinite(costmap)
    weights = np.maximum((costmap * 100).astype(np.int32), 1)
    grid = Grid(matrix=np.where(walkable, weights, 0))
    finder = AStarFinder(diagonal_movement=DiagonalMovement.only_when_no_obstacle)
    start_row, start_col = np.clip(start_index[0], 0, np.array(costmap.shape) - 1)
    goal_row, goal_col = np.clip(goal_index[0], 0, np.array(costmap.shape) - 1)
    if not walkable[start_row, start_col] or not walkable[goal_row, goal_col]:
        print("[planning] A_STAR_UNREACHABLE_BLOCKED_ENDPOINT reason=blocked_endpoint "
              f"start_walkable={bool(walkable[start_row, start_col])} "
              f"goal_walkable={bool(walkable[goal_row, goal_col])}")
        return []
    start = grid.node(start_col, start_row)
    goal = grid.node(goal_col, goal_row)
    path, _ = finder.find_path(start, goal, grid)
    if not path:
        print("[planning] A_STAR_UNREACHABLE_DISCONNECTED reason=disconnected")
    return path
