"""
Gym Environment For Maze3D
"""
import numpy
import gymnasium as gym
import pygame

from gymnasium import spaces
from xenoverse.mazeworld.envs.maze_continuous_3d import MazeCoreContinuous3D
from xenoverse.mazeworld.envs.dynamics import (
        DEFAULT_TURN_RATES,
        DEFAULT_WALK_SPEEDS,
        DISCRETE_ACTION_SPACE_PRESETS,
        get_discrete_action_space,
        )


def _validate_normalized_values(values, parameter_name):
    """Validate a non-empty sequence of normalized control values."""
    if values is None:
        raise ValueError("{} must be provided".format(parameter_name))

    try:
        normalized_values = tuple(float(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise ValueError(
                "{} must be a non-empty sequence of numeric values".format(parameter_name)
                ) from exc

    if not normalized_values:
        raise ValueError("{} must not be empty".format(parameter_name))
    if not all(numpy.isfinite(value) and -1.0 <= value <= 1.0 for value in normalized_values):
        raise ValueError("{} values must be finite and within [-1, 1]".format(parameter_name))
    return normalized_values


def _validate_discrete_actions(discrete_actions):
    """Validate a custom sequence of (turn_rate, walk_speed) actions."""
    if discrete_actions is None:
        raise ValueError(
                "discrete_actions must be provided when action_space_type is 'Custom'"
                )

    try:
        actions = list(discrete_actions)
    except TypeError as exc:
        raise ValueError("discrete_actions must be a non-empty sequence of action pairs") from exc

    if not actions:
        raise ValueError("discrete_actions must not be empty")

    normalized_actions = []
    for index, action in enumerate(actions):
        try:
            turn_rate, walk_speed = action
        except (TypeError, ValueError) as exc:
            raise ValueError(
                    "discrete_actions[{}] must be a (turn_rate, walk_speed) pair".format(index)
                    ) from exc
        normalized_actions.append(
                _validate_normalized_values(
                        (turn_rate, walk_speed), "discrete_actions[{}]".format(index)
                        )
                )
    return normalized_actions


def _format_control_value(value):
    return "{:g}".format(value)


def _format_action_table(actions):
    return "; ".join(
            "{}=({}, {})".format(
                    index,
                    _format_control_value(turn_rate),
                    _format_control_value(walk_speed),
                    )
            for index, (turn_rate, walk_speed) in enumerate(actions)
            )

class MazeWorldEnvBase(gym.Env):
    """
    All Maze World Environments Use This Base Class
    """
    def __init__(self, 
            maze_type,
            enable_render=True,
            render_scale=480,
            max_steps=5000,
            ):
        self.maze_type = maze_type
        self.enable_render = enable_render
        self.render_viewsize = render_scale

        self.need_reset = True
        self.need_set_task = True

    def set_task(self, task_config):
        self.maze_core.set_task(task_config)
        self.need_set_task = False

    def reset(self, *args, **kwargs):
        if(self.need_set_task):
            raise Exception("Must call \"set_task\" before reset")
        state = self.maze_core.reset()
        if(self.enable_render):
            self.maze_core.render_init(self.render_viewsize)
            self.keyboard_press = pygame.key.get_pressed()
        info = {"steps": self.maze_core.steps}
        self.maze_core.get_info(info)
        self.need_reset = False
        self.key_done = False
        return state, info

    def action_control(self, action):
        raise NotImplementedError("Must implement the action control logic")

    def step(self, action=None):
        if(self.need_reset):
            raise Exception("Must \"reset\" before doing any actions")

        internal_action = self.action_control(action)

        # In keyboard control, process only continues when key is pressed
        if(internal_action is None):
            info = {"steps": self.maze_core.steps}
            return self.maze_core.get_observation(), 0, False, False, info 
        reward, terminated, truncated = self.maze_core.do_action(internal_action)
        info = {"steps": self.maze_core.steps}
        self.maze_core.get_info(info)

        if(terminated or truncated):
            self.need_reset=True

        return self.maze_core.get_observation(), reward, terminated, truncated, info

    def render(self, mode="human"):
        if(mode != "human"):
            raise NotImplementedError("Only human mode is supported")
        if(self.enable_render):
            self.key_done, self.keyboard_press = self.maze_core.render_update()

    def get_local_map(self, map_range=8, resolution=(128, 128)):
        """
        Returns the localized god-view map relative to the agent's standpoint
        """
        return self.maze_core.get_local_map(map_range=map_range, resolution=resolution)

    def get_global_map(self, resolution=(128, 128)):
        """
        Returns the global god-view map
        """
        return self.maze_core.get_global_map(resolution=resolution)

    def get_target_location(self):
        """
        Acquire relative position of the target to the agent
        Return (Distance, Angle)
        """
        target_id = self.maze_core._commands_sequence[self.maze_core._commands_sequence_idx]
        target_grid = self.maze_core._landmarks_coordinates[target_id]
        deta_grid = numpy.zeros(shape=(2,), dtype=numpy.float32)
        deta_grid[0] = target_grid[0] - self.maze_core._agent_grid[0]
        deta_grid[1] = target_grid[1] - self.maze_core._agent_grid[1]
        angle = numpy.arctan2(deta_grid[1], deta_grid[0]) - self.maze_core._agent_ori
        if(angle < -numpy.pi):
            angle += 2 * numpy.pi
        elif(angle > numpy.pi):
            angle -= 2 * numpy.pi
        dist = numpy.sqrt(numpy.sum(deta_grid * deta_grid))
        return dist, angle

    def save_trajectory(self, file_name, view_size=480):
        if(not self.enable_render):
            self.maze_core.render_init(view_size)
        self.maze_core.render_trajectory(file_name)

class MazeWorldContinuous3D(MazeWorldEnvBase):
    def __init__(self, 
            enable_render=True,
            render_scale=480,
            max_steps = 5000,
            resolution=(320, 320),
            visibility_3D=12.0,
            command_in_observation=False,
            action_space_type="Discrete16",
            discrete_actions=None,
            turn_rates=None,
            walk_speeds=None,
            ):
        super(MazeWorldContinuous3D, self).__init__(
            "Continuous3D",
            enable_render=enable_render,
            render_scale=render_scale,
            max_steps=max_steps
        )
        # Keep the configured action-space name available to producers and
        # wrappers that serialize the environment contract.
        self.action_space_type = action_space_type
        self.maze_core = MazeCoreContinuous3D(
                resolution_horizon = resolution[0],
                resolution_vertical = resolution[1],
                max_steps = max_steps,
                visibility_3D=visibility_3D,
                command_in_observation=command_in_observation
                )
        
        self.inner_action_list = None
        self._turn_rates = None
        self._walk_speeds = None
        self._custom_discrete_actions = discrete_actions is not None

        if(action_space_type in DISCRETE_ACTION_SPACE_PRESETS):
            self.inner_action_list = (get_discrete_action_space(action_space_type)
                                      if discrete_actions is None else
                                      _validate_discrete_actions(discrete_actions))
            if len(self.inner_action_list) != len(DISCRETE_ACTION_SPACE_PRESETS[action_space_type]):
                raise ValueError("discrete_actions length must match {}".format(action_space_type))
            self.action_space = spaces.Discrete(len(self.inner_action_list))
        elif(action_space_type == "Custom"):
            self.inner_action_list = _validate_discrete_actions(discrete_actions)
            self.action_space = spaces.Discrete(len(self.inner_action_list))
        elif(action_space_type == "MultiDiscrete"):
            self._turn_rates = _validate_normalized_values(
                    DEFAULT_TURN_RATES if turn_rates is None else turn_rates, "turn_rates"
                    )
            self._walk_speeds = _validate_normalized_values(
                    DEFAULT_WALK_SPEEDS if walk_speeds is None else walk_speeds, "walk_speeds"
                    )
            self.action_space = spaces.MultiDiscrete(
                    [len(self._turn_rates), len(self._walk_speeds)]
                    )
        elif(action_space_type == "Continuous"):
            # Turning Left/Right and go backward / forward
            self.action_space = spaces.Box(low=-1, high=1, shape=(2,), dtype=numpy.float32)
        else:
            supported = list(DISCRETE_ACTION_SPACE_PRESETS) + [
                    "Custom", "MultiDiscrete", "Continuous"
                    ]
            raise ValueError(
                    "Invalid action_space_type {!r}. Supported values: {}"
                    .format(action_space_type, ", ".join(supported))
                    )

        # observation is the x, y coordinate of the grid
        # The renderer stores pixels as (W, H, C), but the public Gym
        # observation uses the conventional (H, W, C) layout.
        self.observation_space = spaces.Box(low=0, high=255, shape=(resolution[1], resolution[0], 3), dtype=numpy.uint8)

    def action_control(self, action):
        if(action is None): # Only when there is no action input can we use keyboard control
            pygame.time.delay(20) # 50 FPS
            tr, ws = self.maze_core.movement_control(self.keyboard_press)
        else:
            if(self.inner_action_list is not None):
                if not self.action_space.contains(action):
                    raise ValueError("Invalid discrete action {!r}".format(action))
                tr, ws = self.inner_action_list[action]
            elif(self.action_space_type == "MultiDiscrete"):
                if not self.action_space.contains(action):
                    raise ValueError("Invalid MultiDiscrete action {!r}".format(action))
                turn_index, speed_index = numpy.asarray(action, dtype=numpy.int64)
                tr = self._turn_rates[turn_index]
                ws = self._walk_speeds[speed_index]
            else:
                action = numpy.asarray(action, dtype=numpy.float32)
                if action.shape != (2,) or not numpy.all(numpy.isfinite(action)):
                    raise ValueError("Continuous actions must be a finite (turn_rate, walk_speed) pair")
                tr, ws = action
        if(tr is None or ws is None):
            return None
        return [tr, ws]

    def get_action_prompt(self, language="en"):
        """Return a concise action-selection instruction for the active mode.

        This method is available immediately after environment construction and
        does not require a task or reset.  ``language`` may be ``"en"`` or
        ``"zh"``.
        """
        if language not in ("en", "zh"):
            raise ValueError("language must be 'en' or 'zh'")

        if self.action_space_type == "Discrete3" and not self._custom_discrete_actions:
            if language == "zh":
                return "控制迷宫智能体。每步只返回一个整数：0=前进，1=原地左转，2=原地右转。"
            return "Control the maze agent. Return only one integer: 0=move forward, 1=turn left in place, 2=turn right in place."

        if self.action_space_type == "Discrete4" and not self._custom_discrete_actions:
            if language == "zh":
                return "控制迷宫智能体。每步只返回一个整数：0=前进，1=后退，2=原地左转，3=原地右转。"
            return "Control the maze agent. Return only one integer: 0=move forward, 1=move backward, 2=turn left in place, 3=turn right in place."

        if self.action_space_type == "Discrete5" and not self._custom_discrete_actions:
            if language == "zh":
                return "控制迷宫智能体。每步只返回一个整数：0=停止，1=前进，2=后退，3=原地左转，4=原地右转。"
            return "Control the maze agent. Return only one integer: 0=stop, 1=move forward, 2=move backward, 3=turn left in place, 4=turn right in place."

        if self.action_space_type == "Discrete9" and not self._custom_discrete_actions:
            if language == "zh":
                return (
                        "控制迷宫智能体。每步只返回 0 到 8 的整数。"
                        "动作编号=3*转向索引+速度索引；转向索引依次对应 [-0.5, 0, 0.5]，"
                        "速度索引依次对应 [-1, 0, 1]。"
                        )
            return (
                    "Control the maze agent. Return only an integer from 0 to 8. "
                    "action=3*turn_index+speed_index; turn_index selects [-0.5, 0, 0.5] "
                    "and speed_index selects [-1, 0, 1]."
                    )

        if self.inner_action_list is not None:
            action_table = _format_action_table(self.inner_action_list)
            if language == "zh":
                return (
                        "控制迷宫智能体。每步只返回一个整数动作编号。动作表按编号为：{}。"
                        "每项格式为 (转向率, 行走速度)；负速度表示后退。"
                        .format(action_table)
                        )
            return (
                    "Control the maze agent. Return only one integer action id. "
                    "The action table is: {}. Each entry is (turn_rate, walk_speed); "
                    "negative speed moves backward."
                    .format(action_table)
                    )

        if self.action_space_type == "MultiDiscrete":
            turn_rates = ", ".join(_format_control_value(value) for value in self._turn_rates)
            walk_speeds = ", ".join(_format_control_value(value) for value in self._walk_speeds)
            if language == "zh":
                return (
                        "控制迷宫智能体。每步只返回 [转向索引, 速度索引]。"
                        "转向档位为 [{}]，速度档位为 [{}]；负速度表示后退。"
                        .format(turn_rates, walk_speeds)
                        )
            return (
                    "Control the maze agent. Return only [turn_index, speed_index]. "
                    "Turn levels are [{}]; speed levels are [{}]. Negative speed moves backward."
                    .format(turn_rates, walk_speeds)
                    )

        if language == "zh":
            return (
                    "控制迷宫智能体。每步只返回 [转向率, 行走速度] 两个数，"
                    "每个数必须在 [-1, 1] 内；负速度表示后退。"
                    )
        return (
                "Control the maze agent. Return only [turn_rate, walk_speed], with both "
                "values in [-1, 1]. Negative speed moves backward."
                )
    
    @property
    def list_actions(self):
        return self.inner_action_list
