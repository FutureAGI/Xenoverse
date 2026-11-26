import unittest

import gymnasium as gym
import numpy

import xenoverse.mazeworld
from xenoverse.mazeworld import MazeTaskSampler
from xenoverse.mazeworld.envs.dynamics import (
        DEFAULT_ACTION_SPACE_16,
        DEFAULT_ACTION_SPACE_32,
        )
from xenoverse.mazeworld.envs.maze_env import MazeWorldContinuous3D


class TestActionSpaces(unittest.TestCase):
    def make_env(self, **kwargs):
        return MazeWorldContinuous3D(
                enable_render=False,
                resolution=(16, 16),
                **kwargs
                )

    def test_discrete_presets(self):
        expected_sizes = {
                "Discrete3": 3,
                "Discrete4": 4,
                "Discrete5": 5,
                "Discrete9": 9,
                "Discrete16": 16,
                "Discrete32": 32,
                }
        for action_space_type, expected_size in expected_sizes.items():
            with self.subTest(action_space_type=action_space_type):
                env = self.make_env(action_space_type=action_space_type)
                self.assertIsInstance(env.action_space, gym.spaces.Discrete)
                self.assertEqual(env.action_space.n, expected_size)
                action = env.action_space.sample()
                self.assertEqual(
                        env.action_control(action),
                        list(env.list_actions[int(action)]),
                        )

    def test_legacy_discrete_actions_keep_their_order(self):
        self.assertEqual(
                self.make_env(action_space_type="Discrete16").list_actions,
                DEFAULT_ACTION_SPACE_16,
                )
        self.assertEqual(
                self.make_env(action_space_type="Discrete32").list_actions,
                DEFAULT_ACTION_SPACE_32,
                )

    def test_multidiscrete_and_custom_actions(self):
        multi_env = self.make_env(action_space_type="MultiDiscrete")
        self.assertIsInstance(multi_env.action_space, gym.spaces.MultiDiscrete)
        self.assertEqual(multi_env.action_control(numpy.array([2, 0])), [0.5, -1.0])

        custom_env = self.make_env(
                action_space_type="Custom",
                discrete_actions=[(0.0, 0.0), (-0.25, 1.0)],
                )
        self.assertEqual(custom_env.action_space.n, 2)
        self.assertEqual(custom_env.action_control(1), [-0.25, 1.0])

    def test_named_discrete_preset_accepts_matching_override(self):
        actions = [(0.0, 0.0), (-0.25, 1.0), (0.25, -1.0)]
        env = self.make_env(action_space_type="Discrete3", discrete_actions=actions)
        self.assertEqual(env.list_actions, actions)
        self.assertEqual(env.action_control(1), [-0.25, 1.0])
        self.assertIn("1=(-0.25, 1)", env.get_action_prompt())
        with self.assertRaises(ValueError):
            self.make_env(action_space_type="Discrete3", discrete_actions=actions[:2])

    def test_action_prompts_describe_the_active_action_space(self):
        self.assertEqual(
                self.make_env(action_space_type="Discrete4").get_action_prompt("zh"),
                "控制迷宫智能体。每步只返回一个整数：0=前进，1=后退，2=原地左转，3=原地右转。",
                )

        multi_prompt = self.make_env(
                action_space_type="MultiDiscrete",
                turn_rates=(-0.25, 0.25),
                walk_speeds=(0.0, 0.5, 1.0),
                ).get_action_prompt()
        self.assertIn("[turn_index, speed_index]", multi_prompt)
        self.assertIn("[-0.25, 0.25]", multi_prompt)
        self.assertIn("[0, 0.5, 1]", multi_prompt)

        custom_prompt = self.make_env(
                action_space_type="Custom",
                discrete_actions=[(0.0, 0.0), (-0.25, 1.0)],
                ).get_action_prompt("zh")
        self.assertIn("0=(0, 0)", custom_prompt)
        self.assertIn("1=(-0.25, 1)", custom_prompt)

    def test_invalid_action_space_configuration(self):
        with self.assertRaises(ValueError):
            self.make_env(action_space_type="Custom")
        with self.assertRaises(ValueError):
            self.make_env(
                    action_space_type="Custom",
                    discrete_actions=[(0.0, 2.0)],
                    )
        with self.assertRaises(ValueError):
            self.make_env(action_space_type="Unknown")

    def test_registered_environment_resets_and_steps_with_multidiscrete(self):
        env = gym.make(
                "mazeworld-v2",
                enable_render=False,
                resolution=(16, 16),
                max_steps=2,
                action_space_type="MultiDiscrete",
                )
        task = MazeTaskSampler(
                n_range=(7, 8),
                landmarks_number_range=(2, 3),
                commands_sequence=1,
                seed=0,
                )
        env.set_task(task)
        observation, info = env.reset()
        self.assertEqual(observation.shape, (16, 16, 3))
        self.assertIn("command", info)

        observation, reward, terminated, truncated, info = env.step(numpy.array([1, 2]))
        self.assertEqual(observation.shape, (16, 16, 3))
        self.assertIsInstance(reward, (float, numpy.floating))
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["steps"], 1)


if __name__ == "__main__":
    unittest.main()
