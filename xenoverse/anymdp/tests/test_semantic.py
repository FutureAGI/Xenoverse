"""Checks for task-local AnyMDP state and action vocabularies."""

import unittest

from xenoverse.anymdp import AnyMDPTaskSampler, AnyPOMDPTaskSampler
from xenoverse.anymdp.semantic import (
    attach_semantic_vocabulary, decode_action, decode_observation,
    task_system_prompt,
)


class AnyMDPSemanticTests(unittest.TestCase):
    def test_separate_reproducible_mappings_and_prompt(self):
        first = attach_semantic_vocabulary(
            {"ns": 8, "na": 4, "task_type": "MDP"}, seed=9)
        second = attach_semantic_vocabulary(
            {"ns": 8, "na": 4, "task_type": "MDP"}, seed=9)
        self.assertEqual(first, second)
        self.assertEqual(len(first["visible_tokens"]), 8)
        self.assertEqual(len(first["action_tokens"]), 4)
        self.assertFalse(set(first["visible_tokens"]) & set(first["action_tokens"]))
        self.assertFalse(set(first["visible_token_group_ids"]) &
                         set(first["action_token_group_ids"]))
        self.assertEqual(decode_observation(first, 2), first["visible_tokens"][2])
        self.assertEqual(decode_action(first, 1), first["action_tokens"][1])
        prompt = task_system_prompt(first)
        for action in first["action_tokens"]:
            self.assertIn(action, prompt)

    def test_samplers_attach_vocabularies_without_exposing_hidden_state(self):
        mdp = AnyMDPTaskSampler(
            state_space=1, action_space=3, seed=7,
            visible_group_ids=("lexical-00", "code-00"),
            action_group_ids=("number-00", "symbol-00"))
        self.assertEqual(len(mdp["visible_tokens"]), 1)
        self.assertEqual(len(mdp["action_tokens"]), 3)
        self.assertEqual(mdp["visible_token_group_ids"], ["code-00", "lexical-00"])
        self.assertEqual(mdp["action_token_group_ids"], ["number-00", "symbol-00"])

        pomdp = AnyPOMDPTaskSampler(
            state_space=8, action_space=3, observation_space=5, seed=7)
        self.assertEqual(len(pomdp["visible_tokens"]), 8)
        self.assertEqual(len(pomdp["action_tokens"]), 3)
        self.assertIn("隐藏状态不可见", task_system_prompt(pomdp))
        self.assertEqual(decode_observation(pomdp, 4), pomdp["visible_tokens"][4])


if __name__ == "__main__":
    unittest.main()
