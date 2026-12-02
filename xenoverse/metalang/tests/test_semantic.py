"""Checks for sampled MetaLang task metadata and semantic outputs."""

import unittest
import numpy as np

from xenoverse.metalang import (
    MetaLangV1, MetaLangV2, MetaLangV4, MetaLMV3Env, TaskSamplerV1, TaskSamplerV2,
    TaskSamplerV3, TaskSamplerV4, decode_tokens, describe_task,
)


class SemanticMetaLangTests(unittest.TestCase):
    def test_sampled_task_parameters_and_vocabulary(self):
        for version, sampler in (("v1", TaskSamplerV1), ("v2", TaskSamplerV2),
                                 ("v3", TaskSamplerV3)):
            task = sampler(seed=17, vocab_size_range=(32, 40))
            facts = describe_task(task, version)
            self.assertGreaterEqual(facts["vocab_size"], 32)
            self.assertLessEqual(facts["vocab_size"], 40)
            self.assertEqual(len(set(task["surface_tokens"])), facts["vocab_size"])
            self.assertEqual(decode_tokens(task, [0]), [task["surface_tokens"][0]])

        first = TaskSamplerV1(seed=17, n_vocab=48, n_gram=12)
        second = TaskSamplerV1(seed=17, n_vocab=48, n_gram=12)
        self.assertEqual(first["n_gram"], 12)
        self.assertEqual(first["n_vocab"], 48)
        self.assertEqual(first["surface_tokens"], second["surface_tokens"])
        self.assertEqual(first["surface_tokens"][:2], ["<separator>", "<mask>"])
        self.assertTrue(all((pattern >= 2).all() for pattern in first["patterns"]))
        self.assertTrue(all((a == b).all() for a, b in zip(
            first["patterns"], second["patterns"])))

    def test_v1_and_v2_structural_output(self):
        task1 = TaskSamplerV1(seed=3, n_vocab=32, n_gram=5)
        v1 = MetaLangV1(L=24)
        v1.set_task(task1)
        sample1 = v1.sample_semantic(seed=2)
        self.assertEqual(len(sample1["input_ids"]), 24)
        self.assertEqual(len(sample1["target_ids"]), 24)
        self.assertEqual(sample1["segments"][0]["start"], 0)

        task2 = TaskSamplerV2(seed=3, n_vocab=32, n_gram=3)
        v2 = MetaLangV2(L=8)
        v2.set_task(task2)
        sample2 = v2.sample_semantic(seed=2)
        self.assertEqual(len(sample2["token_ids"]), 9)
        self.assertEqual(sample2["segments"][0]["end"], 9)

    def test_v3_transition(self):
        task = TaskSamplerV3(seed=7, vocab_size=32)
        env = MetaLMV3Env(max_steps=1)
        env.set_task(task)
        query = env.reset()
        result = env.step_semantic(env.policy(T=1.0))
        self.assertEqual(result["query_ids"], query)
        self.assertIsInstance(result["reward"], float)
        self.assertTrue(result["truncated"])
        self.assertEqual([part["type"] for part in result["segments"]],
                         ["query", "answer"])

    def test_v4_banded_hmm_and_readable_output(self):
        task = TaskSamplerV4(seed=11, n_vocab=48, n_states=12,
                             backward_band=2, forward_band=3,
                             emission_width=4)
        repeat = TaskSamplerV4(seed=11, n_vocab=48, n_states=12,
                               backward_band=2, forward_band=3,
                               emission_width=4)
        np.testing.assert_array_equal(task["transition"], repeat["transition"])
        np.testing.assert_allclose(task["transition"].sum(axis=1), 1)
        np.testing.assert_allclose(task["emission"].sum(axis=1), 1)
        for state, row in enumerate(task["transition"]):
            self.assertTrue(np.all(row[:max(0, state - 2)] == 0))
            self.assertTrue(np.all(row[min(12, state + 4):] == 0))
            self.assertGreater(np.count_nonzero(row), 1)

        invalid = dict(task)
        invalid["transition"] = task["transition"].copy()
        invalid["transition"][0] = 0
        invalid["transition"][0, 11] = 1
        with self.assertRaisesRegex(ValueError, "outside its band"):
            MetaLangV4(L=8).set_task(invalid)

        generator = MetaLangV4(L=128)
        generator.set_task(task)
        sample = generator.sample_semantic(seed=19)
        self.assertEqual(sample["segments"], [
            {"type": "sequence", "start": 0, "end": 128}])
        self.assertEqual(sample["token_ids"],
                         generator.sample_semantic(seed=19)["token_ids"])
        for before, after in zip(sample["hidden_state_ids"],
                                 sample["hidden_state_ids"][1:]):
            self.assertLessEqual(-2, after - before)
            self.assertLessEqual(after - before, 3)
        self.assertEqual(len(decode_tokens(task, sample["token_ids"])), 128)
        self.assertEqual(generator.batch_generator(2, seed=19).shape, (2, 128))
        self.assertEqual(describe_task(task, "v4")["hidden_state_count"], 12)


if __name__ == "__main__":
    unittest.main()
