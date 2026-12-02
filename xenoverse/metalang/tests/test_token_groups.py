"""Checks for reusable mixed token-group mappings."""

import unittest

from xenoverse.token_groups import (
    compose_token_groups, sample_token_mapping, seed_group_ids,
    seed_group_tokens,
)
from xenoverse.metalang import TaskSamplerV1, TaskSamplerV4, describe_task


class TokenGroupTests(unittest.TestCase):
    def test_catalog_and_combinations(self):
        identifiers = seed_group_ids()
        self.assertEqual(len(identifiers), 256)
        self.assertEqual(len(set(identifiers)), 256)
        for identifier in identifiers:
            words = seed_group_tokens(identifier)
            self.assertEqual(len(words), 128)
            self.assertEqual(len(set(words)), 128)
        for count in (2, 3, 4):
            mixed = compose_token_groups(identifiers[:count], seed=17)
            self.assertEqual(len(mixed["group_ids"]), count)
            self.assertEqual(len(mixed["tokens"]), len(set(mixed["tokens"])))

    def test_generic_mapping_is_repeatable_and_unblocked(self):
        kwargs = dict(size=120, seed=19, group_count=3,
                      reserved={0: "<start>", 119: "<end>"})
        first = sample_token_mapping(**kwargs)
        self.assertEqual(first, sample_token_mapping(**kwargs))
        self.assertEqual(len(first["surface_tokens"]), 120)
        self.assertEqual(len(set(first["surface_tokens"])), 120)
        self.assertEqual(first["surface_tokens"][0], "<start>")
        self.assertEqual(first["surface_tokens"][-1], "<end>")
        self.assertEqual(len(first["token_group_ids"]), 3)

    def test_explicit_groups_and_metalang_provenance(self):
        groups = ("number-00", "code-00", "lexical-00")
        task = TaskSamplerV1(seed=7, n_vocab=80, token_group_ids=groups)
        facts = describe_task(task, "v1")
        self.assertEqual(facts["token_group_ids"], sorted(groups))
        self.assertTrue(facts["token_group_id"].startswith("mixed-"))
        self.assertEqual(task["surface_tokens"][:2], ["<separator>", "<mask>"])
        visible = task["surface_tokens"][2:]
        self.assertTrue(any(word.isdecimal() for word in visible))
        self.assertTrue(any(word.startswith("AA") for word in visible))
        self.assertTrue(any(word in seed_group_tokens("lexical-00")
                            for word in visible))

        v4 = TaskSamplerV4(seed=7, n_vocab=48, n_states=8,
                           token_group_ids=groups)
        self.assertEqual(v4["token_group_ids"], sorted(groups))


if __name__ == "__main__":
    unittest.main()
