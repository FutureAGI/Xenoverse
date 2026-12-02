"""Task-local readable vocabulary and structural descriptions for MetaLang."""

from __future__ import annotations

import numpy as np
from xenoverse.token_groups import WORD_POOLS, sample_token_mapping


DEFAULT_VOCAB_RANGE = (32, 128)
DEFAULT_V1_PATTERN_RANGE = (8, 64)
DEFAULT_V2_NGRAM_RANGE = (2, 6)

def choose_size(value, bounds, rng, *, minimum=1):
    """Choose an inclusive integer range unless an explicit value was supplied."""
    if value is not None:
        result = int(value)
    else:
        low, high = map(int, bounds)
        if low > high:
            raise ValueError("range minimum must not exceed maximum")
        result = int(rng.integers(low, high + 1))
    if result < minimum:
        raise ValueError(f"value must be at least {minimum}")
    return result


def sample_surface_tokens(size, rng, *, reserved=None, pools=None,
                          surface_tokens=None, group_ids=None,
                          group_count=None, number_range=None,
                          return_group_info=False):
    """Return one unique display string per model ID, including reserved IDs."""
    reserved = dict(reserved or {})
    if any(not 0 <= int(index) < size for index in reserved):
        raise ValueError("reserved token ID is outside the vocabulary")
    group_info = {"token_group_id": None, "token_group_ids": []}
    if surface_tokens is None and pools is None:
        mapping = sample_token_mapping(
            size, rng=rng, reserved=reserved, group_ids=group_ids,
            group_count=group_count, number_range=number_range)
        result = mapping["surface_tokens"]
        group_info = {key: mapping[key] for key in group_info}
    elif surface_tokens is not None:
        if len(surface_tokens) != size:
            raise ValueError("surface_tokens length must equal vocabulary size")
        result = list(map(str, surface_tokens))
        for index, name in reserved.items():
            if result[int(index)] != name:
                raise ValueError("surface_tokens conflict with reserved tokens")
    else:
        result = [None] * size
        for index, name in reserved.items():
            result[int(index)] = name
        source = pools or WORD_POOLS
        categories = ("entity", "number", "chinese", "english", "letter", "other")
        blocked = set(reserved.values())
        candidates = {}
        for category in categories:
            values = [word for word in map(str, source.get(category, ()))
                      if word and word not in blocked]
            candidates[category] = list(dict.fromkeys(values))
            rng.shuffle(candidates[category])
        needed = size - len(reserved)
        if len(set(word for values in candidates.values() for word in values)) < needed:
            raise ValueError("word pools contain too few unique tokens")
        selected = []
        used = set(blocked)
        while len(selected) < needed:
            progressed = False
            for category in categories:
                while candidates[category] and candidates[category][-1] in used:
                    candidates[category].pop()
                if candidates[category] and len(selected) < needed:
                    word = candidates[category].pop()
                    selected.append(word)
                    used.add(word)
                    progressed = True
            if not progressed:
                raise ValueError("word pools contain too few unique tokens")
        iterator = iter(selected)
        result = [word if word is not None else next(iterator) for word in result]
    if len(set(result)) != size or any(not word for word in result):
        raise ValueError("surface tokens must be nonempty and unique")
    if return_group_info:
        return result, group_info
    return result


def decode_tokens(task, ids):
    vocabulary = task["surface_tokens"]
    return [vocabulary[int(index)] for index in ids]


def describe_task(task, version):
    """Return public task facts suitable for downstream prompt rendering."""
    description = {
        "schema_version": 1,
        "version": version,
        "vocab_size": int(task.get("n_vocab", task.get("vocabulary"))),
        "surface_tokens": list(task["surface_tokens"]),
    }
    if task.get("token_group_id") is not None:
        description["token_group_id"] = task["token_group_id"]
        description["token_group_ids"] = list(task["token_group_ids"])
    if version == "v1":
        description.update(pattern_count=int(task["n_patterns"]),
                           pattern_length_mean=int(task["n_gram"]),
                           error_ratio=float(task["error_ratio"]))
    elif version == "v2":
        description.update(n_gram=int(task["n_gram"]),
                           sampling_sharpness=float(task["_lambda"]))
    elif version == "v3":
        description.update(score_rule="mean_negative_log_probability_v1")
    elif version == "v4":
        description.update(
            hidden_state_count=int(task["n_states"]),
            backward_band=int(task["backward_band"]),
            forward_band=int(task["forward_band"]),
            emission_width=int(task["emission_width"]),
            transition_rule="banded_local_hmm_v1",
        )
    else:
        raise ValueError(f"unknown MetaLang version: {version}")
    return description
