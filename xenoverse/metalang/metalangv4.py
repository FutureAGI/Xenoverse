"""Sequence generator backed by a task-specific hidden Markov model."""

from __future__ import annotations

import numpy as np


class MetaLangV4:
    """Sample observed tokens from a banded hidden-state transition model."""

    def __init__(self, L=4096):
        self.L = int(L)
        if self.L < 2:
            raise ValueError("sequence length must be at least 2")
        self.task_set = False

    def set_task(self, task):
        transition = np.asarray(task["transition"], dtype=float)
        emission = np.asarray(task["emission"], dtype=float)
        initial = np.asarray(task["initial_state_probs"], dtype=float)
        ns = int(task["n_states"])
        nv = int(task["n_vocab"])
        if transition.shape != (ns, ns) or emission.shape != (ns, nv):
            raise ValueError("HMM matrix shape does not match task dimensions")
        if initial.shape != (ns,):
            raise ValueError("initial-state distribution has the wrong shape")
        for matrix in (transition, emission):
            if not np.isfinite(matrix).all() or (matrix < 0).any():
                raise ValueError("HMM probabilities must be finite and nonnegative")
            if not np.allclose(matrix.sum(axis=1), 1.0):
                raise ValueError("HMM probability rows must sum to one")
        if (not np.isfinite(initial).all() or (initial < 0).any()
                or not np.isclose(initial.sum(), 1.0)):
            raise ValueError("initial-state probabilities must sum to one")
        backward = int(task["backward_band"])
        forward = int(task["forward_band"])
        if not 1 <= backward < ns or not 1 <= forward < ns:
            raise ValueError("transition bands must be between 1 and n_states - 1")
        for state, row in enumerate(transition):
            if (np.any(row[:max(0, state - backward)] > 1e-12)
                    or np.any(row[min(ns, state + forward + 1):] > 1e-12)):
                raise ValueError("HMM transition has probability outside its band")
        self.task = task
        self.transition = transition
        self.emission = emission
        self.initial_state_probs = initial
        self.n_states = ns
        self.n_vocab = nv
        self.task_set = True

    def sample_semantic(self, seed=None):
        if not self.task_set:
            raise RuntimeError("set_task must be called before generating data")
        rng = np.random.default_rng(seed)
        states = np.empty(self.L, dtype=np.int32)
        tokens = np.empty(self.L, dtype=np.int32)
        state = int(rng.choice(self.n_states, p=self.initial_state_probs))
        for index in range(self.L):
            states[index] = state
            tokens[index] = rng.choice(self.n_vocab, p=self.emission[state])
            if index + 1 < self.L:
                state = int(rng.choice(self.n_states, p=self.transition[state]))
        return {
            "version": "v4",
            "token_ids": tokens.tolist(),
            "hidden_state_ids": states.tolist(),
            "segments": [{"type": "sequence", "start": 0, "end": self.L}],
        }

    def data_generator(self, seed=None):
        return np.asarray(self.sample_semantic(seed=seed)["token_ids"], dtype=np.int32)

    def batch_generator(self, batch_size, seed=None):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        return np.stack([self.data_generator(
            seed=None if seed is None else seed + index)
            for index in range(batch_size)])
