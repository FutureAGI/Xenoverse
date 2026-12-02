#   Copyright (c) 2021 DeepEvolution Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy
from xenoverse.utils import RandomLM
from .semantic import (DEFAULT_VOCAB_RANGE, DEFAULT_V1_PATTERN_RANGE,
                       DEFAULT_V2_NGRAM_RANGE, choose_size, sample_surface_tokens)


def _vocabulary(size, rng, *, reserved=None, surface_tokens=None,
                word_pools=None, token_group_ids=None,
                token_group_count=None, number_range=None):
    surface, info = sample_surface_tokens(
        size, rng, reserved=reserved, pools=word_pools,
        surface_tokens=surface_tokens, group_ids=token_group_ids,
        group_count=token_group_count, number_range=number_range,
        return_group_info=True)
    return {"surface_tokens": surface, **info}

def TaskSamplerV2(seed=None,
                n_emb=16,
                n_hidden=64,
                n_vocab=None,
                n_gram=None,
                _lambda=5.0,
                vocab_size_range=DEFAULT_VOCAB_RANGE,
                n_gram_range=DEFAULT_V2_NGRAM_RANGE,
                surface_tokens=None,
                word_pools=None,
                token_group_ids=None,
                token_group_count=None,
                number_range=None):
    rng = numpy.random.default_rng(seed)
    n_vocab = choose_size(n_vocab, vocab_size_range, rng, minimum=2)
    if isinstance(n_gram, (list, tuple)):
        n_gram = int(rng.choice(n_gram))
    n_gram = choose_size(n_gram, n_gram_range, rng)
    word_emb = rng.normal(0, 1.0, size=(n_vocab, n_emb))
    weights_inputlayer = rng.normal(0, 1.0, size=(n_gram, n_emb, n_hidden))
    bias_inputlayer = rng.normal(0, 1.0, size=(n_gram, 1, n_hidden))
    weights_outputlayer = rng.normal(0, 1.0, size=(n_hidden, n_vocab))
    bias_outputlayer = rng.normal(0, 1.0, size=(1, n_vocab))
    return {
                'word_emb': word_emb,
                'weights_inputlayer': weights_inputlayer,
                'bias_inputlayer': bias_inputlayer,
                'weights_outputlayer': weights_outputlayer,
                'bias_outputlayer': bias_outputlayer,
                '_lambda': _lambda,
                'n_emb': n_emb,
                'n_hidden': n_hidden,
                'n_vocab': n_vocab,
                'n_gram': n_gram,
                **_vocabulary(n_vocab, rng, surface_tokens=surface_tokens,
                              word_pools=word_pools,
                              token_group_ids=token_group_ids,
                              token_group_count=token_group_count,
                              number_range=number_range),
                'seed': seed,
            }

def TaskSamplerV1(seed=None,
                n_vocab=None,
                n_patterns=10, 
                n_gram=None,
                error_ratio=0.1,
                vocab_size_range=DEFAULT_VOCAB_RANGE,
                pattern_length_mean_range=DEFAULT_V1_PATTERN_RANGE,
                surface_tokens=None,
                word_pools=None,
                token_group_ids=None,
                token_group_count=None,
                number_range=None):
    patterns = []
    rng = numpy.random.default_rng(seed)
    n_vocab = choose_size(n_vocab, vocab_size_range, rng, minimum=3)
    if isinstance(n_gram, (list, tuple)):
        n_gram = int(rng.choice(n_gram))
    n_gram = choose_size(n_gram, pattern_length_mean_range, rng)
    for _ in range(n_patterns):
        l_r = max(3, rng.poisson(n_gram))
        patterns.append(rng.integers(2, n_vocab, size=l_r, dtype="int32"))
    return {
            'patterns': patterns,
            'n_vocab': n_vocab,
            'n_patterns': n_patterns,
            'error_ratio': error_ratio,
            'n_gram': n_gram,
            **_vocabulary(n_vocab, rng,
                          reserved={0: '<separator>', 1: '<mask>'},
                          surface_tokens=surface_tokens, word_pools=word_pools,
                          token_group_ids=token_group_ids,
                          token_group_count=token_group_count,
                          number_range=number_range),
            'seed': seed,
        }

function_vocabulary = {'s':0,
    'q':1,
    'a':2,
    'r1':3,
    'r2':4,
    'r3':5,
    'r4':6,
    'r5':7,
    'r>':8,
    'r=':9,
    'r<':10}

def TaskSamplerV3(vocab_size=None,
                 embedding_size=16,
                 hidden_size=32,
                 seed=None,
                 vocab_size_range=DEFAULT_VOCAB_RANGE,
                 surface_tokens=None,
                 word_pools=None,
                 token_group_ids=None,
                 token_group_count=None,
                 number_range=None):
    rng = numpy.random.default_rng(seed)
    vocab_size = choose_size(vocab_size, vocab_size_range, rng,
                             minimum=len(function_vocabulary) + 1)
    reserved = {index: f'<{name}>' for name, index in function_vocabulary.items()}
    return {"vocabulary": vocab_size,
            "embedding": embedding_size,
            "hidden": hidden_size,
            "function_vocabulary": function_vocabulary,
            **_vocabulary(vocab_size, rng, reserved=reserved,
                          surface_tokens=surface_tokens, word_pools=word_pools,
                          token_group_ids=token_group_ids,
                          token_group_count=token_group_count,
                          number_range=number_range),
            "seed": seed,
            "lm": RandomLM(n_vocab=vocab_size, 
                           function_vocab=function_vocabulary,
                           n_emb=embedding_size, 
                           n_hidden=hidden_size, 
                           seed=seed)}


def TaskSamplerV4(seed=None, n_vocab=None, n_states=None,
                  vocab_size_range=DEFAULT_VOCAB_RANGE,
                  state_range=(8, 32), backward_band=None,
                  forward_band=None, emission_width=None,
                  surface_tokens=None, word_pools=None,
                  token_group_ids=None, token_group_count=None,
                  number_range=None):
    """Sample a local-transition HMM with overlapping state emissions.

    The banded transition follows the locality principle of AnyMDP's
    state-transition sampler, without its actions or terminal states.
    """
    rng = numpy.random.default_rng(seed)
    n_vocab = choose_size(n_vocab, vocab_size_range, rng, minimum=4)
    if n_states is None:
        low, high = map(int, state_range)
        n_states = choose_size(None, (low, min(high, n_vocab)), rng, minimum=2)
    else:
        n_states = choose_size(n_states, state_range, rng, minimum=2)
    if n_states > n_vocab:
        raise ValueError("n_states must not exceed vocabulary size")
    backward_band = choose_size(
        backward_band, (1, max(1, min(4, n_states // 6))), rng)
    forward_band = choose_size(
        forward_band, (1, max(1, min(3, n_states // 8))), rng)
    if backward_band >= n_states or forward_band >= n_states:
        raise ValueError("transition bands must be smaller than n_states")
    emission_width = choose_size(
        emission_width, (2, min(6, n_vocab)), rng, minimum=2)
    if emission_width > n_vocab:
        raise ValueError("emission_width must not exceed vocabulary size")

    transition = numpy.zeros((n_states, n_states), dtype=float)
    decay = max(1.0, (backward_band + forward_band) / 3.0)
    for state in range(n_states):
        neighbors = numpy.arange(max(0, state - backward_band),
                                 min(n_states, state + forward_band + 1))
        weights = rng.gamma(2.0, 1.0, size=len(neighbors))
        weights *= numpy.exp(-numpy.abs(neighbors - state) / decay)
        weights[neighbors == state] *= 1.5
        transition[state, neighbors] = weights / weights.sum()

    emission = numpy.full((n_states, n_vocab), 0.02 / n_vocab, dtype=float)
    for state in range(n_states):
        center = round((state + 0.5) * n_vocab / n_states - 0.5)
        start = min(max(0, center - emission_width // 2),
                    n_vocab - emission_width)
        tokens = numpy.arange(start, start + emission_width)
        weights = rng.gamma(2.0, 1.0, size=emission_width)
        weights *= numpy.exp(-numpy.abs(tokens - center) / max(1, emission_width / 2))
        emission[state, tokens] += 0.98 * weights / weights.sum()

    start_count = min(3, n_states)
    initial_state_probs = numpy.zeros(n_states, dtype=float)
    initial_state_probs[:start_count] = rng.dirichlet(numpy.ones(start_count))
    return {
        "n_vocab": n_vocab, "n_states": n_states,
        "backward_band": backward_band, "forward_band": forward_band,
        "emission_width": emission_width,
        "transition": transition, "emission": emission,
        "initial_state_probs": initial_state_probs,
        **_vocabulary(n_vocab, rng, surface_tokens=surface_tokens,
                      word_pools=word_pools,
                      token_group_ids=token_group_ids,
                      token_group_count=token_group_count,
                      number_range=number_range),
        "seed": seed,
    }
