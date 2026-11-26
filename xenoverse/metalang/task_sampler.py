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

def TaskSamplerV2(seed=None,
                n_emb=16,
                n_hidden=64,
                n_vocab=None,
                n_gram=None,
                _lambda=5.0,
                vocab_size_range=DEFAULT_VOCAB_RANGE,
                n_gram_range=DEFAULT_V2_NGRAM_RANGE,
                surface_tokens=None,
                word_pools=None):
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
                'surface_tokens': sample_surface_tokens(
                    n_vocab, rng,
                    pools=word_pools, surface_tokens=surface_tokens),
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
                word_pools=None):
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
            'surface_tokens': sample_surface_tokens(
                n_vocab, rng, reserved={0: '<separator>', 1: '<mask>'},
                pools=word_pools, surface_tokens=surface_tokens),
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
                 word_pools=None):
    rng = numpy.random.default_rng(seed)
    vocab_size = choose_size(vocab_size, vocab_size_range, rng,
                             minimum=len(function_vocabulary) + 1)
    reserved = {index: f'<{name}>' for name, index in function_vocabulary.items()}
    return {"vocabulary": vocab_size,
            "embedding": embedding_size,
            "hidden": hidden_size,
            "function_vocabulary": function_vocabulary,
            "surface_tokens": sample_surface_tokens(
                vocab_size, rng, reserved=reserved, pools=word_pools,
                surface_tokens=surface_tokens),
            "seed": seed,
            "lm": RandomLM(n_vocab=vocab_size, 
                           function_vocab=function_vocabulary,
                           n_emb=embedding_size, 
                           n_hidden=hidden_size, 
                           seed=seed)}
