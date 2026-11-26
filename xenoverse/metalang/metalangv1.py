#   Copyright (c) 2021 PaddlePaddle Authors. All Rights Reserved.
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

import sys
import _io
import numpy

class MetaLangV1(object):
    """
    Meta Language Model
    MetaLM(V, n, l, e, L) generates n Exponential(1/l)-length sequences, which appears repeatedly until reaching length L
    Each time it repeats, we add a noise by replacing the number with e probablity 
    V: Vocabulary Size
    l: mean repeating length
    e: noise ratio
    L: Sequence Length

    The task require the agent to recover the correct sequence.
    """

    def __init__(self, L=2048):
        self.L = int(L)
        self.mask_ratio = 0.30
        self.task_set = False
        assert self.L > 1

    def add_noise(self, seq, rng=None):
        """
        Add noise to a sequence, return the new sequence
        """
        rng = rng if rng is not None else numpy.random.default_rng()
        noise_value = rng.integers(2, self.n_vocab, size=numpy.shape(seq), dtype="int32")
        noise_ratio = (rng.random(size=numpy.shape(seq)) < self.error_ratio).astype("int32")
        mask_ratio = (rng.random(size=numpy.shape(seq)) < self.mask_ratio).astype("int32")
        diff = noise_value - seq
        diff = diff * (noise_ratio!=0).astype("int32")
        new_seq = seq + diff
        new_seq = numpy.where(mask_ratio * noise_ratio, self.MaskID, new_seq)
        return new_seq

    def set_task(self, task):
        for key, val in task.items():
            self.__dict__[key] = val
        self.task_set = True
        
    def data_generator(self, seed=None):
        if(not self.task_set):
            raise Exception("Please set task before using data generator")
        features = []
        labels = []
        segments = []
        rng = numpy.random.default_rng(seed)
        cur_l = 0
        while cur_l < self.L + 1:
            seq = self.patterns[int(rng.integers(0, self.n_patterns))]
            fea = self.add_noise(seq, rng=rng)
            sep = numpy.array([self.SepID], dtype="int32")
            features.append(fea)
            labels.append(seq)
            features.append(sep)
            labels.append(sep)
            segments.append({"type": "subsequence", "start": cur_l,
                             "end": min(cur_l + len(seq), self.L)})
            cur_l += len(seq) + 1
        features = numpy.concatenate(features, axis=0).astype("int32")
        labels = numpy.concatenate(labels, axis=0).astype("int32")
        self.last_segments = segments
        return features[:self.L], labels[1:(self.L+1)]

    def sample_semantic(self, seed=None):
        features, labels = self.data_generator(seed=seed)
        return {"version": "v1", "input_ids": features.tolist(),
                "target_ids": labels.tolist(), "segments": self.last_segments}

    def batch_generator(self, batch_size, seed=None):
        features = []
        labels = []
        for index in range(batch_size):
            fea, lab = self.data_generator(seed=None if seed is None else seed + index)
            features.append(fea.tolist())
            labels.append(lab.tolist())
        features = numpy.asarray(features)
        labels = numpy.asarray(labels)
        return features, labels

    def generate_text(self, size, output_stream):
        features, labels = self.batch_generator(size)
        if(isinstance(output_stream, _io.TextIOWrapper)):
            need_close = False
        elif(isinstance(output_stream, str)):
            output_stream = open(output_stream, "w")
            need_close = True
        for i in range(features.shape[0]):
            output_stream.write("\t".join(map(lambda x: "%d,%d"%(x[0],x[1]), zip(features[i].tolist(), labels[i].tolist()))))
            output_stream.write("\n")
        if(need_close):
            output_stream.close()

    def generate_npy(self, size, file_name):
        feas, labs = self.batch_generator(size)
        numpy.save(file, numpy.stack([feas, labs], axis=0))

    @property
    def VocabSize(self):
        return self.n_vocab

    @property
    def SepID(self):
        return 0

    @property
    def MaskID(self):
        return 1

    @property
    def PaddingID(self):
        return 0
