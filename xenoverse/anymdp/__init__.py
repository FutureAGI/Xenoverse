#   Copyright (c) 2018 PaddlePaddle Authors. All Rights Reserved.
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

from gymnasium.envs.registration import register
from xenoverse.anymdp.anymdp_env import AnyMDPEnv
from xenoverse.anymdp.anymdp_solver_opt import AnyMDPSolverOpt
from xenoverse.anymdp.anymdp_solver_mbrl import AnyMDPSolverMBRL
from xenoverse.anymdp.anymdp_solver_q import AnyMDPSolverQ
from xenoverse.anymdp.task_sampler import AnyMDPTaskSampler, GarnetTaskSampler
from xenoverse.anymdp.task_sampler import AnyPOMDPTaskSampler, MultiTokensAnyPOMDPTaskSampler
from xenoverse.anymdp.semantic import (attach_semantic_vocabulary,
                                       decode_observation, decode_action,
                                       task_system_prompt)
from xenoverse.anymdp.visualizer import anymdp_task_visualizer

register(
    id='anymdp-v0',
    entry_point='xenoverse.anymdp:AnyMDPEnv',
    order_enforce=False,
    disable_env_checker=True,
    kwargs={"max_steps": 5000},
)
