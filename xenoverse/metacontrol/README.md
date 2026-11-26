# MetaControl

English | [中文](README.zh.md)

`xenoverse.metacontrol` provides procedurally randomized Gymnasium environments:
randomized CartPole, Acrobot, and MuJoCo Humanoid morphology.

## Environments

| ID | Randomized task |
| --- | --- |
| `random-cartpole-v0` | gravity, cart mass, pole mass, length |
| `random-acrobot-v0` | link geometry, masses, centers of mass, gravity |
| `random-humanoid-v0` | body geometry, joints, actuators, contacts |

Import `xenoverse.metacontrol` before `gym.make(...)` to register these IDs.

## Installation

Python 3.10 or newer is required. From the repository root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install "gymnasium[mujoco]>=1.0.0"
```

Use `python -m pip` rather than bare `pip`. If `pip` is missing after activation,
run `python -m ensurepip --upgrade`. Human rendering requires desktop OpenGL;
use `render_mode="rgb_array"` for off-screen frames.

## Basic workflow

```python
import gymnasium as gym
import xenoverse.metacontrol
from xenoverse.metacontrol import sample_cartpole

env = gym.make("random-cartpole-v0")
env.set_task(sample_cartpole())
observation, info = env.reset()
terminated = truncated = False
while not (terminated or truncated):
    observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

Call `set_task(...)` before the first `reset()`. CartPole and Acrobot tasks are
dictionaries; a Humanoid task is a generated XML path.

## Random Humanoid visualization

```python
import time
import gymnasium as gym
import xenoverse.metacontrol
from xenoverse.metacontrol import sample_humanoid

env = gym.make("random-humanoid-v0", render_mode="human")
task = sample_humanoid(noise_scale=1.0)
print("Generated XML:", task)
env.set_task(task)
try:
    for _ in range(3):
        observation, info = env.reset()
        for _ in range(1000):
            observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
            time.sleep(1 / 60)
            if terminated or truncated:
                break
finally:
    env.close()
```

Gymnasium renders automatically during `step(...)` in human mode. Random actions
usually make the humanoid fall quickly. For screenshots or video, use
`render_mode="rgb_array"` and call `env.render()`.

## Samplers and reusable tasks

- `sample_cartpole(...)` returns gravity, mass, and length parameters.
- `sample_acrobot(...)` returns randomized link geometry, masses, centers of mass, and gravity.
- `sample_humanoid(root_path=None, noise_scale=1.0)` generates an XML file and returns its absolute path. Defaults to `xenoverse/metacontrol/assets/`.

Reuse generated Humanoid tasks with:

```python
from xenoverse.metacontrol import get_humanoid_tasks
tasks = get_humanoid_tasks("xenoverse/metacontrol/assets")
```

Keep XML files for reproducible train/test splits; sampling does not remove old files.
CartPole and Acrobot accept `frameskip` and `reset_bounds_scale`; default
`frameskip` is `1`.

## Troubleshooting and tests

- `int | None` errors indicate Python older than 3.10; recreate the environment.
- `No module named 'attr'`: install the project; the distribution is `attrs`.
- MuJoCo/GLFW errors: install `gymnasium[mujoco]`; use a desktop session for human rendering.

Source: [random_cartpole.py](random_cartpole.py), [random_acrobot.py](random_acrobot.py),
[random_humanoid.py](random_humanoid.py), and [humanoid_xml_sampler.py](humanoid_xml_sampler.py).

Run the smoke test:

```bash
python -m xenoverse.metacontrol.tests.test
```
