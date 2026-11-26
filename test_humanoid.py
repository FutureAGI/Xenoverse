import time
import gymnasium as gym
import xenoverse.metacontrol
from xenoverse.metacontrol import sample_humanoid

env = gym.make("random-humanoid-v0", render_mode="human")

# 生成随机 humanoid XML，并注入环境
task = sample_humanoid(noise_scale=1.0)
print("XML task:", task)
env.set_task(task)

for episode in range(3):
  obs, info = env.reset()

for step in range(1000):
  action = env.action_space.sample()  # 随机策略
  obs, reward, terminated, truncated, info = env.step(action)
  env.render()
  time.sleep(1 / 60)

  if terminated or truncated:
      break

env.close()
