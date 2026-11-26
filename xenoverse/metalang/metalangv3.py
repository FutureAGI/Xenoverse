import gymnasium as gym
import numpy

class MetaLMV3Env(gym.Env):
    def __init__(self, max_steps=10000):
        super().__init__()
        self.action_space = gym.spaces.Sequence(gym.spaces.Discrete(16))
        self.observation_space = gym.spaces.Sequence(gym.spaces.Discrete(16))
        self.max_steps = max_steps
        self.task_set = False
    
    def set_task(self, task):
        self.vocabulary = task["vocabulary"]
        self.embedding = task["embedding"]
        self.hidden = task["hidden"]
        self.function_vocabulary = task["function_vocabulary"]
        self.lm = task["lm"]
        self.action_space = gym.spaces.Sequence(gym.spaces.Discrete(self.vocabulary))
        self.observation_space = gym.spaces.Sequence(gym.spaces.Discrete(self.vocabulary))
        self.task_set = True

    def reset(self, *args, **kwargs):
        if(self.task_set == False):
            raise Exception("Task not set")
        self.cached_query = self.lm.generate_query()
        self.steps = 0
        return self.cached_query
    
    def step(self, action, cached=False):
        label, ppl = self.lm.label_answer(list(action))
        _, ppl_min = self.lm.generate_answer_greedy()
        _, ppl_max = self.lm.generate_answer_low()
        r = (ppl_max - ppl_min) / max(ppl - ppl_min + 0.1, 1.0e-3) - 2.0
        if(not cached):
            s = self.lm.generate_query()
            self.cached_query = s
        else:
            s = self.cached_query
        self.steps += 1
        return tuple(s), r, False, (self.steps >= self.max_steps), {"label": label,
                "answer_nll": float(ppl), "reference_low_nll": float(ppl_max),
                "reference_greedy_nll": float(ppl_min)}

    def step_semantic(self, action, cached=False):
        action = list(action)
        query = list(self.cached_query)
        next_query, reward, terminated, truncated, info = self.step(action, cached=cached)
        return {"version": "v3", "query_ids": query,
                "answer_ids": list(map(int, action)),
                "next_query_ids": list(next_query), "reward": float(reward),
                "terminated": terminated, "truncated": truncated,
                "score": {key: info[key] for key in (
                    "answer_nll", "reference_low_nll", "reference_greedy_nll")},
                "label_ids": list(map(int, info["label"])),
                "segments": [{"type": "query", "start": 0, "end": len(query)},
                             {"type": "answer", "start": 0, "end": len(action)}]}
    
    def policy(self, T=1.0):
        ans, _ = self.lm.generate_answer_softmax(T=T)
        return list(ans)
