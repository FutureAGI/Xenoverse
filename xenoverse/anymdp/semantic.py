"""Task-local readable symbols for AnyMDP observations and actions."""

import numpy as np

from xenoverse.token_groups import sample_token_mapping, seed_group_ids


def attach_semantic_vocabulary(task, *, seed=None, visible_group_ids=None,
                               action_group_ids=None, visible_group_count=None,
                               action_group_count=None):
    """Give visible states/observations and actions separate token mappings."""
    rng = np.random.default_rng(seed)
    visible_size = max(int(task["ns"]), int(task.get("no", task["ns"])))
    if visible_group_ids is None and action_group_ids is not None:
        available = [group for group in seed_group_ids()
                     if group not in action_group_ids]
        count = visible_group_count or int(rng.integers(2, 5))
        visible_group_ids = tuple(rng.choice(available, size=count, replace=False))
    visible = sample_token_mapping(
        visible_size, rng=rng, group_ids=visible_group_ids,
        group_count=visible_group_count)
    if action_group_ids is None:
        available = [group for group in seed_group_ids()
                     if group not in visible["token_group_ids"]]
        count = action_group_count or int(rng.integers(2, 5))
        action_group_ids = tuple(rng.choice(available, size=count, replace=False))
    if set(action_group_ids) & set(visible["token_group_ids"]):
        raise ValueError("visible and action seed groups must be distinct")
    actions = sample_token_mapping(
        int(task["na"]), rng=rng, group_ids=action_group_ids,
        group_count=action_group_count,
        excluded_tokens=visible["surface_tokens"])
    task.update({
        "visible_tokens": visible["surface_tokens"],
        "action_tokens": actions["surface_tokens"],
        "visible_token_group_id": visible["token_group_id"],
        "visible_token_group_ids": visible["token_group_ids"],
        "action_token_group_id": actions["token_group_id"],
        "action_token_group_ids": actions["token_group_ids"],
    })
    return task


def decode_observation(task, observation):
    """Render a visible scalar or multi-token observation."""
    values = np.asarray(observation)
    tokens = task["visible_tokens"]
    if values.ndim == 0:
        return tokens[int(values)]
    return [tokens[int(value)] for value in values.flat]


def decode_action(task, action):
    """Render a scalar or multi-token action."""
    values = np.asarray(action)
    tokens = task["action_tokens"]
    if values.ndim == 0:
        return tokens[int(values)]
    return [tokens[int(value)] for value in values.flat]


def task_system_prompt(task, *, language="zh"):
    """Explain the task and list its actual valid action tokens."""
    is_pomdp = task.get("task_type") in ("POMDP", "MTPOMDP")
    actions = ", ".join(task["action_tokens"])
    if language == "zh":
        visible = ("观测由隐藏状态产生；隐藏状态不可见。" if is_pomdp
                   else "每轮直接看到当前状态。")
        multi = (f"每次按顺序提交 {task['da']} 个动作词元。"
                 if task.get("da", 1) > 1 else "每次提交一个动作词元。")
        return (f"你是离散 {task['task_type']} 决策智能体。{visible}"
                f"可用动作词元：{actions}。{multi}文本动作写成 Action=词元；"
                "调用 SelectAction 时将词元传给 action 参数。"
                "词元是任务内的动作名称，可根据反馈学习其效果。"
                "环境会反馈奖励和终止信息；"
                "请尽量提高每个 Episode 的累计奖励。")
    if language == "en":
        visible = ("Observations come from hidden states, which are not shown. "
                   if is_pomdp else "Each turn shows the current state. ")
        multi = (f"Submit {task['da']} action tokens in order. "
                 if task.get("da", 1) > 1 else "Submit one action token. ")
        return (f"You are a discrete {task['task_type']} decision agent. "
                f"{visible}Valid action tokens: {actions}. {multi}"
                "Write text actions as Action=token; pass the token as the "
                "action argument to SelectAction. Learn their effects from feedback. "
                "The environment returns reward and termination status. "
                "Maximize cumulative reward in each episode.")
    raise ValueError("language must be 'zh' or 'en'")
