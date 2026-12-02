"""Reusable, task-local mappings from integer IDs to readable symbols.

The 256 seed groups are generated deterministically. Mixed groups are composed
on demand; their combinations are never materialized as a giant catalog.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np


WORD_POOLS = {
    "entity": ("苹果", "香蕉", "梨", "桃", "橙子", "葡萄", "胡萝卜", "番茄",
               "黄瓜", "土豆", "猫", "狗", "海豚", "松树", "河流", "月亮"),
    "number": tuple(str(i) for i in range(1, 101)),
    "chinese": ("清晨", "山谷", "阅读", "旅行", "温暖", "蓝色", "微风", "星空"),
    "english": ("apple", "river", "garden", "cloud", "window", "green", "quiet", "travel"),
    "letter": tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
    "other": ("◆", "●", "▲", "north", "south", "spring", "summer"),
}

_EXTRA_WORDS = (
    "草莓", "柠檬", "西瓜", "南瓜", "菠菜", "白菜", "茄子", "蘑菇",
    "熊猫", "狐狸", "兔子", "老虎", "狮子", "蝴蝶", "蜜蜂", "企鹅",
    "书本", "桌子", "椅子", "杯子", "钥匙", "背包", "时钟", "灯笼",
    "山峰", "湖泊", "森林", "海洋", "沙漠", "岛屿", "雪花", "彩虹",
    "奔跑", "跳跃", "思考", "歌唱", "安静", "明亮", "柔软", "迅速",
    "早晨", "中午", "夜晚", "昨天", "今天", "明天", "东方", "西方",
    "strawberry", "lemon", "melon", "pumpkin", "spinach", "mushroom",
    "panda", "fox", "rabbit", "tiger", "lion", "butterfly", "bee",
    "book", "table", "chair", "cup", "key", "backpack", "clock",
    "mountain", "lake", "forest", "ocean", "desert", "island", "rainbow",
    "running", "jumping", "thinking", "singing", "bright", "soft", "swift",
    "morning", "noon", "night", "today", "tomorrow", "east", "west",
)

_FAMILY_SIZES = {"lexical": 64, "number": 64, "code": 64,
                 "symbol": 32, "pseudo": 32}
_GROUP_LENGTH = 128
_GROUP_ID = re.compile(r"^(lexical|number|code|symbol|pseudo)-(\d{2})$")


def seed_group_ids():
    """List the 256 stable built-in seed group identifiers."""
    return tuple(f"{family}-{index:02d}"
                 for family, count in _FAMILY_SIZES.items()
                 for index in range(count))


def seed_group_tokens(group_id):
    """Materialize one seed group of 128 distinct display tokens."""
    match = _GROUP_ID.fullmatch(str(group_id))
    if match is None:
        raise ValueError(f"unknown token group: {group_id!r}")
    family, suffix = match.groups()
    index = int(suffix)
    if index >= _FAMILY_SIZES[family]:
        raise ValueError(f"unknown token group: {group_id!r}")
    if family == "lexical":
        source = tuple(dict.fromkeys(
            word for category, values in WORD_POOLS.items()
            if category != "number" for word in values)) + _EXTRA_WORDS
        source = tuple(dict.fromkeys(source))
        rng = np.random.default_rng(index + 1024)
        return tuple(rng.choice(source, size=_GROUP_LENGTH, replace=False).tolist())
    if family == "number":
        start = index * _GROUP_LENGTH + 1
        return tuple(str(value) for value in range(start, start + _GROUP_LENGTH))
    if family == "code":
        prefix = chr(65 + index // 26) + chr(65 + index % 26)
        return tuple(f"{prefix}{value:02d}" for value in range(_GROUP_LENGTH))
    if family == "symbol":
        glyphs = "◆▲●■◇☆◉◈"
        return tuple(f"{glyphs[index % len(glyphs)]}{index:02d}{value:02d}"
                     for value in range(_GROUP_LENGTH))
    syllables = ("ka", "mi", "to", "ra", "su", "ne", "lo", "pa")
    return tuple(f"{syllables[index % 8]}{syllables[value % 8]}"
                 f"{index:02d}{value // 8}" for value in range(_GROUP_LENGTH))


def compose_token_groups(group_ids, *, seed=None, number_range=None):
    """Deduplicate and shuffle one to four seed groups without category blocks."""
    identifiers = tuple(sorted(map(str, group_ids)))
    if not 1 <= len(identifiers) <= 4 or len(set(identifiers)) != len(identifiers):
        raise ValueError("choose one to four distinct seed groups")
    words = list(dict.fromkeys(word for identifier in identifiers
                               for word in seed_group_tokens(identifier)))
    if number_range is not None:
        low, high = map(int, number_range)
        if low > high:
            raise ValueError("number range minimum must not exceed maximum")
        words = [word for word in words
                 if not word.isdecimal() or low <= int(word) <= high]
    rng = np.random.default_rng(seed)
    rng.shuffle(words)
    digest = hashlib.sha256("|".join(identifiers).encode("utf-8")).hexdigest()[:16]
    return {"id": f"mixed-{digest}", "group_ids": identifiers,
            "tokens": tuple(words)}


def sample_token_mapping(size, *, seed=None, rng=None, reserved=None,
                         group_ids=None, group_count=None, number_range=None,
                         excluded_tokens=None):
    """Map integer IDs to readable tokens from two to four seed groups.

    The returned list is in ID order, with the mixture shuffled independently
    of token categories. Any environment can use it as a task-local decoder.
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    reserved = {int(index): str(word) for index, word in (reserved or {}).items()}
    excluded = set(map(str, excluded_tokens or ()))
    if size < 1 or any(index < 0 or index >= size for index in reserved):
        raise ValueError("reserved token ID is outside the vocabulary")
    if len(set(reserved.values())) != len(reserved):
        raise ValueError("reserved display tokens must be unique")
    if group_count is not None and not 2 <= group_count <= 4:
        raise ValueError("group_count must be between two and four")
    if group_ids is not None and not 2 <= len(group_ids) <= 4:
        raise ValueError("choose two to four seed groups")
    if group_ids is not None and group_count is not None and len(group_ids) != group_count:
        raise ValueError("group_count must match group_ids")
    candidates = seed_group_ids()
    needed = size - len(reserved)
    for _ in range(100):
        count = group_count or int(rng.integers(2, 5))
        selected = (tuple(group_ids) if group_ids is not None else
                    tuple(rng.choice(candidates, size=count, replace=False)))
        composition = compose_token_groups(
            selected, seed=int(rng.integers(0, 2**32)),
            number_range=number_range)
        words = [word for word in composition["tokens"]
                 if word not in reserved.values() and word not in excluded]
        if len(words) >= needed:
            result = [None] * size
            for index, word in reserved.items():
                result[index] = word
            selected_words = iter(words[:needed])
            result = [word if word is not None else next(selected_words)
                      for word in result]
            return {"surface_tokens": result,
                    "token_group_id": composition["id"],
                    "token_group_ids": list(composition["group_ids"])}
        if group_ids is not None:
            break
    raise ValueError("selected token groups cannot supply enough unique tokens")
