"""Rebuild episode splits from the actual export mapping, not stale counts."""

from __future__ import annotations

from collections.abc import Iterable, Mapping


def remap_episode_splits(
    episodes: Iterable[tuple[Mapping[str, str] | None, int, int]],
) -> dict[str, str]:
    """Preserve source split membership through cropping and reindexing.

    Each tuple contains source splits, original episode index, and exported
    index. LeRobot v2.1 uses one contiguous start:stop range per named split;
    refuse unrepresentable merges instead of leaking validation into training.
    """
    members: dict[str, list[int]] = {}
    for splits, original, exported in episodes:
        if not splits:
            members.setdefault("train", []).append(exported)
            continue
        if not isinstance(splits, Mapping):
            raise ValueError("info.splits 必须是名称到 episode 区间的映射。")
        for name, interval in splits.items():
            if not isinstance(name, str) or not isinstance(interval, str):
                raise ValueError("info.splits 的名称和区间必须是字符串。")
            bounds = interval.split(":")
            if len(bounds) != 2 or any(not value.strip().isdigit() for value in bounds):
                raise ValueError(
                    f"split {name!r} 需要非负的 '起点:终点' episode 区间。"
                )
            start, stop = (int(value) for value in bounds)
            if start > stop:
                raise ValueError(f"split {name!r} 的结束编号不能小于起点。")
            selected = members.setdefault(name, [])
            if start <= original < stop:
                selected.append(exported)
    if not members:
        return {"train": "0:0"}
    result = {}
    for name, selected in members.items():
        indices = sorted(set(selected))
        if not indices:
            result[name] = "0:0"
            continue
        if indices != list(range(indices[0], indices[-1] + 1)):
            raise ValueError(
                f"split {name!r} 在拼接后不连续，无法用 LeRobot v2.1 的单个区间表示；"
                "请分别导出同一 split 的数据，不要将验证集自动并入训练集。"
            )
        result[name] = f"{indices[0]}:{indices[-1] + 1}"
    return result
