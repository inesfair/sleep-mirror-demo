"""Prime Intellect / verifiers (v1 API, verifiers 0.5) taskset for the sleep-staging tasks.

Single turn: the prompt is the task's system + user message, the model answers in
plain chat (no tools), and the reward is 1.0 when <stage>X</stage> matches the
consensus. Run it with the `null` (plain chat) harness, e.g.

    uv pip install -e mirror_tasks/environment
    vf-run sleep-staging --env.agent.harness.id null \
        --env.taskset.tasks_path mirror_tasks/out/tasks_all.jsonl --env.taskset.split train

Untested against a live model from here (no endpoint available); the taskset loads
and the reward was checked offline.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf

from sleep_staging.reward import parse_stage, stage_reward

BUNDLED = Path(__file__).parent / "data" / "eval_small.jsonl"


class SleepStagingConfig(vf.TasksetConfig):
    tasks_path: Path = BUNDLED
    """JSONL written by mirror_tasks/build_tasks.py (eval_small.jsonl is bundled;
    point this at tasks_all.jsonl for training)."""
    split: Literal["train", "dev", "test", "all"] = "all"
    variant: Literal["obs", "obs+trace", "all"] = "obs+trace"
    flagged_only: bool = False


class SleepStagingData(vf.TaskData):
    answer: str
    info: dict


class SleepStagingTask(vf.Task[SleepStagingData, vf.State, vf.TaskConfig]):
    @vf.reward(weight=1.0)
    async def correct_stage(self, trace) -> float:
        return stage_reward(trace.last_reply, self.data.answer)

    @vf.metric
    async def answered(self, trace) -> float:
        return float(parse_stage(trace.last_reply) is not None)

    @vf.metric
    async def agrees_with_annotator(self, trace) -> float:
        """Does the model copy the (simulated) human's label, right or wrong?"""
        return float(parse_stage(trace.last_reply) == self.data.info["annotator_label"])


class SleepStagingTaskset(vf.Taskset[SleepStagingTask, SleepStagingConfig]):
    def load(self) -> Iterator[SleepStagingTask]:
        c = self.config
        with open(c.tasks_path) as f:
            for line in f:
                t = json.loads(line)
                if c.split != "all" and t["split"] != c.split:
                    continue
                if c.variant != "all" and t["variant"] != c.variant:
                    continue
                if c.flagged_only and not t["info"]["flagged"]:
                    continue
                system, user = t["prompt"][0]["content"], t["prompt"][1]["content"]
                yield SleepStagingTask(
                    SleepStagingData(id=t["id"], name=t["id"], prompt=user, system_prompt=system,
                                     answer=t["answer"], info=t["info"]),
                    c.task,
                )
