"""Prime Intellect / verifiers (v1 API, verifiers 0.5) taskset for the sleep-staging tasks.

Single turn: the prompt is the question's system + user message, the model answers
in plain chat (no tools) with its reasons and <stage>X</stage>, and the reward is 1.0
when the stage matches the consensus (RLVR). Reasons are not scored yet (RAR is
later work); `gave_reasons` only records whether the model wrote any.

The model can be served from anywhere with an OpenAI-compatible API, including a
vLLM server on the lab's own GPUs. Run it with the `null` (plain chat) harness, e.g.

    uv pip install -e mirror_tasks/environment
    vf-run sleep-staging --env.agent.harness.id null \
        --env.taskset.tasks_path mirror_tasks/out/tasks_all.jsonl --env.taskset.split train --env.taskset.set hard

Untested against a live model from here (no endpoint available); the taskset loads
and the reward was checked offline.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf

from sleep_staging.reward import gave_reasons, parse_stage, stage_reward

BUNDLED = Path(__file__).parent / "data" / "eval_small.jsonl"


class SleepStagingConfig(vf.TasksetConfig):
    tasks_path: Path = BUNDLED
    """JSONL written by mirror_tasks/build_tasks.py (eval_small.jsonl is bundled;
    point this at tasks_all.jsonl for training)."""
    split: Literal["train", "dev", "test", "all"] = "all"
    set: Literal["hard", "easy", "all"] = "all"
    """hard = flagged epochs, easy = random unflagged epochs."""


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
    async def gave_reasons(self, trace) -> float:
        return float(gave_reasons(trace.last_reply))


class SleepStagingTaskset(vf.Taskset[SleepStagingTask, SleepStagingConfig]):
    def load(self) -> Iterator[SleepStagingTask]:
        c = self.config
        with open(c.tasks_path) as f:
            for line in f:
                t = json.loads(line)
                if c.split != "all" and t["split"] != c.split:
                    continue
                if c.set != "all" and t["set"] != c.set:
                    continue
                system, user = t["prompt"][0]["content"], t["prompt"][1]["content"]
                yield SleepStagingTask(
                    SleepStagingData(id=t["id"], name=t["id"], prompt=user, system_prompt=system,
                                     answer=t["answer"], info=t["info"]),
                    c.task,
                )
