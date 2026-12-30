#!/usr/bin/env python3
"""Run an off-the-shelf LLM on the tasks through any OpenAI-compatible chat API
(OpenAI, OpenRouter, Prime Intellect inference, a local vLLM or Ollama server ...).

    export OPENAI_API_KEY=...                      # key for that provider
    export OPENAI_BASE_URL=https://openrouter.ai/api/v1   # optional, default api.openai.com
    python3 mirror_tasks/run_llm.py --model qwen/qwen3-8b
    python3 mirror_tasks/baselines.py --preds mirror_tasks/out/preds_qwen_qwen3-8b.jsonl

By default it runs mirror_tasks/out/eval_small.jsonl (149 questions from the test
nights: 89 hard, 60 easy). Finished tasks are skipped on a rerun, so it can be stopped and resumed.
`--mock` answers with YASA's stage instead of calling a model (checks the plumbing).
Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reward import gave_reasons, stage_reward  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def chat(base_url, key, model, messages, temperature, max_tokens):
    body = json.dumps({"model": model, "messages": messages,
                       "temperature": temperature, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions", data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.load(r)["choices"][0]["message"]["content"] or ""
        except Exception as e:  # rate limits, timeouts
            if attempt == 4:
                raise
            time.sleep(2 ** attempt * 3)
            last = e  # noqa: F841


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", default=os.path.join(OUT, "eval_small.jsonl"))
    ap.add_argument("--set", choices=["hard", "easy", "both"], default="both")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    key = os.environ.get("OPENAI_API_KEY", "")
    if not args.mock and not key:
        sys.exit("Set OPENAI_API_KEY (and OPENAI_BASE_URL for a non-OpenAI provider), or use --mock.")

    tasks = [json.loads(l) for l in open(args.tasks)]
    if args.set != "both":
        tasks = [t for t in tasks if t["set"] == args.set]
    tasks = tasks[: args.limit]
    out_path = os.path.join(OUT, f"preds_{re.sub(r'[^A-Za-z0-9._-]+', '_', 'mock' if args.mock else args.model)}.jsonl")
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["id"] for l in open(out_path)}
    todo = [t for t in tasks if t["id"] not in done]
    print(f"{len(todo)} to run, {len(done)} already in {out_path}")

    def run(t):
        if args.mock:
            completion = f"- YASA says so (mock answer).\n<stage>{t['info']['yasa_stage']}</stage>"
        else:
            completion = chat(base_url, key, args.model, t["prompt"], args.temperature, args.max_tokens)
        return {"id": t["id"], "set": t["set"], "answer": t["answer"], "completion": completion,
                "reward": stage_reward(completion, t["answer"]), "gave_reasons": gave_reasons(completion)}

    n, total = 0, 0.0
    with open(out_path, "a") as f, ThreadPoolExecutor(args.workers) as pool:
        for fut in as_completed([pool.submit(run, t) for t in todo]):
            r = fut.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            n += 1
            total += r["reward"]
            if n % 25 == 0:
                print(f"{n}/{len(todo)}  running accuracy {total / n:.2f}")
    print(f"done -> {out_path}")


if __name__ == "__main__":
    main()
