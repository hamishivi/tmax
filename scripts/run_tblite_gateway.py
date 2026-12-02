"""Run disjoint Harbor shards as local processes against one LiteRegistry gateway."""

import argparse
import asyncio
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import time

from compute_stats import compute_metrics


def read_scores(job):
    scores = defaultdict(list)
    ungraded = []
    for config in sorted(job.glob("*/config.json")):
        result = config.with_name("result.json")
        record = json.loads(result.read_text()) if result.exists() else {}
        reward = ((record.get("verifier_result") or {}).get("rewards") or {}).get(
            "reward"
        )
        if isinstance(reward, (float, int)) and math.isfinite(reward):
            scores[record["task_name"]].append(reward)
        else:
            ungraded.append(config.parent)
    return scores, ungraded


async def run_harbor(args, env):
    process = await asyncio.create_subprocess_exec("harbor", *args, env=env)
    try:
        code = await process.wait()
    except asyncio.CancelledError:
        if process.returncode is None:
            process.terminate()
        await process.wait()
        raise
    if code:
        raise RuntimeError(f"Harbor exited with status {code}: {args}")


async def run_shard(args, index, names, env):
    job = args.output / f"shard-{index}"
    filters = [value for name in names for value in ("--include-task-name", name)]
    await run_harbor(
        [
            "run",
            "--dataset",
            "openthoughts-tblite@2.0",
            "--environment-import-path",
            "Vanillux2Agent.literegistry_env:LiteRegistryEnvironment",
            "--agent-import-path",
            "Vanillux2Agent:Vanillux2Agent",
            "--model",
            f"hosted_vllm/{args.model}",
            "--agent-kwarg",
            "gateway_affinity=true",
            "--agent-kwarg",
            "temperature=0.0",
            "--agent-kwarg",
            "top_p=1.0",
            "--jobs-dir",
            str(args.output),
            "--job-name",
            job.name,
            "--n-concurrent",
            str(args.per_shard),
            "-k",
            str(args.attempts),
            *filters,
        ],
        env,
    )
    for retry in range(args.retries + 1):
        scores, ungraded = read_scores(job)
        if set(scores) - set(names) or any(
            len(v) > args.attempts for v in scores.values()
        ):
            raise RuntimeError(f"Unexpected or duplicate trial results in {job}")
        if not ungraded and all(len(scores[name]) == args.attempts for name in names):
            return scores
        if retry == args.retries:
            raise RuntimeError(f"Incomplete verifier results in {job}")
        archive = args.output / "ungraded" / f"{job.name}-{time.time_ns()}"
        archive.mkdir(parents=True)
        for trial in ungraded:
            trial.rename(archive / trial.name)
        await run_harbor(
            [
                "jobs",
                "resume",
                "--job-path",
                str(job),
                "--filter-error-type",
                "NoAutomaticDeletion",
            ],
            env,
        )


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gateway", required=True, help="LiteRegistry gateway root URL"
    )
    parser.add_argument(
        "--model", required=True, help="Model ID registered at the gateway"
    )
    parser.add_argument("--output", type=Path, required=True, help="New job directory")
    parser.add_argument(
        "--manifest", type=Path, default=Path(__file__).parent / "tblite/tasks.json"
    )
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument(
        "--per-shard", type=int, default=32, help="Concurrent trials per shard"
    )
    parser.add_argument("--attempts", type=int, default=5)
    parser.add_argument(
        "--retries", type=int, default=4, help="Recovery rounds per shard"
    )
    args = parser.parse_args()
    names = sorted(json.loads(args.manifest.read_text()))
    if (
        not names
        or min(args.attempts, args.shards, args.per_shard) < 1
        or args.retries < 0
    ):
        parser.error(
            "Supply a nonempty manifest, positive counts and nonnegative retries"
        )
    gateway = args.gateway.rstrip("/")
    env = dict(
        os.environ,
        PODMAN_GATEWAY=gateway,
        OPENAI_BASE_URL=f"{gateway}/v1",
        TBLITE_TASK_MANIFEST=str(args.manifest.resolve()),
    )
    env.setdefault("OPENAI_API_KEY", "unused")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    count = min(args.shards, len(names))
    async with asyncio.TaskGroup() as group:
        jobs = [
            group.create_task(run_shard(args, i, names[i::count], env))
            for i in range(count)
        ]
    scores = {name: values for job in jobs for name, values in job.result().items()}
    metrics = compute_metrics(str(args.output), scores)
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics["pass_at_k"], indent=2))


if __name__ == "__main__":
    asyncio.run(main())
