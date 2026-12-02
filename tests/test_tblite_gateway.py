"""Local regression tests for the TBLite gateway evaluation path."""

import asyncio
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_tblite_gateway as runner
from Vanillux2Agent import Vanillux2Agent
from Vanillux2Agent.literegistry_env import LiteRegistryEnvironment


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_model_affinity_is_per_trial(self):
        with tempfile.TemporaryDirectory() as tmp:

            def agent(enabled):
                return Vanillux2Agent(
                    logs_dir=Path(tmp),
                    model_name="hosted_vllm/test",
                    gateway_affinity=enabled,
                )

            first = agent(True)
            with patch(
                "Vanillux2Agent.agent.litellm.acompletion", new_callable=AsyncMock
            ) as call:
                for trial in (first, first, agent(True), agent(False)):
                    await trial._query_with_retry("hosted_vllm/test", [])
            calls = [args.kwargs for args in call.await_args_list]
            self.assertEqual(calls[0]["extra_headers"], calls[1]["extra_headers"])
            self.assertNotEqual(calls[0]["extra_headers"], calls[2]["extra_headers"])
            self.assertNotIn("extra_headers", calls[3])

    async def test_long_script_and_natural_exit_124(self):
        class ShellSession:
            async def execute(self, command, stdin=None, **kwargs):
                self.launcher_length = len(command)
                proc = await asyncio.create_subprocess_exec(
                    "bash",
                    "-c",
                    command,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                out, err = await proc.communicate(stdin.encode())
                return SimpleNamespace(
                    stdout=out.decode(),
                    stderr=err.decode(),
                    exit_code=proc.returncode,
                    timed_out=False,
                )

        env = LiteRegistryEnvironment.__new__(LiteRegistryEnvironment)
        env.session = ShellSession()
        env.workdir = "/tmp"
        env.task_env_config = SimpleNamespace(env={}, user=None)
        with (
            patch.object(env, "_resolve_user", return_value=None),
            patch.object(env, "_merge_env", return_value={}),
        ):
            result = await env.exec(
                "echo ok\n#" + "x" * 17000 + "\nexit 124", timeout_sec=20
            )
        self.assertLess(env.session.launcher_length, 16384)
        self.assertEqual(
            (result.stdout, result.return_code, result.timed_out), ("ok\n", 124, False)
        )

    async def test_local_shards_and_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "tasks.json"
            manifest.write_text(json.dumps(dict.fromkeys(["one", "two", "three"], {})))
            output = root / "job"
            batches = {}

            def write_result(job, name, i, graded):
                trial = job / f"{name}-{i}"
                trial.mkdir(parents=True)
                (trial / "config.json").write_text("{}")
                result = {"task_name": name}
                if graded:
                    result["verifier_result"] = {"rewards": {"reward": int(i == 0)}}
                (trial / "result.json").write_text(json.dumps(result))

            async def fake_harbor(args, env):
                self.assertEqual(env["OPENAI_BASE_URL"], "http://gateway/v1")
                if args[0] == "run":
                    job = output / args[args.index("--job-name") + 1]
                    names = [
                        v for k, v in zip(args, args[1:]) if k == "--include-task-name"
                    ]
                    batches[job.name] = names
                    for name in names:
                        for i in range(5):
                            write_result(job, name, i, graded=(name, i) != ("two", 3))
                else:
                    job = Path(args[args.index("--job-path") + 1])
                    self.assertFalse((job / "two-3").exists())
                    write_result(job, "two", 3, True)

            cli = [
                "run",
                "--gateway",
                "http://gateway",
                "--model",
                "model",
                "--manifest",
                str(manifest),
                "--output",
                str(output),
                "--shards",
                "2",
            ]
            with (
                patch.object(sys, "argv", cli),
                patch.object(runner, "run_harbor", fake_harbor),
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    await runner.main()
            self.assertEqual(batches, {"shard-0": ["one", "two"], "shard-1": ["three"]})
            scores = json.loads((output / "metrics.json").read_text())["pass_at_k"]
            self.assertAlmostEqual(scores["1"], 0.2)
            self.assertEqual(scores["5"], 1.0)
            self.assertEqual(len(list((output / "ungraded").glob("*/two-3"))), 1)
