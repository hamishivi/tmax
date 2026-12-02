"""Vanillux2Agent - direct LiteLLM agent using the vanillux prompt harness.

This is the Harbor-agent version of ``rl_data.generator.vanillux_solver``:
it uses the same mini-SWE-agent-derived prompts, bash tool schema, submit
marker, format-error recovery, and output truncation, but executes commands
through Harbor's active environment and calls the model directly with LiteLLM.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import shlex
import time
import uuid
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import litellm
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from rl_data.generator.sample_solutions import SUBMIT_MARKER, TOOL_SCHEMAS, _extract_tool_call
from rl_data.generator.vanillux_solver import (
    _SYSTEM_TEMPLATE,
    _format_error_message,
    _render_instance,
    _truncate_observation,
)

os.environ.setdefault("OPENAI_API_KEY", "dummy")

logger = logging.getLogger(__name__)

ABORT_EXCEPTIONS = (
    litellm.exceptions.AuthenticationError,
    litellm.exceptions.NotFoundError,
    litellm.exceptions.ContextWindowExceededError,
    litellm.exceptions.UnsupportedParamsError,
    litellm.exceptions.PermissionDeniedError,
)

MAX_RETRIES = 5
RETRY_BASE_DELAY = 2.0
LLM_TIMEOUT_SECONDS = 5 * 60 * 60
LLM_OUTER_TIMEOUT_BUFFER_SECONDS = 30
_STATE_DIR = "/tmp/.vanillux2"
_COMPOSE_PROVIDER_RE = re.compile(
    r"\x1b\[4m>>>> Executing external compose provider "
    r'"[^"]*docker-compose"\. Please see podman-compose\(1\) for how to disable '
    r"this message\. <<<<\n\n\x1b\[0m"
)
_DOCKER_EXEC_ERROR_RE = re.compile(
    r"(?ms)^Error: executing [^\n]*(?:docker-compose|docker compose)"
    r".*?: exit status \d+\s*$"
)


@dataclass
class _CommandResult:
    stdout: str | None
    stderr: str | None
    return_code: int
    timed_out: bool = False


class Vanillux2Agent(BaseAgent):
    """Bash-tool Harbor agent with vanillux prompts and direct API calls."""

    @staticmethod
    def name() -> str:
        return "vanillux2-agent"

    def version(self) -> str:
        return "0.2.3"

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        max_steps: int = 64,
        temperature: float = 0.7,
        top_p: float | None = 0.95,
        top_k: int | None = None,
        max_tokens: int = 16384,
        cost_limit: float = 0.0,
        api_base: str | None = None,
        command_timeout: int = 120,
        persistent_bash: bool = True,
        gateway_affinity: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self.max_steps = max_steps
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.max_tokens = max_tokens
        self.cost_limit = cost_limit
        self.api_base = api_base
        self.chat_session_id = f"tblite-{uuid.uuid4().hex}" if gateway_affinity else None
        self.command_timeout = command_timeout
        self.persistent_bash = persistent_bash
        self.cost: float = 0.0

    async def setup(self, environment: BaseEnvironment) -> None:
        if not self.persistent_bash:
            return
        result = await environment.exec(
            command=(
                f"mkdir -p {_STATE_DIR} && pwd > {_STATE_DIR}/cwd && (unset FAKEROOTKEY; export -p) > {_STATE_DIR}/env"
            ),
            timeout_sec=10,
        )
        if result.return_code != 0:
            raise RuntimeError(
                "Failed to initialize Vanillux runtime state "
                f"(exit={result.return_code}): {result.stderr or result.stdout}"
            )

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        model = self.model_name or "anthropic/claude-haiku-4-5"
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _SYSTEM_TEMPLATE},
            {"role": "user", "content": _render_instance(instruction.strip())},
        ]

        timing_log: list[dict[str, Any]] = []
        usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "reasoning_tokens": 0}

        try:
            for step in range(self.max_steps):
                logger.info("Step %s/%s", step + 1, self.max_steps)

                if self.cost_limit > 0 and self.cost >= self.cost_limit:
                    logger.warning("Cost limit reached: $%.2f >= $%.2f", self.cost, self.cost_limit)
                    break

                t0 = time.monotonic()
                try:
                    response = await self._query_with_retry(model, messages)
                except litellm.exceptions.ContextWindowExceededError:
                    logger.warning("Context window exceeded; stopping current run")
                    break
                llm_time = time.monotonic() - t0

                self._accumulate_usage(response, usage_totals)
                with contextlib.suppress(Exception):
                    self.cost += litellm.completion_cost(response, model=model)

                msg = response.choices[0].message.model_dump()
                try:
                    action = _extract_tool_call(msg)
                except (AttributeError, TypeError):
                    action = {"type": "no_tool_call"}
                if action["type"] == "no_tool_call":
                    msg.pop("tool_calls", None)
                    msg["content"] = msg.get("content") or ""
                    messages.append(msg)
                    self._append_format_error(messages)
                    timing_log.append({"step": step + 1, "llm_s": round(llm_time, 1), "format_error": True})
                    continue

                # Retain only the call that will receive a tool response.
                msg["tool_calls"] = msg["tool_calls"][:1]
                messages.append(msg)
                command = action.get("command") or ""
                tool_call_id = action.get("tool_call_id") or ""
                if not command:
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": _format_error_message("'command' parameter is required."),
                    })
                    timing_log.append({"step": step + 1, "llm_s": round(llm_time, 1), "format_error": True})
                    continue

                t1 = time.monotonic()
                result = await self._execute_bash(command, environment)
                exec_time = time.monotonic() - t1

                tool_content = self._format_tool_result(result)
                messages.append({"role": "tool", "tool_call_id": tool_call_id, "content": tool_content})

                timing_log.append(
                    {
                        "step": step + 1,
                        "llm_s": round(llm_time, 1),
                        "bash_s": round(exec_time, 1),
                        "return_code": result.return_code,
                        "timed_out": result.timed_out,
                        "cmd": command[:200],
                    }
                )

                if result.timed_out:
                    # A command deadline ends this action, not the evaluation.
                    # Preserve partial output so the model can recover on its
                    # next turn; Harbor still enforces the overall task budget.
                    continue
                if action["type"] == "done" or SUBMIT_MARKER in tool_content:
                    break
        finally:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            (self.logs_dir / "trajectory.json").write_text(json.dumps(messages, indent=2, default=str) + "\n")
            (self.logs_dir / "timing.json").write_text(json.dumps(timing_log, indent=2) + "\n")
            (self.logs_dir / "usage.json").write_text(
                json.dumps({**usage_totals, "cost_usd": self.cost, "max_steps": self.max_steps}, indent=2) + "\n"
            )
            context.cost_usd = self.cost
            context.n_input_tokens = usage_totals["prompt_tokens"]
            context.n_output_tokens = usage_totals["completion_tokens"]

    async def _query_with_retry(self, model: str, messages: list[dict[str, Any]]) -> Any:
        api_base = self.api_base or os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_BASE")
        tool_schemas = deepcopy(TOOL_SCHEMAS)
        if self.persistent_bash:
            tool_schemas[0]["function"]["description"] = (
                "Execute a bash command in a persistent shell. "
                "Working directory and environment variables are preserved between calls."
            )
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                llm_timeout = LLM_TIMEOUT_SECONDS
                completion_kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "tools": tool_schemas,
                    "max_tokens": self.max_tokens,
                    "api_base": api_base,
                    "timeout": llm_timeout,
                    "request_timeout": llm_timeout,
                    "num_retries": 0,
                }
                if self.chat_session_id:
                    completion_kwargs["extra_headers"] = {"X-Session-ID": self.chat_session_id}
                if self.temperature is not None:
                    completion_kwargs["temperature"] = self.temperature
                if self.top_p is not None and not (model.startswith("anthropic/") and self.temperature is not None):
                    completion_kwargs["top_p"] = self.top_p
                if self.top_k is not None:
                    completion_kwargs.setdefault("extra_body", {})["top_k"] = self.top_k
                return await asyncio.wait_for(
                    litellm.acompletion(**completion_kwargs),
                    timeout=llm_timeout + LLM_OUTER_TIMEOUT_BUFFER_SECONDS,
                )
            except ABORT_EXCEPTIONS:
                raise
            except Exception as exc:
                if attempt == MAX_RETRIES:
                    logger.error("Max retries reached: %s: %s", type(exc).__name__, exc)
                    raise
                delay = RETRY_BASE_DELAY * (2 ** (attempt - 1))
                logger.warning(
                    "Retry %s/%s after %s: %s (waiting %.0fs)", attempt, MAX_RETRIES, type(exc).__name__, exc, delay
                )
                await asyncio.sleep(delay)

    @staticmethod
    def _accumulate_usage(response: Any, usage_totals: dict[str, int]) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        for key in usage_totals:
            usage_totals[key] += getattr(usage, key, 0) or 0

    @staticmethod
    def _append_format_error(messages: list[dict[str, Any]]) -> None:
        # Invalid tool calls have been removed from the assistant message.
        content = _format_error_message("Your last response did not include a valid `bash` tool call.")
        messages.append({"role": "user", "content": content})

    def _wrap_command(self, command: str) -> str:
        if not self.persistent_bash:
            return command
        # Apptainer supplies a fresh fakeroot connection for each exec. Persist
        # user exports, but never restore a previous exec's connection key.
        return (
            f'cd "$(cat {_STATE_DIR}/cwd)" 2>/dev/null || true\n'
            f". {_STATE_DIR}/env 2>/dev/null || true\n"
            f"{command}\n"
            "_vanillux2_ec=$?\n"
            f"pwd > {_STATE_DIR}/cwd\n"
            f"(unset FAKEROOTKEY; export -p) > {_STATE_DIR}/env\n"
            "exit $_vanillux2_ec"
        )

    async def _execute_bash(self, command: str, environment: BaseEnvironment) -> _CommandResult:
        if getattr(environment, "preserves_command_timeout", False):
            result = await environment.exec(command=self._wrap_command(command), timeout_sec=self.command_timeout)
            timed_out = getattr(result, "timed_out", None)
            if type(timed_out) is not bool:
                raise RuntimeError("Backend promised explicit command deadlines but omitted timed_out")
            return _CommandResult(result.stdout, result.stderr, result.return_code, timed_out)
        # Harbor's base ExecResult has no timeout field. Match the
        # trainer's completion marker fallback, including explicit `exit 124`:
        # the outer shell observes normal exits even when the command exits
        # before the persistent-state epilogue. Backend cancellation must stop
        # the whole command group before returning, as Sandfleet guarantees.
        status_path = shlex.quote(f"/tmp/.vanillux2_exit.{uuid.uuid4().hex}")
        wrapped = (
            f"bash -c {shlex.quote(self._wrap_command(command))}\n"
            "_vanillux2_status=$?\n"
            'if [ "$_vanillux2_status" -eq 124 ]; then\n'
            f"  printf '124\\n' > {status_path}\n"
            "fi\n"
            'exit "$_vanillux2_status"'
        )
        result = await environment.exec(command=wrapped, timeout_sec=self.command_timeout)
        stderr = result.stderr
        timed_out = False
        if result.return_code == 124:
            completion = await environment.exec(
                command=f"if [ -f {status_path} ]; then cat {status_path}; rm -f {status_path}; fi", timeout_sec=10
            )
            if completion.return_code != 0:
                raise RuntimeError(
                    f"Could not inspect command completion status (probe exit_code={completion.return_code})."
                )
            timed_out = (completion.stdout or "").strip() != "124"
            if not timed_out and stderr:
                stderr = stderr.removeprefix(f"Command timed out after {self.command_timeout}s.\n")
        return _CommandResult(result.stdout, stderr, result.return_code, timed_out)

    @staticmethod
    def _format_tool_result(result: Any) -> str:
        output = result.stdout or ""
        if result.stderr:
            output += f"\n{result.stderr}" if output else result.stderr
        output = _COMPOSE_PROVIDER_RE.sub("", output)
        output = _DOCKER_EXEC_ERROR_RE.sub("", output).rstrip()
        truncated = _truncate_observation(output) if output else "(no output)"
        return f"{truncated}\n\n(exit_code={result.return_code})"
