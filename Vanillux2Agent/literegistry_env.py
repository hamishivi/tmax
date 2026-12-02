import asyncio
import base64
import io
import json
import os
from pathlib import Path
import shlex
import tarfile
import uuid

from harbor.environments.base import BaseEnvironment, ExecResult
from literegistry_podman_client import PodmanClient, PodmanGatewayError

q = shlex.quote
CHUNK = 12 * 1024


class CommandResult(ExecResult):
    timed_out: bool = False


class LiteRegistryEnvironment(BaseEnvironment):
    preserves_command_timeout = True

    @staticmethod
    def type():
        return "shared-podman"

    def _validate_definition(self):
        manifest = Path(os.environ["TBLITE_TASK_MANIFEST"])
        task = json.loads(manifest.read_text())[self.environment_name]
        self.image = task["image"]
        self.workdir = self.task_env_config.workdir or task["workdir"]

    async def start(self, force_build):
        self.client = PodmanClient(os.environ["PODMAN_GATEWAY"], workdir="/")
        try:
            self.session = await self.client.handshake(
                image=self.image, client_id=self.session_id
            )
            self.logger.info(
                "Podman worker %s, image %s", self.session.instance_id, self.image
            )
            await self._prepare_log_dirs()
        except BaseException:
            await self.stop(delete=True)
            raise

    async def _prepare_log_dirs(self):
        for attempt in range(3):
            try:
                result = await self.session.execute(
                    "mkdir -p /logs/agent /logs/verifier /logs/artifacts",
                    timeout=45,
                )
                if result.timed_out:
                    raise PodmanGatewayError(
                        "Timed out creating log directories", status_code=408
                    )
                result.check_returncode()
                return
            except PodmanGatewayError as exc:
                if attempt == 2 or exc.status_code not in (408, 502, 503, 504):
                    raise
                await asyncio.sleep(2**attempt)

    async def stop(self, delete):
        if hasattr(self, "client"):
            try:
                if hasattr(self, "session"):
                    await self.session.close()
            finally:
                await self.client.aclose()

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        args = [
            "env",
            *(f"{k}={v}" for k, v in (self._merge_env(env) or {}).items()),
            "bash",
            "-c",
            command,
        ]
        user = self._resolve_user(user)
        if user not in (None, "root", 0, "0"):
            args = ["runuser", "-u", str(user), "--", *args]
        timeout = timeout_sec or 1200
        shell = shlex.join(args)
        if timeout <= 300 and len(command.encode()) <= 1024 * 1024:
            # Read the script from the request body, leaving stdin empty for
            # commands inside it, as in the local Harbor environment.
            script_runner = """f=$(mktemp) || exit 1; trap 'rm -f -- "$f"' EXIT; cat > "$f" && bash "$f" </dev/null"""
            marker = "HARBOR_EXIT_" + uuid.uuid4().hex + "="
            script_runner += f'; rc=$?; case "$rc" in 124|137) printf "{marker}%s" "$rc" >&2; exit 0;; esac; exit "$rc"'
            launcher = shlex.join(args[:-2] + ["-c", script_runner])
            try:
                result = await self.session.execute(
                    launcher,
                    stdin=command,
                    workdir=cwd or self.workdir,
                    timeout=timeout,
                )
            except PodmanGatewayError as exc:
                if exc.status_code != 408:
                    raise
                return CommandResult(
                    stdout="",
                    stderr=f"Command timed out after {timeout}s.",
                    return_code=124,
                    timed_out=True,
                )
            stderr, sep, code = result.stderr.rpartition(marker)
            if sep and code in {"124", "137"} and result.exit_code == 0:
                return CommandResult(
                    stdout=result.stdout, stderr=stderr, return_code=int(code)
                )
            return CommandResult(
                stdout=result.stdout,
                stderr=result.stderr,
                return_code=124 if result.timed_out else result.exit_code,
                timed_out=result.timed_out,
            )
        if len(shell.encode()) <= 15000:
            return await self._execute_shell(shell, cwd, timeout)
        script = "/tmp/harbor-script-" + uuid.uuid4().hex
        try:
            await self._upload(command.encode(), script)
            return await self._execute_shell(
                shlex.join(args[:-2] + [script]), cwd, timeout
            )
        finally:
            await self.session.execute(f"rm -f -- {script}")

    async def _execute_shell(self, shell, cwd, timeout):
        if timeout <= 300:
            try:
                result = await self.session.execute(
                    shell, workdir=cwd or self.workdir, timeout=timeout
                )
            except PodmanGatewayError as exc:
                if exc.status_code != 408:
                    raise
                return CommandResult(
                    stdout="",
                    stderr=f"Command timed out after {timeout}s.",
                    return_code=124,
                    timed_out=True,
                )
            return CommandResult(
                stdout=result.stdout,
                stderr=result.stderr,
                return_code=124 if result.timed_out else result.exit_code,
                timed_out=result.timed_out,
            )
        # The shared service caps a synchronous request at 300 seconds.
        path = "/tmp/harbor-command-" + uuid.uuid4().hex
        # A natural exit 124 is distinct from reaching the deadline.
        wrapped = f"{shell}; rc=$?; echo $rc > {path}/completed; exit $rc"
        launch = (
            f"mkdir -m 700 {path} && (timeout {int(timeout)} bash -c {q(wrapped)}; "
            f"echo $? > {path}/rc.tmp; mv {path}/rc.tmp {path}/rc) "
            f"</dev/null >{path}/stdout 2>{path}/stderr &"
        )
        await self.session.execute(launch, workdir=cwd or self.workdir, check=True)
        try:
            async with asyncio.timeout(timeout + 30):
                while True:
                    status = await self.session.execute(f"cat {path}/rc")
                    if status.exit_code == 0:
                        break
                    await asyncio.sleep(1)
            stdout = await self.session.execute(f"cat {path}/stdout", check=True)
            stderr = await self.session.execute(f"cat {path}/stderr", check=True)
            code = int(status.stdout)
            completed = (
                await self.session.execute(f"test -f {path}/completed")
                if code == 124
                else None
            )
            return CommandResult(
                stdout=stdout.stdout,
                stderr=stderr.stdout,
                return_code=code,
                timed_out=completed is not None and completed.exit_code != 0,
            )
        finally:
            await self.session.execute(f"rm -rf -- {path}")

    async def _upload(self, data, target):
        await self.session.execute(
            f"mkdir -p -- {q(str(Path(target).parent))} && : > {q(target)}", check=True
        )
        for start in range(0, len(data), 192 * 1024):
            chunk = base64.b64encode(data[start : start + 192 * 1024]).decode()
            await self.session.execute(
                f"base64 -d >> {q(target)}", stdin=chunk, check=True
            )

    async def upload_file(self, source_path, target_path):
        await self._upload(Path(source_path).read_bytes(), target_path)

    async def upload_dir(self, source_dir, target_dir):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as archive:
            archive.add(source_dir, arcname=".")
        tmp = "/tmp/harbor-upload-" + uuid.uuid4().hex
        try:
            await self._upload(buf.getvalue(), tmp)
            await self.session.execute(
                f"mkdir -p {q(target_dir)} && tar -xzf {tmp} -C {q(target_dir)}",
                check=True,
            )
        finally:
            await self.session.execute(f"rm -f {tmp}")

    async def download_file(self, source_path, target_path):
        size = int(
            (
                await self.session.execute(
                    f"stat -c %s -- {q(source_path)}", check=True
                )
            ).stdout
        )
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as out:
            for start in range(0, size, CHUNK):
                r = await self.session.execute(
                    f"dd if={q(source_path)} bs={CHUNK} skip={start // CHUNK} count=1 status=none | base64 -w0",
                    check=True,
                )
                data = base64.b64decode(r.stdout, validate=True)
                if len(data) != min(CHUNK, size - start):
                    raise IOError("Incomplete remote file transfer")
                out.write(data)

    async def download_dir(self, source_dir, target_dir):
        from tempfile import TemporaryDirectory

        tmp = "/tmp/harbor-download-" + uuid.uuid4().hex
        try:
            await self.session.execute(
                f"tar -czf {tmp} -C {q(source_dir)} .", check=True
            )
            with TemporaryDirectory() as local:
                path = Path(local) / "transfer.tgz"
                await self.download_file(tmp, path)
                Path(target_dir).mkdir(parents=True, exist_ok=True)
                with tarfile.open(path) as archive:
                    archive.extractall(target_dir, filter="data")
        finally:
            await self.session.execute(f"rm -f {tmp}")
