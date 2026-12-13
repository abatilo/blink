import json
import re
import sys
import time
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager, suppress
from itertools import chain

import httpx
from cwsandbox import (
    AuthHeaders,
    AuthStrategy,
    Process,
    ResourceOptions,
    Sandbox,
    SandboxExecutionError,
    SandboxNotFoundError,
    SandboxStatus,
)
from openai import OpenAI

API = "https://api.cwsandbox.com"
REGISTRY = "ghcr.io/abatilo/blink"
TERMINAL = {SandboxStatus.COMPLETED, SandboxStatus.FAILED, SandboxStatus.TERMINATED}


def remaining(deadline: float) -> float:
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("trial timed out")
    return seconds


def terminate(sandbox: Sandbox) -> None:
    if sandbox.sandbox_id is None:
        return
    try:
        if sandbox.get_status() not in TERMINAL:
            sandbox.stop(
                graceful_shutdown_seconds=1,
                missing_ok=True,
                wait_for_ready=False,
            ).result(timeout=40)
        deadline = time.monotonic() + 70
        while sandbox.get_status() not in TERMINAL:
            time.sleep(min(1, remaining(deadline)))
        status = sandbox.status.value
    except SandboxNotFoundError:
        status = "not_found"
    print(f"closed {sandbox.sandbox_id} {status}", file=sys.stderr, flush=True)


@contextmanager
def launch(
    digest: str,
    options: Sequence[str] = (),
    *,
    auth: AuthStrategy | AuthHeaders = AuthStrategy.COREWEAVE_API_KEY,
    timeout: int = 180,
) -> Iterator[tuple[Sandbox, float]]:
    if re.fullmatch(r"sha256:[a-f0-9]{64}", digest) is None:
        raise ValueError("specify the sha256 digest of the CI image")
    if not 1 <= timeout <= 7200:
        raise ValueError("expected a timeout from 1 to 7200 seconds")
    resources = {"cpu": "8", "memory": "20Gi"}
    sandbox = Sandbox(
        command="/blink",
        args=["serve", *options],
        container_image=f"{REGISTRY}@{digest}",
        base_url=API,
        auth=auth,
        resources=ResourceOptions(
            requests=resources,
            limits=resources,
            gpu={"count": 1, "type": "rtxp6000-8x"},
        ),
        tags=["blink", digest[7:19]],
        max_lifetime_seconds=max(900, timeout + 120),
        request_timeout_seconds=min(140, timeout),
    )
    try:
        start = time.monotonic()
        deadline = start + timeout
        sandbox.start().result(timeout=remaining(deadline))
        print(f"created {sandbox.sandbox_id}", file=sys.stderr, flush=True)
        sandbox.wait(timeout=remaining(deadline))
        if sandbox.status != SandboxStatus.RUNNING:
            raise RuntimeError(f"sandbox entered {sandbox.status.value}")
        yield sandbox, start
    finally:
        terminate(sandbox)


def cancel(process: Process) -> None:
    if process.poll() is not None:
        return
    try:
        if process.stdin is None:
            raise RuntimeError("missing relay input")
        with suppress(SandboxExecutionError):
            process.stdin.writeline("cancel").result(timeout=3)
        result = process.result(timeout=5)
        if result.returncode:
            raise RuntimeError("relay did not acknowledge cancellation")
    finally:
        if process.returncode is None:
            process.cancel()


def events(chunks: Iterable[str]) -> Iterator[bytes]:
    pending = ""
    for chunk in chunks:
        pending = (pending + chunk).replace("\r\n", "\n")
        while "\n\n" in pending:
            event, _, pending = pending.partition("\n\n")
            if event.startswith(":"):
                continue
            label, separator, data = event.partition(":")
            if label != "data" or not separator:
                raise ValueError("invalid Blink event")
            payload = data.lstrip(" ")
            if payload == "[DONE]":
                return
            if not payload.startswith("{"):
                raise ValueError("invalid Blink payload")
            yield (event + "\n\n").encode()
    raise RuntimeError("stream closed before [DONE]")


class RelayStream(httpx.SyncByteStream):
    def __init__(
        self, process: Process, initial: str, deadline: float, status: int
    ) -> None:
        self.process = process
        self.initial = initial
        self.deadline = deadline
        self.status = status

    def chunks(self) -> Iterator[str]:
        for part in chain((self.initial,), self.process.stdout):
            remaining(self.deadline)
            if part:
                yield part

    def __iter__(self) -> Iterator[bytes]:
        if self.status == 200:
            yield from events(self.chunks())
        else:
            for part in self.chunks():
                yield part.encode()
        result = self.process.result(timeout=remaining(self.deadline))
        if result.returncode != 0:
            raise RuntimeError(f"relay exited with {result.returncode}")
        if self.status == 200:
            yield b"data: [DONE]\n\n"

    def close(self) -> None:
        cancel(self.process)


class Relay(httpx.BaseTransport):
    def __init__(self, sandbox: Sandbox, deadline: float) -> None:
        self.sandbox = sandbox
        self.deadline = deadline

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if request.method != "POST" or request.url.path != "/v1/chat/completions":
            raise ValueError("only streaming chat completions are supported")
        body = (
            json.dumps(
                json.loads(request.content), ensure_ascii=False, separators=(",", ":")
            ).encode()
            + b"\n"
        )
        process = self.sandbox.exec(
            ["/blink", "relay", "--wait"],
            timeout_seconds=remaining(self.deadline),
            stdin=True,
        )
        try:
            if process.stdin is None:
                raise RuntimeError("relay has no input stream")
            size = 64 * 1024
            for offset in range(0, len(body), size):
                process.stdin.write(body[offset : offset + size]).result(
                    timeout=remaining(self.deadline)
                )
            header = ""
            for part in process.stdout:
                header += part
                code, newline, rest = header.partition("\n")
                if len(code) > 3:
                    raise ValueError("invalid relay status")
                if newline:
                    status = int(code)
                    kind = "text/event-stream" if status == 200 else "application/json"
                    return httpx.Response(
                        status,
                        headers={"content-type": kind},
                        stream=RelayStream(process, rest, self.deadline, status),
                    )
            raise RuntimeError("relay closed before HTTP status")
        except BaseException:
            cancel(process)
            raise


def connect(sandbox: Sandbox, deadline: float) -> OpenAI:
    return OpenAI(
        base_url="http://blink.invalid/v1",
        api_key="local",
        max_retries=0,
        http_client=httpx.Client(
            transport=Relay(sandbox, deadline),
            trust_env=False,
        ),
    )
