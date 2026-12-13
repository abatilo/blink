import re
import secrets
from pathlib import Path

import wasmtime
from fixtures import verified

INTERPRETER = "e5dc5a398b07b54ea8fdb503bf68fb583d533f10ec3f930963e02b9505f7a763"


def source(answer: str) -> str:
    if "```" not in answer:
        return answer
    blocks = re.findall(
        r"```(?:python3?|py)?[ \t]*\r?\n(.*?)\r?\n```",
        answer,
        re.IGNORECASE | re.DOTALL,
    )
    return blocks[0] if len(blocks) == 1 else ""


def deny_wait(*args: int) -> int:
    raise wasmtime.Trap("blocking waits are disabled")


class Grader:
    def __init__(self, directory: Path) -> None:
        options = wasmtime.Config()
        options.consume_fuel = True
        self.engine = wasmtime.Engine(options)
        self.linker = wasmtime.Linker(self.engine)
        self.linker.define_wasi()
        binary = verified(directory / "python-3.12.0.wasm", INTERPRETER)
        self.module = wasmtime.Module(self.engine, binary)
        self.linker.allow_shadowing = True
        for function in self.module.imports:
            if function.name == "poll_oneoff":
                self.linker.define_func(
                    function.module, function.name, function.type, deny_wait
                )

    def passed(self, problem: dict, answer: str) -> bool:
        marker = secrets.token_hex(16)
        program = (
            "answer = {}\n"
            f"exec({problem['prompt']!r}, answer)\n"
            f"del answer[{problem['entry_point']!r}]\n"
            f"exec({source(answer)!r}, answer)\n"
            f"exec({problem['test']!r}, answer)\n"
            f'answer["check"](answer[{problem["entry_point"]!r}])\n'
            f"print({marker!r}, flush=True)\n"
        )
        output = bytearray()

        def capture(data: bytes) -> int:
            output.extend(data[: max(0, 1024 - len(output))])
            return len(data)

        runtime = wasmtime.WasiConfig()
        runtime.argv = ["python", "-I", "-B", "-S", "-c", program]
        runtime.stdout_custom = capture
        with wasmtime.Store(self.engine) as store:
            store.set_limits(memory_size=160 << 20, instances=1)
            store.set_fuel(12_000_000_000)
            store.set_wasi(runtime)
            instance = self.linker.instantiate(store, self.module)
            try:
                instance.exports(store)["_start"](store)
            except wasmtime.ExitTrap as error:
                if error.code:
                    return False
            except wasmtime.Trap:
                return False
        return output.strip() == marker.encode()
