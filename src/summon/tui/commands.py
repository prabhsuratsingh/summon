"""The ``:`` command line: parse what was typed into an action and its arguments."""

import argparse
import shlex
from dataclasses import dataclass, field

from summon.core.errors import SummonError
from summon.ui.deploy_wizard import DeployOptions

ALIASES = {
    "q": "quit",
    "q!": "quit",
    "exit": "quit",
    "wq": "quit",
    "h": "help",
    "?": "help",
    "d": "deploy",
    "c": "chat",
    "r": "refresh",
    "ls": "refresh",
    "rm": "destroy",
    "kill": "destroy",
}
NAME_COMMANDS = ("chat", "logs", "status", "pause", "resume", "destroy")
SIMPLE = ("quit", "help", "refresh", "history", "credits", "init", "config")


@dataclass
class Command:
    name: str
    target: str | None = None  # deployment name, for NAME_COMMANDS
    deploy: DeployOptions | None = None
    key: str = ""  # set KEY VALUE
    value: str = ""
    args: list[str] = field(default_factory=list)


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise SummonError(f"deploy: {message}", hint="See :help for the options.")


def _deploy_parser() -> _Parser:
    p = _Parser(prog="deploy", add_help=False, exit_on_error=False)
    p.add_argument("repo", nargs="?")
    p.add_argument("-m", "--model")
    p.add_argument("-e", "--engine")
    p.add_argument("--context", type=int)
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--race", type=int)
    p.add_argument("--variant")
    p.add_argument("--max-price", type=float)
    p.add_argument("--gpu", action="append", default=[])
    p.add_argument("--country", action="append", default=[])
    p.add_argument("--interruptible", action="store_true")
    return p


def parse(line: str) -> Command:
    """``deploy Qwen/Qwen2.5-7B-Instruct --context 8192`` -> Command("deploy", deploy=...)."""
    try:
        words = shlex.split(line.strip().lstrip(":"))
    except ValueError as exc:
        raise SummonError(f"Could not read that command: {exc}") from exc
    if not words:
        raise SummonError("Empty command", hint="Type :help for the list.")
    name = ALIASES.get(words[0].lower(), words[0].lower())
    rest = words[1:]
    if name == "deploy":
        try:
            ns = _deploy_parser().parse_args(rest)
        except argparse.ArgumentError as exc:
            raise SummonError(f"deploy: {exc}", hint="See :help for the options.") from exc
        if ns.gpus < 1 or (ns.race is not None and not 1 <= ns.race <= 3):
            raise SummonError("deploy: --gpus must be >= 1 and --race 1-3")
        opts = DeployOptions(
            model=ns.model or ns.repo,
            engine=ns.engine,
            context=ns.context,
            num_gpus=ns.gpus,
            gpu_names=ns.gpu,
            countries=ns.country,
            max_price=ns.max_price,
            variant=ns.variant,
            interruptible=ns.interruptible,
            race=ns.race,
        )
        return Command("deploy", deploy=opts)
    if name in NAME_COMMANDS:
        if len(rest) > 1:
            raise SummonError(f"{name} takes at most one deployment name")
        return Command(name, target=rest[0] if rest else None)
    if name == "set":
        if len(rest) < 2:
            raise SummonError("Usage: set KEY VALUE", hint="e.g. set chat.temperature 0.5")
        return Command("set", key=rest[0], value=" ".join(rest[1:]))
    if name in SIMPLE:
        return Command(name, args=rest)
    raise SummonError(f"Unknown command '{words[0]}'", hint="Type :help for the list.")
