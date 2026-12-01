"""The chat REPL: prompt, slash commands, streaming replies, status bar.

Keys: Enter sends. Esc then Enter (or Alt+Enter) adds a new line; a message starting
with triple quotes continues until the closing triple quotes. Ctrl+C stops a reply (or
clears the input line); Ctrl+D or /exit leaves.
"""

import contextlib
import shlex
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from summon.chat import files, history, research
from summon.chat.render import MathMode, StreamView, render
from summon.chat.session import MODES, ChatSession, TurnStats
from summon.core import secrets
from summon.core.errors import SummonError
from summon.core.secrets import Secret

HELP = [
    ("/help", "this list"),
    ("/new", "start a new conversation"),
    ("/system [text|none]", "show or set the system prompt"),
    ("/temp <0-2>", "sampling temperature"),
    ("/max <n|auto>", "max tokens per reply (auto: all the room left)"),
    ("/math unicode|raw", "how LaTeX math is shown (re-renders the last reply)"),
    ("/retry", "regenerate the last reply"),
    ("/attach <file> [file...]", "send documents (text, code, PDF, .docx) with your next message"),
    ("/save [n|all|reply] [name]", "save a file from the last reply (default: Downloads/summon)"),
    ("/research [--cited] [--n N] <question>", "look up papers and answer from them"),
    ("/research key", "add a free Semantic Scholar API key (it rarely answers without one)"),
    ("/mode chat|transcript|complete", "how messages reach the model (base models: transcript)"),
    ("/more", "keep writing the last reply"),
    ("/stop [text|none]", "show, add or clear a stop sequence"),
    ("/compact", "drop the oldest turns to free context"),
    ("/history [n]", "recent saved conversations"),
    ("/load <id>", "continue a saved conversation"),
    ("/title <text>", "rename this conversation (it is saved automatically)"),
    ("/export md|json [file]", "write this conversation to a file"),
    ("/cost", "what this session has cost so far"),
    ("/model", "model, engine, GPU, context"),
    ("/logs [n]", "last lines of the engine log"),
    ("/clear", "clear the screen"),
    ("/exit", "leave (Ctrl+D also works)"),
]


@dataclass
class ChatContext:
    """What the REPL knows about where the model runs. All optional (tests, local use)."""

    engine: str = ""
    gpu: str = ""
    dph: float | None = None
    started_at: float | None = None  # epoch seconds the instance started billing
    balance: Callable[[], float | None] | None = None
    logs: Callable[[int], str] | None = None
    reconnect: Callable[[], None] | None = None  # reopen the tunnel
    heartbeat: Callable[[], None] | None = None  # tell the on-instance watchdog we are here
    idle_timeout_s: float = 0  # destroy after this long without input (0 = never)


IDLE_WARNING_S = 120  # show the countdown this long before an idle shutdown
BALANCE_EVERY_S = 60
HEARTBEAT_EVERY_S = 300


def split_paths(arg: str) -> list[str]:
    """File paths from ``/attach``. One existing path is taken whole, spaces and all
    (``C:/Users/Jane Doe/a.pdf``); otherwise words split, quotes group, backslashes stay."""
    whole = arg.strip().strip('"').strip("'")
    if Path(whole).expanduser().is_file():
        return [whole]
    return [p.strip('"').strip("'") for p in shlex.split(arg, posix=False)]


def _tokens(n: int) -> str:
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


class ChatApp:
    def __init__(
        self,
        console: Console,
        session: ChatSession,
        ctx: ChatContext | None = None,
        *,
        math: MathMode = "unicode",
        on_turn: Callable[[], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.console = console
        self.session = session
        self.ctx = ctx or ChatContext()
        self.math: MathMode = math
        self.on_turn = on_turn
        self.clock = clock
        self._balance: float | None = None
        self._balance_at = 0.0
        self._heartbeat_at = 0.0
        self._stop = threading.Event()
        self.last_activity = clock()
        self.busy = False
        self.idle_warning = ""
        self.exit_reason: str | None = None  # "idle" when the idle timer ended the chat
        self._pt_app: object = None
        self.attachments: list[files.Attachment] = []  # sent with the next message
        self.ask_secret: Callable[[str], str] = _ask_secret  # the app swaps in a dialog
        session.on_notice = lambda message: self.console.print(f"[yellow]{escape(message)}[/]")

    # ----------------------------------------------------------------------- status

    def session_cost(self) -> float | None:
        if self.ctx.dph is None or self.ctx.started_at is None:
            return None
        return self.ctx.dph * max(0.0, time.time() - self.ctx.started_at) / 3600

    def _refresh_balance(self) -> None:
        if self.ctx.balance is None:
            return
        with contextlib.suppress(Exception):  # the status bar must never crash the chat
            self._balance = self.ctx.balance()
        self._balance_at = time.monotonic()

    def _send_heartbeat(self) -> None:
        if self.ctx.heartbeat is None:
            return
        with contextlib.suppress(Exception):  # best effort; the watchdog has a long timeout
            self.ctx.heartbeat()
        self._heartbeat_at = self.clock()

    def tick(self) -> None:
        """Background housekeeping, called every few seconds: idle timer, balance, heartbeat."""
        now = self.clock()
        if now - self._balance_at >= BALANCE_EVERY_S:
            self._refresh_balance()
        if now - self._heartbeat_at >= HEARTBEAT_EVERY_S:
            self._send_heartbeat()
        timeout = self.ctx.idle_timeout_s
        if not timeout or self.busy:
            self.idle_warning = ""
            return
        idle = now - self.last_activity
        if idle >= timeout:
            self.stop("idle")
        elif idle >= timeout - IDLE_WARNING_S:
            left = int(timeout - idle)
            self.idle_warning = (
                f"idle: instance will be destroyed in {left // 60}:{left % 60:02d} "
                "unless you type something"
            )
        else:
            self.idle_warning = ""

    def _background(self) -> None:
        while not self._stop.wait(5):
            self.tick()

    def stop(self, reason: str) -> None:
        """End the REPL from another thread (idle timer)."""
        self.exit_reason = reason
        app = self._pt_app
        if app is not None and getattr(app, "is_running", False):
            loop = app.loop  # type: ignore[attr-defined]
            if loop is not None:
                loop.call_soon_threadsafe(lambda: app.exit(exception=EOFError()))  # type: ignore[attr-defined]

    def toolbar(self) -> str:
        parts = [self.session.model.rsplit("/", 1)[-1]]
        if self.session.mode != "chat":
            parts.append(f"{self.session.mode} mode")
        if self.ctx.engine:
            parts.append(self.ctx.engine)
        if self.ctx.gpu:
            parts.append(self.ctx.gpu)
        last = self.session.last
        if last and last.tokens_per_second:
            parts.append(f"{last.tokens_per_second:.0f} tok/s")
        used = self.session.tokens_in_context
        parts.append(f"ctx {_tokens(used)}/{_tokens(self.session.context)}")
        cost = self.session_cost()
        if cost is not None:
            parts.append(f"session ${cost:.2f}")
        if self._balance is not None:
            parts.append(f"balance ${self._balance:.2f}")
        if self.idle_warning:
            parts.append(f"⚠ {self.idle_warning}")
        return " " + " · ".join(parts) + " "

    # ----------------------------------------------------------------------- turns

    def ask(self, text: str) -> TurnStats | None:
        content = self.compose(text)
        return self._run_turn(lambda on_event: self.session.send(content, on_event))

    def compose(self, text: str) -> str:
        """The message to send: queued attachments (then cleared) plus ``text``."""
        if not self.attachments:
            return text
        names = ", ".join(a.name for a in self.attachments)
        self.console.print(f"[dim]Sending with {escape(names)}[/]")
        content = files.with_attachments(text, self.attachments)
        self.attachments = []
        return content

    def _run_turn(self, call: Callable[..., TurnStats]) -> TurnStats | None:
        self.busy = True
        try:
            return self._turn(call)
        finally:
            self.busy = False
            self.last_activity = self.clock()

    def _turn(self, call: Callable[..., TurnStats]) -> TurnStats | None:
        think = {"chars": 0, "start": 0.0, "done": False}
        view = StreamView(self.console, self.math)

        def on_event(kind: str, chunk: str) -> None:
            if kind == "think":
                if not think["chars"]:
                    think["start"] = time.monotonic()
                think["chars"] = int(think["chars"]) + len(chunk)
                view.set_status(f"Thinking... ({_tokens(int(think['chars']) // 4)} tokens)")
                return
            if think["chars"] and not think["done"]:
                think["done"] = True
                view.set_status("")
                view.note(f"(thought for {time.monotonic() - float(think['start']):.0f} s)")
            view.feed(chunk)

        attempts = 2 if self.ctx.reconnect else 1
        stats: TurnStats | None = None
        for attempt in range(attempts):
            try:
                with view:
                    view.set_status("...")
                    stats = call(on_event)
                break
            except SummonError as exc:
                if "connection" in exc.message.lower() and attempt + 1 < attempts:
                    self.console.print("[dim]Connection lost; reopening the tunnel...[/]")
                    try:
                        assert self.ctx.reconnect is not None
                        self.ctx.reconnect()
                    except SummonError as again:
                        self._error(again)
                        return None
                    view = StreamView(self.console, self.math)
                    continue
                self._error(exc)
                return None
        if stats is None:
            return None
        self._report(stats)
        if self.on_turn:
            self.on_turn()
        self._send_heartbeat()
        return stats

    def _report(self, stats: TurnStats) -> None:
        bits = []
        if stats.ttft_s is not None:
            bits.append(f"{stats.total_s:.1f} s")
        if stats.tokens_per_second:
            bits.append(f"{stats.tokens_per_second:.0f} tok/s")
        if stats.completion_tokens:
            bits.append(f"{stats.completion_tokens} tokens")
        note = " · ".join(bits)
        if stats.interrupted:
            note += " · stopped"
        if stats.finish_reason == "length":
            note += " · hit the reply limit (/more continues it)"
        self.console.print(f"[dim]{note}[/]")
        self.files_note()
        if self.session.near_limit():
            self.console.print(
                f"[yellow]Context is nearly full ({_tokens(self.session.tokens_in_context)}"
                f"/{_tokens(self.session.context)}).[/] /compact drops old turns; /new starts over."
            )

    def files_note(self) -> None:
        """After a reply: name the files in it, so the user knows /save will work."""
        reply = self._last_reply()
        blocks = files.code_blocks(reply) if reply else []
        if blocks:
            names = ", ".join(self._names(blocks))
            self.console.print(f"[cyan]Files in this reply:[/] {escape(names)}  [dim](/save)[/]")

    def _last_reply(self) -> str | None:
        return next(
            (m["content"] for m in reversed(self.session.messages) if m["role"] == "assistant"),
            None,
        )

    def _names(self, blocks: list[files.CodeBlock]) -> list[str]:
        stem = f"summon-{self.session.conversation_id or 'reply'}"
        return [files.default_name(b, i, stem) for i, b in enumerate(blocks, 1)]

    def _error(self, exc: SummonError) -> None:
        self.console.print(f"[red]{escape(exc.message)}[/]")
        if exc.hint:
            self.console.print(f"[dim]{escape(exc.hint)}[/]")

    # ----------------------------------------------------------------------- commands

    def handle(self, line: str) -> bool:
        """Process one input line. Returns False when the user wants to leave."""
        self.last_activity = self.clock()
        self.idle_warning = ""
        text = line.strip()
        if not text:
            return True
        if not text.startswith("/") or text.startswith("//"):
            self.ask(text[1:] if text.startswith("//") else line.strip("\n"))
            return True
        cmd, _, arg = text.partition(" ")
        arg = arg.strip()
        handler = self._commands().get(cmd.lower())
        if handler is None:
            self.console.print(f"Unknown command {escape(cmd)}. /help lists them.")
            return True
        try:
            return handler(arg) is not False
        except SummonError as exc:
            self._error(exc)
            return True

    def _commands(self) -> dict[str, Callable[[str], bool | None]]:
        return {
            "/help": self._help,
            "/?": self._help,
            "/new": self._new,
            "/system": self._system,
            "/temp": self._temp,
            "/max": self._max,
            "/math": self._math,
            "/retry": self._retry,
            "/attach": self._attach,
            "/research": self._research,
            "/save": self._save,
            "/mode": self._mode,
            "/more": self._more,
            "/stop": self._stop_seq,
            "/compact": self._compact,
            "/history": self._history,
            "/load": self._load,
            "/title": self._title,
            "/export": self._export,
            "/cost": self._cost,
            "/model": self._model,
            "/logs": self._logs,
            "/clear": lambda _: self.console.clear(),
            "/exit": lambda _: False,
            "/quit": lambda _: False,
        }

    def _help(self, _: str) -> None:
        table = Table(show_header=False, box=None, padding=(0, 2))
        for name, desc in HELP:
            table.add_row(f"[cyan]{escape(name)}[/]", desc)
        self.console.print(table)
        self.console.print(
            "[dim]Esc+Enter: new line · Ctrl+C: stop a reply · start a line with // to send "
            "a message that begins with /[/]"
        )

    def _new(self, _: str) -> None:
        self.session.reset(self.session.system_prompt)
        self.console.print("[green]New conversation.[/]")

    def _system(self, arg: str) -> None:
        if not arg:
            self.console.print(escape(self.session.system_prompt or "(none)"))
            return
        prompt = None if arg.lower() == "none" else arg
        self.session.set_system_prompt(prompt)
        self.console.print(
            "[green]System prompt " + ("cleared." if prompt is None else "set.") + "[/]"
        )

    def _temp(self, arg: str) -> None:
        try:
            value = float(arg)
        except ValueError:
            value = -1.0
        if not 0 <= value <= 2:
            raise SummonError("Usage: /temp <0-2>", hint=f"Now {self.session.temperature}")
        self.session.temperature = value
        self.console.print(f"Temperature {value}")

    def _max(self, arg: str) -> None:
        if arg.lower() == "auto":
            self.session.max_tokens = None
            self.console.print("Replies can use all the room left in the context.")
            return
        if not arg.isdigit() or not 1 <= int(arg) < self.session.context:
            raise SummonError(
                f"Usage: /max <1-{self.session.context - 1}|auto>",
                hint=f"Now {max_label(self.session.max_tokens)}",
            )
        self.session.max_tokens = int(arg)
        self.console.print(f"Max reply tokens {arg}")

    def _math(self, arg: str) -> None:
        if arg not in ("unicode", "raw"):
            raise SummonError("Usage: /math unicode|raw", hint=f"Now {self.math}")
        self.math = arg  # type: ignore[assignment]
        self.console.print(f"Math shown as {arg}.")
        last = next(
            (m["content"] for m in reversed(self.session.messages) if m["role"] == "assistant"),
            None,
        )
        if last:
            self.console.rule(style="dim")
            self.console.print(render(last, self.math))

    def mode_banner(self) -> None:
        """Explain a non-chat mode when the chat opens."""
        notes = {
            "transcript": "Transcript mode: this model has no chat template, so the "
            "conversation is sent as a script and the model writes the assistant's lines. "
            "Works best on 7B+ models. /mode complete for raw text completion.",
            "complete": "Complete mode: each message is text for the model to continue; "
            "/more keeps going.",
        }
        note = notes.get(self.session.mode)
        if note:
            self.console.print(f"[cyan]{note}[/]")

    def _mode(self, arg: str) -> None:
        if arg not in MODES:
            raise SummonError(
                "Usage: /mode chat|transcript|complete",
                hint=f"Now {self.session.mode}. chat: the model's chat template. transcript: "
                "the conversation as a script (base models). complete: raw text completion.",
            )
        self.session.set_mode(arg)
        extra = (
            f" (temperature {self.session.temperature:g}, "
            f"repetition penalty {self.session.frequency_penalty:g})"
            if arg != "chat"
            else ""
        )
        self.console.print(f"Mode: {arg}{extra}")
        self.mode_banner()

    def _more(self, _: str) -> None:
        self._run_turn(self.session.continue_last)

    def _stop_seq(self, arg: str) -> None:
        if not arg:
            shown = ", ".join(repr(s) for s in self.session.stop) or "(none)"
            self.console.print(f"Stop sequences: {escape(shown)}")
            return
        if arg.lower() == "none":
            self.session.stop.clear()
            self.console.print("Stop sequences cleared.")
            return
        text = arg.replace("\\n", "\n")  # "/stop \n\n" stops at a blank line
        self.session.stop.append(text)
        self.console.print(f"Generation stops at {escape(repr(text))}.")

    def _research(self, arg: str) -> None:
        content = self.research_message(arg)
        if content is not None:
            self._run_turn(lambda on_event: self.session.send(content, on_event))

    def research_message(self, arg: str) -> str | None:
        """``/research``: look papers up, list them, and return the message for the model
        (the papers as a document, then the question). None: nothing to send."""
        if arg.strip().lower() == "key":
            self._research_key()
            return None
        question, sort, n = parse_research(arg)
        queries: list[str] = []
        if self.session.mode == "chat":
            self.console.print("[dim]Turning the question into search queries...[/]")
            queries = research.model_queries(self.session.client, self.session.model, question)
        searched = " · ".join(queries) or research.topic_text(question)
        self.console.print(f"[dim]Searching arXiv and Semantic Scholar for: {escape(searched)}[/]")
        results = research.search(
            question, n=n, sort=sort, s2_key=secrets.get(Secret.S2_API_KEY), queries=queries
        )
        for note in results.notes:
            self.console.print(f"[yellow]{escape(note)}[/]")
        if not results.papers:
            raise SummonError(
                f"No papers found for {results.query!r}",
                hint="Try fewer or broader words, or --cited to search all years.",
            )
        today = date.today()
        room = self.session.context - self.session.tokens_in_context
        doc, shown = research.document(
            results, today, max_chars=int(room * 0.5 * files.CHARS_PER_TOKEN)
        )
        for i, p in enumerate(results.papers[:shown], 1):
            extra = f" · {p.citations} citations" if p.citations is not None else ""
            self.console.print(
                f"  [cyan]\\[{i}][/] [dim]{p.published}[/] "
                f"[link={p.url}]{escape(p.title)}[/link][dim]{extra}[/]"
            )
        if shown < len(results.papers):
            self.console.print(f"[dim]  (only {shown} fit the context)[/]")
        self.attachments.append(files.Attachment(f"research: {results.query}", doc, "research"))
        return self.compose(research.instruction(question, today))

    def _research_key(self) -> None:
        secret = Secret.S2_API_KEY
        current = secrets.get(secret)
        if current and secrets.source(secret) == "env":
            self.console.print(f"Using {secret.env_var} from the environment.")
            return
        state = f"saved ({secrets.mask(current)})" if current else "not set"
        self.console.print(
            f"Semantic Scholar API key: {state}. Keys are free: "
            f"[link={research.S2_KEY_URL}]{research.S2_KEY_URL}[/link]"
        )
        value = self.ask_secret("Key (Enter keeps it as it is, 'none' removes it):").strip()
        if not value:
            return
        if value.lower() == "none":
            secrets.delete(secret)
            self.console.print("Removed.")
            return
        where = secrets.put(secret, value)
        self.console.print(f"[green]Saved[/] to the {where}.")

    def _attach(self, arg: str) -> None:
        if not arg:
            if not self.attachments:
                self.console.print(
                    "Nothing attached. /attach <file> adds a document to your next message."
                )
                return
            for a in self.attachments:
                self.console.print(f"  {escape(a.name)}  (~{_tokens(a.tokens)} tokens)")
            self.console.print("[dim]Sent with your next message. /attach clear removes them.[/]")
            return
        if arg.lower() == "clear":
            self.attachments = []
            self.console.print("Attachments cleared.")
            return
        for path in split_paths(arg):
            att = files.read_attachment(path)
            self.attachments.append(att)
            self.console.print(
                f"[green]Attached[/] {escape(att.name)} "
                f"(~{_tokens(att.tokens)} tokens{', from PDF' if att.kind == 'pdf' else ''})"
            )
        total = sum(a.tokens for a in self.attachments) + self.session.tokens_in_context
        if total > self.session.context * 0.8:
            self.console.print(
                f"[yellow]That is ~{_tokens(total)} tokens; this deployment's context is "
                f"{_tokens(self.session.context)}.[/] It may not fit: attach less, /new to start "
                "over, or deploy with a longer --context."
            )
        else:
            self.console.print("[dim]It goes with your next message.[/]")

    def _save(self, arg: str) -> None:
        reply = self._last_reply()
        if reply is None:
            raise SummonError("Nothing to save yet")
        from summon.core import config

        folder = files.files_dir(config.load().chat.files_dir)
        words = arg.split(maxsplit=1)
        which = words[0].lower() if words else ""
        name = words[1].strip() if len(words) > 1 else None
        blocks = files.code_blocks(reply)
        names = self._names(blocks)
        if which == "reply":
            path = files.save_text(reply, name or f"summon-reply-{self.session.turns}.md", folder)
            self.console.print(f"[green]Saved[/] {escape(str(path))}")
            return
        if which and not which.isdigit() and which != "all":
            name, which = arg.strip(), ""  # "/save answer.tex": a name for the only block
        if not blocks:
            raise SummonError(
                "No files in the last reply",
                hint='Ask for a file ("write that as a LaTeX file"), or /save reply for the '
                "whole reply as Markdown.",
            )
        if which == "all":
            for block, block_name in zip(blocks, names, strict=True):
                path = files.save_text(block.code, block_name, folder)
                self.console.print(f"[green]Saved[/] {escape(str(path))}")
            return
        if not which and len(blocks) > 1:
            for i, (block, block_name) in enumerate(zip(blocks, names, strict=True), 1):
                self.console.print(f"  {i}. {escape(block_name)}  ({block.lines} lines)")
            self.console.print("[dim]/save <n> [name] saves one, /save all saves them all.[/]")
            return
        index = int(which) - 1 if which else 0
        if not 0 <= index < len(blocks):
            raise SummonError(f"The last reply has {len(blocks)} file(s)")
        path = files.save_text(blocks[index].code, name or names[index], folder)
        self.console.print(f"[green]Saved[/] {escape(str(path))}")

    def _retry(self, _: str) -> None:
        self._run_turn(self.session.retry)

    def _compact(self, _: str) -> None:
        before = self.session.tokens_in_context
        dropped = self.session.compact()
        if dropped:
            self.console.print(
                f"Dropped the {dropped} oldest messages "
                f"(~{_tokens(before)} -> ~{_tokens(self.session.tokens_in_context)} tokens)."
            )
        else:
            self.console.print("Nothing to drop.")

    def _history(self, arg: str) -> None:
        limit = int(arg) if arg.isdigit() else 15
        convs = history.list_recent(limit)
        if not convs:
            self.console.print("No saved conversations yet.")
            return
        self.console.print(history_table(convs, current=self.session.conversation_id))
        self.console.print("[dim]/load <id> to continue one.[/]")

    def _load(self, arg: str) -> None:
        if not arg.isdigit():
            raise SummonError("Usage: /load <id>", hint="/history lists ids.")
        conv = self.session.load(int(arg))
        if conv.model_id != self.session.model:
            self.console.print(
                f"[yellow]Note:[/] this conversation was with {escape(conv.model_id)}; "
                "continuing it with the current model."
            )
        self.console.print(f"[green]Loaded #{conv.id}[/] {escape(conv.title or '')}")
        self.replay()

    def replay(self, last_n: int = 6) -> None:
        """Show the tail of the loaded conversation."""
        shown = [m for m in self.session.messages if m["role"] in ("user", "assistant")]
        if len(shown) > last_n:
            self.console.print(f"[dim]... {len(shown) - last_n} earlier messages[/]")
        for m in shown[-last_n:]:
            if m["role"] == "user":
                shown_text = files.collapse_attachments(m["content"])
                self.console.print(f"[bold cyan]>[/] {escape(shown_text)}")
            else:
                self.console.print(render(m["content"], self.math))
        self.console.rule(style="dim")

    def _title(self, arg: str) -> None:
        conv_id = self.session.conversation_id
        if conv_id is None:
            self.console.print("Nothing saved yet - send a message first.")
            return
        if arg:
            history.set_title(conv_id, arg)
            self.console.print(f"Conversation #{conv_id} titled {escape(arg)!r}.")
        else:
            self.console.print(f"Saved automatically as conversation #{conv_id}.")

    def _export(self, arg: str) -> None:
        fmt, _, target = arg.partition(" ")
        if fmt not in ("md", "json"):
            raise SummonError("Usage: /export md|json [file]")
        conv_id = self.session.conversation_id
        if conv_id is None:
            raise SummonError("Nothing to export yet")
        path = Path(target.strip() or f"summon-chat-{conv_id}.{fmt}").expanduser()
        path.write_text(history.export(conv_id, fmt), encoding="utf-8")
        self.console.print(f"Wrote {escape(str(path.resolve()))}")

    def _cost(self, _: str) -> None:
        cost = self.session_cost()
        if cost is None:
            self.console.print("No cost information for this connection.")
            return
        self._refresh_balance()
        hours = (time.time() - (self.ctx.started_at or time.time())) / 3600
        line = f"${cost:.3f} so far ({hours:.2f} h at ${self.ctx.dph or 0:.3f}/hr)"
        if self._balance is not None:
            line += f" · balance ${self._balance:.2f}"
            if self.ctx.dph:
                line += f" (≈ {self._balance / self.ctx.dph:.0f} h left)"
        self.console.print(line)

    def _model(self, _: str) -> None:
        s = self.session
        self.console.print(
            f"{escape(s.model)} · {self.ctx.engine or '?'} · {self.ctx.gpu or '?'} · "
            f"context {s.context:,} · temp {s.temperature} · max reply {max_label(s.max_tokens)}"
        )

    def _logs(self, arg: str) -> None:
        if self.ctx.logs is None:
            self.console.print("Logs are not available for this connection.")
            return
        lines = int(arg) if arg.isdigit() else 40
        self.console.print(self.ctx.logs(lines).rstrip(), markup=False, highlight=False)

    # ----------------------------------------------------------------------- loop

    def run(self, read_line: Callable[[], str] | None = None) -> None:
        """The REPL. ``read_line`` replaces the prompt (tests); it raises EOFError to stop."""
        self._refresh_balance()
        self._send_heartbeat()
        self.last_activity = self.clock()
        threading.Thread(target=self._background, daemon=True).start()
        reader = read_line or self._prompt_reader()
        self.console.print(
            f"[bold]Chatting with {escape(self.session.model)}[/]  "
            "[dim]/help for commands · Ctrl+D to leave[/]"
        )
        try:
            while True:
                try:
                    line = reader()
                except KeyboardInterrupt:
                    continue
                except EOFError:
                    break
                if self.exit_reason or not self.handle(line):
                    break
        finally:
            self._stop.set()
        if self.exit_reason == "idle":
            minutes = self.ctx.idle_timeout_s / 60
            self.console.print(f"\n[yellow]No input for {minutes:.0f} minutes.[/]")

    def _prompt_reader(
        self, pt_input: object = None, pt_output: object = None
    ) -> Callable[[], str]:
        """The real prompt; ``pt_input``/``pt_output`` let tests drive it without a terminal."""
        from prompt_toolkit import PromptSession
        from prompt_toolkit.history import FileHistory
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.keys import Keys

        from summon.core import paths

        bindings = KeyBindings()

        @bindings.add(Keys.Enter)
        def _(event):  # type: ignore[no-untyped-def]
            buf = event.current_buffer
            text = buf.text
            if text.lstrip().startswith('"""') and text.count('"""') < 2:
                buf.insert_text("\n")
            else:
                buf.validate_and_handle()

        @bindings.add(Keys.Escape, Keys.Enter)
        def _(event):  # type: ignore[no-untyped-def]
            event.current_buffer.insert_text("\n")

        hist_file = paths.data_dir() / "chat_input_history"
        hist_file.parent.mkdir(parents=True, exist_ok=True)
        prompt: PromptSession[str] = PromptSession(
            history=FileHistory(str(hist_file)),
            key_bindings=bindings,
            multiline=True,  # Enter is handled above; this lets the buffer hold newlines
            bottom_toolbar=self.toolbar,
            prompt_continuation="... ",
            refresh_interval=5,
            input=pt_input,  # type: ignore[arg-type]
            output=pt_output,  # type: ignore[arg-type]
        )

        self._pt_app = prompt.app

        def read() -> str:
            if self.exit_reason:
                raise EOFError
            text = prompt.prompt("> ")
            stripped = text.strip()
            if stripped.startswith('"""'):
                stripped = stripped[3:]
                if stripped.endswith('"""'):
                    stripped = stripped[:-3]
                return stripped.strip("\n")
            return text

        return read


def _local_time(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return iso[:16]


def history_table(convs: list[history.Conversation], current: int | None = None) -> Table:
    table = Table(header_style="bold")
    table.add_column("ID", justify="right")
    table.add_column("Title", overflow="fold")
    table.add_column("Model", overflow="fold")
    table.add_column("Msgs", justify="right")
    table.add_column("Updated")
    for c in convs:
        mark = " *" if c.id == current else ""
        table.add_row(
            f"{c.id}{mark}",
            escape(c.title or "(untitled)"),
            escape(c.model_id),
            str(c.message_count),
            _local_time(c.updated_at),
        )
    return table


def max_label(max_tokens: int | None) -> str:
    return "auto" if max_tokens is None else str(max_tokens)


def parse_research(arg: str) -> tuple[str, str, int]:
    """``[--cited] [--n N] question`` -> (question, sort, number of papers)."""
    words = arg.split()
    sort, n, rest = "recent", research.DEFAULT_PAPERS, []
    i = 0
    while i < len(words):
        word = words[i]
        if word == "--cited":
            sort = "cited"
        elif word in ("--n", "-n") and i + 1 < len(words) and words[i + 1].isdigit():
            n = max(1, min(int(words[i + 1]), research.MAX_PAPERS))
            i += 1
        else:
            rest.append(word)
        i += 1
    question = " ".join(rest)
    if not question:
        raise SummonError(
            "Usage: /research [--cited] [--n N] <question>",
            hint="/research latest papers on mechanistic interpretability",
        )
    return question, sort, n


def _ask_secret(message: str) -> str:
    from prompt_toolkit import prompt

    return prompt(message + " ", is_password=True)
