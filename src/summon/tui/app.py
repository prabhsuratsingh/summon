"""``summon``: the full-screen app.

Deployments on the left; overview, chat, engine log and action output on the right; a
``:`` command line at the bottom. All the real work is the same code the commands use:
wizards run in a worker thread through :mod:`summon.tui.bridge`, the chat pane drives a
:class:`~summon.chat.session.ChatSession`.
"""

import contextlib
import threading
import time
from collections.abc import Callable
from typing import Any

from rich.console import Group, RenderableType
from rich.markup import escape
from rich.table import Table
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.widgets import DataTable, Footer, Input, RichLog, Static, TabbedContent, TabPane

from summon import __version__, billing
from summon.chat import history
from summon.chat.files import collapse_attachments
from summon.chat.launch import Connection, build_chat, connect
from summon.chat.render import render
from summon.chat.repl import ChatApp
from summon.core import config, db, secrets
from summon.core.errors import SummonError
from summon.deploy import remote
from summon.deploy.remote import SshTarget
from summon.engines.base import LOG_FILE
from summon.providers.vast.client import VastClient
from summon.providers.vast.models import Instance
from summon.tui import bridge, commands, screens
from summon.ui import deploy_wizard, live, tables
from summon.ui import pause as pause_ui
from summon.ui.prompts import Aborted

DB_REFRESH_S = 2.0
VAST_REFRESH_S = 30.0
LOG_REFRESH_S = 4.0
CHAT_TICK_S = 5.0
STREAM_UPDATE_S = 0.05
BUSY = ("creating", "pulling_image", "connecting", "downloading", "loading")

CSS = """
Screen { layout: vertical; }
#title { height: 1; background: $primary-darken-2; color: $text; padding: 0 1; }
#body { height: 1fr; }
#side { width: 38; border-right: solid $primary-darken-3; }
#side-title { padding: 0 1; text-style: bold; }
#deps { height: 1fr; }
#account { height: auto; padding: 1 1; border-top: solid $primary-darken-3; }
#main { width: 1fr; }
#overview-scroll, #output-box { padding: 0 1; }
#progress { height: auto; }
#chatlog { height: 1fr; padding: 0 1; }
#chatinput { dock: bottom; }
.user { color: $accent; text-style: bold; margin-top: 1; }
.note { color: $text-muted; }
#cmd { dock: bottom; display: none; }
#cmd.open { display: block; }
.dialog { width: 90%; max-width: 130; height: auto; max-height: 85%; padding: 1 2;
          background: $panel; border: thick $primary; }
.dialog OptionList { height: auto; max-height: 20; }
.picker { height: 80%; }
.picker DirectoryTree { height: 1fr; }
.dialog-title { text-style: bold; margin-bottom: 1; width: 100%; }
.buttons { height: auto; margin-top: 1; }
.buttons Button { margin-right: 2; }
ModalScreen { align: center middle; }
.page { padding: 1 2; }
"""


class SummonApp(App[None]):
    TITLE = "summon"
    CSS = CSS
    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("d", "deploy", "Deploy"),
        Binding("c", "chat", "Chat"),
        Binding("o", "tab('overview')", "Overview", show=False),
        Binding("l", "tab('logs')", "Logs"),
        Binding("u", "tab('output')", "Output", show=False),
        Binding("p", "pause", "Pause"),
        Binding("r", "resume", "Resume"),
        Binding("x", "destroy", "Destroy"),
        Binding("h", "history", "History"),
        Binding("g", "refresh", "Refresh", show=False),
        Binding("j", "move(1)", show=False),
        Binding("k", "move(-1)", show=False),
        Binding("colon", "command", ":cmd"),
        Binding("question_mark", "help", "Help"),
        Binding("escape", "escape", show=False),
        Binding("ctrl+x", "stop_reply", "Stop reply", show=False),
    ]

    def __init__(
        self,
        *,
        client_factory: Callable[[], VastClient] | None = None,
        auto_init: bool = True,
        background: bool = True,
    ) -> None:
        super().__init__()
        self.client_factory = client_factory
        self.auto_init = auto_init
        self.background = background  # periodic Vast/log refresh (off in tests)
        self.vast: VastClient | None = None
        self.prompter = bridge.TuiPrompter(self)
        self.output = bridge.pane_console(self._emit_output)
        self.chat_console = bridge.pane_console(self._emit_chat, width=96)
        self.selected: str | None = None
        self.instances: dict[int, Instance] = {}
        self.account: billing.Account | None = None
        self.busy_task: str | None = None  # the running wizard/action, one at a time
        self.chat: ChatApp | None = None
        self.conn: Connection | None = None
        self.targets: dict[str, SshTarget] = {}
        self._progress_view: RenderableType | None = None
        self._rows: list[tuple[str, str, str, str]] = []
        self._stop_reply = False
        self._logs_busy = False
        self._ui_thread: int | None = None

    # ----------------------------------------------------------------------- layout

    def compose(self) -> ComposeResult:
        yield Static(f"summon {__version__}", id="title")
        with Horizontal(id="body"):
            with Vertical(id="side"):
                yield Static("Deployments", id="side-title")
                yield DataTable(id="deps", cursor_type="row", zebra_stripes=True)
                yield Static("", id="account")
            with TabbedContent(id="main", initial="overview"):
                with TabPane("Overview", id="overview"), VerticalScroll(id="overview-scroll"):
                    yield Static("", id="overview-body")
                with TabPane("Chat", id="chat"):
                    yield VerticalScroll(id="chatlog")
                    yield Input(placeholder="Open a chat with c", id="chatinput", disabled=True)
                with TabPane("Logs", id="logs"):
                    yield RichLog(id="logbody", wrap=True, markup=False, highlight=False)
                with TabPane("Output", id="output"), Vertical(id="output-box"):
                    yield Static("", id="progress")
                    yield RichLog(id="outlog", wrap=True, markup=False, highlight=False)
        yield Input(placeholder=":command  (Esc to close, :help for the list)", id="cmd")
        yield Footer()

    def on_mount(self) -> None:
        self._ui_thread = threading.get_ident()
        live.set_factory(bridge.live_factory(self._show_progress))
        table = self.query_one("#deps", DataTable)
        table.add_columns("Name", "Status", "$/hr")
        self.refresh_db()
        self.set_interval(DB_REFRESH_S, self.refresh_db)
        self.set_interval(0.25, self._tick_progress)
        if self.background:
            self.set_interval(VAST_REFRESH_S, self.action_refresh)
            self.set_interval(LOG_REFRESH_S, self._maybe_refresh_logs)
            self.set_interval(CHAT_TICK_S, self._chat_tick)
        if secrets.get(secrets.Secret.VAST_API_KEY):
            self._open_vast()
            if self.background:
                self.action_refresh()
        elif self.auto_init:
            self.output.print("Welcome! First, summon needs your Vast.ai API key.")
            self.run_init()
        table.focus()

    def on_unmount(self) -> None:
        live.set_factory(None)
        self._close_chat(quiet=True)  # the panes are already gone
        if self.vast is not None:
            self.vast.close()

    def _open_vast(self) -> None:
        if self.vast is None:
            from summon.providers.vast.session import client_from_secrets

            self.vast = (self.client_factory or client_from_secrets)()

    # ----------------------------------------------------------------------- panes

    def _emit_output(self, line: Text) -> None:
        def write() -> None:
            with contextlib.suppress(NoMatches):  # after the app has closed
                self.query_one("#outlog", RichLog).write(line)

        bridge.on_ui(self, write)

    def _emit_chat(self, line: Text) -> None:
        bridge.on_ui(self, self._chat_append, Static(line, classes="note"))

    def _chat_append(self, widget: Static) -> None:
        try:
            log = self.query_one("#chatlog", VerticalScroll)
        except NoMatches:  # after the app has closed
            return
        log.mount(widget)
        log.scroll_end(animate=False)

    def _show_progress(self, view: RenderableType | None) -> None:
        def show() -> None:
            self._progress_view = view
            self.query_one("#progress", Static).update(view or "")

        bridge.on_ui(self, show)

    def _tick_progress(self) -> None:
        if self._progress_view is not None:
            self.query_one("#progress", Static).update(self._progress_view)

    def set_tab(self, tab: str) -> None:
        self.query_one("#main", TabbedContent).active = tab

    # ----------------------------------------------------------------------- data

    def deployments(self) -> list[db.Deployment]:
        return db.list_all(active_only=True)

    def selected_dep(self) -> db.Deployment | None:
        return db.get(self.selected) if self.selected else None

    def instance_of(self, dep: db.Deployment) -> Instance | None:
        return self.instances.get(dep.instance_id) if dep.instance_id is not None else None

    def refresh_db(self) -> None:
        deps = self.deployments()
        rows = [
            (
                d.name,
                d.status,
                f"{d.dph:.3f}" if d.dph else "-",
                "chat" if self._chatting(d) else "",
            )
            for d in deps
        ]
        table = self.query_one("#deps", DataTable)
        if rows != self._rows:
            self._rows = rows
            table.clear()
            for name, status, dph, chatting in rows:
                color = {"ready": "green", db.PAUSED: "cyan", "failed": "red"}.get(
                    status, "yellow" if status in BUSY else "white"
                )
                label = Text(name + (" *" if chatting else ""))
                table.add_row(label, Text(status, style=color), dph, key=name)
            names = [r[0] for r in rows]
            if self.selected not in names:
                self.selected = names[0] if names else None
            if self.selected in names:
                table.move_cursor(row=names.index(self.selected))
        self._render_overview()
        self._render_account()

    def _chatting(self, dep: db.Deployment) -> bool:
        return self.conn is not None and self.conn.dep.name == dep.name

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.row_key is not None and event.row_key.value != self.selected:
            self.selected = str(event.row_key.value)
            self._render_overview()
            if self.query_one("#main", TabbedContent).active == "logs":
                self.query_one("#logbody", RichLog).clear()
                self._maybe_refresh_logs()

    def _render_overview(self) -> None:
        dep = self.selected_dep()
        body = self.query_one("#overview-body", Static)
        if dep is None:
            body.update(
                Text.from_markup(
                    "[b]Nothing running.[/]\n\n"
                    "Press [cyan]d[/] to deploy a model, or type [cyan]:deploy REPO[/].\n"
                    "Press [cyan]h[/] for saved conversations and [cyan]?[/] for every key."
                )
            )
            return
        hints = Text.from_markup(
            "\n[cyan]c[/] chat   [cyan]l[/] engine log   [cyan]p[/] pause   "
            "[cyan]r[/] resume   [cyan]x[/] destroy"
        )
        body.update(Group(tables.deployment_view(dep, self.instance_of(dep)), hints))

    def _render_account(self) -> None:
        acc = self.account
        spent = billing.spent_by_summon()
        lines = []
        if acc is not None and acc.credit is not None:
            lines.append(f"Balance  [b]${acc.credit:.2f}[/]")
            lines.append(f"Burn     ${acc.burn:.3f}/hr")
            if acc.hours_left is not None:
                lines.append(f"Lasts    {acc.hours_left:.1f} h")
        elif self.vast is None:
            lines.append("[yellow]No Vast.ai key[/]: [cyan]:init[/]")
        else:
            lines.append("[dim]Balance: checking...[/]")
        lines.append(f"[dim]Spent via summon ${spent.total:.2f}[/]")
        self.query_one("#account", Static).update(Text.from_markup("\n".join(lines)))
        running = sum(1 for d in self.deployments() if d.status == "ready")
        title = f"summon {__version__}"
        if acc is not None and acc.credit is not None:
            title += f" · balance ${acc.credit:.2f}"
        title += f" · {running} ready" + (f" · {self.busy_task}..." if self.busy_task else "")
        self.query_one("#title", Static).update(title)

    @work(thread=True, group="vast", exclusive=True)
    def action_refresh(self) -> None:
        if self.vast is None:
            return
        from summon.commands.deploy import reconcile

        try:
            rows, _ = reconcile(self.vast)
            account = billing.account(self.vast)
        except SummonError as exc:
            self.call_from_thread(self.notify, exc.message, severity="warning")
            return
        instances = {inst.id: inst for _, inst in rows if inst is not None}

        def apply() -> None:
            self.instances = instances
            self.account = account
            self.refresh_db()

        self.call_from_thread(apply)

    # ----------------------------------------------------------------------- tasks

    def _start_task(self, name: str) -> bool:
        if self.busy_task is not None:
            self.notify(f"Wait for '{self.busy_task}' to finish first.", severity="warning")
            return False
        self.busy_task = name
        self.set_tab("output")
        self.output.rule(name)
        return True

    def _finish_task(self) -> None:
        def done() -> None:
            self.busy_task = None
            self.refresh_db()

        bridge.on_ui(self, done)

    def _guard(self, fn: Callable[[], Any]) -> Any:
        """Run a task body: errors are reported in the Output pane, never crash the app."""
        try:
            return fn()
        except Aborted:
            self.output.print("[yellow]Cancelled.[/]")
        except SummonError as exc:
            self.output.print(f"[red]Error:[/] {escape(exc.message)}")
            if exc.hint:
                self.output.print(f"[dim]{escape(exc.hint)}[/]")
        except Exception as exc:  # a bug: show it, keep the app (and its deployments) alive
            self.output.print(f"[red]Unexpected error:[/] {escape(repr(exc))}")
        finally:
            self._finish_task()
        return None

    def need_vast(self) -> VastClient | None:
        if self.vast is None:
            self.notify("Set up credentials first: :init", severity="error")
        return self.vast

    def target_dep(self, name: str | None) -> db.Deployment | None:
        dep = db.get(name) if name else self.selected_dep()
        if dep is None:
            self.notify(
                f"No deployment named '{name}'" if name else "No deployment selected",
                severity="warning",
            )
        return dep

    # deploy ---------------------------------------------------------------------

    def action_deploy(self, opts: deploy_wizard.DeployOptions | None = None) -> None:
        if self.need_vast() is None or not self._start_task("deploy"):
            return
        self._deploy(opts or deploy_wizard.DeployOptions())

    @work(thread=True, group="task")
    def _deploy(self, opts: deploy_wizard.DeployOptions) -> None:
        assert self.vast is not None
        vast = self.vast

        def ready(running: Any) -> None:
            running.tunnel.close()  # the chat pane opens its own
            name = running.deployment.name
            self.output.print(f"[green]{name} is ready.[/] Opening the chat...")
            self.call_from_thread(self._select_and_chat, name)

        self._guard(
            lambda: deploy_wizard.run_deploy(self.output, self.prompter, vast, opts, on_ready=ready)
        )

    def _select_and_chat(self, name: str) -> None:
        self.selected = name
        self.refresh_db()
        self.open_chat(name)

    # pause / resume / destroy ------------------------------------------------------

    def action_pause(self, name: str | None = None) -> None:
        dep = self.target_dep(name)
        if dep is None or self.need_vast() is None:
            return
        problem = pause_ui.pausable(dep)
        if problem:
            self.notify(f"Cannot pause {dep.name}: {problem}", severity="warning")
            return
        if self._start_task(f"pause {dep.name}"):
            if self._chatting(dep):
                self._close_chat()
            self._pause(dep.name)

    @work(thread=True, group="task")
    def _pause(self, name: str) -> None:
        dep = db.get(name)
        assert dep is not None and self.vast is not None
        vast = self.vast
        self._guard(lambda: pause_ui.pause_deployment(self.output, vast, dep))

    def action_resume(self, name: str | None = None) -> None:
        dep = self.target_dep(name)
        if dep is None or self.need_vast() is None:
            return
        if dep.status != db.PAUSED:
            self.notify(f"{dep.name} is {dep.status}, not paused", severity="warning")
            return
        if self._start_task(f"resume {dep.name}"):
            self._resume(dep.name, then_chat=True)

    @work(thread=True, group="task")
    def _resume(self, name: str, then_chat: bool) -> None:
        dep = db.get(name)
        assert dep is not None and self.vast is not None
        vast = self.vast
        running = self._guard(
            lambda: pause_ui.resume_deployment(self.output, self.prompter, vast, dep)
        )
        if running is not None:
            running.tunnel.close()
            if then_chat:
                self.call_from_thread(self._select_and_chat, name)

    def action_destroy(self, name: str | None = None) -> None:
        dep = self.target_dep(name)
        if dep is None or self.need_vast() is None:
            return
        cost = ""
        inst = self.instance_of(dep)
        if inst is not None:
            cost = f" (~${billing.cost_so_far(dep, inst):.2f} so far)"

        def answered(yes: bool | None) -> None:
            if yes and self._start_task(f"destroy {dep.name}"):
                if self._chatting(dep):
                    self._close_chat()
                self._destroy(dep.name)

        self.push_screen(
            screens.ConfirmDialog(
                f"Destroy {dep.name}{cost}? Its disk and weights are deleted.", default=False
            ),
            answered,
        )

    @work(thread=True, group="task")
    def _destroy(self, name: str) -> None:
        from summon.commands.deploy import _check_label

        dep = db.get(name)
        assert dep is not None and self.vast is not None
        vast = self.vast

        def go() -> None:
            _check_label(vast, dep)
            deploy_wizard.destroy_deployment(vast, dep)
            self.output.print(f"[green]Destroyed {name}.[/] Billing stopped.")

        self._guard(go)

    # init -------------------------------------------------------------------------

    def run_init(self) -> None:
        if self._start_task("init"):
            self._init()

    @work(thread=True, group="task")
    def _init(self) -> None:
        from summon.ui import init_wizard

        def go() -> None:
            init_wizard.run_init(self.output, self.prompter)
            if secrets.get(secrets.Secret.VAST_API_KEY):
                self.call_from_thread(self._open_vast)
                self.call_from_thread(self.action_refresh)

        self._guard(go)

    # ----------------------------------------------------------------------- chat

    def action_chat(self, name: str | None = None) -> None:
        dep = self.target_dep(name)
        if dep is None or self.need_vast() is None:
            return
        if dep.status == db.PAUSED:

            def answered(yes: bool | None) -> None:
                if yes and self._start_task(f"resume {dep.name}"):
                    self._resume(dep.name, then_chat=True)

            self.push_screen(
                screens.ConfirmDialog(f"{dep.name} is paused. Resume it (about a minute)?"),
                answered,
            )
            return
        if dep.status != "ready":
            self.notify(f"{dep.name} is {dep.status}; chat opens when it is ready.")
            return
        self.open_chat(dep.name)

    def open_chat(self, name: str) -> None:
        if self.conn is not None and self.conn.dep.name == name:
            self.set_tab("chat")
            self.query_one("#chatinput", Input).focus()
            return
        self._close_chat()
        self.set_tab("chat")
        log = self.query_one("#chatlog", VerticalScroll)
        log.remove_children()
        self._chat_append(Static(Text(f"Connecting to {name}...", style="dim")))
        self._connect_chat(name)

    @work(thread=True, group="chat-connect", exclusive=True)
    def _connect_chat(self, name: str) -> None:
        dep = db.get(name)
        if dep is None or self.vast is None:
            return
        try:
            conn = connect(self.vast, dep)
            chat = build_chat(
                self.chat_console, self.vast, dep, conn.tunnel, conn.target, conn.api_key,
                started_at=conn.started_at,
            )  # fmt: skip
            chat.ask_secret = self.prompter.secret  # /research key: a password dialog
        except SummonError as exc:
            self.chat_console.print(f"[red]{escape(exc.message)}[/]")
            if exc.hint:
                self.chat_console.print(f"[dim]{escape(exc.hint)}[/]")
            return
        self.targets[name] = conn.target

        def ready() -> None:
            self.conn, self.chat = conn, chat
            box = self.query_one("#chatinput", Input)
            box.disabled = False
            box.placeholder = (
                f"Message {dep.served_name}  (/help for chat commands, /exit to close)"
            )
            box.focus()
            self.refresh_db()

        self.call_from_thread(ready)
        self.chat_console.print(
            f"[green]Connected to {name}[/] ({dep.model_id}). "
            f"[dim]Endpoint for other tools: {conn.tunnel.base_url}/v1[/]"
        )

    def _close_chat(self, quiet: bool = False) -> None:
        if self.conn is not None:
            self.conn.tunnel.close()
            if not quiet:
                self.chat_console.print("[dim]Chat closed. The deployment keeps running.[/]")
        self.conn = None
        self.chat = None
        try:
            box = self.query_one("#chatinput", Input)
        except Exception:  # during shutdown
            return
        box.disabled = True
        box.placeholder = "Open a chat with c"

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "cmd":
            self._run_command(event.value)
            event.input.value = ""
            self._hide_command()
        elif event.input.id == "chatinput":
            text = event.value
            event.input.value = ""
            self._chat_line(text)

    def _chat_line(self, text: str) -> None:
        chat = self.chat
        if chat is None or not text.strip():
            return
        stripped = text.strip()
        word = stripped.split(" ", 1)[0].lower()
        if word in ("/exit", "/quit"):
            self._close_chat()
            self.query_one("#deps", DataTable).focus()
            return
        if word == "/clear":
            self.query_one("#chatlog", VerticalScroll).remove_children()
            return
        if chat.busy:
            self.notify("Still answering (Ctrl+X stops it).", severity="warning")
            return
        if word == "/attach" and stripped == "/attach":
            self._pick_attachment()
            return
        if stripped == "/edit" and chat.editing is None:
            self._pick_document()
            return
        if word in ("/retry", "/more"):
            self._chat_append(Static(Text(stripped), classes="user"))
            self._turn(word[1:], "")
        elif word == "/research" and stripped.lower() != "/research key":
            self._chat_append(Static(Text(stripped), classes="user"))
            self._research(stripped[len(word) :].strip())
        elif word == "/edit":
            self._chat_append(Static(Text(stripped), classes="user"))
            self._edit(stripped[len(word) :].strip())
        elif stripped.startswith("/") and not stripped.startswith("//"):
            self._chat_append(Static(Text(stripped), classes="user"))
            self._chat_command(stripped)
        else:
            message = stripped[1:] if stripped.startswith("//") else text.strip("\n")
            self._chat_append(Static(Text(f"> {message}"), classes="user"))
            if chat.editing is not None:
                self._edit_request(message)
            else:
                self._turn("send", chat.compose(message))

    @work(thread=True, group="chat")
    def _chat_command(self, line: str) -> None:
        chat = self.chat
        if chat is not None:
            chat.handle(line)

    @work(thread=True, group="chat")
    def _turn(self, kind: str, text: str) -> None:
        chat = self.chat
        if chat is None:
            return
        reply = Static(Text("...", style="dim"))
        self.call_from_thread(self._chat_append, reply)
        parts: list[str] = []
        thought = [0]
        last = [0.0]
        self._stop_reply = False

        def show(renderable: RenderableType) -> None:
            self.call_from_thread(reply.update, renderable)
            self.call_from_thread(
                self.query_one("#chatlog", VerticalScroll).scroll_end, animate=False
            )

        def on_event(kind_: str, chunk: str) -> None:
            if self._stop_reply:
                raise KeyboardInterrupt  # the session stops the stream and keeps the text
            if kind_ == "think":
                thought[0] += len(chunk)
                if time.monotonic() - last[0] > 0.2:
                    last[0] = time.monotonic()
                    show(Text(f"Thinking... ({thought[0] // 4} tokens)", style="dim italic"))
                return
            parts.append(chunk)
            if time.monotonic() - last[0] > STREAM_UPDATE_S:
                last[0] = time.monotonic()
                show(Text("".join(parts)))

        chat.busy = True
        try:
            if kind == "send":
                stats = chat.session.send(text, on_event)
            elif kind == "retry":
                chat.before_retry()
                stats = chat.session.retry(on_event)
            else:
                stats = chat.session.continue_last(on_event)
        except SummonError as exc:
            show(Text(exc.message + (f"\n{exc.hint}" if exc.hint else ""), style="red"))
            return
        finally:
            chat.busy = False
            chat.last_activity = chat.clock()
        kept = chat.session.messages[-1] if chat.session.messages else None
        if kept is not None and kept["role"] == "assistant":
            final = kept["content"]  # as kept: any stray reasoning removed
        else:
            final = "".join(parts)
        final = final or "(no reply)"
        show(render(final, chat.math))
        bits = []
        if stats.tokens_per_second:
            bits.append(f"{stats.tokens_per_second:.0f} tok/s")
        if stats.completion_tokens:
            bits.append(f"{stats.completion_tokens} tokens")
        if stats.interrupted:
            bits.append("stopped")
        if stats.finish_reason == "length":
            bits.append("hit the reply limit (/more continues it)")
        if bits:
            self.call_from_thread(
                self._chat_append, Static(Text(" · ".join(bits), style="dim"), classes="note")
            )
        chat.after_reply()
        if chat.on_turn:
            chat.on_turn()

    @work(thread=True, group="chat")
    def _research(self, arg: str) -> None:
        """Look the papers up here (it takes a few seconds), then answer like any turn."""
        chat = self.chat
        if chat is None:
            return
        chat.busy = True
        try:
            content = chat.research_message(arg)
        except SummonError as exc:
            message = exc.message + (f"\n{exc.hint}" if exc.hint else "")
            self.call_from_thread(
                self._chat_append, Static(Text(message, style="red"), classes="note")
            )
            return
        finally:
            chat.busy = False
        if content is not None:
            self.call_from_thread(self._turn, "send", content)

    @work(thread=True, group="chat")
    def _edit(self, arg: str) -> None:
        """Open a document (or undo/diff/done); a change request then runs as a turn."""
        chat = self.chat
        if chat is None:
            return
        try:
            content = chat.edit_command(arg)
        except SummonError as exc:
            message = exc.message + (f"\n{exc.hint}" if exc.hint else "")
            self.call_from_thread(
                self._chat_append, Static(Text(message, style="red"), classes="note")
            )
            return
        if content is not None:
            self.call_from_thread(self._turn, "send", content)

    @work(thread=True, group="chat")
    def _edit_request(self, message: str) -> None:
        """A change request while editing: long documents are edited here, in parts."""
        chat = self.chat
        if chat is None:
            return
        try:
            content = chat.edit_request(message)
        except SummonError as exc:
            text = exc.message + (f"\n{exc.hint}" if exc.hint else "")
            self.call_from_thread(
                self._chat_append, Static(Text(text, style="red"), classes="note")
            )
            return
        if content is not None:
            self.call_from_thread(self._turn, "send", content)

    def _pick_document(self) -> None:
        def picked(path: str | None) -> None:
            if path and self.chat is not None:
                self._chat_append(Static(Text(f"/edit {path}"), classes="user"))
                self._edit(f'"{path}"')

        self.push_screen(screens.FilePicker("Pick a document to edit"), picked)

    def _pick_attachment(self) -> None:
        def picked(path: str | None) -> None:
            if path and self.chat is not None:
                self._chat_command(f'/attach "{path}"')

        self.push_screen(screens.FilePicker(), picked)

    def action_stop_reply(self) -> None:
        self._stop_reply = True

    def _chat_tick(self) -> None:
        if self.chat is not None:
            self._tick_worker()

    @work(thread=True, group="chat-tick", exclusive=True)
    def _tick_worker(self) -> None:
        chat = self.chat
        if chat is None:
            return
        chat.tick()  # balance, watchdog heartbeat, idle timer
        if chat.exit_reason == "idle" and self.conn is not None:
            self.call_from_thread(self._idle_timeout, self.conn.dep.name)

    def _idle_timeout(self, name: str) -> None:
        self._close_chat()
        if self._start_task(f"idle timeout {name}"):
            self._idle_end(name)

    @work(thread=True, group="task")
    def _idle_end(self, name: str) -> None:
        dep = db.get(name)
        assert dep is not None and self.vast is not None
        vast = self.vast
        self._guard(
            lambda: deploy_wizard.end_of_session(
                self.output, vast, dep, self.prompter, keep=False, reason="idle"
            )
        )

    # ----------------------------------------------------------------------- logs

    def on_tabbed_content_tab_activated(self, event: TabbedContent.TabActivated) -> None:
        if event.pane.id == "logs":
            self._maybe_refresh_logs()

    def _maybe_refresh_logs(self) -> None:
        if self.query_one("#main", TabbedContent).active != "logs" or self._logs_busy:
            return
        dep = self.selected_dep()
        if dep is None or self.vast is None or dep.status in (db.PAUSED,):
            return
        self._logs_busy = True
        self._fetch_logs(dep.name)

    @work(thread=True, group="logs", exclusive=True)
    def _fetch_logs(self, name: str) -> None:
        try:
            dep = db.get(name)
            if dep is None or self.vast is None:
                return
            target = self.targets.get(name)
            if target is None:
                from summon.commands.deploy import reach

                try:
                    _, target = reach(self.vast, dep)
                except SummonError as exc:
                    text = Text(f"{exc.message}\n{exc.hint or ''}", style="yellow")
                    self.call_from_thread(self._set_logs, name, text)
                    return
                self.targets[name] = target
            result = remote.run(target, f"tail -n 300 {LOG_FILE} 2>&1", timeout=30)
            raw = result.stdout if result.returncode == 0 else result.stderr
            lines = "\n".join(line.rsplit("\r", 1)[-1] for line in raw.splitlines())
            self.call_from_thread(self._set_logs, name, Text(lines or "(empty log)"))
        finally:
            self._logs_busy = False

    def _set_logs(self, name: str, text: Text) -> None:
        if name != self.selected:
            return
        log = self.query_one("#logbody", RichLog)
        log.clear()
        log.write(text)

    # ----------------------------------------------------------------------- misc actions

    def action_tab(self, tab: str) -> None:
        self.set_tab(tab)
        if tab == "chat" and self.chat is not None:
            self.query_one("#chatinput", Input).focus()

    def action_move(self, step: int) -> None:
        table = self.query_one("#deps", DataTable)
        if table.row_count:
            table.move_cursor(row=max(0, min(table.row_count - 1, table.cursor_row + step)))

    def action_help(self) -> None:
        self.push_screen(screens.HelpScreen())

    def action_history(self) -> None:
        convs = history.list_recent(50)
        if not convs:
            self.notify("No saved conversations yet.")
            return
        rows = [
            (f"#{c.id:<4} {(c.title or '(untitled)')[:50]:<50}  {c.model_id}  "
             f"{c.message_count} msgs", c.id)
            for c in convs
        ]  # fmt: skip

        def chosen(conv_id: int | None) -> None:
            if conv_id is not None:
                self._show_conversation(conv_id)

        self.push_screen(screens.PickScreen("Saved conversations", rows), chosen)

    def _show_conversation(self, conv_id: int) -> None:
        conv = history.get(conv_id)
        if conv is None:
            return
        parts: list[RenderableType] = []
        if conv.system_prompt:
            parts.append(Text(f"System: {conv.system_prompt}", style="dim"))
        for m in history.messages(conv_id):
            if m.role == "user":
                shown = collapse_attachments(m.content)
                parts.append(Text(f"\n> {shown}", style="bold cyan"))
            elif m.role == "assistant":
                parts.append(render(m.content, config.load().chat.math))
        self.push_screen(
            screens.TextScreen(Group(*parts), f"#{conv.id} {conv.title or ''} · {conv.model_id}")
        )

    def action_command(self) -> None:
        box = self.query_one("#cmd", Input)
        box.add_class("open")
        box.value = ""
        box.focus()

    def _hide_command(self) -> None:
        box = self.query_one("#cmd", Input)
        box.remove_class("open")
        self.query_one("#deps", DataTable).focus()

    def action_escape(self) -> None:
        if self.query_one("#cmd", Input).has_class("open"):
            self._hide_command()
        else:
            self.query_one("#deps", DataTable).focus()

    def _run_command(self, line: str) -> None:
        if not line.strip():
            return
        try:
            cmd = commands.parse(line)
        except SummonError as exc:
            self.notify(exc.message + (f" - {exc.hint}" if exc.hint else ""), severity="error")
            return
        handlers: dict[str, Callable[[], Any]] = {
            "quit": self.action_quit,
            "help": self.action_help,
            "refresh": self.action_refresh,
            "history": self.action_history,
            "init": self.run_init,
            "deploy": lambda: self.action_deploy(cmd.deploy),
            "chat": lambda: self.action_chat(cmd.target),
            "pause": lambda: self.action_pause(cmd.target),
            "resume": lambda: self.action_resume(cmd.target),
            "destroy": lambda: self.action_destroy(cmd.target),
            "logs": lambda: self._logs_for(cmd.target),
            "status": lambda: self._overview_for(cmd.target),
            "credits": self._credits,
            "config": self._config,
            "set": lambda: self._set(cmd.key, cmd.value),
        }
        handlers[cmd.name]()

    def _logs_for(self, name: str | None) -> None:
        if name:
            self.selected = name
            self.refresh_db()
        self.set_tab("logs")

    def _overview_for(self, name: str | None) -> None:
        if name:
            self.selected = name
            self.refresh_db()
        self.set_tab("overview")

    def _credits(self) -> None:
        self.set_tab("output")
        acc = self.account
        spent = billing.spent_by_summon()
        if acc is None:
            self.output.print("[dim]Balance not loaded yet; press g to refresh.[/]")
        else:
            self.output.print(
                f"Balance ${acc.credit or 0:.2f} · burn ${acc.burn:.3f}/hr (all instances) · "
                f"summon ${acc.summon_burn:.3f}/hr"
            )
        self.output.print(
            f"Spent via summon ≈ ${spent.total:.2f} over {spent.deployments} deployments"
        )

    def _config(self) -> None:
        settings = config.load()
        table = Table("Key", "Value", box=None)
        for key in config.all_keys():
            table.add_row(key, escape(str(config.get_value(settings, key))))
        self.push_screen(screens.TextScreen(table, "Settings (:set KEY VALUE to change)"))

    def _set(self, key: str, value: str) -> None:
        try:
            config.set_value(key, value)
        except SummonError as exc:
            self.notify(exc.message + (f" - {exc.hint}" if exc.hint else ""), severity="error")
            return
        self.notify(f"{key} = {config.get_value(config.load(), key)}")

    # ----------------------------------------------------------------------- quit

    async def action_quit(self) -> None:
        if self.busy_task is not None:

            def leave_anyway(yes: bool | None) -> None:
                if yes:
                    self._quit_check()

            self.push_screen(
                screens.ConfirmDialog(
                    f"'{self.busy_task}' is still running. Quit anyway? Anything it rented keeps "
                    "billing (`summon ls` shows it).",
                    default=False,
                ),
                leave_anyway,
            )
            return
        self._quit_check()

    def _quit_check(self) -> None:
        billing_deps = [d for d in self.deployments() if d.instance_id is not None]
        if not billing_deps:
            self.exit()
            return
        names = ", ".join(d.name for d in billing_deps)
        options = [
            "Quit and keep them (they keep billing)",
            "Destroy them all, then quit",
            "Cancel",
        ]

        def chosen(index: int | None) -> None:
            if index == 0:
                self.exit()
            elif index == 1 and self._start_task("destroy all"):
                self._destroy_all([d.name for d in billing_deps])

        self.push_screen(screens.SelectDialog(f"Still billing: {names}", options, start=0), chosen)

    @work(thread=True, group="task")
    def _destroy_all(self, names: list[str]) -> None:
        assert self.vast is not None
        vast = self.vast

        def go() -> None:
            from summon.commands.deploy import _check_label

            for name in names:
                dep = db.get(name)
                if dep is None:
                    continue
                _check_label(vast, dep)
                deploy_wizard.destroy_deployment(vast, dep)
                self.output.print(f"[green]Destroyed {name}.[/]")
            self.call_from_thread(self.exit)

        self._guard(go)


def run() -> None:
    SummonApp().run()
