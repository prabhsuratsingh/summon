"""Modal dialogs (the wizards' questions) and full screens (help, history)."""

from pathlib import Path
from typing import Any

from rich.console import RenderableType
from rich.markup import escape
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import Button, DirectoryTree, Input, Label, OptionList, Static
from textual.widgets.option_list import Option

# --------------------------------------------------------------------------- dialogs


class SelectDialog(ModalScreen[int | None]):
    """Pick one; dismisses with the index, or None on Esc."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, message: str, labels: list[str], start: int = 0) -> None:
        super().__init__()
        self.message = message
        self.labels = labels
        self.start = start

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(escape(self.message), classes="dialog-title")
            yield OptionList(*[Option(escape(label)) for label in self.labels], id="choices")
            yield Label("[dim]Enter: choose · Esc: cancel[/]")

    def on_mount(self) -> None:
        options = self.query_one("#choices", OptionList)
        options.highlighted = self.start
        options.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(event.option_index)

    def action_cancel(self) -> None:
        self.dismiss(None)


class ConfirmDialog(ModalScreen[bool | None]):
    BINDINGS = [
        Binding("escape", "cancel", "Cancel"),
        Binding("y", "answer(True)", "Yes"),
        Binding("n", "answer(False)", "No"),
    ]

    def __init__(self, message: str, default: bool = True) -> None:
        super().__init__()
        self.message = message
        self.default = default

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(escape(self.message), classes="dialog-title")
            with Horizontal(classes="buttons"):
                yield Button("Yes (y)", id="yes", variant="primary" if self.default else "default")
                yield Button("No (n)", id="no", variant="default" if self.default else "primary")

    def on_mount(self) -> None:
        self.query_one("#yes" if self.default else "#no", Button).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "yes")

    def action_answer(self, value: bool) -> None:
        self.dismiss(value)

    def action_cancel(self) -> None:
        self.dismiss(None)


class TextDialog(ModalScreen[str | None]):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, message: str, default: str = "", password: bool = False) -> None:
        super().__init__()
        self.message = message
        self.default = default
        self.password = password

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(escape(self.message), classes="dialog-title")
            yield Input(value=self.default, password=self.password, id="answer")
            yield Label("[dim]Enter: OK · Esc: cancel[/]")

    def on_mount(self) -> None:
        self.query_one("#answer", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.dismiss(event.value)

    def action_cancel(self) -> None:
        self.dismiss(None)


class FilePicker(ModalScreen[str | None]):
    """Choose a document to attach: browse, or type/paste a path (drag a file onto the
    terminal to paste its path)."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(
        self, title: str = "Attach a document (text, code, PDF, .docx)", start: str | None = None
    ) -> None:
        super().__init__()
        self.title_text = title
        self.start = start or str(Path.cwd())

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog picker"):
            yield Label(self.title_text, classes="dialog-title")
            yield Input(placeholder="Path, or pick below", id="path")
            yield DirectoryTree(self.start, id="tree")
            yield Label("[dim]Enter on a file: attach · Backspace in the tree: up · Esc: cancel[/]")

    def on_mount(self) -> None:
        self.query_one("#tree", DirectoryTree).focus()

    def on_directory_tree_file_selected(self, event: DirectoryTree.FileSelected) -> None:
        self.dismiss(str(event.path))

    def on_input_submitted(self, event: Input.Submitted) -> None:
        value = event.value.strip().strip('"')
        if value:
            self.dismiss(value)

    def key_backspace(self) -> None:
        tree = self.query_one("#tree", DirectoryTree)
        if tree.has_focus:
            tree.path = Path(str(tree.path)).resolve().parent

    def action_cancel(self) -> None:
        self.dismiss(None)


# --------------------------------------------------------------------------- screens


HELP_TEXT = """\
[b]summon[/b] - open LLMs on rented GPUs

[b]Keys[/b]
  [cyan]j / k[/], arrows   move between deployments
  [cyan]d[/]               deploy a new model (the wizard asks the rest)
  [cyan]c[/]               chat with the selected deployment (resumes it if paused)
  [cyan]o  l  u[/]         overview · engine log · output of the last action
  [cyan]p  r  x[/]         pause · resume · destroy the selected deployment
  [cyan]h[/]               saved conversations
  [cyan]g[/]               refresh from Vast.ai now
  [cyan]:[/]               command line
  [cyan]Esc[/]             leave the chat or the command line
  [cyan]?[/]               this help        [cyan]q[/]  quit

[b]Commands[/b] (type [cyan]:[/] first)
  deploy [REPO] [-e ENGINE] [--context N] [--gpus N] [--race N] [--interruptible]
         [--max-price X] [--variant Q4_K_M]
  chat [NAME]   logs [NAME]   pause [NAME]   resume [NAME]   destroy [NAME]
  history       credits       init          refresh
  set KEY VALUE (e.g. set deploy.idle_timeout_minutes 20)       config
  help          quit (q)

[b]In the chat[/b]
  Enter sends. Every chat command works: /new /system /temp /max /mode /more /stop
  /retry /compact /history /load /export /cost /model /logs. Ctrl+X stops a reply.
  /attach            pick a document (text, code, PDF, .docx) to send with your next message
  /attach FILE       the same, by path (drag a file onto the terminal to paste its path)
  /save              save the file in the last reply ("write that as a LaTeX file")
  /save all | N | reply [NAME]   every file, one of them, or the whole reply as Markdown
  /edit              pick a document to edit (LaTeX, text, Markdown, code, Word)
  /edit FILE [WHAT]  the same, by path; then say what to change, as often as you like
  /edit undo | diff | done   take back the last change; all changes; stop editing
  /save              while editing: save the edited document (NAME-edited.ext)
  /research QUESTION look up recent papers (arXiv, Semantic Scholar) and answer from them
                     --cited: most-cited, any year · --n N: how many papers (default 12)
  /research key      add a free Semantic Scholar API key (it rarely answers without one)

Quitting with deployments still running asks what to do with them.
"""


class HelpScreen(Screen[None]):
    BINDINGS = [Binding("escape,q,question_mark", "app.pop_screen", "Back")]

    def compose(self) -> ComposeResult:
        with VerticalScroll(classes="page"):
            yield Static(HELP_TEXT)


class TextScreen(Screen[None]):
    """A scrollable page of any rich renderable (a saved conversation, settings)."""

    BINDINGS = [Binding("escape,q", "app.pop_screen", "Back")]

    def __init__(self, body: RenderableType, title: str = "") -> None:
        super().__init__()
        self.body = body
        self.page_title = title

    def compose(self) -> ComposeResult:
        with VerticalScroll(classes="page"):
            if self.page_title:
                yield Label(f"[b]{escape(self.page_title)}[/]  [dim]Esc: back[/]")
            yield Static(self.body)


class PickScreen(Screen[Any]):
    """A full-screen list (saved conversations). Dismisses with the chosen value."""

    BINDINGS = [Binding("escape,q", "cancel", "Back")]

    def __init__(self, title: str, rows: list[tuple[str, Any]]) -> None:
        super().__init__()
        self.page_title = title
        self.rows = rows

    def compose(self) -> ComposeResult:
        with Vertical(classes="page"):
            yield Label(f"[b]{escape(self.page_title)}[/]  [dim]Enter: open · Esc: back[/]")
            yield OptionList(*[Option(escape(label)) for label, _ in self.rows], id="rows")

    def on_mount(self) -> None:
        self.query_one("#rows", OptionList).focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(self.rows[event.option_index][1])

    def action_cancel(self) -> None:
        self.dismiss(None)
