"""summon: run open LLMs on rented Vast.ai GPUs and chat with them from the terminal."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("summon")
except PackageNotFoundError:  # running from a source tree without installation
    __version__ = "0.0.0"
