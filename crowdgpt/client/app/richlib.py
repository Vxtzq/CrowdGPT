"""Optional import of rich; the client runs with plain line logs without it."""


try:
    from rich.console import Console, Group
    from rich.layout import Layout
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    from rich import box as rich_box
    _RICH_OK = True
except Exception:
    # Rich is optional; the client still runs with plain line logs.
    Console = Group = Layout = Live = Panel = Table = Text = None
    rich_box = None
    _RICH_OK = False
