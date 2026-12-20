"""Handle on client.py, the entry point.

client.py keeps the release version, the signed-manifest check and the self-update, because it is
the file the installer and the updater fetch by name. It can run as `__main__` or be imported as
`client`, so the package does not import it: client.py calls `bind(globals())` before it imports
any other module of crowdgpt.client, and `launcher.NAME` then reads `NAME` from it.
"""

_entry = None


def bind(namespace):
    global _entry
    _entry = namespace


def __getattr__(name):
    try:
        return _entry[name]
    except (TypeError, KeyError):
        raise AttributeError(
            f"client.py has no {name!r}"
            if _entry is not None
            else f"launcher.{name}: client.py has not bound itself yet"
        ) from None
