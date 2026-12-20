"""The CrowdGPT client.

`client.py`, in the folder that holds the `crowdgpt` package, is the entry point; it checks this package against the signed
release before importing it. The package has no version of its own: `__version__` is client.py's `CLIENT_VERSION`, and
which release the files on disk are is recorded only by the signed manifest kept next to them (`crowdgpt/release.txt`,
or `docs/version.txt` in a checkout).
"""


def __getattr__(name):
    if name == "__version__":
        from crowdgpt.client.core import launcher

        return launcher.CLIENT_VERSION
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
