"""Rotating client log file with secrets redacted."""

import logging
import os
import re
import sys
from logging.handlers import RotatingFileHandler

from crowdgpt.client.core import launcher, storage

log = logging.getLogger("client")


_FILE_EVENTS = logging.getLogger("crowdgpt.file_events")
_FILE_EVENTS.setLevel(logging.INFO)
_FILE_EVENTS.propagate = False
_LOG_QUERY_SECRET = re.compile(
    r"(?i)([?&](?:token|access_token|signature|x-amz-signature|x-goog-signature|x-amz-security-token|sig)=)[^&\s\"']+"
)
_LOG_URL_USERINFO = re.compile(r"(https?://)[^/\s]+@", re.IGNORECASE)
_LOG_BEARER = re.compile(r"(?i)(\bBearer\s+)[A-Za-z0-9._~+/=-]+")


class _ClientFileLog(RotatingFileHandler):
    def _open(self):
        return open(
            self.baseFilename,
            self.mode,
            encoding=self.encoding,
            errors=self.errors,
            opener=lambda path, flags: os.open(path, flags, 0o600),
        )

    def format(self, record):
        message = super().format(record)
        message = _LOG_URL_USERINFO.sub(r"\1<redacted>@", message)
        message = _LOG_QUERY_SECRET.sub(r"\1<redacted>", message)
        return _LOG_BEARER.sub(r"\1<redacted>", message)

    def emit(self, record):
        # Each message opens and closes under the same lock, including during rotation.
        # This lets clients in one installation share the log on Windows and POSIX.
        try:
            with storage._local_file_lock(self.baseFilename + ".lock"):
                try:
                    super().emit(record)
                finally:
                    if self.stream is not None:
                        self.stream.close()
                        self.stream = None
        except OSError:
            self.handleError(record)

    def handleError(self, record):
        # Handler errors must not dump the original, unredacted record.
        if not getattr(self, "_failed", False):
            self._failed = True
            print("CrowdGPT could not write its diagnostic log.", file=sys.stderr)


def _configure_file_logging():
    log_dir = storage._client_log_dir()
    if os.environ.get("CROWDGPT_LOG_FILE", "1").strip().lower() in {"0", "false", "no", "off"}:
        return
    try:
        level = os.environ.get("CROWDGPT_LOG_LEVEL", "INFO").upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("CROWDGPT_LOG_LEVEL must be DEBUG, INFO, WARNING, ERROR or CRITICAL")
        max_bytes = int(os.environ.get("CROWDGPT_LOG_MAX_BYTES", 5 * 1024 * 1024))
        backups = int(os.environ.get("CROWDGPT_LOG_BACKUPS", 3))
        if max_bytes < 1 or backups < 1:
            raise ValueError("CROWDGPT_LOG_MAX_BYTES and CROWDGPT_LOG_BACKUPS must be positive")
        log_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        handler = _ClientFileLog(
            log_dir / "client.log",
            maxBytes=max_bytes,
            backupCount=backups,
            encoding="utf-8",
            errors="replace",
            delay=True,
        )
        handler.setLevel(level)
    except (OSError, TypeError, ValueError) as exc:
        log.warning("Could not enable file logging (%s). Check the settings and %s.", type(exc).__name__, log_dir)
        return
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] [pid=%(process)d] %(message)s"))
    logging.getLogger().addHandler(handler)
    _FILE_EVENTS.addHandler(handler)
    if level == "DEBUG":
        logging.getLogger().setLevel(logging.DEBUG)
    log.info("[client] v%s", launcher.CLIENT_VERSION)
