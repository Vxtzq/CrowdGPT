"""Rotating client log file with secrets redacted and crash diagnostics."""
import faulthandler, logging, os, re, sys, threading
from logging.handlers import RotatingFileHandler

from crowdgpt.client.core import launcher, storage

log = logging.getLogger("client")

_CRASH_LOG_STREAM = None
_PREV_SYS_EXCEPTHOOK = None
_PREV_THREAD_EXCEPTHOOK = None
_DEFAULT_CRASH_LOG_MAX_BYTES = 1024 * 1024


def _open_private(path, mode, **kwargs):
    return open(path, mode, opener=lambda p, flags: os.open(p, flags, 0o600), **kwargs)


_FILE_EVENTS = logging.getLogger("crowdgpt.file_events")
_FILE_EVENTS.setLevel(logging.INFO)
_FILE_EVENTS.propagate = False
_LOG_QUERY_SECRET = re.compile(r"(?i)([?&](?:token|access_token|signature|x-amz-signature|x-goog-signature|x-amz-security-token|sig)=)[^&\s\"']+")
_LOG_URL_USERINFO = re.compile(r"(https?://)[^/\s]+@", re.IGNORECASE)
_LOG_BEARER = re.compile(r"(?i)(\bBearer\s+)[A-Za-z0-9._~+/=-]+")


class _ClientFileLog(RotatingFileHandler):
    def _open(self):
        return _open_private(self.baseFilename, self.mode, encoding=self.encoding, errors=self.errors)

    def format(self, record):
        message = super().format(record)
        message = _LOG_URL_USERINFO.sub(r"\1<redacted>@", message)
        message = _LOG_QUERY_SECRET.sub(r"\1<redacted>", message)
        return _LOG_BEARER.sub(r"\1<redacted>", message)

    def emit(self, record):
        # Each message opens and closes under the same lock, including during rotation.
        # This lets clients in one installation share the log on Windows and POSIX.
        try:
            with storage._cross_process_lock(self.baseFilename + ".lock"):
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


def _log_unhandled_exception(exc_type, exc_value, exc_tb):
    if not issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
        try:
            log.critical("[crash] Unhandled exception", exc_info=(exc_type, exc_value, exc_tb))
        except Exception:
            pass
    if _PREV_SYS_EXCEPTHOOK is not None:
        _PREV_SYS_EXCEPTHOOK(exc_type, exc_value, exc_tb)


def _log_unhandled_thread_exception(args):
    if not issubclass(args.exc_type, SystemExit):
        thread_name = getattr(args.thread, "name", None) or "unknown"
        try:
            log.critical("[crash] Unhandled exception in thread %s", thread_name,
                         exc_info=(args.exc_type, args.exc_value, args.exc_traceback))
        except Exception:
            pass
    if _PREV_THREAD_EXCEPTHOOK is not None:
        _PREV_THREAD_EXCEPTHOOK(args)


def _install_exception_hooks():
    global _PREV_SYS_EXCEPTHOOK, _PREV_THREAD_EXCEPTHOOK
    if _PREV_SYS_EXCEPTHOOK is None and sys.excepthook is not _log_unhandled_exception:
        _PREV_SYS_EXCEPTHOOK = sys.excepthook
        sys.excepthook = _log_unhandled_exception
    if _PREV_THREAD_EXCEPTHOOK is None and threading.excepthook is not _log_unhandled_thread_exception:
        _PREV_THREAD_EXCEPTHOOK = threading.excepthook
        threading.excepthook = _log_unhandled_thread_exception


def _enable_crash_log(log_dir):
    global _CRASH_LOG_STREAM
    try:
        max_bytes = int(os.environ.get("CROWDGPT_CRASH_LOG_MAX_BYTES", _DEFAULT_CRASH_LOG_MAX_BYTES))
        if max_bytes < 1:
            raise ValueError("CROWDGPT_CRASH_LOG_MAX_BYTES must be positive")
    except (TypeError, ValueError):
        log.warning("Invalid CROWDGPT_CRASH_LOG_MAX_BYTES; using %d bytes.", _DEFAULT_CRASH_LOG_MAX_BYTES)
        max_bytes = _DEFAULT_CRASH_LOG_MAX_BYTES

    if _CRASH_LOG_STREAM is not None:
        try:
            faulthandler.disable()
        except Exception:
            pass
        try:
            _CRASH_LOG_STREAM.close()
        except Exception:
            pass
        _CRASH_LOG_STREAM = None

    crash_path = log_dir / "crash.log"
    try:
        with storage._cross_process_lock(str(crash_path) + ".lock"):
            try:
                if crash_path.stat().st_size >= max_bytes:
                    os.replace(crash_path, crash_path.with_name("crash.log.1"))
            except OSError:
                pass
            stream = _open_private(crash_path, "a", encoding="utf-8", errors="replace")
    except OSError as exc:
        log.warning("Could not open crash log (%s) in %s.", type(exc).__name__, log_dir)
        return
    try:
        faulthandler.enable(file=stream, all_threads=True)
    except Exception as exc:
        try:
            stream.close()
        except Exception:
            pass
        log.warning("Could not enable native crash handler (%s).", type(exc).__name__)
        return
    _CRASH_LOG_STREAM = stream


def _disable_crash_diagnostics():
    """Disable native crash handler, close crash.log, and restore exception hooks."""
    global _CRASH_LOG_STREAM, _PREV_SYS_EXCEPTHOOK, _PREV_THREAD_EXCEPTHOOK
    if _CRASH_LOG_STREAM is not None:
        try:
            faulthandler.disable()
        except Exception:
            pass
        try:
            _CRASH_LOG_STREAM.close()
        except Exception:
            pass
        _CRASH_LOG_STREAM = None
    if sys.excepthook is _log_unhandled_exception and _PREV_SYS_EXCEPTHOOK is not None:
        sys.excepthook = _PREV_SYS_EXCEPTHOOK
        _PREV_SYS_EXCEPTHOOK = None
    if threading.excepthook is _log_unhandled_thread_exception and _PREV_THREAD_EXCEPTHOOK is not None:
        threading.excepthook = _PREV_THREAD_EXCEPTHOOK
        _PREV_THREAD_EXCEPTHOOK = None


def _configure_file_logging():
    log_dir = storage._client_log_dir()
    if os.environ.get("CROWDGPT_LOG_FILE", "1").strip().lower() in {"0", "false", "no", "off"}:
        return
    raw_level = os.environ.get("CROWDGPT_LOG_LEVEL", "")
    level = raw_level.strip().upper() or "INFO"
    if level == "WARN":
        level = "WARNING"
    bad_level = level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
    if bad_level:
        # A typo here should not cost the log file and crash.log, so fall back to INFO.
        level = "INFO"
    try:
        max_bytes = int(os.environ.get("CROWDGPT_LOG_MAX_BYTES", 5 * 1024 * 1024))
        backups = int(os.environ.get("CROWDGPT_LOG_BACKUPS", 3))
        if max_bytes < 1 or backups < 1:
            raise ValueError("CROWDGPT_LOG_MAX_BYTES and CROWDGPT_LOG_BACKUPS must be positive")
        log_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        handler = _ClientFileLog(log_dir / "client.log", maxBytes=max_bytes, backupCount=backups,
                                 encoding="utf-8", errors="replace", delay=True)
        handler.setLevel(level)
    except (OSError, TypeError, ValueError) as exc:
        log.warning("Could not enable file logging (%s). Check the settings and %s.",
                    type(exc).__name__, log_dir)
        return
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] [pid=%(process)d] %(message)s"))
    logging.getLogger().addHandler(handler)
    _FILE_EVENTS.addHandler(handler)
    if level == "DEBUG": logging.getLogger().setLevel(logging.DEBUG)
    if bad_level:
        log.warning("Unknown CROWDGPT_LOG_LEVEL=%r, using INFO. Use DEBUG, INFO, WARNING, ERROR or CRITICAL.",
                    raw_level)
    _install_exception_hooks()
    _enable_crash_log(log_dir)
    log.info("[client] v%s", launcher.CLIENT_VERSION)
