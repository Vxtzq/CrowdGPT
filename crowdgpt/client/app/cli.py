"""Picks the runner for the given arguments; main()."""
import ctypes, logging, os, sys

from crowdgpt.client.core import config, device_id, filelog, launcher, migration, profiler, storage
from crowdgpt.client.device import gpu_pin
from crowdgpt.client.app import doctor, update_policy, arguments, headless, web_runner, gui, account_cli

log = logging.getLogger("client")


def _pick_runner(args):
    """--web serves the UI over HTTP (with or without --headless, no TUI); else headless or the window."""
    if args.web: return web_runner.run_web
    return headless.run_headless if args.headless else gui.run_gui

def _warn_about_config():
    """Say once, at start-up, what the client ignored in its environment (importing config logs nothing)."""
    if config.MODELDATA_ENDPOINT_WARNING: log.warning(config.MODELDATA_ENDPOINT_WARNING)

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    args = arguments.parse_args()
    if args.repair:                     # client.py answers --repair itself, before it imports this package
        sys.exit(launcher._repair_cli())
    if args.debug: logging.getLogger().setLevel(logging.DEBUG)
    if args.profile_log: os.environ[profiler.ENV_VAR] = args.profile_log

    if args.no_engram and config.ENGRAM_ACTIVE:
        os.environ["CROWDGPT_ENGRAM"] = "0"; config.ENGRAM_ACTIVE = False

    if not args.doctor:
        storage.ensure_checkpoint_dir()
        migration.migrate_if_needed()
        device_id.init_device_id()

    if args.gpu is not None and not (args.register or args.login):
        try: gpu_pin._pin_gpu(args.gpu, args.backend)
        except RuntimeError as e: log.error(f"[gpu] {e}"); sys.exit(2)
    elif args.gpus is not None and not (args.register or args.login):
        try: gpu_pin._pin_multi_gpus(args.gpus, args.backend)
        except (RuntimeError, ValueError) as e: log.error(f"[gpus] {e}"); sys.exit(2)

    if args.doctor:
        sys.exit(doctor.run_doctor(args))
    filelog._configure_file_logging()
    _warn_about_config()
    if args.register:
        sys.exit(account_cli.run_register(args))
    if args.login:
        sys.exit(account_cli.run_login(args))
    if sys.platform == "win32":
        try: ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Vxtzq.CrowdGPT.1")
        except Exception: pass

    if not args.no_update and args.headless:
        try: update_policy._check_at_start()
        except Exception: pass

    sys.exit(_pick_runner(args)(args))
