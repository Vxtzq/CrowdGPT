"""Command-line arguments."""

import argparse
import os

from crowdgpt.client.app import update_policy
from crowdgpt.client.core import config, launcher
from crowdgpt.client.device import gpu_pin


def parse_args():
    p = argparse.ArgumentParser(
        prog="client.py",
        description="CrowdGPT client. Runs GUI by default; use --headless for SSH/servers.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--headless", action="store_true", help="no window; train in the terminal")
    p.add_argument("--register", action="store_true", help="create an account, save the session, and exit")
    p.add_argument("--login", action="store_true", help="log in with --user, save the session, and exit")
    p.add_argument("--server", default=config.DEFAULT_SERVER, help="coordinator URL")
    p.add_argument("--user", default=None, help="username")
    p.add_argument("--email", default=None, help="email for --register (or env CROWDGPT_EMAIL)")
    p.add_argument("--password", default=None, help="password (or env CROWDGPT_PASSWORD)")
    p.add_argument("--token", default=None, help="auth token (or env CROWDGPT_TOKEN)")
    p.add_argument("--anon", action="store_true", help="train without an account")
    p.add_argument(
        "--backend",
        default=None,
        choices=[
            "auto",
            "cpu",
            "cuda",
            "rocm",
            "mps",
            "xpu",
            "directml",
            "burn-cuda",
            "burn-rocm",
            "burn-vulkan",
            "burn-metal",
            "rs-cuda",
            "rs-rocm",
            "rs-metal",
        ],
    )
    p.add_argument(
        "--vram-gb",
        type=float,
        default=0.0,
        help="max VRAM to use in GB (0 = auto); 2 or less turns on the low-VRAM mode on CUDA",
    )
    p.add_argument(
        "--gpu",
        type=int,
        metavar="N",
        default=os.environ.get("CROWDGPT_GPU", "").strip() or None,
        help="train on GPU N only (CUDA/ROCm/XPU index) as a device of its own, so one install can run "
        "one process per GPU (or env CROWDGPT_GPU)",
    )
    p.add_argument(
        "--gpus",
        default=os.environ.get("CROWDGPT_GPUS", "").strip() or None,
        metavar="SPEC",
        help="train across multiple local GPUs in ONE pool slot via micro-batch parallelism "
        "(e.g. '0,1' or 'all', or env CROWDGPT_GPUS)",
    )
    p.add_argument("--rounds", type=int, default=0)
    p.add_argument("--no-tokenizer", action="store_true")
    p.add_argument("--no-update", action="store_true", help="skip update checks (or env CROWDGPT_NO_UPDATE=1)")
    p.add_argument("--no-engram", action="store_true")
    p.add_argument(
        "--paradigm",
        default=os.environ.get("CROWDGPT_PARADIGM", ""),
        choices=("", "backprop", "solo", "relora", "dust", "mosaic"),
        help="v2 training paradigm (default backprop; per-paradigm knobs are env vars)",
    )
    p.add_argument(
        "--diloco-inner",
        type=int,
        default=int(os.environ.get("CROWDGPT_DILOCO_INNER", "0") or 0),
        help="DiLoCo inner steps per outer round (0 = sync every round, v1 behaviour)",
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--debug", action="store_true")
    p.add_argument(
        "--profile-log",
        default=None,
        metavar="PATH",
        help="profile each round into PATH: time per training section, memory over time, and what slows it down (or env CROWDGPT_PROFILE_LOG)",
    )
    p.add_argument("--tui", action="store_true", help="force the full-screen terminal dashboard in headless mode")
    p.add_argument("--no-tui", action="store_true", help="use plain log lines instead of the dashboard")
    p.add_argument("--doctor", action="store_true", help="run read-only environment diagnostics and exit")
    p.add_argument("--json", action="store_true", help="with --doctor, print the report as JSON")
    p.add_argument(
        "--repair",
        action="store_true",
        help="restore every file that differs from the signed release (the replaced copies are kept as <name>.bak), and exit",
    )
    p.add_argument("--web", action="store_true", help="serve the client UI over HTTP")
    p.add_argument("--no-browser", action="store_true", help="with --web on a desktop, don't open the browser")
    p.add_argument(
        "--web-autostart",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="with --web, start training after login (or env CROWDGPT_WEB_AUTOSTART; default on with --headless)",
    )
    p.add_argument("--web-host", default=None, help="web UI bind address (or env CROWDGPT_WEB_HOST; default 127.0.0.1)")
    p.add_argument("--web-port", type=int, default=None, help="web UI port (or env CROWDGPT_WEB_PORT; default 8765)")
    p.add_argument(
        "--web-auth",
        default=None,
        help="web UI auth mode: auto, token or none (or env CROWDGPT_WEB_AUTH; default auto)",
    )
    p.add_argument("--web-token", default=None, help="fixed web UI token, 16+ characters (or env CROWDGPT_WEB_TOKEN)")
    p.add_argument("--version", action="version", version=f"crowdgpt-client {launcher.CLIENT_VERSION}")
    args = p.parse_args()
    # The Docker entrypoint turns CROWDGPT_NO_UPDATE=1 into --no-update; read it here too for installs outside Docker.
    if update_policy._no_update_env():
        args.no_update = True
    if getattr(args, "paradigm", ""):
        os.environ["CROWDGPT_PARADIGM"] = str(args.paradigm)
    os.environ["CROWDGPT_DILOCO_INNER"] = str(int(getattr(args, "diloco_inner", 0) or 0))
    if args.json and not args.doctor:
        p.error("--json requires --doctor")
    if args.gpu is not None and args.gpus is not None:
        p.error("--gpu and --gpus cannot be combined")
    if args.gpu is not None:
        if args.gpu < 0:
            p.error("--gpu must be 0 or more")
        if not (args.headless or args.web or args.doctor or args.register or args.login):
            p.error("--gpu (or CROWDGPT_GPU) needs --headless or --web; the window has its own GPU selector")
        if args.backend in (
            "cpu",
            "mps",
            "directml",
            "burn-cuda",
            "burn-rocm",
            "burn-vulkan",
            "burn-metal",
            "rs-cuda",
            "rs-rocm",
            "rs-metal",
        ):
            p.error(f"--gpu picks a CUDA, ROCm or XPU device, not --backend {args.backend}")
        # One web UI per worker: without --web-port or CROWDGPT_WEB_PORT, GPU N listens on 8765 + N.
        if args.web and args.web_port is None and not os.environ.get("CROWDGPT_WEB_PORT", "").strip():
            args.web_port = 8765 + args.gpu
    if args.gpus is not None:
        try:
            gpu_pin._parse_gpus_spec(args.gpus)
        except ValueError as err:
            p.error(str(err))
        if not (args.headless or args.web or args.doctor or args.register or args.login):
            p.error("--gpus (or CROWDGPT_GPUS) needs --headless or --web")
        if args.backend in (
            "cpu",
            "mps",
            "directml",
            "burn-cuda",
            "burn-rocm",
            "burn-vulkan",
            "burn-metal",
            "rs-cuda",
            "rs-rocm",
            "rs-metal",
        ):
            p.error(f"--gpus picks CUDA, ROCm or XPU devices, not --backend {args.backend}")
    return args
