"""Golden path: contributing training anonymously (`--anon`).

Tests the complete anonymous volunteer journey from an installed client:
  * Standard anonymous round with file logging disabled (`CROWDGPT_LOG_FILE=0`) — verifies zero
    Authorization headers, zero log file created, valid SPK2 delta uploaded, clean exit 0.
  * Anonymous round with file logging enabled (`CROWDGPT_LOG_FILE=1`) — verifies `0o600` log file.
  * Resilience: HF weight download 500 -> coordinator inline weight stream fallback; direct submit
    503 -> chunked async finalize + status poll; multi-round (`--rounds 2`) across `X-Status: wait`.
  * Preflight & failure modes: `--dry-run` (ok and refused), coordinator refusal 403 (exit 7),
    update required 426 (exit 7), upload rejection 422 (clean finish without hang).
"""

from __future__ import annotations

import concurrent.futures
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from support import golden_path


@unittest.skipUnless(golden_path.FULL_STACK, "needs torch, numpy, safetensors, and requests")
class AnonymousContributionGoldenPathTests(unittest.TestCase):
    """End-to-end anonymous (`--anon`) contribution journeys from a temp-HOME installation."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="crowdgpt-gp-anon-")
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.cfg, cls.weights, cls.shard, cls.geometry = golden_path.build_tiny_artifacts(cls.root)

        scenarios = {
            "anon_nolog": cls._run_anon_nolog,
            "anon_with_log": cls._run_anon_with_log,
            "hf_fallback": cls._run_hf_fallback,
            "submit_503_chunked": cls._run_submit_503_chunked,
            "multi_round_wait": cls._run_multi_round_wait,
            "refused_403": cls._run_refused_403,
            "update_426": cls._run_update_426,
            "submit_422": cls._run_submit_422,
            "dry_run": cls._run_dry_run,
        }
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
            futs = {name: pool.submit(fn) for name, fn in scenarios.items()}
            cls.out = {name: f.result() for name, f in futs.items()}

    @classmethod
    def _fresh_install(cls, name: str) -> tuple[Path, Path]:
        home = cls.root / f"home-{name}"
        home.mkdir(parents=True, exist_ok=True)
        return home, golden_path.install_into_temp_home(home)

    @classmethod
    def _run_one(cls, name: str, *, scenario="ok", log_file="0", extra_args=(), overrides=None):
        home, app = cls._fresh_install(name)
        coord = golden_path.start_coordinator(cls.cfg, cls.weights, cls.shard, cls.geometry, scenario=scenario)
        try:
            env = {"HOME": str(home), "CROWDGPT_MODELDATA_ENDPOINT": coord.url, "CROWDGPT_LOG_FILE": log_file}
            cli = [
                "--headless",
                "--anon",
                "--no-update",
                "--no-tui",
                "--no-tokenizer",
                "--backend",
                "cpu",
                "--server",
                coord.url,
                *extra_args,
            ]
            rc, lines = golden_path.run_installed_client(app, cli, env_extra=env, overrides=overrides)
            log_path = app / "logs" / "client.log"
            return {
                "rc": rc,
                "lines": lines,
                "submissions": list(coord.submissions),
                "problems": list(coord.problems),
                "auth_headers": list(coord.auth_headers),
                "paths": coord.paths(),
                "requests": list(coord.requests),
                "log_exists": log_path.is_file(),
                "log_mode": (log_path.stat().st_mode & 0o777) if log_path.is_file() else None,
            }
        finally:
            coord.stop()

    @classmethod
    def _run_anon_nolog(cls):
        return cls._run_one("nolog", extra_args=["--rounds", "1"], log_file="0")

    @classmethod
    def _run_anon_with_log(cls):
        return cls._run_one("with-log", extra_args=["--rounds", "1"], log_file="1")

    @classmethod
    def _run_hf_fallback(cls):
        return cls._run_one("hf-fallback", scenario="hf-fallback", extra_args=["--rounds", "1"])

    @classmethod
    def _run_submit_503_chunked(cls):
        return cls._run_one(
            "submit-503",
            scenario="submit-503",
            extra_args=["--rounds", "1"],
            overrides={"UPLOAD_CHUNK_BYTES": 256 * 1024},
        )

    @classmethod
    def _run_multi_round_wait(cls):
        return cls._run_one("multi-wait", scenario="wait-header", extra_args=["--rounds", "2"])

    @classmethod
    def _run_refused_403(cls):
        return cls._run_one("refused-403", scenario="refused", extra_args=["--rounds", "1"])

    @classmethod
    def _run_update_426(cls):
        return cls._run_one("update-426", scenario="update-required", extra_args=["--rounds", "1"])

    @classmethod
    def _run_submit_422(cls):
        return cls._run_one("submit-422", scenario="submit-422", extra_args=["--rounds", "1"])

    @classmethod
    def _run_dry_run(cls):
        ok = cls._run_one("dry-ok", scenario="ok", extra_args=["--dry-run"])
        ref = cls._run_one("dry-ref", scenario="refused", extra_args=["--dry-run"])
        return {"ok": ok, "ref": ref}

    def test_anonymous_without_file_logging_trains_cleanly(self):
        r = self.out["anon_nolog"]
        self.assertEqual(r["rc"], 0, "\n".join(r["lines"][-30:]))
        self.assertEqual(r["problems"], [])
        self.assertEqual(len(r["submissions"]), 1)
        self.assertEqual(r["submissions"][0]["problems"], [])
        self.assertTrue(all(h is None for _, _, h in r["auth_headers"]))
        self.assertFalse(r["log_exists"])

    def test_anonymous_with_file_logging_writes_private_log(self):
        r = self.out["anon_with_log"]
        self.assertEqual(r["rc"], 0, "\n".join(r["lines"][-30:]))
        self.assertEqual(len(r["submissions"]), 1)
        self.assertTrue(r["log_exists"])
        if os.name != "nt":
            self.assertEqual(r["log_mode"], 0o600)

    def test_hf_weight_failure_falls_back_to_coordinator_inline_stream(self):
        r = self.out["hf_fallback"]
        self.assertEqual(r["rc"], 0, "\n".join(r["lines"][-30:]))
        self.assertEqual(r["problems"], [])
        self.assertEqual(len(r["submissions"]), 1)
        self.assertEqual(r["submissions"][0]["problems"], [])
        self.assertTrue(any("Falling back to coordinator weight stream" in ln for ln in r["lines"]))

    def test_direct_submit_503_falls_back_to_chunked_async_upload(self):
        r = self.out["submit_503_chunked"]
        self.assertEqual(r["rc"], 0, "\n".join(r["lines"][-30:]))
        self.assertEqual(r["problems"], [])
        self.assertEqual(len(r["submissions"]), 1)
        sub = r["submissions"][0]
        self.assertTrue(sub["via"].startswith("chunked"))
        self.assertEqual((sub["finalize"], sub["collected"]), ("async", True))
        self.assertIn("GET /fl/submit/status", r["paths"])

    def test_multi_round_recovers_from_wait_header_and_trains_both_rounds(self):
        r = self.out["multi_round_wait"]
        self.assertEqual(r["rc"], 0, "\n".join(r["lines"][-30:]))
        self.assertEqual(r["problems"], [])
        self.assertEqual(len(r["submissions"]), 2)
        self.assertTrue(all(s["problems"] == [] for s in r["submissions"]))

    def test_refused_403_and_update_426_exit_7_without_training(self):
        self.assertEqual((self.out["refused_403"]["rc"], self.out["refused_403"]["submissions"]), (7, []))
        self.assertEqual((self.out["update_426"]["rc"], self.out["update_426"]["submissions"]), (7, []))

    def test_upload_rejected_422_exits_cleanly_without_hanging(self):
        r = self.out["submit_422"]
        self.assertEqual(r["rc"], 0, "\n".join(r["lines"][-30:]))
        self.assertEqual(r["submissions"], [])
        self.assertTrue(any(m == "POST" and p == "/fl/submit" and st == 422 for m, p, st in r["requests"]))

    def test_dry_run_checks_task_without_training(self):
        r = self.out["dry_run"]
        self.assertEqual((r["ok"]["rc"], len(r["ok"]["submissions"])), (0, 0))
        self.assertEqual((r["ref"]["rc"], len(r["ref"]["submissions"])), (7, 0))


if __name__ == "__main__":
    unittest.main()
