#!/usr/bin/env python3
"""Run the client through one complete round offline, against a fake coordinator on localhost.

    python3 tools/offline_round.py                      # small model on the CPU, a few seconds
    python3 tools/offline_round.py --profile full       # the real model, from the cached weights
    python3 tools/offline_round.py --scenario bad-chunk # a round where the coordinator misbehaves
    python3 tools/offline_round.py --help

It needs the client's own Python environment (torch, numpy, requests, safetensors).

What happens, in order:

 1. A copy of client.py and the files it loads (crowd_*.py, crowdgpt_ng/, client.html, the signed
    manifest) is made in a temporary folder, so the run has its own checkpoints/ and never touches
    a saved session, the weight cache or the logs of this checkout.
 2. Base weights and a token shard are prepared: generated from a seed (`tiny`), or the real
    weights found in checkpoints/hf_weights/blobs with a generated shard (`full`).
 3. A fake coordinator starts on 127.0.0.1 (tools/fake_coordinator.py). It also stands in
    for Hugging Face: the client is pointed at it with HF_ENDPOINT.
 4. The unmodified client runs one round in a child process: round status, task, weights, shard,
    training, delta encoding, upload. For `tiny`, the model sizes are overridden in that process.
 5. The fake coordinator decodes the uploaded delta and compares it with the task it handed out.
 6. A summary is printed; the exit status is 0 only if every check passed.

Nothing leaves the machine: the child process is given no credentials and the only server it is
told about is the local one. The fake coordinator is written from what the client expects, so this
shows that the client's whole path works, not that the real coordinator would accept the result.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent

# The real vocabulary is kept (the shard holds real token ids); everything else is shrunk.
TINY = dict(DIM=32, N_LAYERS=2, N_HEADS=4, N_KV_HEADS=2, HEAD_DIM=8, MLP_HIDDEN=64, MAX_SEQ_LEN=64, ENG_NUM_BUCKETS=4099)
MODEL_SEED = 20261209
CREATED_AT = 1796842144292        # fixed: the embedding projection's schedule depends on the task's date
REVISION = "offline"
SHARD_REPO = "offline/shard"
CHUNKED = dict(MAX_DIRECT_UPLOAD_BYTES=0, UPLOAD_CHUNK_BYTES=256 * 1024)
REFUSALS = ("refused", "update-required")


def apply_overrides(client, overrides):
    """Set values of client.py's module globals and recompute the sizes derived from them."""
    for name, value in overrides.items():
        if not hasattr(client, name): raise SystemExit(f"client.py has no setting named {name}")
        setattr(client, name, value)
    client.MODEL_CONFIG.update(dim=client.DIM, nLayers=client.N_LAYERS, nHeads=client.N_HEADS, nKvHeads=client.N_KV_HEADS,
                               headDim=client.HEAD_DIM, maxSeqLen=client.MAX_SEQ_LEN, mlpHidden=client.MLP_HIDDEN)
    client.EXPECTED_MODEL_SIZE = client._calc_model_size()
    client.EXPECTED_ENGRAM_SIZE = client.ENG_NUM_BUCKETS * client.DIM
    client.EXPECTED_MODEL_BYTES = client.EXPECTED_MODEL_SIZE * 2
    client.EXPECTED_ENGRAM_BYTES = client.EXPECTED_ENGRAM_SIZE * 2
    client.EXPECTED_WEIGHT_BYTES = client.EXPECTED_MODEL_BYTES + client.EXPECTED_ENGRAM_BYTES


def copy_client(dest):
    """Copy client.py and what it loads from this checkout into `dest`, laid out as in the checkout."""
    dest = Path(dest)
    for name in ["client.py", "client.html"] + sorted(p.name for p in REPO.glob("crowd_*.py")):
        shutil.copy(REPO / name, dest / name)
    shutil.copytree(REPO / "crowdgpt_ng", dest / "crowdgpt_ng", ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)
    (dest / "docs").mkdir(exist_ok=True)
    for name in ("version.txt", "version.txt.sig", "logo-black.svg", "logo-white.svg"):
        if (REPO / "docs" / name).is_file(): shutil.copy(REPO / "docs" / name, dest / "docs" / name)


# ---------------------------------------------------------------- child processes (the client's copy)

def _enter_copy(copy_dir, overrides):
    """Make the copy in `copy_dir` the one that is imported, with the overrides applied first. Returns client."""
    sys.path[:] = [str(copy_dir)] + [p for p in sys.path if Path(p or ".").resolve() != HERE]
    import client
    apply_overrides(client, overrides)
    return client


def child_prepare(copy_dir, overrides, out_dir, write_weights):
    """Print the geometry of the (overridden) model as one JSON line; with `write_weights`, also write
    seeded base weights for it, in the layout the client loads."""
    sys.argv = ["client.py", "--headless", "--no-update"]
    client = _enter_copy(copy_dir, overrides)
    geometry = {"model_size": client.EXPECTED_MODEL_SIZE, "engram_rows": client.ENG_NUM_BUCKETS, "dim": client.DIM,
                "max_seq_len": client.MAX_SEQ_LEN, "vocab_size": client.VOCAB_SIZE, "hf_repo": client.HF_MODEL_REPO_ID,
                "model_config": client.MODEL_CONFIG}
    if write_weights == "1":
        import torch
        from safetensors.torch import save_file
        client.train_device = torch.device("cpu"); client.train_backend = "CPU"
        torch.manual_seed(MODEL_SEED)
        model = client.SotaGPT("CPU", client.train_device, gpu_layers=0, bs=2, sl=client.MAX_SEQ_LEN)
        flat = torch.cat([p.detach().reshape(-1) for n, p in model.named_parameters() if client._is_server_param(n, {})])
        assert flat.numel() == client.EXPECTED_MODEL_SIZE, (flat.numel(), client.EXPECTED_MODEL_SIZE)
        engram = model.engram.table.weight.detach().reshape(-1)
        assert engram.numel() == client.EXPECTED_ENGRAM_SIZE, (engram.numel(), client.EXPECTED_ENGRAM_SIZE)
        save_file({"weights": flat.to(torch.bfloat16).contiguous()}, str(Path(out_dir) / "model_bf16.safetensors"))
        save_file({"weights": engram.to(torch.bfloat16).contiguous()}, str(Path(out_dir) / "engram_bf16.safetensors"))
    print("GEOMETRY " + json.dumps(geometry)); sys.stdout.flush(); os._exit(0)   # the client's background threads must not keep this helper alive


def child_client(copy_dir, overrides, client_args):
    """Run the client's own `if __name__ == "__main__"` block, taken from the copy's source, after the overrides."""
    import ast
    sys.argv = ["client.py"] + client_args
    client = _enter_copy(copy_dir, overrides)
    tree = ast.parse(Path(client.__file__).read_text(encoding="utf-8"))
    blocks = [n for n in tree.body if isinstance(n, ast.If) and ast.unparse(n.test).replace("'", '"') == '__name__ == "__main__"']
    if not blocks: raise SystemExit('client.py has no `if __name__ == "__main__"` block to run')
    client.__dict__["__name__"] = "__main__"
    exec(compile(ast.Module(body=[blocks[-1]], type_ignores=[]), client.__file__, "exec"), client.__dict__)


# ---------------------------------------------------------------- the launcher

def _child(mode, copy_dir, overrides, *rest, env, on_line=None, timeout=None):
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), mode, str(copy_dir), json.dumps(overrides), *rest]
    proc = subprocess.Popen(cmd, env=env, cwd=str(copy_dir), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
    lines = []; deadline = None if timeout is None else time.monotonic() + timeout
    import threading
    def pump():
        for line in proc.stdout:
            line = line.rstrip("\n"); lines.append(line)
            if on_line: on_line(line)
    reader = threading.Thread(target=pump, daemon=True); reader.start()
    timed_out = False
    while proc.poll() is None:
        if deadline is not None and time.monotonic() > deadline:
            proc.kill(); timed_out = True; break
        time.sleep(0.1)
    proc.wait(); reader.join(5)
    return (None if timed_out else proc.returncode), lines


def _find_cached_weights(weights_dir):
    """The newest complete model and engram blobs of the client's weight cache: {role: (path, sha256, size)}."""
    found = {}
    for role in ("model", "engram"):
        best = None
        for path in Path(weights_dir).glob(f"{role}__*__*.safetensors"):
            _role, cid, size = path.stem.split("__")
            if len(cid) == 64 and size.isdigit() and path.stat().st_size == int(size) and (best is None or path.stat().st_mtime > best[0].stat().st_mtime):
                best = (path, cid, int(size))
        if best is None:
            raise SystemExit(f"no cached {role} weights in {weights_dir}: run the client once so that it downloads them, "
                             "or pass --weights-dir, or use --profile tiny")
        found[role] = best
    return found


def _write_shard(path, windows, tokens_per_sample, vocab, seed):
    import numpy as np
    np.random.RandomState(seed).randint(0, vocab, size=windows * tokens_per_sample, dtype=np.uint32).tofile(path)


def run(profile="tiny", scenario="ok", backend=None, steps=None, batch_size=2, accum=4, codec="sparse", upload="direct",
        autocast=None, seed=1234, weights_dir=None, client_args=(), timeout=None, keep=False, out=print, show_client=True):
    """One offline round. Returns a dict; its "ok" says whether every check passed."""
    if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
    if str(REPO) not in sys.path: sys.path.insert(0, str(REPO))     # the fake coordinator decodes with crowd_sparse.py
    import fake_coordinator

    if scenario not in fake_coordinator.SCENARIOS: raise SystemExit(f"unknown scenario {scenario!r}")
    overrides = dict(TINY) if profile == "tiny" else {}
    if upload == "chunked" or scenario == "bad-chunk": overrides.update(CHUNKED)
    elif scenario == "submit-503": overrides.update(UPLOAD_CHUNK_BYTES=CHUNKED["UPLOAD_CHUNK_BYTES"])
    if profile == "full" and "UPLOAD_CHUNK_BYTES" in overrides: overrides["UPLOAD_CHUNK_BYTES"] = 8 * 1024 * 1024
    backend = backend or ("cpu" if profile == "tiny" else None)
    steps = int(steps or (16 if profile == "tiny" else 8))
    autocast = autocast or ("fp32" if (profile == "tiny" or backend == "cpu") else "bf16")
    timeout = timeout or (600 if profile == "tiny" else 3600)

    started = time.monotonic()
    copy_dir = Path(tempfile.mkdtemp(prefix="crowdgpt-offline-", suffix="-client"))
    data_dir = copy_dir / "offline-data"; data_dir.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("CROWDGPT_")}
    env.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    result = {"ok": False, "profile": profile, "scenario": scenario, "failures": [], "folder": str(copy_dir)}
    fail = result["failures"].append
    coordinator = None
    try:
        out(f"[1/6] Client copied to {copy_dir}")
        copy_client(copy_dir)

        code, lines = _child("_prepare", copy_dir, overrides, str(data_dir), "1" if profile == "tiny" else "0", env=env, timeout=300)
        found = [json.loads(line[len("GEOMETRY "):]) for line in lines if line.startswith("GEOMETRY ")]
        if code != 0 or not found:
            raise SystemExit("could not read the model's geometry" + (" and generate the weights" if profile == "tiny" else "") + ":\n" + "\n".join(lines[-30:]))
        info = found[-1]
        geometry = (info["model_size"], info["engram_rows"], info["dim"])
        tokens_per_sample = info["max_seq_len"] + 1; hf_repo = info["hf_repo"]
        if profile == "tiny":
            weights = {role: (data_dir / f"{role}_bf16.safetensors",) for role in ("model", "engram")}
            weights = {role: (p[0], fake_coordinator.sha256_file(p[0]), p[0].stat().st_size) for role, p in weights.items()}
        else:
            weights = _find_cached_weights(weights_dir or REPO / "checkpoints" / "hf_weights" / "blobs")
            blobs = copy_dir / "checkpoints" / "hf_weights" / "blobs"; blobs.mkdir(parents=True)
            for role, (path, cid, size) in weights.items():
                try: os.symlink(path, blobs / path.name)      # already "cached": 2 GB are not copied
                except OSError: pass                          # no symlinks here: the client downloads them from localhost
        windows = max(64, steps * batch_size * 2)
        shard = data_dir / "chunk_0000.bin"
        _write_shard(shard, windows, tokens_per_sample, info["vocab_size"], seed)
        out(f"[2/6] Weights: {geometry[0]:,} values ({profile}); shard: {windows} windows of {tokens_per_sample} tokens")

        files = {f"/datasets/{SHARD_REPO}/resolve/main/chunks/chunk_0000.bin": shard}
        weight_files = {}
        for role, (path, sha, size) in weights.items():
            url_path = f"/{hf_repo}/resolve/{REVISION}/{role}_bf16.safetensors"
            files[url_path] = path
            weight_files[role] = {"path": f"{role}_bf16.safetensors", "url_path": url_path, "sha256": sha, "size": size,
                                  "dtype": "bf16", "layout": "flat", "tensorKey": "weights"}
        task = {
            "taskId": f"round_1_offline_{seed}", "currentRound": 1, "globalStep": 0, "createdAt": CREATED_AT, "weightFormat": "bf16",
            "modelSize": geometry[0], "engramParams": geometry[1] * geometry[2], "modelConfig": dict(info["model_config"]),
            "crossCheck": {"enabled": True, "cohortSize": 1, "cohortPosition": 1, "targetSeed": seed, "targetLocalSteps": steps,
                           "targetBatchSize": batch_size, "targetAccumSteps": accum, "targetAutocast": autocast,
                           "targetOptimizer": "adamw_fp32", "targetLr": 1e-4, "targetWarmupSteps": 2,
                           "targetDeltaCodec": "sparse" if codec == "sparse" else "off",
                           **({"targetSparseFrac": 0.03125} if codec == "sparse" else {})},
            "datasetConfig": {"repoId": SHARD_REPO, "chunkIdx": 0, "epoch": 0, "subChunkSize": 10 * 1024 * 1024, "tokenBytes": 4,
                              "tokensPerSample": tokens_per_sample, "totalChunks": 1},
            "shardConfig": {"shardId": "offline", "slot": 0, "total": 1},
            "roundConfig": {"maxHours": 3.0, "targetDurationHours": 3.0},
            "weights": {"source": "huggingface", "format": "bf16", "repo": hf_repo, "revision": REVISION, "step": 0,
                        "files": weight_files},
        }
        coordinator = fake_coordinator.FakeCoordinator(task, files, geometry, scenario=scenario, revision=REVISION)
        if profile == "full":        # the cache names each blob by its hash: no need to hash 2 GB again
            for role, (path, sha, size) in weights.items(): coordinator._etags[path] = sha
        url = coordinator.start()
        for info in weight_files.values(): info["url"] = url + info.pop("url_path")
        out(f"[3/6] Fake coordinator listening on {url} (scenario: {scenario}, {fake_coordinator.SCENARIOS[scenario]})")

        env["HF_ENDPOINT"] = url
        args = ["--headless", "--anon", "--no-update", "--no-tui", "--no-tokenizer", "--rounds", "1", "--server", url]
        if backend: args += ["--backend", backend]
        args += list(client_args)
        out(f"[4/6] Client: {' '.join(args)}")
        code, lines = _child("_client", copy_dir, overrides, *args, env=env, timeout=timeout,
                             on_line=(lambda line: out("      | " + line)) if show_client else None)
        result.update(client_exit=code, client_log=lines)

        out("[5/6] Checks")
        expect_refusal = scenario in REFUSALS
        if code is None: fail(f"the client did not finish within {timeout} s")
        elif code != (7 if expect_refusal else 0): fail(f"the client exited with status {code}, expected {7 if expect_refusal else 0}")
        for problem in coordinator.problems: fail(problem)
        submissions = coordinator.submissions
        if expect_refusal:
            if submissions: fail("the client uploaded a delta although the coordinator refused it")
        elif len(submissions) != 1: fail(f"{len(submissions)} deltas were uploaded, expected 1")
        else:
            sub = submissions[0]
            for problem in sub["problems"]: fail("delta: " + problem)
            if scenario in ("submit-503", "bad-chunk") or upload == "chunked":
                if not sub["via"].startswith("chunked"): fail(f"the delta arrived by {sub['via']} upload, expected chunked")
            elif sub["via"] != "direct": fail(f"the delta arrived by {sub['via']} upload, expected direct")
            result["submission"] = {"via": sub["via"], **sub["report"]}
        result.update(requests=coordinator.paths(), ok=not result["failures"], seconds=round(time.monotonic() - started, 1))
    finally:
        if coordinator: coordinator.stop()
        if keep: out(f"      kept: {copy_dir}")
        else: shutil.rmtree(copy_dir, ignore_errors=True)

    out("[6/6] Summary")
    out("      requests, in order of first appearance:")
    for line in result.get("requests", []): out("        " + line)
    sub = result.get("submission")
    if sub:
        meta = sub["meta"]
        out(f"      trained:  {meta['actualSteps']} steps, {meta['optimizerSteps']} optimizer steps, loss {meta['loss']:.4f} (last {meta['lastLoss']:.4f})")
        out(f"      delta:    {sub['bytes']:,} bytes by {sub['via']} upload, {sub['base']['container']} with {sub['base']['entries']:,} entries, "
            f"{sub['engram_rows']:,} engram rows")
        out(f"      payload sha256: {sub['payload_sha256']}")
    for failure in result["failures"]: out("      FAILED: " + failure)
    out(f"      {'PASSED' if result['ok'] else 'FAILED'} in {result.get('seconds', 0)} s")
    return result


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["_prepare"]: return child_prepare(argv[1], json.loads(argv[2]), argv[3], argv[4])
    if argv[:1] == ["_client"]: return child_client(argv[1], json.loads(argv[2]), argv[3:])
    if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
    from fake_coordinator import SCENARIOS
    p = argparse.ArgumentParser(prog="tools/offline_round.py", formatter_class=argparse.RawDescriptionHelpFormatter,
                                description="Run the client through one complete round offline, against a fake coordinator on localhost.",
                                epilog="scenarios:\n" + "\n".join(f"  {name:16} {text}" for name, text in SCENARIOS.items())
                                       + "\n\nArguments after -- are passed to the client, for example: -- --gpu 1")
    p.add_argument("--profile", choices=["tiny", "full"], default="tiny",
                   help="tiny: a small seeded model on the CPU (default). full: the real model, from the weights the client has cached")
    p.add_argument("--scenario", choices=list(SCENARIOS), default="ok")
    p.add_argument("--backend", default=None, help="the client's --backend (default: cpu for tiny, the client's own choice for full)")
    p.add_argument("--steps", type=int, default=None, help="training steps of the task (default: 16 for tiny, 8 for full)")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--accum", type=int, default=4, help="steps per optimizer step")
    p.add_argument("--codec", choices=["sparse", "dense"], default="sparse", help="delta codec the task asks for")
    p.add_argument("--upload", choices=["direct", "chunked"], default="direct")
    p.add_argument("--autocast", choices=["fp32", "bf16", "any"], default=None, help="precision the task asks for (default: fp32 on the CPU, bf16 otherwise)")
    p.add_argument("--seed", type=int, default=1234, help="the task's seed; it also generates the shard")
    p.add_argument("--weights-dir", default=None, help="full: folder holding model__<sha256>__<size>.safetensors (default: checkpoints/hf_weights/blobs)")
    p.add_argument("--timeout", type=int, default=None, help="seconds the client may run")
    p.add_argument("--keep", action="store_true", help="keep the temporary folder (client copy, weights, shard, logs)")
    p.add_argument("--quiet", action="store_true", help="do not print the client's own output")
    p.add_argument("--json", default=None, metavar="PATH", help="also write the result to this file")
    client_args = []
    if "--" in argv: client_args = argv[argv.index("--") + 1:]; argv = argv[:argv.index("--")]
    a = p.parse_args(argv)
    result = run(profile=a.profile, scenario=a.scenario, backend=a.backend, steps=a.steps, batch_size=a.batch_size, accum=a.accum,
                 codec=a.codec, upload=a.upload, autocast=a.autocast, seed=a.seed, weights_dir=a.weights_dir, client_args=client_args,
                 timeout=a.timeout, keep=a.keep, show_client=not a.quiet)
    if a.json: Path(a.json).write_text(json.dumps(result, indent=1) + "\n")
    sys.exit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
