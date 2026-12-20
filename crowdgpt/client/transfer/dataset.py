"""Streaming token-shard dataset."""

import json
import logging
import struct
import threading
import time

import numpy as np
import requests
import torch

from crowdgpt.client.core import config
from crowdgpt.client.transfer import client_headers, transport

log = logging.getLogger("client")


class StreamingShardDataset:
    STEPS_PER_SUBCHUNK = 500
    COHORT_MAX_SLICE = 64 * 1024 * 1024  # held in RAM as uint32 for the whole task; 4 094 steps at bs 2

    def __init__(
        self, repo_id, ci, ss=10 * 1024 * 1024, tps=65, slot=0, at=None, cohort_mode=False, steps=0, bs=0, token_bytes=4
    ):
        self.repo_id = repo_id
        self.ci = ci
        self.sub_size = ss
        self.tps = tps
        self.auth_token = at
        self.slot = int(slot)
        self.token_bytes = 2 if int(token_bytes or 4) == 2 else 4
        self.cohort_mode = cohort_mode
        self._fmt = "chunk_{:04d}.bin"
        self.chunk_size = self._discover(ci)
        # A cohort reads one slice for the whole task, so it is sized to the task (steps x bs windows) when that needs more than the server's slice
        if cohort_mode:
            self.sub_size = ss = self.cohort_slice_bytes(
                ss, self.chunk_size, tps, steps, bs, token_bytes=self.token_bytes
            )
        self.off = (slot % max(1, self.chunk_size // ss)) * ss
        self.data = None
        self.n = 0
        self.steps_used = 0  # whole sub-chunks only, never past the end of the file
        self._pos = 0
        self._perm = None
        self._pft = None
        self._pfr = None
        self._lock = threading.Lock()
        self._load(self.off)
        self._prefetch(self.off + ss)

    @classmethod
    def cohort_slice_bytes(cls, ss, chunk, tps, steps, bs, token_bytes=4):
        """Bytes for a cohort slice: steps x bs windows of tps tokens, rounded up to a whole MiB.

        Never below the server's slice (a 566-step bs-2 task keeps its 10 MiB, at the same offset),
        never above COHORT_MAX_SLICE (past that the reading order wraps into a fresh pass), never
        past the chunk. Every input comes from the task, so every member computes the same size.
        """
        mib = 1024 * 1024
        tb = 2 if int(token_bytes or 4) == 2 else 4
        try:
            need = max(0, int(steps)) * max(0, int(bs)) * int(tps) * tb
        except (TypeError, ValueError):
            need = 0
        need = -(-need // mib) * mib
        return max(1, min(int(chunk), max(int(ss), min(need, cls.COHORT_MAX_SLICE))))

    def _url(self):
        return f"{config.MODELDATA_ENDPOINT}/datasets/{self.repo_id}/resolve/main/chunks/" + self._fmt.format(self.ci)

    def _discover(self, idx):
        last = "no response"
        for fmt in ("chunk_{:04d}.bin", "chunk_{:d}.bin"):
            url = f"{config.MODELDATA_ENDPOINT}/datasets/{self.repo_id}/resolve/main/chunks/" + fmt.format(idx)
            for _ in range(2):
                try:
                    r = requests.head(url, allow_redirects=True, timeout=30)
                    if r.status_code == 200:
                        sz = int(r.headers.get("content-length", 0))
                        if sz > 0:
                            self._fmt = fmt
                            return sz
                        last = f"{url}: empty content-length"
                    else:
                        last = f"{url}: HTTP {r.status_code}"
                except requests.RequestException as e:
                    last = f"{url}: {e}"
                    time.sleep(1)
                log.warning("Data chunk lookup failed: %s", last)
        raise RuntimeError(f"No chunk {idx} ({last})")

    def _slice(self, off):
        end = min(off + self.sub_size, self.chunk_size) - 1
        return transport._fetch_with_retry(self._url(), headers={"Range": f"bytes={off}-{end}"}, timeout=120).content

    def _set(self, raw):
        tb = 2 if int(getattr(self, "token_bytes", 4) or 4) == 2 else 4
        dt = np.uint16 if tb == 2 else np.uint32
        usable = (len(raw) // tb) * tb
        tk = np.frombuffer(raw[:usable], dtype=dt)
        self.data = tk
        self.n = len(tk) // self.tps
        self.steps_used = 0
        self._perm = None

    def _load(self, off):
        self._set(self._slice(off))
        self.off = off

    def _prefetch(self, off):
        if off >= self.chunk_size or self.cohort_mode:
            return  # a cohort never advances: the next slice would be downloaded for nothing
        with self._lock:
            self._pfr = None

        def w():
            try:
                r = self._slice(off)
                with self._lock:
                    self._pfr = (off, r)
            except Exception:
                pass

        self._pft = threading.Thread(target=w, daemon=True)
        self._pft.start()

    def needs_new_subchunk(self, bs=1):
        """Should we move to the next slice of this chunk?

        A cohort never advances: every pool member must read the identical bytes, or the
        cross-check compares two different shards and its distance means nothing.

        Outside a cohort, advance once this slice has been traversed once. A fixed 500 steps
        was right while every slice was 10 MiB -- 2 619 392 tokens, 639 steps at bs=2 x 2048 --
        but the coordinator now sizes the slice to the pool's own step budget, so a 500-step
        cut would abandon the tail of a bigger slice (and, before, over-read a small one).
        """
        if self.n == 0:
            return True
        if self.cohort_mode:
            return False
        cover = max(1, int(self.n) // max(1, int(bs)))  # windows in the slice / windows per step
        return self.steps_used >= cover

    def advance(self, srv=None, fmt="bf16"):
        no = self.off + self.sub_size
        if no < self.chunk_size:
            if self._pft:
                self._pft.join(timeout=120)
                self._pft = None
            with self._lock:
                r = self._pfr
                self._pfr = None
            if r and r[0] == no:
                self.off = no
                self._set(r[1])
            else:
                self._load(no)
            self._prefetch(no + self.sub_size)
            return True
        self._req(srv, fmt)
        self.chunk_size = self._discover(self.ci)
        self.off = 0
        self._load(0)
        self._prefetch(self.sub_size)
        return True

    def _req(self, srv, fmt="bf16"):
        if not srv or self.cohort_mode:
            return False
        try:
            h = {"Authorization": f"Bearer {self.auth_token}"} if self.auth_token else {}
            r = requests.get(
                f"{srv}/fl/task?format={fmt}&skip_weights=true",
                headers={**h, **client_headers._hardware_headers()},
                timeout=30,
            )
            if r.status_code != 200:
                return False
            ct = (r.headers.get("content-type") or "").lower()
            if "json" in ct:
                md = r.json()
            else:
                raw = r.content
                if len(raw) < 4:
                    return False
                ml = struct.unpack("<I", raw[:4])[0]
                if len(raw) < 4 + ml:
                    return False
                md = json.loads(raw[4 : 4 + ml].decode())
            ni = md.get("datasetConfig", {}).get("chunkIdx", self.ci)
            if ni != self.ci:
                self.ci = ni
                return True
        except Exception:
            pass
        return False

    def _cohort_windows(self, pos, bs):
        """Entries pos..pos+bs-1 of the cohort's reading order over the slice's windows.

        Each pass over the slice is a fresh permutation, so a task sees every window once before
        any repeats (drawing with replacement left ~34% of a 566-step task's windows as repeats).
        Seeded from the slot -- the cohort seed -- and the pass number through the legacy
        RandomState, whose stream numpy keeps stable across versions: members on different numpy
        builds must still pick the same windows in the same order.
        """
        out = np.empty(bs, dtype=np.int64)
        for i in range(bs):
            ep, j = divmod(pos + i, self.n)
            if self._perm is None or self._perm[0] != ep:
                self._perm = (ep, np.random.RandomState([self.slot & 0xFFFFFFFF, ep & 0xFFFFFFFF]).permutation(self.n))
            out[i] = self._perm[1][j]
        return out

    def get_batch(self, bs, seed=None, step=None):
        """bs windows as (inputs, targets).

        Outside a cohort the windows are drawn at random from `seed`. In a cohort `seed` is unused:
        micro-step k takes entries k*bs.. of the cohort's reading order (`_cohort_windows`), so two
        members with the same seed and bs read identical batches. Pass `step` so a unit resumed from
        a checkpoint continues at its own step; without it each call takes the next bs entries.
        """
        if self.data is None or self.n == 0:
            self.advance()
        self.steps_used += 1
        if self.cohort_mode:
            p = self._pos if step is None else int(step) * bs
            self._pos = p + bs
            s = self._cohort_windows(p, bs) * self.tps
        else:
            rng = np.random.RandomState(seed)
            s = rng.randint(0, self.n, size=bs) * self.tps
        inp = np.stack([self.data[x : x + self.tps - 1] for x in s])
        tgt = np.stack([self.data[x + 1 : x + self.tps] for x in s])
        return torch.tensor(inp.astype(np.int64, copy=False), dtype=torch.long), torch.tensor(
            tgt.astype(np.int64, copy=False), dtype=torch.long
        )
