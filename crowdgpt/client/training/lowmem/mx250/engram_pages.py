"""Bound the temporary RAM for sparse CPU Engram updates. No change to Adam's rule."""

import io
import tempfile

import numpy as np
import torch

MIB = 1024**2
PAGE = 128
WORKSPACE = 12 * MIB


def plan(optim, param, grad):
    if grad.sparse_dim() != 1 or grad.dense_dim() != 1 or param.dtype != torch.float32:
        raise ValueError("Engram pages require row-sparse gradients and a CPU FP32 table.")
    n, dim = param.shape
    used = grad._indices()[0].unique()
    slots = optim.slot_of_row
    fresh = used.numel() if slots is None else int((slots[used] < 0).sum())
    live_pages = (optim.n + fresh + PAGE - 1) // PAGE
    existing = getattr(optim, "_engram_pages", None)
    old_pages = existing.pages if existing is not None else 0
    file_growth = max(0, live_pages - old_pages) * PAGE * dim * 8
    # Slot map, sorted sparse indices, bounded COO working sets, page buffers,
    # and additional allowance for allocator overhead. Existing grads are resident.
    ram = 2 * WORKSPACE + 32 * MIB + n * 8 + 160 * grad._nnz() + PAGE * dim * 4 * 12
    return ram, file_growth


class Pages:
    def __init__(self, dim):
        self.dim = dim
        self.files = (tempfile.TemporaryFile(), tempfile.TemporaryFile())  # noqa: SIM115 - kept on self
        self.pages = 0

    def read(self, page):
        pair = torch.empty((2, PAGE, self.dim), dtype=torch.float32)
        if page >= self.pages:
            return pair.zero_()
        for f, part in zip(self.files, pair):
            raw = memoryview(part.numpy()).cast("B")
            f.seek(page * len(raw))
            if f.readinto(raw) != len(raw):
                raise OSError("Truncated Engram moments")
        return pair

    def write(self, page, pair):
        for f, part in zip(self.files, pair):
            raw = memoryview(part.numpy()).cast("B")
            f.seek(page * len(raw))
            if f.write(raw) != len(raw):
                raise OSError("Incomplete Engram moments write")
        self.pages = max(self.pages, page + 1)

    def state(self, used):
        if not used:
            return None, None
        result = []
        for f in self.files:
            f.flush()
            # Standard checkpoint layout. Only map the used portion on demand.
            arr = np.memmap(f, mode="r+", dtype=np.float32, shape=(used, self.dim))
            result.append(torch.from_numpy(arr))
        return tuple(result)


@torch.no_grad()
def step(optim, *, scratch_bytes=WORKSPACE):
    (p,) = optim.params
    g = p.grad
    optim.t += 1
    if g is None or g._nnz() == 0:
        return
    dim = p.size(1)
    if getattr(optim, "_engram_pages", None) is None:
        store = Pages(dim)
        # Import standard optimizer checkpoint state, if present.
        if optim.n:
            for start in range(0, optim.n, PAGE):
                stop = min(start + PAGE, optim.n)
                pair = store.read(start // PAGE)
                for part, old in zip(pair, (optim.m, optim.v)):
                    part[: stop - start].copy_(old[start:stop])
                store.write(start // PAGE, pair)
        optim._engram_pages = store
        optim.m = optim.v = None
    store = optim._engram_pages
    if optim.slot_of_row is None:
        optim.slot_of_row = torch.full((len(p),), -1, dtype=torch.int64)
    rows = g._indices()[0]
    touched = rows.unique(sorted=True)
    fresh = touched[optim.slot_of_row[touched] < 0]
    optim.slot_of_row[fresh] = torch.arange(optim.n, optim.n + len(fresh))
    optim.n += len(fresh)

    pages = optim.slot_of_row[rows] // PAGE
    order = pages.argsort(stable=True)
    ids, counts = pages[order].unique_consecutive(return_counts=True)
    b1, b2 = optim.betas
    rate = optim.lr / (1 - b1**optim.t)
    corr2 = 1 - b2**optim.t
    offset = 0
    for page, count in zip(ids.tolist(), counts.tolist()):
        selection = order[offset : offset + count]
        offset += count
        pair = store.read(page)
        keys = rows[selection].unsqueeze(0)
        # All occurrences of a row land in one page. For heavily repeated rows,
        # bound the coalescing allocation by splitting only the feature dimension.
        width = max(1, min(dim, scratch_bytes // (16 * count)))
        for col in range(0, dim, width):
            span = slice(col, min(dim, col + width))
            vals = g._values()[:, span].index_select(0, selection)
            coo = torch.sparse_coo_tensor(keys, vals, (len(p), vals.size(1))).coalesce()
            unique = coo.indices()[0]
            vals = coo.values()
            local = optim.slot_of_row[unique] % PAGE
            m = pair[0, local, span]
            v = pair[1, local, span]
            m.mul_(b1).add_(vals, alpha=1 - b1)
            v.mul_(b2).addcmul_(vals, vals, value=1 - b2)
            pair[0, local, span] = m
            pair[1, local, span] = v
            denom = optim._sqrt_(v / corr2).add_(optim.eps)
            p[unique, span] = p[unique, span] - (m / denom) * rate
        store.write(page, pair)


def verify(cls):
    # Repeats, untouched rows, cross-page updates and native checkpoint import.
    rng = torch.Generator().manual_seed(3177)
    a = torch.nn.Parameter(torch.randn(450, 13, generator=rng))
    b = torch.nn.Parameter(a.detach().clone())
    ref, trial = cls([a]), cls([b])
    for i in range(4):
        rows = (torch.arange(210) + i * 65) % len(a)
        rows = torch.cat((rows, rows[::2], rows[:3].repeat(40)))
        val = torch.randn(len(rows), a.size(1), generator=rng)
        a.grad = torch.sparse_coo_tensor(rows[None], val, a.shape)
        b.grad = a.grad.clone()
        ref.step()
        if i == 0:
            trial.step()  # existing native state for the migration path
        else:
            step(trial, scratch_bytes=4096)
        torch.testing.assert_close(b, a, rtol=2e-6, atol=2e-7)
        if i:
            assert ref.t == trial.t and ref.n == trial.n
            torch.testing.assert_close(trial.slot_of_row, ref.slot_of_row, rtol=0, atol=0)
            for x, y in zip(trial._engram_pages.state(trial.n), (ref.m, ref.v)):
                torch.testing.assert_close(x, y[: ref.n], rtol=3e-6, atol=2e-7)
        if i == 2:
            stream = io.BytesIO()
            torch.save(trial.state_dict(), stream)
            stream.seek(0)
            trial = cls([b])
            trial.load_state_dict(torch.load(stream, weights_only=True))
