"""Minimal torch stand-in for the Flash (Burn-only) install, where PyTorch is not installed.

The normal client imports torch from many modules, even though the Burn path never executes
PyTorch code. This stub only satisfies those imports; any real tensor operation should fail
clearly, and burn_backend marks every PyTorch backend unavailable when this stub is active.
"""

from __future__ import annotations

import sys
import types

ACTIVE = False


def _missing(name):
    def fail(*args, **kwargs):
        raise RuntimeError(f"PyTorch is not installed in this Flash/Burn-only install (tried torch.{name}).")

    return fail


class _NoGrad:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __call__(self, fn=None):
        return fn if fn is not None else self


def _decorator(fn=None, *args, **kwargs):
    if fn is not None and callable(fn) and not args and not kwargs:
        return fn
    return lambda wrapped: wrapped


def install():
    """Create and register the minimal torch module tree in sys.modules."""
    global ACTIVE
    ACTIVE = True
    existing = sys.modules.get("torch")
    if existing is not None and getattr(existing, "__crowdgpt_stub__", False):
        return existing

    torch = types.ModuleType("torch")
    torch.__crowdgpt_stub__ = True
    torch.__version__ = "0.0.0+crowdgpt-stub"

    class Tensor:
        pass

    class dtype:
        pass

    class Module:
        pass

    class Parameter:
        pass

    class Function:
        pass

    class Device:
        def __init__(self, *args, **kwargs):
            self.type = "cpu"
            self.index = None

    nn = types.ModuleType("torch.nn")
    nn.Module = Module
    nn.Parameter = Parameter
    functional = types.ModuleType("torch.nn.functional")
    nn.functional = functional

    checkpoint = types.ModuleType("torch.utils.checkpoint")
    checkpoint.checkpoint = _missing("utils.checkpoint.checkpoint")
    utils = types.ModuleType("torch.utils")
    utils.checkpoint = checkpoint

    autograd = types.ModuleType("torch.autograd")
    autograd.Function = Function
    compiler = types.ModuleType("torch.compiler")
    compiler.is_compiling = lambda: False
    dynamo = types.ModuleType("torch._dynamo")
    dynamo.disable = _decorator
    mps = types.ModuleType("torch.mps")
    library = types.ModuleType("torch.library")
    ops = types.ModuleType("torch.ops")

    version = types.SimpleNamespace(hip=None, cuda=None)
    cuda = types.SimpleNamespace(
        is_available=lambda: False,
        device_count=lambda: 0,
        current_device=lambda: 0,
        is_initialized=lambda: False,
        empty_cache=lambda: None,
        synchronize=lambda *a, **k: None,
        mem_get_info=lambda *a, **k: (0, 0),
        memory_reserved=lambda *a, **k: 0,
        get_device_properties=_missing("cuda.get_device_properties"),
    )
    backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
    xpu = types.SimpleNamespace(
        is_available=lambda: False,
        is_initialized=lambda: False,
        mem_get_info=lambda *a, **k: (0, 0),
    )

    torch.Tensor = Tensor
    torch.dtype = dtype
    torch.float32 = dtype()
    torch.bfloat16 = dtype()
    torch.float16 = dtype()
    torch.int64 = dtype()
    torch.long = dtype()
    torch.device = Device
    torch.no_grad = _NoGrad()
    torch.nn = nn
    torch.utils = utils
    torch.autograd = autograd
    torch.compiler = compiler
    torch._dynamo = dynamo
    torch.mps = mps
    torch.library = library
    torch.ops = ops
    torch.version = version
    torch.cuda = cuda
    torch.backends = backends
    torch.xpu = xpu

    modules = {
        "torch": torch,
        "torch.nn": nn,
        "torch.nn.functional": functional,
        "torch.utils": utils,
        "torch.utils.checkpoint": checkpoint,
        "torch.autograd": autograd,
        "torch.compiler": compiler,
        "torch._dynamo": dynamo,
        "torch.mps": mps,
        "torch.library": library,
        "torch.ops": ops,
    }
    sys.modules.update(modules)
    return torch
