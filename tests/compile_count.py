"""Count the XLA programs a block compiles, on the hwoutils testbudget counter."""

import contextlib
from dataclasses import dataclass

import jax
from hwoutils.testbudget import compiles
from jax._src import compilation_cache


@dataclass
class Compiled:
    """Programs and backend seconds compiled inside a ``count_compiles`` block."""

    programs: int = 0
    seconds: float = 0.0


@contextlib.contextmanager
def count_compiles():
    """Yield a ``Compiled`` filled in when the block exits.

    Reuses the process-wide listeners of ``hwoutils.testbudget.compiles``. The
    persistent compilation cache is switched off inside the block: the test suite
    keeps it on, and a program loaded from it is not a compile, which would hide
    a recompile that only costs a trace and a load.
    """
    compiles.install()
    result = Compiled()
    was = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    compilation_cache.reset_cache()
    n0, s0 = compiles.compile_count(), compiles.compile_seconds()
    try:
        yield result
    finally:
        result.programs = compiles.compile_count() - n0
        result.seconds = compiles.compile_seconds() - s0
        jax.config.update("jax_enable_compilation_cache", was)
        compilation_cache.reset_cache()
