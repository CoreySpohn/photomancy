"""Static Bonferroni allocations for detector tests with stochastic acceptance."""

import ast
from dataclasses import dataclass
from math import fsum
from pathlib import Path

import ineedvalidation as vv
import pytest

TOTAL_LEVEL = 1e-3

# The sibling detector suite leaves 1.8e-5. Reserve at most 1.5e-5 here.
CAMPAIGN_LEVEL = 1.5e-5


@dataclass(frozen=True)
class Decision:
    """An individual decision and its total allocation across all tails."""

    name: str
    tails: int
    level: float

    @property
    def tail_level(self):
        """Return the per-tail probability allocation."""
        return self.level / self.tails


@dataclass(frozen=True)
class Allocation:
    """A static family with a level shared equally among its named decisions."""

    names: tuple[str, ...]
    tails: int
    level: float


# Keys also describe the literal parts of each registration in the test sources.
ALLOCATIONS = {
    "EMCCD flux coverage": Allocation(("EMCCD flux coverage",), 2, 1e-5),
    "EMCCD mean flux ratio": Allocation(("EMCCD mean flux ratio",), 2, 4e-6),
}
UNSPENT_LEVEL = TOTAL_LEVEL - fsum(row.level for row in ALLOCATIONS.values())


def register(name, *, tails, level):
    """Look up a decision without changing the budget during collection."""
    for row in ALLOCATIONS.values():
        if name in row.names:
            if tails != row.tails or level != row.level / len(row.names):
                raise ValueError(f"mismatched stochastic allocation for {name}")
            return Decision(name, tails, level)
    raise ValueError(f"unknown stochastic decision {name}")


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_stochastic_error_budget():
    """Sum all decisions, including tests collected in other processes."""
    names = [name for row in ALLOCATIONS.values() for name in row.names]
    assert len(names) == len(set(names))
    assert all(row.tails > 0 and row.level > 0 for row in ALLOCATIONS.values())
    assert (
        fsum(row.level for row in ALLOCATIONS.values()) <= CAMPAIGN_LEVEL <= TOTAL_LEVEL
    )


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_register_validates_each_request():
    """A misspelled generated name or changed per-cell budget must fail."""
    name = "EMCCD flux coverage"
    level = 1e-5
    with pytest.raises(ValueError, match="unknown"):
        register("unallocated coverage", tails=2, level=level)
    with pytest.raises(ValueError, match="mismatched"):
        register(name, tails=1, level=level)
    with pytest.raises(ValueError, match="mismatched"):
        register(name, tails=2, level=2 * level)


def _registration_names(arg):
    """Resolve a source literal or family pattern to its allocated names."""
    if isinstance(arg, ast.JoinedStr):
        pattern = "".join(
            part.value if isinstance(part, ast.Constant) else "{}"
            for part in arg.values
        )
        assert pattern in ALLOCATIONS, pattern
        return ALLOCATIONS[pattern].names
    assert isinstance(arg, ast.Constant) and isinstance(arg.value, str), ast.dump(arg)
    assert any(arg.value in row.names for row in ALLOCATIONS.values()), arg.value
    return (arg.value,)


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_registry_matches_test_sources():
    """Check direct, aliased and qualified registrations without importing callers."""
    used = set()
    registry = Path(__file__)
    for path in registry.parent.rglob("*.py"):
        if path == registry:
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        aliases = {"register"}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[-1] == registry.stem:
                    # Consumers must validate allocations through register().
                    assert all(a.name not in {"*", "ALLOCATIONS"} for a in node.names)
                    aliases.update(
                        a.asname or a.name for a in node.names if a.name == "register"
                    )
        calls = {
            node.func: node for node in ast.walk(tree) if isinstance(node, ast.Call)
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr != "ALLOCATIONS", path
            if not (
                (isinstance(node, ast.Name) and node.id in aliases)
                or (isinstance(node, ast.Attribute) and node.attr == "register")
            ):
                continue
            assert node in calls, (path, node.lineno, "indirect registration")
            call = calls[node]
            arg = (
                call.args[0]
                if call.args
                else next(kw.value for kw in call.keywords if kw.arg == "name")
            )
            names = _registration_names(arg)
            assert used.isdisjoint(names), (path, call.lineno, "duplicate allocation")
            used.update(names)
    assert used == {name for row in ALLOCATIONS.values() for name in row.names}
