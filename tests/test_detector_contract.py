"""Production code asks a detector for what it declares, never for what kind it is."""

import ast
from pathlib import Path

import ineedvalidation as vv
import pytest


def _attr(node, name):
    return isinstance(node, ast.Attribute) and node.attr == name


def _literal_string(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _literal_string(node.left), _literal_string(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def _attributes(node):
    return _attr(node, "__dict__") or (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "vars"
    )


def _reads_flag(node, constants):
    def flag(key):
        return _literal_string(key) == "photon_counting" or (
            isinstance(key, ast.Name) and key.id in constants
        )

    if isinstance(node, ast.Attribute):
        return node.attr == "photon_counting" and isinstance(node.ctx, ast.Load)
    if isinstance(node, ast.Subscript):
        return (
            isinstance(node.ctx, ast.Load)
            and _attributes(node.value)
            and flag(node.slice)
        )
    if isinstance(node, ast.Compare):
        return (
            flag(node.left)
            and isinstance(node.ops[0], ast.In | ast.NotIn)  # codespell:ignore notin
            and _attributes(node.comparators[0])
        )
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in ("getattr", "hasattr"):
            return len(node.args) >= 2 and flag(node.args[1])
        return (
            _attr(node.func, "get")
            and _attributes(node.func.value)
            and bool(node.args)
            and flag(node.args[0])
        )
    return False


def _contract_hits(source, path):
    hits = []
    if "ReparameterizedDetector" in source:
        hits.append(str(path))
    tree = ast.parse(source)
    constants = {
        target.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign | ast.AnnAssign)
        and _literal_string(node.value) == "photon_counting"
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Name)
    }
    for node in ast.walk(tree):
        old_flag = _reads_flag(node, constants)
        identity = (
            isinstance(node, ast.Compare)
            and any(isinstance(op, ast.Is | ast.IsNot) for op in node.ops)
            and any(_attr(part, "log_prob") for part in (node.left, *node.comparators))
        )
        old_root = (
            isinstance(node, ast.Call)
            and _attr(node.func, "fisher_root")
            and "detector" in ast.unparse(node.func.value).lower()
        )
        if old_flag or identity or old_root:
            hits.append(f"{path}:{node.lineno}")
    return hits


@pytest.mark.parametrize(
    "read",
    [
        "x.photon_counting",
        'getattr(x, "photon_counting")',
        'getattr(x, "photon_" "counting", False)',
        'getattr(x, "photon_" + "counting")',
        "getattr(x, FLAG)",
        "hasattr(x, FLAG)",
        'hasattr(x, "photon_counting")',
        "FLAG in vars(x)",
        'x.__dict__["photon_counting"]',
        "x.__dict__.get(FLAG)",
        "vars(x)[FLAG]",
        'vars(x).get("photon_counting")',
    ],
)
def test_detector_contract_scan_detects_indirect_reads(read):
    """Each forbidden access has a matched control reading a supported field."""
    source = 'FLAG = "photon_counting"\n' + read
    assert _contract_hits(source, "mutant") == ["mutant:2"]
    assert not _contract_hits(source.replace("photon_", "frame_"), "control")


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_source_uses_declared_detector_contract():
    """Scan all production modules, including helpers outside the likelihoods."""
    hits = []
    scanned = 0
    for path in (Path(__file__).resolve().parents[1] / "src").rglob("*.py"):
        scanned += 1
        source = path.read_text()
        hits.extend(_contract_hits(source, path))
    assert scanned > 0
    assert not hits, hits
