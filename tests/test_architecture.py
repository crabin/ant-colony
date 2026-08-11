import ast
from pathlib import Path

CORE_MODULES = {
    "behavior.py",
    "collision.py",
    "config.py",
    "editing.py",
    "entities.py",
    "fields.py",
    "metrics.py",
    "scenarios.py",
    "simulation.py",
}


def imported_roots(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_domain_modules_do_not_depend_on_pygame() -> None:
    package = Path(__file__).parents[1] / "src" / "ant_foraging"
    for name in CORE_MODULES:
        assert "pygame" not in imported_roots(package / name), name


def test_simulation_does_not_import_presentation_layers() -> None:
    path = Path(__file__).parents[1] / "src" / "ant_foraging" / "simulation.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    relative_modules = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.level > 0
    }
    assert relative_modules.isdisjoint({"app", "renderer", "ui"})
