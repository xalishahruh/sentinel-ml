"""Exercise experiment memory reporting when resource is unavailable."""

import ast
import builtins
from pathlib import Path

import pytest


@pytest.mark.parametrize("script", ["run_experiments.py", "run_robustness.py"])
def test_memory_reporting_without_resource(script, monkeypatch):
    tree = ast.parse((Path("experiments") / script).read_text())
    resource_import = next(node for node in tree.body if isinstance(node, ast.Try))
    rss_assignment = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "rss" for target in node.targets)
    )
    real_import = builtins.__import__

    def without_resource(name, *args, **kwargs):
        if name == "resource":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_resource)
    scope = {}
    exec(compile(ast.Module(body=[resource_import, rss_assignment], type_ignores=[]), script, "exec"), scope)
    assert scope["resource"] is None
    assert scope["rss"] is None
    unit = next(
        value for node in ast.walk(tree) if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values)
        if isinstance(key, ast.Constant) and key.value == "max_rss_unit"
        and isinstance(value, ast.IfExp)
    )
    assert eval(compile(ast.Expression(unit), script, "eval"), scope) is None
