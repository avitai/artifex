"""Contract: a class or function of artifex has one name."""

import importlib
import inspect
import pkgutil
from types import ModuleType

import artifex


def _second_names(module: ModuleType) -> list[str]:
    """Return the names in a module that are bound to an artifex object of another name."""
    return [
        f"{module.__name__}.{name} is {value.__module__}.{value.__name__}"
        for name, value in vars(module).items()
        if (inspect.isclass(value) or inspect.isfunction(value))
        and value.__module__.startswith("artifex.")
        and not name.startswith("__")
        and value.__name__ != name
    ]


def test_every_class_and_function_has_one_name() -> None:
    """A second name for a class splits its uses in two and hides which class is meant."""
    modules = [
        importlib.import_module(info.name)
        for info in pkgutil.walk_packages(artifex.__path__, "artifex.")
        if not info.name.endswith(".__main__")
    ]

    assert "artifex.generative_models.core.base" in {module.__name__ for module in modules}
    assert [entry for module in modules for entry in _second_names(module)] == []


def test_a_second_name_is_reported() -> None:
    """The check sees an alias, and leaves a class under its own name alone."""
    base = importlib.import_module("artifex.generative_models.core.base")
    module = ModuleType("planted")
    module.__dict__.update({"GenerativeModel": base.GenerativeModel, "Model": base.GenerativeModel})

    assert _second_names(module) == [
        "planted.Model is artifex.generative_models.core.base.GenerativeModel"
    ]
