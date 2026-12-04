"""The old import paths of the code moved into ``perforatedai.dendrite_training`` still give the same objects.

The work described in ``perforatedbp/isolating_dendrite_training.md`` (steps 5.2 to 5.5) moved code
out of ``modules_perforatedai``, ``dendrite_axis_codes`` and ``dendrite_loss_events`` into the package
``perforatedai.dendrite_training``. The old modules re-export every moved public name, so that outside
code, the licensed ``perforatedbp`` package and saved models keep working. These tests check that:

* each moved name is the same object at its old path and at its new path;
* the eight cache variables of the value names are not re-exported, because a re-exported copy would
  not follow the real variables;
* every moved name that ``perforatedbp`` uses (section 3.3 of the plan) imports from its old path;
* ``invalidate_cached_value_names`` clears the four cache variables it is meant to clear, and no other;
* ``DendriteValueTracker`` keeps its old class path, which pickled models contain.

The tests need neither ``pytest`` nor ``perforatedbp``: they run under ``pytest``, and also with plain
Python (``python tests/test_dendrite_training_reexports.py``) in an environment without ``pytest``.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from types import ModuleType

__all__ = [
    "MOVED_NAMES",
    "CACHE_VARIABLE_NAMES",
    "test_moved_names_are_the_same_object_at_both_paths",
    "test_cache_variables_are_not_reexported",
    "test_names_used_by_perforatedbp_import_from_old_paths",
    "test_invalidate_cached_value_names_clears_four_variables",
    "test_dendrite_value_tracker_keeps_old_class_path",
]

# (old module, new module, names moved from the old module to the new one)
MOVED_NAMES: list[tuple[str, str, tuple[str, ...]]] = [
    (
        "perforatedai.dendrite_axis_codes",
        "perforatedai.dendrite_training.axis_codes",
        ("REDUCE_AXIS", "NODE_AXIS", "NOT_REDUCE_OR_NODE_AXIS"),
    ),
    (
        "perforatedai.globals_perforatedai",
        "perforatedai.dendrite_training.axis_codes",
        ("REDUCE_AXIS", "NODE_AXIS", "NOT_REDUCE_OR_NODE_AXIS"),
    ),
    (
        "perforatedai.dendrite_loss_events",
        "perforatedai.dendrite_training.epoch_events",
        ("register_epoch_hooks", "notify_epoch_start", "notify_epoch_stop"),
    ),
    (
        "perforatedai.modules_perforatedai",
        "perforatedai.dendrite_training.value_names",
        (
            "_DENDRITE_TENSOR_VALUES_BASE",
            "_DENDRITE_SINGLE_VALUES_BASE",
            "DENDRITE_INIT_VALUES",
            "_VALUE_TRACKER_ARRAYS_BASE",
            "get_DENDRITE_TENSOR_VALUES",
            "get_DENDRITE_SINGLE_VALUES",
            "get_VALUE_TRACKER_ARRAYS",
            "get_DENDRITE_REINIT_VALUES",
            "get_DENDRITE_SAVE_VALUES",
            "invalidate_cached_value_names",
        ),
    ),
    (
        "perforatedai.modules_perforatedai",
        "perforatedai.dendrite_training.dendrite_value_tracker",
        ("DendriteValueTracker",),
    ),
    (
        "perforatedai.modules_perforatedai",
        "perforatedai.dendrite_training.backward_filter",
        ("filter_backward",),
    ),
    (
        "perforatedai.modules_perforatedai",
        "perforatedai.dendrite_training.candidate_creation",
        ("init_params",),
    ),
]

CACHE_VARIABLE_NAMES: tuple[str, ...] = (
    "_cached_dendrite_tensor_values",
    "_cached_dendrite_tensor_pb_state",
    "_cached_dendrite_tensor_loss_class",
    "_cached_dendrite_single_values",
    "_cached_dendrite_single_pb_state",
    "_cached_dendrite_single_loss_class",
    "_cached_value_tracker_arrays",
    "_cached_value_tracker_pb_state",
)

# The four cache variables that invalidate_cached_value_names() clears.
CLEARED_CACHE_VARIABLE_NAMES: tuple[str, ...] = (
    "_cached_dendrite_tensor_values",
    "_cached_dendrite_tensor_pb_state",
    "_cached_dendrite_single_values",
    "_cached_dendrite_single_pb_state",
)


def import_module(module_name: str) -> ModuleType:
    """Import a module by its full name.

    Args:
        module_name: The full name of the module.

    Returns:
        The module.
    """
    return importlib.import_module(name=module_name)


def test_moved_names_are_the_same_object_at_both_paths() -> None:
    """Each moved name is the same object at its old path and at its new path."""
    for old_module_name, new_module_name, names in MOVED_NAMES:
        old_module = import_module(module_name=old_module_name)
        new_module = import_module(module_name=new_module_name)
        for name in names:
            assert getattr(old_module, name) is getattr(
                new_module, name
            ), f"{old_module_name}.{name}"


def test_cache_variables_are_not_reexported() -> None:
    """The cache variables exist only in ``value_names``, not in ``modules_perforatedai``."""
    old_module = import_module(module_name="perforatedai.modules_perforatedai")
    new_module = import_module(module_name="perforatedai.dendrite_training.value_names")
    for name in CACHE_VARIABLE_NAMES:
        assert not hasattr(
            old_module, name
        ), f"modules_perforatedai.{name} must not be re-exported"
        assert hasattr(new_module, name), f"value_names.{name} is missing"


def test_names_used_by_perforatedbp_import_from_old_paths() -> None:
    """Every moved name that ``perforatedbp`` uses imports from its old path (section 3.3 of the plan)."""
    from perforatedai.dendrite_loss_events import (  # noqa: F401
        notify_epoch_start,
        notify_epoch_stop,
        register_epoch_hooks,
    )
    from perforatedai.modules_perforatedai import (  # noqa: F401
        DendriteValueTracker,
        get_DENDRITE_REINIT_VALUES,
        get_DENDRITE_SINGLE_VALUES,
        invalidate_cached_value_names,
    )


def test_invalidate_cached_value_names_clears_four_variables() -> None:
    """``invalidate_cached_value_names`` sets its four variables to None and leaves the others alone."""
    value_names = import_module(
        module_name="perforatedai.dendrite_training.value_names"
    )
    saved_values = {name: getattr(value_names, name) for name in CACHE_VARIABLE_NAMES}
    try:
        for name in CACHE_VARIABLE_NAMES:
            setattr(value_names, name, ["placeholder for " + name])
        value_names.invalidate_cached_value_names()
        for name in CACHE_VARIABLE_NAMES:
            if name in CLEARED_CACHE_VARIABLE_NAMES:
                assert getattr(value_names, name) is None, name
            else:
                assert getattr(value_names, name) == ["placeholder for " + name], name
    finally:
        for name, value in saved_values.items():
            setattr(value_names, name, value)


def test_dendrite_value_tracker_keeps_old_class_path() -> None:
    """``DendriteValueTracker`` names its old module, so pickles made before and after the move load."""
    from perforatedai.modules_perforatedai import DendriteValueTracker

    assert DendriteValueTracker.__module__ == "perforatedai.modules_perforatedai"
    assert DendriteValueTracker.__qualname__ == "DendriteValueTracker"


if __name__ == "__main__":
    test_functions: list[Callable[[], None]] = [
        test_moved_names_are_the_same_object_at_both_paths,
        test_cache_variables_are_not_reexported,
        test_names_used_by_perforatedbp_import_from_old_paths,
        test_invalidate_cached_value_names_clears_four_variables,
        test_dendrite_value_tracker_keeps_old_class_path,
    ]
    for test_function in test_functions:
        test_function()
        print(f"passed: {test_function.__name__}")
