"""
The only module of perforatedai.dendrite_training that calls the licensed perforatedbp package.

The code that creates and trains candidate dendrites calls a few functions of perforatedbp when Perforated Backpropagation is enabled.
Those calls are gathered here, one function per call, so that the rest of perforatedai.dendrite_training never names perforatedbp.
 This adds no new reference to perforatedbp. It collects the references that the moved code already had.

How each function reaches perforatedbp:

* It imports the perforatedbp module it needs inside its body, never at module level.
  A module level import would start an import cycle (perforatedbp.modules_pbp imports
  perforatedai.modules_perforatedai at module level, which imports the modules of this package,
  which import this module).
* It calls the function through the module object (modules_pbp.<name>) at the moment of the call,
  so that a replacement assigned to modules_pbp.<name> is still used.
* When perforatedbp is not installed, it returns the value that the open source path expects.
  It catches only a ModuleNotFoundError for the package perforatedbp itself, so that a missing
  dependency of an installed perforatedbp still raises.

Python keeps imported modules in sys.modules, so after the first call each import inside a function needs one dictionary lookup.

Every caller already checks GPA.pc.get_perforated_backpropagation() before calling,
except is_in_dendrite_training_mode, whose caller runs only when Perforated Backpropagation is enabled,
and create_licensed_dendrite_trainer, which runs whenever a dendrite trainer is created,
because the class of the trainer depends on whether perforatedbp is installed.
"""

from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

__all__ = [
    "licensed_available",
    "update_dendrite_tensor_values",
    "update_dendrite_single_values",
    "update_value_tracker_arrays",
    "get_global_dendrite_loss_class",
    "reinitialize_for_pb",
    "filter_backward_pb",
    "init_candidates",
    "is_in_dendrite_training_mode",
    "create_licensed_dendrite_trainer",
]

LICENSED_PACKAGE_NAME = "perforatedbp"


def _import_licensed_module(module_name: str) -> ModuleType | None:
    """Import a module of perforatedbp, or return None when perforatedbp is not installed.

    Args:
        module_name: The full name of the module, such as perforatedbp.modules_pbp.

    Returns:
        The imported module, or None when the package perforatedbp itself is missing.

    Raises:
        ModuleNotFoundError: When perforatedbp is installed but one of its dependencies is missing.
    """
    import importlib

    try:
        return importlib.import_module(name=module_name)
    except ModuleNotFoundError as error:
        if error.name == LICENSED_PACKAGE_NAME:
            return None
        raise


def licensed_available() -> bool:
    """Tell whether the licensed package perforatedbp can be imported.

    Returns:
        True when perforatedbp is installed.
    """
    return _import_licensed_module(module_name=LICENSED_PACKAGE_NAME) is not None


def update_dendrite_tensor_values(dendrite_tensor_values: list[str]) -> list[str]:
    """Add the tensor value names of the selected dendrite loss (modules_pbp.update_dendrite_tensor_values).

    Args:
        dendrite_tensor_values: The base list of tensor value names.

    Returns:
        The extended list, or the list passed in, unchanged, when perforatedbp is missing.
    """
    modules_pbp = _import_licensed_module(module_name="perforatedbp.modules_pbp")
    if modules_pbp is None:
        return dendrite_tensor_values
    return modules_pbp.update_dendrite_tensor_values(
        DENDRITE_TENSOR_VALUES=dendrite_tensor_values
    )


def update_dendrite_single_values(dendrite_single_values: list[str]) -> list[str]:
    """Add the single value names of the selected dendrite loss (modules_pbp.update_dendrite_single_values).

    Args:
        dendrite_single_values: The base list of single value names.

    Returns:
        The extended list, or the list passed in, unchanged, when perforatedbp is missing.
    """
    modules_pbp = _import_licensed_module(module_name="perforatedbp.modules_pbp")
    if modules_pbp is None:
        return dendrite_single_values
    return modules_pbp.update_dendrite_single_values(
        DENDRITE_SINGLE_VALUES=dendrite_single_values
    )


def update_value_tracker_arrays(value_tracker_arrays: list[str]) -> list[str]:
    """Add the array names that the licensed path tracks (modules_pbp.update_value_tracker_arrays).

    Args:
        value_tracker_arrays: The base list of array names.

    Returns:
        The extended list, or the list passed in, unchanged, when perforatedbp is missing.
    """
    modules_pbp = _import_licensed_module(module_name="perforatedbp.modules_pbp")
    if modules_pbp is None:
        return value_tracker_arrays
    return modules_pbp.update_value_tracker_arrays(
        VALUE_TRACKER_ARRAYS=value_tracker_arrays
    )


def get_global_dendrite_loss_class() -> type | None:
    """Return the selected dendrite loss class (dendrite_loss_selection.get_global_dendrite_loss_class).

    Returns:
        The class, or None when perforatedbp is missing.
    """
    dendrite_loss_selection = _import_licensed_module(
        module_name="perforatedbp.dendrite_losses.dendrite_loss_selection"
    )
    if dendrite_loss_selection is None:
        return None
    return dendrite_loss_selection.get_global_dendrite_loss_class()


def reinitialize_for_pb(dendrite_module: Any) -> None:
    """Reset the licensed values of a dendrite value tracker (modules_pbp.reinitialize_for_pb).

    Args:
        dendrite_module: The DendriteValueTracker to reset.

    Returns:
        None. Does nothing when perforatedbp is missing.
    """
    modules_pbp = _import_licensed_module(module_name="perforatedbp.modules_pbp")
    if modules_pbp is None:
        return None
    return modules_pbp.reinitialize_for_pb(dendrite_module=dendrite_module)


def filter_backward_pb(val: "torch.Tensor", values: list[Any]) -> None:
    """Store the layer's error for the candidates (modules_pbp.filter_backward_pb).

    Args:
        val: The gradient of the layer output.
        values: The layer's DendriteValueTracker objects.

    Returns:
        None. Does nothing when perforatedbp is missing.
    """
    modules_pbp = _import_licensed_module(module_name="perforatedbp.modules_pbp")
    if modules_pbp is None:
        return None
    return modules_pbp.filter_backward_pb(val=val, values=values)


def init_candidates(dendrite_module: Any, j: int) -> None:
    """Initialize the connections from earlier dendrites to candidate j (modules_pbp.init_candidates).

    Args:
        dendrite_module: The PAIDendriteModule whose candidate is initialized.
        j: The index of the candidate.

    Returns:
        None. Does nothing when perforatedbp is missing.
    """
    modules_pbp = _import_licensed_module(module_name="perforatedbp.modules_pbp")
    if modules_pbp is None:
        return None
    return modules_pbp.init_candidates(dendrite_module=dendrite_module, j=j)


def is_in_dendrite_training_mode(tracker: Any) -> bool:
    """Tell whether the tracker is in dendrite mode (cleanup_helper_functions.is_in_dendrite_training_mode).

    Args:
        tracker: The PAINeuronModuleTracker.

    Returns:
        The answer of perforatedbp, or False when perforatedbp is missing.
    """
    cleanup_helper_functions = _import_licensed_module(
        module_name="perforatedbp.cleanup_helper_functions"
    )
    if cleanup_helper_functions is None:
        return False
    return cleanup_helper_functions.is_in_dendrite_training_mode(tracker=tracker)


def create_licensed_dendrite_trainer() -> Any:
    """Create the dendrite trainer of perforatedbp (dendrite_trainer_pbp.CovarianceDendriteTrainer).

    Returns:
        A new CovarianceDendriteTrainer, or None when perforatedbp is missing.
    """
    dendrite_trainer_pbp = _import_licensed_module(
        module_name="perforatedbp.dendrite_training.dendrite_trainer_pbp"
    )
    if dendrite_trainer_pbp is None:
        return None
    return dendrite_trainer_pbp.CovarianceDendriteTrainer()
