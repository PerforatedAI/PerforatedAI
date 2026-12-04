"""The lists of value names that a ``DendriteValueTracker`` keeps, and the functions that build them.

Moved from ``perforatedai.modules_perforatedai`` by step 5.3 of
``perforatedbp/isolating_dendrite_training.md``. The code is unchanged, except that the calls into the
licensed ``perforatedbp`` package go through ``licensed_adapter``.

``perforatedai.modules_perforatedai`` re-exports the four lists, the five ``get_*`` functions and
``invalidate_cached_value_names``. It does not re-export the eight ``_cached_*`` variables: a name
imported from another module is a copy taken at import time, so reading or writing a cache variable
through ``modules_perforatedai`` would not reach the variable here. Code outside this module clears
the caches with ``invalidate_cached_value_names()``.
"""

from perforatedai import globals_perforatedai as GPA
from perforatedai.dendrite_training import licensed_adapter

__all__ = [
    "DENDRITE_INIT_VALUES",
    "get_DENDRITE_TENSOR_VALUES",
    "get_DENDRITE_SINGLE_VALUES",
    "get_VALUE_TRACKER_ARRAYS",
    "get_DENDRITE_REINIT_VALUES",
    "get_DENDRITE_SAVE_VALUES",
    "invalidate_cached_value_names",
]


# Values for Dendrite training, minimally used in open source version
_DENDRITE_TENSOR_VALUES_BASE = [
    "shape"
]  # Shape is tensor of same shape as total neurons in module
_DENDRITE_SINGLE_VALUES_BASE = []

DENDRITE_INIT_VALUES = ["initialized", "current_d_init"]

_VALUE_TRACKER_ARRAYS_BASE = ["dendrite_outs"]

# Cached values to avoid recomputation (each tracks its own state)
# The tensor/single caches also track the selected loss class, because their contents
# come from methods on that class; the loss-class companion fields let the guard rebuild
# when the class changes, not only when Perforated Backpropagation is toggled.
_cached_dendrite_tensor_values = None
_cached_dendrite_tensor_pb_state = None
_cached_dendrite_tensor_loss_class = None
_cached_dendrite_single_values = None
_cached_dendrite_single_pb_state = None
_cached_dendrite_single_loss_class = None
_cached_value_tracker_arrays = None
_cached_value_tracker_pb_state = None


def get_DENDRITE_TENSOR_VALUES():
    """Get DENDRITE_TENSOR_VALUES, updating from MPB if perforated_backpropagation is enabled.

    Parameters
    ----------
    None

    Returns
    -------
    list[str]
        Names of tensor attributes used for dendrite state handling.
    """
    global _cached_dendrite_tensor_values, _cached_dendrite_tensor_pb_state, _cached_dendrite_tensor_loss_class
    current_pb_state = GPA.pc.get_perforated_backpropagation()
    # The loss class is only relevant, and only readable, when PB is enabled. Read it
    # through the accessor (single-writer invariant); it is a class object, so the guard
    # compares it by identity below.
    current_loss_class = (
        licensed_adapter.get_global_dendrite_loss_class() if current_pb_state else None
    )

    if (
        _cached_dendrite_tensor_values is None
        or _cached_dendrite_tensor_pb_state != current_pb_state
        or _cached_dendrite_tensor_loss_class is not current_loss_class
    ):
        _cached_dendrite_tensor_pb_state = current_pb_state
        _cached_dendrite_tensor_loss_class = current_loss_class
        if current_pb_state:
            _cached_dendrite_tensor_values = (
                licensed_adapter.update_dendrite_tensor_values(
                    _DENDRITE_TENSOR_VALUES_BASE.copy()
                )
            )
        else:
            _cached_dendrite_tensor_values = _DENDRITE_TENSOR_VALUES_BASE.copy()

    return _cached_dendrite_tensor_values


def get_DENDRITE_SINGLE_VALUES():
    """Get DENDRITE_SINGLE_VALUES, updating from MPB if perforated_backpropagation is enabled.

    Parameters
    ----------
    None

    Returns
    -------
    list[str]
        Names of scalar attributes used for dendrite state handling.
    """
    global _cached_dendrite_single_values, _cached_dendrite_single_pb_state, _cached_dendrite_single_loss_class
    current_pb_state = GPA.pc.get_perforated_backpropagation()
    # The loss class is only relevant, and only readable, when PB is enabled. Read it
    # through the accessor (single-writer invariant); it is a class object, so the guard
    # compares it by identity below.
    current_loss_class = (
        licensed_adapter.get_global_dendrite_loss_class() if current_pb_state else None
    )

    if (
        _cached_dendrite_single_values is None
        or _cached_dendrite_single_pb_state != current_pb_state
        or _cached_dendrite_single_loss_class is not current_loss_class
    ):
        _cached_dendrite_single_pb_state = current_pb_state
        _cached_dendrite_single_loss_class = current_loss_class
        if current_pb_state:
            _cached_dendrite_single_values = (
                licensed_adapter.update_dendrite_single_values(
                    _DENDRITE_SINGLE_VALUES_BASE.copy()
                )
            )
        else:
            _cached_dendrite_single_values = _DENDRITE_SINGLE_VALUES_BASE.copy()

    return _cached_dendrite_single_values


def get_VALUE_TRACKER_ARRAYS():
    """Get VALUE_TRACKER_ARRAYS, updating from MPB if perforated_backpropagation is enabled.

    Parameters
    ----------
    None

    Returns
    -------
    list[str]
        Names of array-valued fields tracked in ``DendriteValueTracker``.
    """
    global _cached_value_tracker_arrays, _cached_value_tracker_pb_state
    current_pb_state = GPA.pc.get_perforated_backpropagation()

    if (
        _cached_value_tracker_arrays is None
        or _cached_value_tracker_pb_state != current_pb_state
    ):
        _cached_value_tracker_pb_state = current_pb_state
        if current_pb_state:
            _cached_value_tracker_arrays = licensed_adapter.update_value_tracker_arrays(
                _VALUE_TRACKER_ARRAYS_BASE.copy()
            )
        else:
            _cached_value_tracker_arrays = _VALUE_TRACKER_ARRAYS_BASE.copy()

    return _cached_value_tracker_arrays


def get_DENDRITE_REINIT_VALUES():
    """Get DENDRITE_REINIT_VALUES.

    Parameters
    ----------
    None

    Returns
    -------
    list[str]
        Combined list of attribute names that must be reinitialized.
    """
    return get_DENDRITE_TENSOR_VALUES() + get_DENDRITE_SINGLE_VALUES()


def get_DENDRITE_SAVE_VALUES():
    """Get DENDRITE_SAVE_VALUES.

    Parameters
    ----------
    None

    Returns
    -------
    list[str]
        Combined list of attribute names persisted for save/load.
    """
    return (
        get_DENDRITE_TENSOR_VALUES()
        + get_DENDRITE_SINGLE_VALUES()
        + DENDRITE_INIT_VALUES
    )


def invalidate_cached_value_names() -> None:
    """Clear the cached lists of tensor and single value names, so that the next call rebuilds them.

    ``perforatedbp`` calls this after it changes what the lists contain (a new dendrite loss mode, or
    the values of a dendrite variant). It used to write ``None`` into the cache variables through
    ``perforatedai.modules_perforatedai``, which no longer reaches them after the move.

    Clearing all four variables gives the same lists as clearing only some of them: a cache variable
    that holds ``None`` makes the next call of its ``get_*`` function rebuild the list from the same
    setting and the same loss class. The cache of ``get_VALUE_TRACKER_ARRAYS`` is not cleared, because
    no caller cleared it before.

    Returns:
        None.
    """
    global _cached_dendrite_tensor_values, _cached_dendrite_tensor_pb_state
    global _cached_dendrite_single_values, _cached_dendrite_single_pb_state
    _cached_dendrite_tensor_values = None
    _cached_dendrite_tensor_pb_state = None
    _cached_dendrite_single_values = None
    _cached_dendrite_single_pb_state = None
