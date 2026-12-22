from __future__ import annotations

from typing import Iterator

import torch

# Step 5.7 of isolating_dendrite_training.md: is_in_dendrite_training_mode comes from perforatedbp
# through licensed_adapter, which returns False when perforatedbp is not installed.
from perforatedai.dendrite_training import licensed_adapter


from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from torch import nn
    from perforatedai import modules_perforatedai as MPA
    from perforatedai import tracker_perforatedai as TPA
    from perforatedai import globals_perforatedai as GPA
    from perforatedbp.dendrite_losses.dendrite_loss_pbp import DendriteLoss

def register_epoch_hooks() -> None:
    """Call the method register_epoch_hooks of the dendrite trainer, which holds the code of this function."""
    from perforatedai.dendrite_training.dendrite_trainer import get_dendrite_trainer
    return get_dendrite_trainer().register_epoch_hooks()

def notify_epoch_start(tracker: TPA.PAINeuronModuleTracker) -> None:
    """
    TODO this should be a method of some class
    Call ``on_epoch_start(tracker)`` on each dendrite module's ``DendriteLoss`` object.

    See :func:`_dendrite_losses_in_training_mode` for exactly which objects are notified and
    the dendrite-mode gate.  This signature (tracker only) matches what the ``start_epoch``
    boundary loop calls, so it can be registered directly in ``GPA.pc``'s
    ``epoch_start_callbacks``.
    """
    for dendrite_loss in _dendrite_losses_in_training_mode(tracker):
        dendrite_loss.on_epoch_start(tracker)
    for dendrite_loss, value_tracker in _dendrite_losses_and_trackers_in_training_mode(tracker):
        dendrite_loss.on_epoch_start_dendrite(value_tracker)


def notify_epoch_stop(tracker: TPA.PAINeuronModuleTracker) -> None:
    """     TODO this should be a method of some class
    Call ``on_epoch_stop(tracker)`` on each dendrite module's ``DendriteLoss`` object.
    See :func:`_dendrite_losses_in_training_mode` for exactly which objects are notified and
    the dendrite-mode gate.  This signature (tracker only) matches what the ``stop_epoch``
    boundary loop calls, so it can be registered directly in ``GPA.pc``'s
    ``epoch_stop_callbacks``.
    """
    for dendrite_loss in _dendrite_losses_in_training_mode(tracker):
        dendrite_loss.on_epoch_stop(tracker)
    for dendrite_loss, value_tracker in _dendrite_losses_and_trackers_in_training_mode(tracker):
        dendrite_loss.on_epoch_stop_dendrite(value_tracker)



def _dendrite_losses_in_training_mode(
        neuron_module_tracker: TPA.PAINeuronModuleTracker,
) -> 'Iterator[DendriteLoss]':
    """
    Yield each dendrite module's ``DendriteLoss`` object, but only in dendrite mode.

    The library constructs one ``DendriteLoss`` object per ``PAIDendriteModule`` (and only
    where perforated backpropagation is enabled), reachable as
    ``neuron_module.dendrite_module.dendrite_loss`` for each entry in
    ``tracker.neuron_module_vector``.  Yields nothing unless the tracker is in dendrite
    training mode, so the setup and load-path boundary calls (which occur in neuron mode) are
    naturally ignored; a dendrite module lacking a ``dendrite_loss`` attribute is skipped.

    Args:
        neuron_module_tracker: The ``PAINeuronModuleTracker`` whose ``neuron_module_vector`` owns the
            per-layer ``DendriteLoss`` objects.

    Yields:
        Each dendrite module's ``DendriteLoss`` object, in ``neuron_module_vector`` order.
    """
    if not licensed_adapter.is_in_dendrite_training_mode(neuron_module_tracker):
        return
    for neuron_module in neuron_module_tracker.neuron_module_vector:
        dendrite_loss: 'DendriteLoss | None' = getattr(neuron_module.dendrite_module, "dendrite_loss", None)
        if dendrite_loss is not None:
            yield dendrite_loss


def _dendrite_losses_and_trackers_in_training_mode(
        tracker: TPA.PAINeuronModuleTracker,
) -> 'Iterator[tuple[DendriteLoss, MPA.DendriteValueTracker]]':
    """Yield ``(dendrite_loss, dendrite_value_tracker)`` per module, but only in dendrite mode.

    Sibling of :func:`_dendrite_losses_in_training_mode` that additionally reaches the per-module
    value tracker (``dendrite_module.dendrite_values[0]``, per decision D2=A) so the per-dendrite
    hooks receive it directly.  It reproduces the same dendrite-mode gate and the same
    ``dendrite_loss`` skip, and additionally guards ``dendrite_values``: a module reached with a
    ``dendrite_loss`` set but ``dendrite_values`` absent or empty is skipped before the ``[0]``
    index, so the fan-out never raises on a partially constructed module.

    Args:
        tracker: The ``PAINeuronModuleTracker`` whose ``neuron_module_vector`` owns the per-layer
            ``DendriteLoss`` objects and their value trackers.

    Yields:
        Each module's ``(dendrite_loss, dendrite_values[0])`` pair, in ``neuron_module_vector`` order.
    """
    if not licensed_adapter.is_in_dendrite_training_mode(tracker):
        return
    for neuron_module in tracker.neuron_module_vector:
        dendrite_module: 'MPA.PAIDendriteModule' = neuron_module.dendrite_module
        dendrite_loss: 'DendriteLoss | None' = getattr(dendrite_module, "dendrite_loss", None)
        if dendrite_loss is None:
            continue
        dendrite_values: 'nn.ModuleList | None' = getattr(dendrite_module, "dendrite_values", None)
        if not dendrite_values:  # attribute missing, or the ModuleList is empty
            continue
        yield dendrite_loss, dendrite_values[0]


def reset_candidate_scores_at_epoch_start(tracker: TPA.PAINeuronModuleTracker) -> None:
    """Call the method reset_candidate_scores_at_epoch_start of the dendrite trainer, which holds the code of this function."""
    from perforatedai.dendrite_training.dendrite_trainer import get_dendrite_trainer
    return get_dendrite_trainer().reset_candidate_scores_at_epoch_start(tracker)
