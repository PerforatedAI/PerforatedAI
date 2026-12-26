from __future__ import annotations

# Step 5.7 of isolating_dendrite_training.md: is_in_dendrite_training_mode comes from perforatedbp
# through licensed_adapter, which returns False when perforatedbp is not installed.
from perforatedai.dendrite_training import licensed_adapter


from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from perforatedai import tracker_perforatedai as TPA

def register_epoch_hooks() -> None:
    """Empty the lists of epoch callbacks in GPA.pc, and put notify_epoch_start and notify_epoch_stop into them.

    It is a function and not a method of the dendrite trainer, because all it does is to change global state.
    """
    # Imported at call time (not module top level) to avoid a circular import
    from perforatedai import globals_perforatedai as GPA
    start = GPA.pc.get_epoch_start_callbacks()
    stop = GPA.pc.get_epoch_stop_callbacks()
    start.clear();
    stop.clear()  # so repeats do not accumulate
    start.append(notify_epoch_start)
    stop.append(notify_epoch_stop)

def notify_epoch_start(tracker: TPA.PAINeuronModuleTracker) -> None:
    """Call the method on_epoch_start of the dendrite trainer when the tracker is in dendrite training mode.

    That method calls on_epoch_start and on_epoch_start_dendrite of each layer's DendriteLoss object.
    In neuron mode this function does nothing. This signature (tracker only) matches what the
    start_epoch boundary loop calls, so it can be registered directly in GPA.pc's epoch_start_callbacks.
    """
    if licensed_adapter.is_in_dendrite_training_mode(tracker):
        from perforatedai.dendrite_training.dendrite_trainer import get_dendrite_trainer
        get_dendrite_trainer().on_epoch_start(
            neuron_modules=tracker.neuron_module_vector, tracker=tracker
        )


def notify_epoch_stop(tracker: TPA.PAINeuronModuleTracker) -> None:
    """Call the method on_epoch_stop of the dendrite trainer when the tracker is in dendrite training mode.

    That method calls on_epoch_stop and on_epoch_stop_dendrite of each layer's DendriteLoss object.
    In neuron mode this function does nothing. This signature (tracker only) matches what the
    stop_epoch boundary loop calls, so it can be registered directly in GPA.pc's epoch_stop_callbacks.
    """
    if licensed_adapter.is_in_dendrite_training_mode(tracker):
        from perforatedai.dendrite_training.dendrite_trainer import get_dendrite_trainer
        get_dendrite_trainer().on_epoch_stop(
            neuron_modules=tracker.neuron_module_vector, tracker=tracker
        )


def reset_candidate_scores_at_epoch_start(tracker: TPA.PAINeuronModuleTracker) -> None:
    """Call the method reset_candidate_scores of the dendrite trainer, which holds the code of this function.

    When the setting perforated_backpropagation is on, it also sets
    tracker.member_vars["best_mean_score_improved_this_epoch"] to 0.
    """
    # Imported at call time (not module top level) to avoid a circular import
    from perforatedai import globals_perforatedai as GPA
    from perforatedai.dendrite_training.dendrite_trainer import get_dendrite_trainer
    get_dendrite_trainer().reset_candidate_scores(
        neuron_modules=tracker.neuron_module_vector,
        global_candidates=GPA.pc.get_global_candidates(),
        verbose=GPA.pc.get_verbose(),
    )
    if GPA.pc.get_perforated_backpropagation():
        tracker.member_vars["best_mean_score_improved_this_epoch"] = 0
