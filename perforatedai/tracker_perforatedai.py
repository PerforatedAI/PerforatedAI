# Copyright (c) 2025 Perforated AI

import io
import math
import os
import shutil
import sys
import time
from datetime import datetime
from pydoc import locate

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import pdb

from perforatedai import globals_perforatedai as GPA
from perforatedai import modules_perforatedai as PA
from perforatedai import suggestions_perforatedai as SPA
from perforatedai import utils_perforatedai as UPA

try:
    from dashboard_utils.event_emitter import emitter as _dashboard_emitter
except ImportError as e:
    print(f"[ERROR] Failed to import dashboard_utils.event_emitter: {e}")
    _dashboard_emitter = None


def _pai_log(level, message):
    """Emit a tracker log message to dashboard or stdout.

    Parameters
    ----------
    level : str
        Log level such as ``info``, ``warning``, or ``error``.
    message : str
        Message text to emit.
    """
    if _dashboard_emitter is not None:
        _dashboard_emitter.log(GPA.pc, level, message)
    else:
        if level in ("warning", "error") or not GPA.pc.get_silent():
            print(message)


try:
    from perforatedbp import tracker_pbp as TPB
except ModuleNotFoundError:
    pass  # Module not found, pass silently
except ImportError as e:
    print(f"Import error occurred: {e}")

mpl.use("Agg")

# Status constants for restructuring during add_validation_score
NO_MODEL_UPDATE = 0
NETWORK_RESTRUCTURED = 1
TRAINING_COMPLETE = 2
# The LR search reloaded a checkpoint, so the optimizer must be rebuilt, but no
# switch happened: patience and switch events are left alone.
LR_SEARCH_OPT_RESET = 3

# Status constant for each batch
STEP_CLEARED = 0
STEP_CALLED = 1

# Checkpoint rank 0 writes after a DDP restructure for every rank to load
DDP_RESTRUCTURE_SYNC_LABEL = "ddp_restructure_sync"


def _ddp_broadcast_optimizer_and_scheduler():
    """Copy rank 0's optimizer hyperparameters and scheduler state to every rank.

    Only rank 0 runs add_validation_score_internal, which is where the PAI
    scheduler is stepped, so without this the other ranks keep a stale LR.
    """
    optimizer = GPA.pai_tracker.member_vars.get("optimizer_instance")
    scheduler = GPA.pai_tracker.member_vars.get("scheduler_instance")
    rank = torch.distributed.get_rank()
    payload = [None, None]
    if rank == 0:
        if hasattr(optimizer, "param_groups"):
            payload[0] = [
                {key: value for key, value in group.items() if key != "params"}
                for group in optimizer.param_groups
            ]
        if hasattr(scheduler, "state_dict"):
            payload[1] = scheduler.state_dict()
    torch.distributed.broadcast_object_list(payload, src=0)
    if rank == 0:
        return
    if payload[0] is not None and hasattr(optimizer, "param_groups"):
        for group, settings in zip(optimizer.param_groups, payload[0]):
            for key, value in settings.items():
                # Tensor hyperparameters (e.g. capturable lr) unpickle on rank 0's device
                if isinstance(group.get(key), torch.Tensor) and isinstance(value, torch.Tensor):
                    group[key].copy_(value)
                else:
                    group[key] = value
    if payload[1] is not None and hasattr(scheduler, "load_state_dict"):
        scheduler.load_state_dict(payload[1])


def _ddp_check_ranks_in_sync(net, device):
    """Raise on every rank if the model parameters differ between DDP ranks.

    DDP keeps every rank's parameters identical, so a mismatch means training ran
    without DDP synchronizing gradients, most often because the model was not
    wrapped in DDP again after a restructure.  Buffers are skipped (BatchNorm
    statistics legitimately differ with broadcast_buffers=False), and so is
    best_candidate_module, which only rank 0 updates.
    """
    named = [(n, p) for n, p in net.named_parameters() if "best_candidate_module" not in n]
    world_size = torch.distributed.get_world_size()
    count = torch.tensor([len(named)], dtype=torch.long, device=device)
    counts = [torch.zeros_like(count) for _ in range(world_size)]
    torch.distributed.all_gather(counts, count)
    if len({int(c.item()) for c in counts}) != 1:
        raise RuntimeError(
            "PerforatedAI: DDP ranks have different model architectures "
            f"(parameter counts per rank: {[int(c.item()) for c in counts]})."
        )
    if not named:
        return
    with torch.no_grad():
        sums = torch.stack([p.detach().sum(dtype=torch.float64) for _, p in named]).to(device)
    gathered = [torch.zeros_like(sums) for _ in range(world_size)]
    torch.distributed.all_gather(gathered, sums)
    for rank in range(1, world_size):
        mismatch = ~torch.isclose(gathered[rank], gathered[0], rtol=1e-5, atol=1e-6, equal_nan=True)
        if mismatch.any():
            name = named[int(mismatch.nonzero()[0])][0]
            raise RuntimeError(
                f"PerforatedAI: model parameters differ between DDP rank 0 and rank {rank} "
                f"(first mismatch: {name}). Training ran without DDP keeping the ranks in sync. "
                "The usual cause is not wrapping the model in DistributedDataParallel again after "
                "a restructure: add_validation_score returns the unwrapped model when restructured "
                "is True, so wrap it in DDP (with the same arguments) before training continues."
            )

# Shared palette for save_graphs PNGs so the local graphs read as the same
# product as the dashboard charts. White background is kept intentionally -
# these PNGs get embedded in docs and papers.
_PAI_PALETTE = {
    "dendrite": "#00E0B5",  # Dendrite / PAI
    "normal": "#FD4D00",  # Normal
    "validation": "#59CD6C",  # Validation score
    "train": "#E072A4",  # Train score
    "test": "#9781E6",  # Test / next extra score
    "learning_rate": "#1A659E",  # Learning rate
    "grid": "#004145",  # Grid lines (use at low alpha)
    "marker_best": "#1A1A1A",  # Global-best marker (not a data colour)
    "marker_improved": "#7A7A7A",  # Epoch-last-improved marker
}

# Cycle for extra_scores beyond train/test, and for dendrite layer curves.
_PAI_EXTRA_CYCLE = ["#9781E6", "#1A659E", "#00A5A5", "#F2B807"]
_PAI_DENDRITE_CYCLE = [
    "#00E0B5",
    "#00A5A5",
    "#1A659E",
    "#9781E6",
    "#E072A4",
    "#F2B807",
]

# Binary search LR sweep state. Lives at module level (not in member_vars) so that
# UPA.load_system reloads during the search don't wipe mid-search progress.
_lr_search_state = {
    "lr_step_budget": 0,    # LR steps per test: 2 * ceil(N / 2^depth)
    "lr_steps_this_test": 0,  # LR steps elapsed in the current test
    "best_score": None,     # best validation score found so far
    "best_position": 0,     # skip position that achieved best_score
    "best_label": "",       # save/load name used for the current best candidate
    "lo": 0,                # current binary search lower bound
    "hi": 0,                # current binary search upper bound
    "phase": "baseline",    # "baseline" (testing skip=0) or "binary_search"
    "test_index": 0,        # number of completed tests so far (for output filenames)
}
# True once _lr_search_state has been properly seeded this process (either by
# _lr_search_initialize or by restoring from the first checkpoint load on restart).
# Prevents subsequent in-search load_system calls from overwriting live state.
_lr_search_session_initialized = False


def _pai_grid(ax):
    """Apply the shared PAI grid styling to an axis."""
    ax.grid(True, color=_PAI_PALETTE["grid"], alpha=0.25)


def _pai_extra_score_color(extra_name, extra_index):
    """Colour for an ``extra_scores`` series by name, then by cycle position."""
    lowered = str(extra_name).lower()
    if lowered == "train":
        return _PAI_PALETTE["train"]
    if lowered == "test":
        return _PAI_PALETTE["test"]
    return _PAI_EXTRA_CYCLE[extra_index % len(_PAI_EXTRA_CYCLE)]


def update_restructuring_status(old_status, new_status):
    """Update restructured variable during add_validation_score

    Update the restructuring status based on the new status.
    If the new status is that there was not an update,
    dont overwrite the old status which may show there was an update.

    Parameters
    ----------
    old_status : int
        The old restructuring status.
    new_status : int
        The new restructuring status.

    Returns
    -------
    int
        The updated restructuring status.

    """
    if new_status == NETWORK_RESTRUCTURED or new_status == TRAINING_COMPLETE:
        return NETWORK_RESTRUCTURED
    if new_status == LR_SEARCH_OPT_RESET and old_status == NO_MODEL_UPDATE:
        return LR_SEARCH_OPT_RESET
    return old_status


def update_learning_rate():
    """Update the learning rate in the tracker.

    Parameters
    ----------
    None

    Returns
    -------
    None
        This function does not return a value.
    """
    learning_rate = UPA.get_neuron_learning_rate(
        GPA.pai_tracker.member_vars["optimizer_instance"]
    )
    GPA.pai_tracker.add_learning_rate(learning_rate)


def update_param_count(net):
    """Update the parameter count in the tracker if not already set.

    Parameters
    ----------
    net : torch.nn.Module
        The neural network model to count parameters for.
    Returns
    -------
    None
    """
    if len(GPA.pai_tracker.member_vars["param_counts"]) == 0:
        GPA.pai_tracker.member_vars["param_counts"].append(UPA.count_params(net))


def check_input_problems(net, accuracy):
    """Check for potential input problems in add_validation_score.

    Parameters
    ----------
    net : torch.nn.Module
        The neural network model to check.
    accuracy : float, int, or torch.Tensor
        The accuracy score to validate.

    Returns
    -------
    float
        The validated accuracy score.

    """

    if issubclass(type(net), nn.DataParallel):
        raise TypeError(
            "PerforatedAI does not support torch.nn.DataParallel; use "
            "torch.nn.parallel.DistributedDataParallel instead. PyTorch itself recommends "
            "DistributedDataParallel over DataParallel, even on a single machine: "
            "https://docs.pytorch.org/docs/stable/generated/torch.nn.DataParallel.html"
        )

    if "module" in net.__dir__():
        _pai_log("error", "Need to call .module when using add validation score")
        pdb.set_trace()
        sys.exit(-1)

    if not isinstance(accuracy, (float, int)):
        try:
            accuracy = accuracy.item()
        except:
            _pai_log(
                "error",
                f"Scores added for add_validation_score should be float, int, or tensor, yours is a: {type(accuracy)}",
            )
            pdb.set_trace()
            sys.exit(-1)
    return accuracy


def update_running_accuracy(accuracy, epochs_since_cycle_switch):
    """Add the new accuracy to the tracker.

    Parameters
    ----------
    accuracy : float, int, or torch.Tensor
        The accuracy score to add.
    epochs_since_cycle_switch : int
        The number of epochs since the last cycle switch.

    Returns
    -------
    None

    """
    # Only update running_accuracy when neurons are being updated
    if GPA.pai_tracker.member_vars["mode"] == "n" or GPA.pc.get_learn_dendrites_live():
        if epochs_since_cycle_switch < GPA.pc.get_initial_history_after_switches():
            if epochs_since_cycle_switch <= 0:
                GPA.pai_tracker.member_vars["running_accuracy"] = accuracy
            else:
                GPA.pai_tracker.member_vars[
                    "running_accuracy"
                ] = GPA.pai_tracker.member_vars["running_accuracy"] * (
                    1 - (1.0 / (epochs_since_cycle_switch + 1))
                ) + accuracy * (
                    1.0 / (epochs_since_cycle_switch + 1)
                )
        else:
            GPA.pai_tracker.member_vars[
                "running_accuracy"
            ] = GPA.pai_tracker.member_vars["running_accuracy"] * (
                1.0 - 1.0 / GPA.pc.get_history_lookback()
            ) + accuracy * (
                1.0 / GPA.pc.get_history_lookback()
            )

    GPA.pai_tracker.member_vars["accuracies"].append(accuracy)
    if GPA.pai_tracker.member_vars["mode"] == "n":
        GPA.pai_tracker.member_vars["n_accuracies"].append(accuracy)

    if (
        GPA.pc.get_drawing_pai()
        or GPA.pai_tracker.member_vars["mode"] == "n"
        or GPA.pc.get_learn_dendrites_live()
    ):
        GPA.pai_tracker.member_vars["running_accuracies"].append(
            GPA.pai_tracker.member_vars["running_accuracy"]
        )


def score_beats_current_best(new_score, old_score):
    """Check if the new score beats the current best score.

    Parameters
    ----------
    new_score : float
        The new score to compare.
    old_score : float
        The old score to compare against.

    Returns
    -------
    bool
        True if the new score beats the old score, False otherwise.

    Notes
    -----
    Must beat the old score by the margins set in globals for improvement thresholds.

    """
    return (
        GPA.pai_tracker.member_vars["maximizing_score"]
        and (new_score * (1.0 - GPA.pc.get_improvement_threshold()) > old_score)
        and new_score - GPA.pc.get_improvement_threshold_raw() > old_score
    ) or (
        (not GPA.pai_tracker.member_vars["maximizing_score"])
        and (new_score * (1.0 + GPA.pc.get_improvement_threshold()) < old_score)
        and (new_score + GPA.pc.get_improvement_threshold_raw()) < old_score
    )


def check_new_best(net, accuracy, epochs_since_cycle_switch):
    """Check if the new accuracy is a new best.

    Performs saves if new best score is found.

    Parameters
    ----------
    net : torch.nn.Module
        The neural network model being trained.
    accuracy : float
        The accuracy score to check.
    epochs_since_cycle_switch : int
        The number of epochs since the last cycle switch.

    Returns
    -------
    None

    """
    score_improved = score_beats_current_best(
        GPA.pai_tracker.member_vars["running_accuracy"],
        GPA.pai_tracker.member_vars["current_best_validation_score"],
    )

    enough_time = (
        epochs_since_cycle_switch > GPA.pc.get_initial_history_after_switches()
    ) or (GPA.pai_tracker.member_vars["switch_mode"] == GPA.pc.DOING_SWITCH_EVERY_TIME)

    if (
        score_improved
        or GPA.pai_tracker.member_vars["current_best_validation_score"] == 0
    ) and enough_time:

        if GPA.pai_tracker.member_vars["maximizing_score"]:
            if GPA.pc.get_verbose():
                print(
                    f"\n\nGot score of {accuracy:.10f} "
                    f'(average {GPA.pai_tracker.member_vars["running_accuracy"]}, '
                    f"*{1 - GPA.pc.get_improvement_threshold()}="
                    f'{GPA.pai_tracker.member_vars["running_accuracy"] * (1.0 - GPA.pc.get_improvement_threshold())}) '
                    f'which is higher than {GPA.pai_tracker.member_vars["current_best_validation_score"]:.10f} '
                    f"by {GPA.pc.get_improvement_threshold_raw()} so setting epoch to "
                    f'{GPA.pai_tracker.member_vars["num_epochs_run"]}\n\n'
                )
        else:
            if GPA.pc.get_verbose():
                print(
                    f"\n\nGot score of {accuracy:.10f} "
                    f'(average {GPA.pai_tracker.member_vars["running_accuracy"]}, '
                    f"*{1+GPA.pc.get_improvement_threshold()}="
                    f'{GPA.pai_tracker.member_vars["running_accuracy"]*(1.0 + GPA.pc.get_improvement_threshold())}) '
                    f'which is lower than {GPA.pai_tracker.member_vars["current_best_validation_score"]:.10f} '
                    f'so setting epoch to {GPA.pai_tracker.member_vars["num_epochs_run"]}\n\n'
                )

        # Set the new best score
        GPA.pai_tracker.member_vars["current_best_validation_score"] = (
            GPA.pai_tracker.member_vars["running_accuracy"]
        )
        GPA.pai_tracker.member_vars["epoch_last_improved"] = (
            GPA.pai_tracker.member_vars["num_epochs_run"]
        )
        if GPA.pc.get_verbose():
            print(
                f'2 epoch improved is {GPA.pai_tracker.member_vars["epoch_last_improved"]}'
            )
        # Immediately update this list before saving so loading will have it correctly
        GPA.pai_tracker.member_vars["last_improved_accuracies"].append(
            GPA.pai_tracker.member_vars["epoch_last_improved"]
        )
        # Check if global best
        is_global_best = score_beats_current_best(
            GPA.pai_tracker.member_vars["current_best_validation_score"],
            GPA.pai_tracker.member_vars["global_best_validation_score"],
        )

        if (
            is_global_best
            or GPA.pai_tracker.member_vars["global_best_validation_score"] == 0
        ):
            if GPA.pc.get_verbose():
                print(
                    f"This also beats global best of "
                    f'{GPA.pai_tracker.member_vars["global_best_validation_score"]} so saving'
                )
            GPA.pai_tracker.member_vars["global_best_validation_score"] = (
                GPA.pai_tracker.member_vars["current_best_validation_score"]
            )
            GPA.pai_tracker.member_vars["current_n_set_global_best"] = True
            UPA.save_system(net, GPA.pc.get_save_name(), "best_model")
            if GPA.pc.get_pai_saves():
                UPA.pai_save_system(net, GPA.pc.get_save_name(), "best_model")
    else:
        if GPA.pc.get_verbose():
            print("Not saving new best because:")
            if epochs_since_cycle_switch <= GPA.pc.get_initial_history_after_switches():
                print(
                    f"Not enough history since switch {epochs_since_cycle_switch} <= "
                    f"{GPA.pc.get_initial_history_after_switches()}"
                )
            elif GPA.pai_tracker.member_vars["maximizing_score"]:
                print(
                    f"Got score of {accuracy} "
                    f'(average {GPA.pai_tracker.member_vars["running_accuracy"]}, '
                    f"*{1-GPA.pc.get_improvement_threshold()}="
                    f'{GPA.pai_tracker.member_vars["running_accuracy"]*(1.0 - GPA.pc.get_improvement_threshold())}) '
                    f"which is not higher than "
                    f'{GPA.pai_tracker.member_vars["current_best_validation_score"]}'
                )
            else:
                print(
                    f"Got score of {accuracy} "
                    f'(average {GPA.pai_tracker.member_vars["running_accuracy"]}, '
                    f"*{1+GPA.pc.get_improvement_threshold()}="
                    f'{GPA.pai_tracker.member_vars["running_accuracy"]*(1.0 + GPA.pc.get_improvement_threshold())}) '
                    f"which is not lower than "
                    f'{GPA.pai_tracker.member_vars["current_best_validation_score"]}'
                )
        GPA.pai_tracker.member_vars["last_improved_accuracies"].append(
            GPA.pai_tracker.member_vars["epoch_last_improved"]
        )
        # If it's the first epoch, save as best anyway
        if len(GPA.pai_tracker.member_vars["accuracies"]) == 1:
            if GPA.pc.get_verbose():
                print("Saving first model or all models")
            UPA.save_system(net, GPA.pc.get_save_name(), "best_model")
            if GPA.pc.get_pai_saves():
                UPA.pai_save_system(net, GPA.pc.get_save_name(), "best_model")


def process_no_improvement(net):
    """Handle the case where no improvement is observed.

    If the new dendrite did not improve scores, but its time to switch modes
    either trigger the end of learning or reset to the previous dendrite
    to try again.

    Parameters
    ----------
    net : torch.nn.Module
        The neural network model being trained.

    Returns
    -------
    int
        The status of restructuring or training completion.
    torch.nn.Module
        The potentially modified neural network model.

    """
    if GPA.pc.get_verbose():
        print(
            f"Planning to switch to p mode but best beat last: "
            f'{GPA.pai_tracker.member_vars["current_n_set_global_best"]} '
            f"current start lr steps: "
            f'{GPA.pai_tracker.member_vars["current_n_learning_rate_initial_skip_steps"]} '
            f"and last maximum lr steps: "
            f'{GPA.pai_tracker.member_vars["last_max_learning_rate_steps"]} '
            f'for rate: {GPA.pai_tracker.member_vars["last_max_learning_rate_value"]:.8f}'
        )

    now = datetime.now()
    dt_string = now.strftime("_%d.%m.%Y.%H.%M.%S")

    if GPA.pc.get_verbose():
        print(
            f'1 saving break {dt_string}_noImprove_lr_{GPA.pai_tracker.member_vars["current_n_learning_rate_initial_skip_steps"]}'
        )

    GPA.pai_tracker.save_graphs(
        f'{dt_string}_noImprove_lr_{GPA.pai_tracker.member_vars["current_n_learning_rate_initial_skip_steps"]}'
    )

    if (
            GPA.pai_tracker.member_vars["num_dendrite_tries"]
            < GPA.pc.get_max_dendrite_tries() - 1
    ):
        _pai_log(
            "info",
            f"The newest added dendrites did not improve but current tries "
            f'{GPA.pai_tracker.member_vars["num_dendrite_tries"] + 1} '
            f"is less than max tries {GPA.pc.get_max_dendrite_tries()} "
            f"so loading last switch and trying new Dendrites.",
        )
        old_tries = GPA.pai_tracker.member_vars["num_dendrite_tries"]
        # Load best model from previous n mode
        net = UPA.change_learning_modes(
            net,
            GPA.pc.get_save_name(),
            "best_model",
            GPA.pai_tracker.member_vars["doing_pai"],
        )
        GPA.pai_tracker.member_vars["num_dendrite_tries"] = old_tries + 1
        return NETWORK_RESTRUCTURED, net
    else:
        _pai_log(
            "info",
            f"The newest added dendrites did not improve system and "
            f'{GPA.pai_tracker.member_vars["num_dendrite_tries"] + 1} > '
            f"{GPA.pc.get_max_dendrite_tries()} so returning training_complete.",
        )
        _pai_log("info", "You should now exit your training loop and best_model will be your final model for inference")
        if not GPA.pc.get_perforated_backpropagation() and GPA.pai_tracker.member_vars["num_dendrites_added"] > 0:
            _pai_log("info", "For improved results, try perforated backpropagation next time!")
        if GPA.pai_tracker.member_vars["doing_pai"]:
            # net still holds the dendrites that did not improve, one more than the best model.
            dendrites_added = GPA.pai_tracker.member_vars["num_dendrites_added"] > 1
            for suggestion in SPA.analyze_outcome(net, dendrites_added):
                _pai_log("warning", f"Suggestion for your next run: {suggestion}")

        old_silent = GPA.pc.get_silent()
        GPA.pc.set_silent(True)
        UPA.load_system(net, GPA.pc.get_save_name(), "best_model", switch_call=True)
        GPA.pc.set_silent(old_silent)
        GPA.pai_tracker.save_graphs()
        UPA.pai_save_system(net, GPA.pc.get_save_name(), "final_clean")
        return TRAINING_COMPLETE, net


def process_final_network(net):
    """When the max number of dendrites has been hit load the best_model and return

    Parameters
    ----------
    net : torch.nn.Module
        The neural network model being trained.

    Returns
    -------
    torch.nn.Module
        The final neural network model.
    """

    _pai_log("info", f"Last Dendrites were good and this hit the max of {GPA.pc.get_max_dendrites()}")
    if not GPA.pc.get_perforated_backpropagation() and GPA.pai_tracker.member_vars["num_dendrites_added"] > 0:
        _pai_log("info", "For improved results, try perforated backpropagation next time!")
    GPA.pai_tracker.save_graphs("before_final")
    UPA.load_system(net, GPA.pc.get_save_name(), "best_model", switch_call=True)
    GPA.pai_tracker.save_graphs()
    UPA.pai_save_system(net, GPA.pc.get_save_name(), "final_clean")
    return net


_LR_SEARCH_PRE_SEARCH_COPY = "lr_search_pre_search"
_LR_SEARCH_CANDIDATE_COPY = "lr_search_candidate"


def _lr_search_best_model_paths(copy_name):
    """(best_model, copy) path pairs for the standard and _pai checkpoints."""
    folder = GPA.pc.get_save_name()
    return [
        (f"{folder}/best_model.pt", f"{folder}/{copy_name}_best_model.pt"),
        (f"{folder}/best_model_pai.pt", f"{folder}/{copy_name}_best_model_pai.pt"),
    ]


def _lr_search_copy_best_model(copy_name, restore=False):
    """Stash best_model into a named copy, or restore best_model from that copy."""
    if "RANK" in os.environ and int(os.environ["RANK"]) != 0:
        return
    for best_path, copy_path in _lr_search_best_model_paths(copy_name):
        src, dst = (copy_path, best_path) if restore else (best_path, copy_path)
        if os.path.exists(src):
            shutil.copyfile(src, dst)


def _lr_search_discard_best_model_copies():
    """Delete the temporary best_model copies once the search no longer needs them."""
    if "RANK" in os.environ and int(os.environ["RANK"]) != 0:
        return
    for copy_name in (_LR_SEARCH_PRE_SEARCH_COPY, _LR_SEARCH_CANDIDATE_COPY):
        for _, copy_path in _lr_search_best_model_paths(copy_name):
            if os.path.exists(copy_path):
                os.remove(copy_path)


def _lr_search_initialize():
    """Set up binary search state at the start of a new LR search cycle."""
    global _lr_search_session_initialized
    N = GPA.pai_tracker.member_vars["last_max_learning_rate_steps"]
    # Budget in LR steps: 2 × granularity.  Computed now since N is already known.
    # Works for any scheduler: the counter only ticks on LR value changes, not epochs.
    if GPA.pc.get_find_best_lr() and N > 0:
        max_depth = GPA.pc.get_lr_binary_search_max_depth()
        granularity = math.ceil(N / (2 ** max_depth))
        _lr_search_state["lr_step_budget"] = 2 * max(1, granularity)
    else:
        _lr_search_state["lr_step_budget"] = 0
    _lr_search_state["lr_steps_this_test"] = 0
    _lr_search_state["best_score"] = None
    _lr_search_state["best_position"] = 0
    _lr_search_state["best_label"] = ""
    _lr_search_state["lo"] = 0
    _lr_search_state["hi"] = N
    _lr_search_state["phase"] = "baseline"
    _lr_search_state["test_index"] = 0
    _lr_search_session_initialized = True

    _lr_search_discard_best_model_copies()
    if _lr_search_is_eligible():
        # Every trial reloads the switch checkpoint's global best and can rewrite
        # best_model.pt, so keep the pre-search file to reset to before each trial.
        _lr_search_copy_best_model(_LR_SEARCH_PRE_SEARCH_COPY)


def _lr_search_is_eligible():
    """True when binary search LR optimization should be active this cycle."""
    return (
        GPA.pc.get_find_best_lr()
        and GPA.pai_tracker.member_vars["scheduler"] is not None
        and not GPA.pai_tracker.member_vars["committed_to_initial_rate"]
        and GPA.pai_tracker.member_vars["last_max_learning_rate_steps"] > 0
        and (
            GPA.pai_tracker.member_vars["mode"] == "n"
            or GPA.pc.get_learn_dendrites_live()
        )
    )


def _lr_search_current_test_complete():
    """True when the current test has run its full epoch budget."""
    return (
        _lr_search_state["lr_step_budget"] > 0
        and _lr_search_state["lr_steps_this_test"] >= _lr_search_state["lr_step_budget"]
    )


def _lr_search_score_beats_best(score):
    """True if score is better than the best found so far."""
    best = _lr_search_state["best_score"]
    if best is None:
        return True  # anything beats an unset best
    if GPA.pc.get_maximizing_score():
        return score > best
    return score < best


def _lr_search_start_test_at_position(net, position):
    """Reload from the switch checkpoint with the scheduler fast-forwarded to position.

    Each binary search test starts fresh from the switch point so comparisons are fair.
    Returns net after loading.
    """
    GPA.pai_tracker.clear_optimizer_and_scheduler()
    GPA.pai_tracker.member_vars["current_n_learning_rate_initial_skip_steps"] = position
    _lr_search_state["lr_steps_this_test"] = 0
    _lr_search_copy_best_model(_LR_SEARCH_PRE_SEARCH_COPY, restore=True)
    net = UPA.load_system(
        net,
        GPA.pc.get_save_name(),
        f'switch_{len(GPA.pai_tracker.member_vars["switch_epochs"])}',
        switch_call=True,
    )
    # Reset per-cycle score so this test's peak is measured independently
    GPA.pai_tracker.member_vars["current_best_validation_score"] = 0
    # Re-apply position after load (load restores the checkpoint's value)
    GPA.pai_tracker.member_vars["current_n_learning_rate_initial_skip_steps"] = position
    return net


def _lr_search_save_candidate(net, position):
    """Save a checkpoint, PNGs, and CSVs for this position."""
    idx = _lr_search_state["test_index"]
    d = GPA.pai_tracker.member_vars["num_dendrites_added"]
    label = f'lr_search_d{d}_{idx}_pos_{position}'
    if GPA.pc.get_test_saves():
        UPA.save_system(net, GPA.pc.get_save_name(), label)
        _lr_search_copy_best_model(_LR_SEARCH_CANDIDATE_COPY)
    GPA.pai_tracker.save_graphs(f'_{label}')
    _lr_search_state["best_label"] = label
    _lr_search_state["test_index"] += 1


def _lr_search_commit_to_best(net):
    """Load the best candidate, mark search complete, and return net."""
    best_pos = _lr_search_state["best_position"]
    best_score = _lr_search_state["best_score"]
    if not GPA.pc.get_silent():
        print(
            f"LR binary search complete. "
            f"Committing to skip position {best_pos} "
            f"(score {best_score:.4f})."
        )
    GPA.pai_tracker.member_vars["committed_to_initial_rate"] = True
    # Use initial_lr_test_epoch_count (= warmup steps for one cycle, derived from the
    # baseline run at skip=0) rather than current_step_count (which is test_position + N,
    # inflating last_max by the skip offset of the final test).
    GPA.pai_tracker.member_vars["last_max_learning_rate_steps"] = (
        GPA.pai_tracker.member_vars["initial_lr_test_epoch_count"]
    )
    # Read LR before clearing — optimizer is valid here; after the load it is an
    # empty-array placeholder until the caller reinitializes it.
    GPA.pai_tracker.member_vars["last_max_learning_rate_value"] = (
        UPA.get_neuron_learning_rate(GPA.pai_tracker.member_vars["optimizer_instance"])
    )
    GPA.pai_tracker.clear_optimizer_and_scheduler()
    GPA.pai_tracker.member_vars["current_n_learning_rate_initial_skip_steps"] = best_pos
    if GPA.pc.get_test_saves():
        # Training continues from the chosen trial, so keep its best score.
        net = UPA.load_system(
            net,
            GPA.pc.get_save_name(),
            _lr_search_state["best_label"],
            switch_call=True,
            reset_best_scores=False,
        )
        # Re-apply fields that the checkpoint restored to their pre-commit values
        GPA.pai_tracker.member_vars["current_n_learning_rate_initial_skip_steps"] = best_pos
        GPA.pai_tracker.member_vars["committed_to_initial_rate"] = True
        _lr_search_copy_best_model(_LR_SEARCH_CANDIDATE_COPY, restore=True)
        d = GPA.pai_tracker.member_vars["num_dendrites_added"]
        idx = _lr_search_state["test_index"]
        GPA.pai_tracker.save_graphs(f'_lr_search_d{d}_{idx}_pos_{best_pos}_chosen')
    else:
        # Saves disabled: restart from switch point and fast-forward scheduler to best position
        net = _lr_search_start_test_at_position(net, best_pos)
        GPA.pai_tracker.member_vars["committed_to_initial_rate"] = True
    _lr_search_discard_best_model_copies()
    return net


def _lr_search_complete_baseline(net):
    """Baseline (skip=0) test finished. Record score and advance to first binary search midpoint.

    Returns (did_restructure, net).
    """
    baseline_score = GPA.pai_tracker.member_vars["current_best_validation_score"]
    N = _lr_search_state["hi"]

    _lr_search_save_candidate(net, 0)
    _lr_search_state["best_score"] = baseline_score
    _lr_search_state["best_position"] = 0

    if not GPA.pc.get_silent():
        print(
            f"LR search: baseline score at pos=0 is {baseline_score:.4f}. "
            f"Starting binary search over {N} steps."
        )

    if N <= 1:
        net = _lr_search_commit_to_best(net)
        return True, net

    _lr_search_state["phase"] = "binary_search"
    first_mid = (_lr_search_state["lo"] + _lr_search_state["hi"]) // 2
    if not GPA.pc.get_silent():
        print(
            f"LR search: testing midpoint {first_mid} "
            f'(range [{_lr_search_state["lo"]}, {_lr_search_state["hi"]}]).'
        )
    net = _lr_search_start_test_at_position(net, first_mid)
    return True, net


def _lr_search_complete_binary_step(net):
    """One binary search step finished. Update range and either commit or continue.

    Returns (did_restructure, net).
    """
    current_score = GPA.pai_tracker.member_vars["current_best_validation_score"]
    mid = GPA.pai_tracker.member_vars["current_n_learning_rate_initial_skip_steps"]

    if _lr_search_score_beats_best(current_score):
        _lr_search_state["best_score"] = current_score
        _lr_search_state["best_position"] = mid
        _lr_search_save_candidate(net, mid)
        _lr_search_state["lo"] = mid
        if not GPA.pc.get_silent():
            print(
                f"LR search: pos {mid} improved score to {current_score:.4f}. "
                f'Searching right [{_lr_search_state["lo"]}, {_lr_search_state["hi"]}].'
            )
    else:
        _lr_search_state["hi"] = mid
        if not GPA.pc.get_silent():
            print(
                f"LR search: pos {mid} score {current_score:.4f} did not beat "
                f'{_lr_search_state["best_score"]:.4f}. '
                f'Searching left [{_lr_search_state["lo"]}, {_lr_search_state["hi"]}].'
            )
        d = GPA.pai_tracker.member_vars["num_dendrites_added"]
        idx = _lr_search_state["test_index"]
        GPA.pai_tracker.save_graphs(f'_lr_search_d{d}_{idx}_pos_{mid}')
        _lr_search_state["test_index"] += 1

    if _lr_search_state["hi"] - _lr_search_state["lo"] <= 1:
        net = _lr_search_commit_to_best(net)
        return True, net

    new_mid = (_lr_search_state["lo"] + _lr_search_state["hi"]) // 2
    if not GPA.pc.get_silent():
        print(
            f"LR search: testing midpoint {new_mid} "
            f'(range [{_lr_search_state["lo"]}, {_lr_search_state["hi"]}]).'
        )
    net = _lr_search_start_test_at_position(net, new_mid)
    return True, net


def _handle_lr_binary_search(net, stepped):
    """Per-epoch driver for binary search LR optimization.

    Called every epoch while search is eligible. Counts LR steps (not wall-clock
    epochs), triggers evaluation when the LR-step budget is exhausted, and advances
    the search.  Works correctly for any scheduler type: ReduceLROnPlateau (infrequent
    steps), cosine/OneCycleLR (one step per epoch), etc.

    Returns (did_restructure, net). did_restructure is True when the optimizer
    was reset (test transition or commit).
    """
    if stepped:
        _lr_search_state["lr_steps_this_test"] += 1

    if not _lr_search_current_test_complete():
        return False, net

    phase = _lr_search_state["phase"]
    if phase == "baseline":
        return _lr_search_complete_baseline(net)
    else:
        return _lr_search_complete_binary_step(net)


def process_scheduler_update(net, accuracy, epochs_since_cycle_switch):
    """Updates the scheduler

    This increments the scheduler, but if we are automatically sweeping
    to find the best initial learning rate for a new set of dendrites
    this function also triggers the network at addition time to
    try the next value.

    Process for finding best initial learning rate for dendrites (binary search):
    1. Test skip=0 (initial LR) for lr_step_budget LR steps — establishes the baseline
    2. Binary search [0, N]: test midpoint, compare to best score
    3. If midpoint improves: update best, search the right half (lower starting LR)
    4. If midpoint does not improve: search the left half (higher starting LR)
    5. When the range narrows to 1: commit to the best position found

    Parameters
    ----------
    net : torch.nn.Module
        The neural network model being trained.
    accuracy : float
        The accuracy of the model at the current learning rate.
    epochs_since_cycle_switch : int
        The number of epochs since the last cycle switch.

    Returns
    -------
    int
        The status of restructuring or training completion.
    torch.nn.Module
        The potentially modified neural network model.
    """

    restructured = False
    learning_rate1 = UPA.get_neuron_learning_rate(
        GPA.pai_tracker.member_vars["optimizer_instance"]
    )

    if (
        type(GPA.pai_tracker.member_vars["scheduler_instance"])
        is torch.optim.lr_scheduler.ReduceLROnPlateau
    ):
        if (
            epochs_since_cycle_switch > GPA.pc.get_initial_history_after_switches()
            or GPA.pai_tracker.member_vars["mode"] == "p"
        ):
            if GPA.pc.get_verbose():
                print(
                    f"Updating scheduler with last improved "
                    f'{GPA.pai_tracker.member_vars["epoch_last_improved"]} '
                    f'from current {GPA.pai_tracker.member_vars["num_epochs_run"]}'
                )
            if GPA.pai_tracker.member_vars["scheduler"] is not None:
                GPA.pai_tracker.member_vars["scheduler_instance"].step(metrics=accuracy)
                if (
                    GPA.pai_tracker.member_vars["scheduler"]
                    is torch.optim.lr_scheduler.ReduceLROnPlateau
                ):
                    if GPA.pc.get_verbose():
                        print(
                            f"Scheduler is now at "
                            f'{GPA.pai_tracker.member_vars["scheduler_instance"].num_bad_epochs} bad epochs'
                        )
        else:
            if GPA.pc.get_verbose():
                print("Not stepping optimizer since hasnt initialized")

    elif GPA.pai_tracker.member_vars["scheduler"] is not None:
        if (
            epochs_since_cycle_switch > GPA.pc.get_initial_history_after_switches()
            or GPA.pai_tracker.member_vars["mode"] == "p"
        ):
            if GPA.pc.get_verbose():
                if hasattr(GPA.pai_tracker.member_vars["scheduler_instance"], '_step_count'):
                    count = GPA.pai_tracker.member_vars["scheduler_instance"]._step_count
                else:
                    count = GPA.pai_tracker.member_vars["scheduler_instance"].last_epoch

                print(
                    f"Incrementing scheduler to count "
                    f'{count}'
                )
            GPA.pai_tracker.member_vars["scheduler_instance"].step()
            if (
                GPA.pai_tracker.member_vars["scheduler"]
                is torch.optim.lr_scheduler.ReduceLROnPlateau
            ):
                if GPA.pc.get_verbose():
                    print(
                        f"Scheduler is now at "
                        f'{GPA.pai_tracker.member_vars["scheduler_instance"].num_bad_epochs} bad epochs'
                    )

    if (
        epochs_since_cycle_switch <= GPA.pc.get_initial_history_after_switches()
        and GPA.pai_tracker.member_vars["mode"] == "n"
    ):
        if GPA.pc.get_verbose():
            print(
                f"Not stepping with history {GPA.pc.get_initial_history_after_switches()} "
                f"and current {epochs_since_cycle_switch}"
            )

    learning_rate2 = UPA.get_neuron_learning_rate(
        GPA.pai_tracker.member_vars["optimizer_instance"]
    )

    stepped = False
    at_last_count = False

    if GPA.pc.get_verbose():
        print(
            f"Checking if at last with scores "
            f'{len(GPA.pai_tracker.member_vars["current_cycle_lr_max_scores"])}, '
            f"count since switch {epochs_since_cycle_switch} "
            f"and last total lr step count "
            f'{GPA.pai_tracker.member_vars["initial_lr_test_epoch_count"]}'
        )

    # Check if at double or exactly the test count
    if (
        len(GPA.pai_tracker.member_vars["current_cycle_lr_max_scores"]) == 0
        and epochs_since_cycle_switch
        == GPA.pai_tracker.member_vars["initial_lr_test_epoch_count"] * 2
    ) or (
        len(GPA.pai_tracker.member_vars["current_cycle_lr_max_scores"]) == 1
        and epochs_since_cycle_switch
        == GPA.pai_tracker.member_vars["initial_lr_test_epoch_count"]
    ):
        at_last_count = True

    if GPA.pc.get_verbose():
        print(
            f"At last count {at_last_count} with count {epochs_since_cycle_switch} "
            f'and last LR count {GPA.pai_tracker.member_vars["initial_lr_test_epoch_count"]}'
        )

    if learning_rate1 != learning_rate2:
        stepped = True
        GPA.pai_tracker.member_vars["current_step_count"] += 1

        if GPA.pc.get_verbose():
            print(
                f"Learning rate just stepped to {learning_rate2:.10e} "
                f'with {GPA.pai_tracker.member_vars["current_step_count"]} total steps'
            )

        if (
            GPA.pai_tracker.member_vars["current_step_count"]
            == GPA.pai_tracker.member_vars["last_max_learning_rate_steps"]
        ):
            if GPA.pc.get_verbose():
                print(
                    f'{GPA.pai_tracker.member_vars["current_step_count"]} '
                    f"steps is the max of the last switch mode"
                )
            if GPA.pai_tracker.member_vars["initial_lr_test_epoch_count"] <= 0:
                GPA.pai_tracker.member_vars["initial_lr_test_epoch_count"] = (
                    epochs_since_cycle_switch
                )

    if GPA.pc.get_verbose():
        print(
            f"Learning rates were {learning_rate1:.8e} and {learning_rate2:.8e} "
            f'started with {GPA.pai_tracker.member_vars["current_n_learning_rate_initial_skip_steps"]}, '
            f'and is now at {GPA.pai_tracker.member_vars["current_step_count"]} '
            f'committed {GPA.pai_tracker.member_vars["committed_to_initial_rate"]} '
            f"then either this (non zero) or eventually comparing to "
            f'{GPA.pai_tracker.member_vars["last_max_learning_rate_steps"]} '
            f'steps or rate {GPA.pai_tracker.member_vars["last_max_learning_rate_value"]:.8f}'
        )

    # First cycle: no LR history yet — commit to the initial rate on the first step
    if (
        stepped
        and GPA.pai_tracker.member_vars["scheduler"] is not None
        and (
            GPA.pai_tracker.member_vars["mode"] == "n"
            or GPA.pc.get_learn_dendrites_live()
        )
        and not GPA.pai_tracker.member_vars["committed_to_initial_rate"]
        and GPA.pai_tracker.member_vars["last_max_learning_rate_steps"] == 0
    ):
        if GPA.pc.get_verbose():
            print("First LR cycle: committing to initial rate immediately.")
        GPA.pai_tracker.member_vars["committed_to_initial_rate"] = True
        GPA.pai_tracker.member_vars["last_max_learning_rate_steps"] = (
            GPA.pai_tracker.member_vars["current_step_count"]
        )
        GPA.pai_tracker.member_vars["last_max_learning_rate_value"] = learning_rate2

    # Binary search LR sweep — runs every epoch, but budget counter ticks on LR steps only
    elif _lr_search_is_eligible():
        restructured, net = _handle_lr_binary_search(net, stepped)

    # After committing: keep last_max tracking in sync with current step count
    elif (
        stepped
        and GPA.pai_tracker.member_vars["committed_to_initial_rate"]
        and GPA.pai_tracker.member_vars["scheduler"] is not None
        and (
            GPA.pai_tracker.member_vars["mode"] == "n"
            or GPA.pc.get_learn_dendrites_live()
        )
    ):
        if GPA.pc.get_verbose():
            print(
                f"Advancing last_max_learning_rate_steps to "
                f'{GPA.pai_tracker.member_vars["last_max_learning_rate_steps"] + 1} '
                f"at lr {learning_rate2:.8e}"
            )
        GPA.pai_tracker.member_vars["last_max_learning_rate_steps"] += 1
        GPA.pai_tracker.member_vars["last_max_learning_rate_value"] = learning_rate2
    if restructured:
        return LR_SEARCH_OPT_RESET, net
    else:
        return NO_MODEL_UPDATE, net


class PAINeuronModuleTracker:
    """
    Manager class that tracks all neuron layers and dendrite layers,
    controls when new dendrites are added, and communicates signals to modules.
    """

    def __init__(
        self,
        doing_pai,
        save_name,
        making_graphs=True,
        param_vals_setting=-1,
        values_per_train_epoch=-1,
        values_per_val_epoch=-1,
    ):
        """Initialize the tracker

        Parameters
        ----------
        doing_pai : bool
            Whether or not dendrites should be used.
        save_name : str
            The base name for saving models and graphs.
        making_graphs : bool, optional
            Whether or not to generate graphs, by default True.
        param_vals_setting : int, optional
            Parameter values setting, by default -1.
        values_per_train_epoch : int, optional
            The number of values to look back for graphing
            during training, by default -1 (all values).
        values_per_val_epoch : int, optional
            The number of values to look back for graphing
            during validation, by default -1 (all values).
        Returns
        -------
        None
        """

        # Dict of member vars and their types for saving
        self.member_vars = {}
        self.member_var_types = {}

        # Whether or not PAI will be running
        self.member_vars["doing_pai"] = doing_pai
        self.member_var_types["doing_pai"] = "bool"

        # How many Dendrites have been added
        self.member_vars["num_dendrites_added"] = 0
        self.member_var_types["num_dendrites_added"] = "int"

        # How many Dendrites have been successfully integrated, does not count currently training dendrites
        self.member_vars["num_dendrites_integrated"] = 0
        self.member_var_types["num_dendrites_integrated"] = "int"

        # How many cycles have been run, *2 or *2+1 of the above
        self.member_vars["num_cycles"] = 0
        self.member_var_types["num_cycles"] = "int"

        # Pointers to all neuron wrapped modules
        self.neuron_module_vector = []

        # Pointers to all non neuron modules for tracking
        self.tracked_neuron_module_vector = []

        # Neuron training or dendrite training mode
        self.member_vars["mode"] = "n"
        self.member_var_types["mode"] = "string"

        # Number of epochs run excluding overwritten epochs
        self.member_vars["num_epochs_run"] = -1
        self.member_var_types["num_epochs_run"] = "int"

        # Number including overwritten epochs
        self.member_vars["total_epochs_run"] = -1
        self.member_var_types["total_epochs_run"] = "int"

        # Last epoch that validation/correlation score was improved
        self.member_vars["epoch_last_improved"] = 0
        self.member_var_types["epoch_last_improved"] = "int"

        # Running validation accuracy
        self.member_vars["running_accuracy"] = 0
        self.member_var_types["running_accuracy"] = "float"

        # True if maxing validation, False if minimizing Loss
        self.member_vars["maximizing_score"] = True
        self.member_var_types["maximizing_score"] = "bool"

        # Mode for switching back and forth between learning modes
        self.member_vars["switch_mode"] = GPA.pc.get_switch_mode()
        self.member_var_types["switch_mode"] = "int"

        # Epoch of the last switch
        self.member_vars["last_switch"] = 0
        self.member_var_types["last_switch"] = "int"

        # Highest validation score from current cycle
        self.member_vars["current_best_validation_score"] = 0
        self.member_var_types["current_best_validation_score"] = "float"

        # Last epoch where the learning rate was updated
        self.member_vars["initial_lr_test_epoch_count"] = -1
        self.member_var_types["initial_lr_test_epoch_count"] = "int"

        # Highest validation score of full run
        self.member_vars["global_best_validation_score"] = 0
        self.member_var_types["global_best_validation_score"] = "float"

        # List of switch epochs
        self.member_vars["switch_epochs"] = []
        self.member_var_types["switch_epochs"] = "int array"

        # Parameter counts at each network structure
        self.member_vars["param_counts"] = []
        self.member_var_types["param_counts"] = "int array"

        # List of epochs where switch was made to neuron training
        self.member_vars["n_switch_epochs"] = []
        self.member_var_types["n_switch_epochs"] = "int array"

        # List of epochs where switch was made to dendrite training
        self.member_vars["p_switch_epochs"] = []
        self.member_var_types["p_switch_epochs"] = "int array"

        # List of validation accuracies
        self.member_vars["accuracies"] = []
        self.member_var_types["accuracies"] = "float array"

        # List of epochs where score improved for scheduler updates
        self.member_vars["last_improved_accuracies"] = []
        self.member_var_types["last_improved_accuracies"] = "int array"

        # List of test accuracy scores registered
        self.member_vars["test_accuracies"] = []
        self.member_var_types["test_accuracies"] = "float array"

        # List of accuracies registered during neuron training
        self.member_vars["n_accuracies"] = []
        self.member_var_types["n_accuracies"] = "float array"

        # List of accuracies registered during dendrite training
        self.member_vars["p_accuracies"] = []
        self.member_var_types["p_accuracies"] = "float array"

        # Running average accuracies from recent epochs
        self.member_vars["running_accuracies"] = []
        self.member_var_types["running_accuracies"] = "float array"

        # List of additional scores recorded
        self.member_vars["extra_scores"] = {}
        self.member_var_types["extra_scores"] = "float array dictionary"

        # Extra scores not set to be graphed
        self.member_vars["extra_scores_without_graphing"] = {}
        self.member_var_types["extra_scores_without_graphing"] = (
            "float array dictionary"
        )

        # List of test scores
        self.member_vars["test_scores"] = []
        self.member_var_types["test_scores"] = "float array"

        # Extra scores calculated during neuron training
        self.member_vars["n_extra_scores"] = {}
        self.member_var_types["n_extra_scores"] = "float array dictionary"

        # List of training losses calculated
        self.member_vars["training_loss"] = []
        self.member_var_types["training_loss"] = "float array"

        # List of learning rates at each epoch
        self.member_vars["training_learning_rates"] = []
        self.member_var_types["training_learning_rates"] = "float array"

        # Best dendrite scores
        self.member_vars["best_scores"] = []
        self.member_var_types["best_scores"] = "float array array"

        # Current dendrite scores
        self.member_vars["current_scores"] = []
        self.member_var_types["current_scores"] = "float array array"

        # Index into best_scores[layer_id] where best_candidate_module was most recently saved
        # this cycle. -1 means no save yet this cycle. Overwritten each improving epoch;
        # committed into best_candidate_saved_at_all at the p→n switch.
        self.member_vars["best_candidate_saved_at"] = []
        self.member_var_types["best_candidate_saved_at"] = "int array"

        # Persistent cross-cycle history: list-per-layer of epoch indices where the best
        # candidate was saved at the END of each p-mode cycle (one entry per cycle).
        self.member_vars["best_candidate_saved_at_all"] = []
        self.member_var_types["best_candidate_saved_at_all"] = "int array array"

        # Times for neuron training epochs
        self.member_vars["n_epoch_times"] = []
        self.member_var_types["n_epoch_times"] = "float array"

        # Timing values
        self.member_vars["p_epoch_times"] = []
        self.member_var_types["p_epoch_times"] = "float array"
        self.member_vars["n_train_times"] = []
        self.member_var_types["n_train_times"] = "float array"
        self.member_vars["p_train_times"] = []
        self.member_var_types["p_train_times"] = "float array"
        self.member_vars["n_val_times"] = []
        self.member_var_types["n_val_times"] = "float array"
        self.member_vars["p_val_times"] = []
        self.member_var_types["p_val_times"] = "float array"

        # Setting for tracking timing
        self.member_vars["manual_train_switch"] = False
        self.member_var_types["manual_train_switch"] = "bool"

        # Tracking scores overwritten when reloading best model
        self.member_vars["overwritten_extras"] = []
        self.member_var_types["overwritten_extras"] = "float array dictionary array"
        self.member_vars["overwritten_vals"] = []
        self.member_var_types["overwritten_vals"] = "float array array"
        self.member_vars["overwritten_epochs"] = 0
        self.member_var_types["overwritten_epochs"] = "int"

        # Setting for determining scores
        self.member_vars["param_vals_setting"] = GPA.pc.get_param_vals_setting()
        self.member_var_types["param_vals_setting"] = "int"

        # Optimizer and scheduler types and instances
        self.member_vars["optimizer"] = None
        self.member_var_types["optimizer"] = "type"
        self.member_vars["scheduler"] = None
        self.member_var_types["scheduler"] = "type"
        self.member_vars["optimizer_instance"] = None
        self.member_var_types["optimizer_instance"] = "empty array"
        self.member_vars["scheduler_instance"] = None
        self.member_var_types["scheduler_instance"] = "empty array"

        # Flag for if the tracker was loaded
        self.loaded = False

        # flag for 
        self.member_vars["step_status"] = STEP_CLEARED
        self.member_var_types["step_status"] = "int"


        # Settings for tracking learning rates
        self.member_vars["current_n_learning_rate_initial_skip_steps"] = 0
        self.member_var_types["current_n_learning_rate_initial_skip_steps"] = "int"
        self.member_vars["last_max_learning_rate_steps"] = 0
        self.member_var_types["last_max_learning_rate_steps"] = "int"
        self.member_vars["last_max_learning_rate_value"] = -1
        self.member_var_types["last_max_learning_rate_value"] = "float"
        self.member_vars["current_cycle_lr_max_scores"] = []
        self.member_var_types["current_cycle_lr_max_scores"] = "float array"
        self.member_vars["current_step_count"] = 0
        self.member_var_types["current_step_count"] = "int"
        self.member_vars["committed_to_initial_rate"] = True
        self.member_var_types["committed_to_initial_rate"] = "bool"
        self.member_vars["best_mean_score_improved_this_epoch"] = 0
        self.member_var_types["best_mean_score_improved_this_epoch"] = "int"

        # Persisted mirror of _lr_search_state so process restarts resume mid-search
        self.member_vars["lr_search_lr_step_budget"] = 0
        self.member_var_types["lr_search_lr_step_budget"] = "int"
        self.member_vars["lr_search_lr_steps_this_test"] = 0
        self.member_var_types["lr_search_lr_steps_this_test"] = "int"
        self.member_vars["lr_search_best_score_unset"] = True
        self.member_var_types["lr_search_best_score_unset"] = "bool"
        self.member_vars["lr_search_best_score"] = 0.0
        self.member_var_types["lr_search_best_score"] = "float"
        self.member_vars["lr_search_best_position"] = 0
        self.member_var_types["lr_search_best_position"] = "int"
        self.member_vars["lr_search_best_label"] = ""
        self.member_var_types["lr_search_best_label"] = "string"
        self.member_vars["lr_search_lo"] = 0
        self.member_var_types["lr_search_lo"] = "int"
        self.member_vars["lr_search_hi"] = 0
        self.member_var_types["lr_search_hi"] = "int"
        self.member_vars["lr_search_phase"] = "baseline"
        self.member_var_types["lr_search_phase"] = "string"
        self.member_vars["lr_search_test_index"] = 0
        self.member_var_types["lr_search_test_index"] = "int"

        # Flag for if current dendrite achieved highest global score
        self.member_vars["current_n_set_global_best"] = True
        self.member_var_types["current_n_set_global_best"] = "bool"

        # Number of tries adding this dendrite count
        self.member_vars["num_dendrite_tries"] = 0
        self.member_var_types["num_dendrite_tries"] = "int"

        # Count of batches per epoch
        self.values_per_train_epoch = values_per_train_epoch
        self.values_per_val_epoch = values_per_val_epoch

        self.save_name = save_name
        self.making_graphs = making_graphs

        self.start_time = time.time()
        self.saved_time = 0
        self.start_epoch(internal_call=True)

        if GPA.pc.get_verbose():
            print(f'Initializing with switch_mode {self.member_vars["switch_mode"]}')

    def to_string(self):
        """Convert tracker values to string for saving with safetensors.

        Parameters
        ----------
        None

        Returns
        -------
        str
            Serialized tracker state suitable for storage in a safetensors field.
        """

        if GPA.pc.get_find_best_lr():
            self.member_vars["lr_search_lr_step_budget"] = _lr_search_state["lr_step_budget"]
            self.member_vars["lr_search_lr_steps_this_test"] = _lr_search_state["lr_steps_this_test"]
            self.member_vars["lr_search_best_score_unset"] = _lr_search_state["best_score"] is None
            self.member_vars["lr_search_best_score"] = (
                _lr_search_state["best_score"]
                if _lr_search_state["best_score"] is not None
                else 0.0
            )
            self.member_vars["lr_search_best_position"] = _lr_search_state["best_position"]
            self.member_vars["lr_search_best_label"] = _lr_search_state["best_label"]
            self.member_vars["lr_search_lo"] = _lr_search_state["lo"]
            self.member_vars["lr_search_hi"] = _lr_search_state["hi"]
            self.member_vars["lr_search_phase"] = _lr_search_state["phase"]
            self.member_vars["lr_search_test_index"] = _lr_search_state["test_index"]

        full_string = ""
        for var in self.member_vars:
            full_string += var + ","
            if self.member_vars[var] is None:
                full_string += "None"
                full_string += "\n"
            elif self.member_var_types[var] == "bool":
                full_string += str(self.member_vars[var])
                full_string += "\n"
            elif self.member_var_types[var] in ("int", "float", "string"):
                full_string += str(self.member_vars[var])
                full_string += "\n"
            elif self.member_var_types[var] == "type":
                name = (
                    self.member_vars[var].__module__
                    + "."
                    + self.member_vars[var].__name__
                )
                full_string += str(self.member_vars[var])
                full_string += "\n"
            elif self.member_var_types[var] == "empty array":
                full_string += "[]"
                full_string += "\n"
            elif self.member_var_types[var] in ("int array", "float array"):
                full_string += "\n"
                string = ""
                for val in self.member_vars[var]:
                    string += str(val) + ","
                # Remove the last comma
                string = string[:-1]
                full_string += string
                full_string += "\n"
            elif self.member_var_types[var] == "float array dictionary array":
                full_string += "\n"
                for array in self.member_vars[var]:
                    for key in array:
                        string = key + ","
                        for val in array[key]:
                            string += str(val) + ","
                        # Remove the last comma
                        string = string[:-1]
                        full_string += string
                        full_string += "\n"
                    full_string += "endkey"
                    full_string += "\n"
                full_string += "endarray"
                full_string += "\n"
            elif self.member_var_types[var] == "float array dictionary":
                full_string += "\n"
                for key in self.member_vars[var]:
                    string = key + ","
                    for val in self.member_vars[var][key]:
                        string += str(val) + ","
                    # Remove the last comma
                    string = string[:-1]
                    full_string += string
                    full_string += "\n"
                full_string += "end"
                full_string += "\n"
            elif self.member_var_types[var] == "float array array":
                full_string += "\n"
                for array in self.member_vars[var]:
                    string = ""
                    for val in array:
                        string += str(val) + ","
                    # Remove the last comma
                    string = string[:-1]
                    full_string += string
                    full_string += "\n"
                full_string += "end"
                full_string += "\n"
            elif self.member_var_types[var] == "int array array":
                full_string += "\n"
                for array in self.member_vars[var]:
                    string = ""
                    for val in array:
                        string += str(val) + ","
                    string = string[:-1]
                    full_string += string
                    full_string += "\n"
                full_string += "end"
                full_string += "\n"
            else:
                print("Did not find a member variable")
                pdb.set_trace()
        return full_string

    def from_string(self, string):
        """Load tracker values from string.

        Parameters
        ----------
        string : str
            The string to load from.

        Returns
        -------
        None
            This function does not return a value.
        """
        f = io.StringIO(string)
        while True:
            line = f.readline()
            if not line:
                break
            vals = line.split(",")
            var = vals[0]

            if self.member_var_types[var] == "bool":
                val = vals[1][:-1]
                if val == "True":
                    self.member_vars[var] = True
                elif val == "False":
                    self.member_vars[var] = False
                elif val == "1":
                    self.member_vars[var] = 1
                elif val == "0":
                    self.member_vars[var] = 0
                else:
                    print("Something went wrong with loading")
                    pdb.set_trace()
            elif self.member_var_types[var] == "int":
                val = vals[1]
                self.member_vars[var] = int(val)
            elif self.member_var_types[var] == "float":
                val = vals[1]
                self.member_vars[var] = float(val)
            elif self.member_var_types[var] == "string":
                val = vals[1][:-1]
                self.member_vars[var] = val
            elif self.member_var_types[var] == "type":
                # Ignore loading types, tracker should have them set up
                continue
            elif self.member_var_types[var] == "empty array":
                val = vals[1]
                self.member_vars[var] = []
            elif self.member_var_types[var] == "int array":
                vals = f.readline()[:-1].split(",")
                self.member_vars[var] = []
                if vals[0] == "":
                    continue
                for val in vals:
                    self.member_vars[var].append(int(val))
            elif self.member_var_types[var] == "float array":
                vals = f.readline()[:-1].split(",")
                self.member_vars[var] = []
                if vals[0] == "":
                    continue
                for val in vals:
                    self.member_vars[var].append(float(val))
            elif self.member_var_types[var] == "float array dictionary array":
                self.member_vars[var] = []
                line2 = f.readline()[:-1]
                while line2 != "endarray":
                    temp = {}
                    while line2 != "endkey":
                        vals = line2.split(",")
                        name = vals[0]
                        temp[name] = []
                        vals = vals[1:]
                        for val in vals:
                            temp[name].append(float(val))
                        line2 = f.readline()[:-1]
                    self.member_vars[var].append(temp)
                    line2 = f.readline()[:-1]
            elif self.member_var_types[var] == "float array dictionary":
                self.member_vars[var] = {}
                line2 = f.readline()[:-1]
                while line2 != "end":
                    vals = line2.split(",")
                    name = vals[0]
                    self.member_vars[var][name] = []
                    vals = vals[1:]
                    for val in vals:
                        self.member_vars[var][name].append(float(val))
                    line2 = f.readline()[:-1]
            elif self.member_var_types[var] == "float array array":
                self.member_vars[var] = []
                line2 = f.readline()[:-1]
                while line2 != "end":
                    vals = line2.split(",")
                    self.member_vars[var].append([])
                    if line2:
                        for val in vals:
                            self.member_vars[var][-1].append(float(val))
                    line2 = f.readline()[:-1]
            elif self.member_var_types[var] == "int array array":
                self.member_vars[var] = []
                line2 = f.readline()[:-1]
                while line2 != "end":
                    self.member_vars[var].append([])
                    if line2:
                        for val in line2.split(","):
                            self.member_vars[var][-1].append(int(val))
                    line2 = f.readline()[:-1]
            else:
                print("Did not find a member variable")

                pdb.set_trace()

        global _lr_search_session_initialized
        if not _lr_search_session_initialized:
            # First checkpoint load of this process — restore search state saved before restart.
            # Subsequent loads (switch checkpoints, candidate checkpoints loaded mid-search)
            # must NOT overwrite the live _lr_search_state.
            _lr_search_session_initialized = True
            _lr_search_state["lr_step_budget"] = self.member_vars["lr_search_lr_step_budget"]
            _lr_search_state["lr_steps_this_test"] = self.member_vars["lr_search_lr_steps_this_test"]
            _lr_search_state["best_score"] = (
                None
                if self.member_vars["lr_search_best_score_unset"]
                else self.member_vars["lr_search_best_score"]
            )
            _lr_search_state["best_position"] = self.member_vars["lr_search_best_position"]
            _lr_search_state["best_label"] = self.member_vars["lr_search_best_label"]
            _lr_search_state["lo"] = self.member_vars["lr_search_lo"]
            _lr_search_state["hi"] = self.member_vars["lr_search_hi"]
            _lr_search_state["phase"] = self.member_vars["lr_search_phase"]
            _lr_search_state["test_index"] = self.member_vars["lr_search_test_index"]

    def from_string_debug(self, string):
        """Debug function to print tracker values from string without loading them.

        Parameters
        ----------
        string : str
            The string to debug load from.

        Returns
        -------
        None
            This function does not return a value.
        """
        f = io.StringIO(string)
        print("=== DEBUGGING TRACKER VARIABLES ===")

        while True:
            line = f.readline()
            if not line:
                break
            vals = line.split(",")
            var = vals[0]

            print(f"\nVariable: {var}")
            print(f"Type: {self.member_var_types.get(var, 'UNKNOWN TYPE')}")
            print(f"Current value: {self.member_vars.get(var, 'NOT SET')}")

            if self.member_var_types.get(var) == "bool":
                val = vals[1][:-1]
                print(f"Would set to: {val} -> {val == 'True'}")

            elif self.member_var_types.get(var) == "int":
                val = vals[1]
                print(f"Would set to: {int(val)}")

            elif self.member_var_types.get(var) == "float":
                val = vals[1]
                print(f"Would set to: {float(val)}")

            elif self.member_var_types.get(var) == "string":
                val = vals[1][:-1]
                print(f"Would set to: '{val}'")

            elif self.member_var_types.get(var) == "type":
                print("Would skip (type loading)")

            elif self.member_var_types.get(var) == "empty array":
                val = vals[1]
                print(f"Would set to: [] (empty array)")

            elif self.member_var_types.get(var) == "int array":
                vals_line = f.readline()[:-1].split(",")
                print(f"Would set to int array with {len(vals_line)} elements:")
                if vals_line[0] != "":
                    print(
                        f"  Elements: {vals_line[:5]}{'...' if len(vals_line) > 5 else ''}"
                    )
                else:
                    print("  Empty array")

            elif self.member_var_types.get(var) == "float array":
                vals_line = f.readline()[:-1].split(",")
                print(f"Would set to float array with {len(vals_line)} elements:")
                if vals_line[0] != "":
                    print(
                        f"  Elements: {vals_line[:5]}{'...' if len(vals_line) > 5 else ''}"
                    )
                else:
                    print("  Empty array")

            elif self.member_var_types.get(var) == "float array dictionary array":
                print("Would process float array dictionary array:")
                array_count = 0
                line2 = f.readline()[:-1]
                while line2 != "endarray":
                    key_count = 0
                    while line2 != "endkey":
                        vals_dict = line2.split(",")
                        name = vals_dict[0]
                        print(
                            f"  Array {array_count}, Key '{name}': {len(vals_dict)-1} elements"
                        )
                        key_count += 1
                        line2 = f.readline()[:-1]
                    print(f"  Array {array_count} has {key_count} keys")
                    array_count += 1
                    line2 = f.readline()[:-1]
                print(f"  Total arrays: {array_count}")

            elif self.member_var_types.get(var) == "float array dictionary":
                print("Would process float array dictionary:")
                line2 = f.readline()[:-1]
                key_count = 0
                while line2 != "end":
                    vals_dict = line2.split(",")
                    name = vals_dict[0]
                    print(f"  Key '{name}': {len(vals_dict)-1} elements")
                    key_count += 1
                    line2 = f.readline()[:-1]
                print(f"  Total keys: {key_count}")

            elif self.member_var_types.get(var) == "float array array":
                print("Would process float array array:")
                line2 = f.readline()[:-1]
                array_count = 0
                while line2 != "end":
                    if line2:
                        vals_array = line2.split(",")
                        print(f"  Array {array_count}: {len(vals_array)} elements")
                    else:
                        print(f"  Array {array_count}: empty")
                    array_count += 1
                    line2 = f.readline()[:-1]
                print(f"  Total arrays: {array_count}")

            elif self.member_var_types.get(var) == "int array array":
                print("Would process int array array:")
                line2 = f.readline()[:-1]
                array_count = 0
                while line2 != "end":
                    if line2:
                        vals_array = line2.split(",")
                        print(f"  Array {array_count}: {len(vals_array)} elements")
                    else:
                        print(f"  Array {array_count}: empty")
                    array_count += 1
                    line2 = f.readline()[:-1]
                print(f"  Total arrays: {array_count}")

            else:
                print(f"UNKNOWN TYPE: {self.member_var_types.get(var, 'NOT FOUND')}")

        print("\n=== END DEBUG ===")

    def set_optimizer_instance(self, optimizer_instance, additional_optimizers=[]):
        """Set optimizer instance directly.

        Parameters
        ----------
        optimizer_instance : object
            The optimizer instance to set.

        Returns
        -------
        None

        """
        # This call must be first before the parameters get filtered.
        optimizer_instance.zero_grad()
        try:
            for param_group in optimizer_instance.param_groups:
                if (
                    param_group["weight_decay"] > 0
                    and GPA.pc.get_weight_decay_accepted() is False
                ):
                    _pai_log(
                        "warning",
                        "For PAI training it is recommended to not use weight decay in your optimizer",
                    )

        except:
            pass
        if GPA.pc.get_dendrite_lr_multiplier() != 1 and any(
            any(PA.is_dendrite_parameter(p) for p in param_group["params"])
            and not all(PA.is_dendrite_parameter(p) for p in param_group["params"])
            for param_group in optimizer_instance.param_groups
        ):
            _pai_log(
                "warning",
                "dendrite_lr_multiplier is set, but the optimizer trains dendrites at the "
                "learning rate of the neurons. Pass its params through UPA.get_parameter_groups",
            )
        self.member_vars["optimizer_instance"] = optimizer_instance
        if GPA.pc.get_perforated_backpropagation():
            TPB.setup_optimizer_pb(self.member_vars["optimizer_instance"])
            for optimizer in additional_optimizers:
                TPB.filter_params(optimizer)

    def set_optimizer(self, optimizer):
        """Set optimizer type to be initialized later

        Parameters
        ----------
        optimizer : object
            The optimizer type to set.

        Returns
        -------
        None

        """
        self.member_vars["optimizer"] = optimizer

    def set_scheduler(self, scheduler):
        """Set scheduler type to be initialized later

        Parameters
        ----------
        scheduler : object
            The scheduler type to set.

        Returns
        -------
        None

        """
        if scheduler is not torch.optim.lr_scheduler.ReduceLROnPlateau:
            if GPA.pc.get_verbose():
                print("Not using ReduceLROnPlateau, this is not recommended")
        self.member_vars["scheduler"] = scheduler

    def increment_scheduler(self, num_ticks, mode):
        """Increment the scheduler a set number of times.

        Used for finding best initial learning rate when adding dendrites.

        Parameters
        ----------
        num_ticks : int
            The number of scheduler steps to take.
        mode : str
            The mode for stepping the scheduler. Options are:
            - "step_learning_rate": Step based on improved accuracy epochs
            - "increment_epoch_count": Step based on total epoch count

        Returns
        -------
        current_steps : int
            The number of learning rate changes that occurred.
        learning_rate1 : float
            The final learning rate after stepping.

        """

        current_steps = 0
        current_ticker = 0

        learning_rate1 = UPA.get_neuron_learning_rate(
            GPA.pai_tracker.member_vars["optimizer_instance"]
        )

        if GPA.pc.get_verbose():
            print("Using scheduler:")
            print(type(self.member_vars["scheduler_instance"]))

        while current_ticker < num_ticks:
            if GPA.pc.get_verbose():
                print(
                    f"Lower start rate initial {learning_rate1} "
                    f'stepping {GPA.pai_tracker.member_vars["current_n_learning_rate_initial_skip_steps"]} times'
                )

            if (
                type(self.member_vars["scheduler_instance"])
                is torch.optim.lr_scheduler.ReduceLROnPlateau
            ):
                if mode == "step_learning_rate":
                    # Step with counter as last improved accuracy
                    self.member_vars["scheduler_instance"].step(
                        metrics=self.member_vars["last_improved_accuracies"][
                            GPA.pai_tracker.steps_after_switch() - 1
                        ]
                    )
                elif mode == "increment_epoch_count":
                    # Step with improved epoch counts up to current location
                    self.member_vars["scheduler_instance"].step(
                        metrics=self.member_vars["last_improved_accuracies"][
                            -((num_ticks - 1) - current_ticker) - 1
                        ]
                    )
            else:
                self.member_vars["scheduler_instance"].step()

            learning_rate2 = UPA.get_neuron_learning_rate(
                GPA.pai_tracker.member_vars["optimizer_instance"]
            )

            if learning_rate2 != learning_rate1:
                current_steps += 1
                learning_rate1 = learning_rate2
                if mode == "step_learning_rate":
                    current_ticker += 1
                if GPA.pc.get_verbose():
                    print(f"1 step {current_steps} to {learning_rate2}")

            if mode == "increment_epoch_count":
                current_ticker += 1

        return current_steps, learning_rate1

    def setup_optimizer(self, net, opt_args, sched_args=None, parameters=None):
        """Initialize the optimizer and scheduler when added.

        Parameters
        ----------
        net : object
            The neural network model.
        opt_args : dict
            The arguments for the optimizer.
        sched_args : dict, optional
            The arguments for the scheduler, by default None.

        Returns
        -------
        optimizer : object
            The initialized optimizer instance.
        scheduler : object or None
            The initialized scheduler instance, or None if no scheduler was set.

        """
        if "weight_decay" in opt_args and not GPA.pc.get_weight_decay_accepted():
            _pai_log(
                "warning",
                "For PAI training it is recommended to not use weight decay in your optimizer",
            )

        if ("model" not in opt_args.keys()) and "params" not in opt_args.keys():
            print("In setup_optimizer it will be depreciated to not pass in params yourself in the future")
            print("please change the settings to include params")
            if self.member_vars["mode"] == "n":
                if parameters is not None:
                    opt_args["params"] = parameters
                else:
                    opt_args["params"] = filter(lambda p: p.requires_grad, net.parameters())
            else:
                params = UPA.get_pai_network_params(net)
                if parameters is not None:
                    # Filter parameters to only those in params, preserving weight_decay
                    params_set = set(params)
                    filtered_params = []
                    for param_group in parameters:
                        filtered_group_params = [p for p in param_group["params"] if p in params_set]
                        if filtered_group_params:
                            filtered_params.append({
                                "params": filtered_group_params,
                                "weight_decay": param_group["weight_decay"]
                            })
                    opt_args["params"] = filtered_params
                else:
                    opt_args["params"] = params
        elif "params" in opt_args.keys():
            # Check if params is a list of param groups (dicts) or a single param group
            params_value = opt_args["params"]
            if isinstance(params_value, list) and len(params_value) > 0:
                # Check if it's a list of dicts (multiple param groups) or list of tensors (single group)
                if isinstance(params_value[0], dict):
                    # Multiple param groups format: [{"params": [...], "lr": ...}, ...]
                    # Filter each param group for requires_grad
                    filtered_param_groups = []
                    for param_group in params_value:
                        filtered_group_params = [p for p in param_group["params"] if p.requires_grad]
                        if filtered_group_params:
                            new_group = param_group.copy()
                            new_group["params"] = filtered_group_params
                            filtered_param_groups.append(new_group)
                    opt_args["params"] = filtered_param_groups
                else:
                    # Single param group format: [tensor1, tensor2, ...] or generator
                    # Filter for requires_grad
                    opt_args["params"] = [p for p in params_value if p.requires_grad]
            elif hasattr(params_value, '__iter__'):
                # Handle generators or other iterables
                opt_args["params"] = [p for p in params_value if p.requires_grad]

        if "params" in opt_args:
            opt_args["params"] = UPA.get_parameter_groups(
                opt_args["params"], opt_args.get("lr")
            )
        optimizer = self.member_vars["optimizer"](**opt_args)
        self.set_optimizer_instance(optimizer)

        if self.member_vars["scheduler"] is not None:
            # Handle SequentialLR specially
            if self.member_vars["scheduler"] is torch.optim.lr_scheduler.SequentialLR:
                """
                sched_args should be a dict with "schedulers" (list of tuples) and "milestones"
                For example:
                sequential_schedArgs = {
                    "schedulers": [
                        (warmup_scheduler_class, warmup_schedArgs),
                        (main_scheduler_class, main_schedArgs)
                    ],
                    "milestones": [switch_epoch]
                }
                """
                schedulers = []
                milestones = sched_args.get("milestones", [])
                scheduler_configs = sched_args.get("schedulers", [])
                
                for scheduler_class, scheduler_args in scheduler_configs:
                    schedulers.append(scheduler_class(optimizer, **scheduler_args))
                
                self.member_vars["scheduler_instance"] = torch.optim.lr_scheduler.SequentialLR(
                    optimizer, schedulers=schedulers, milestones=milestones
                )
            else:
                self.member_vars["scheduler_instance"] = self.member_vars["scheduler"](
                    optimizer, **sched_args
                )
            current_steps = 0

            learning_rate1 = UPA.get_neuron_learning_rate(
                GPA.pai_tracker.member_vars["optimizer_instance"]
            )

            if GPA.pc.get_verbose():
                print(
                    f"Resetting scheduler with {GPA.pai_tracker.steps_after_switch()} "
                    f"steps and {GPA.pc.get_initial_history_after_switches()} initial ticks to skip"
                )

            # Find setting of previously used learning rate before adding dendrites
            if (
                GPA.pai_tracker.member_vars[
                    "current_n_learning_rate_initial_skip_steps"
                ]
                != 0
            ):
                additional_steps, learning_rate1 = self.increment_scheduler(
                    GPA.pai_tracker.member_vars[
                        "current_n_learning_rate_initial_skip_steps"
                    ],
                    "step_learning_rate",
                )
                current_steps += additional_steps

            if self.member_vars["mode"] == "n" or GPA.pc.get_learn_dendrites_live():
                initial = GPA.pc.get_initial_history_after_switches()
            else:
                initial = 0

            if GPA.pai_tracker.steps_after_switch() > initial:
                # Minus extra 1 because this gets called after start epoch
                additional_steps, learning_rate1 = self.increment_scheduler(
                    (GPA.pai_tracker.steps_after_switch() - initial) - 1,
                    "increment_epoch_count",
                )
                current_steps += additional_steps

            if GPA.pc.get_verbose():
                print(
                    f"Scheduler update loop with {current_steps} "
                    f"ended with {learning_rate1}"
                )
                print(
                    f"Scheduler ended with {current_steps} steps "
                    f"and lr of {learning_rate1}"
                )

            self.member_vars["current_step_count"] = current_steps
            return optimizer, self.member_vars["scheduler_instance"]
        else:
            return optimizer, None

    def clear_optimizer_and_scheduler(self):
        """Clear the instances for saving.

        Parameters
        ----------
        None

        Returns
        -------
        None
            This function does not return a value.
        """
        self.member_vars["optimizer_instance"] = None
        self.member_vars["scheduler_instance"] = None

    def switch_time(self):
        """Determine if it's time to switch between neuron and dendrite training.

        Parameters
        ----------
        None

        Returns
        -------
        bool
            True if it's time to switch, False otherwise.

        Notes
        -----
        Based on current settings and history of scores.
        """

        switch_phrase = "No mode, this should never be the case."
        switch_number = GPA.pc.get_n_epochs_to_switch()
        p_switch_number = GPA.pc.get_p_epochs_to_switch() if GPA.pc.get_perforated_backpropagation() else None
        if self.member_vars["switch_mode"] == GPA.pc.DOING_SWITCH_EVERY_TIME:
            switch_phrase = "DOING_SWITCH_EVERY_TIME"
        elif self.member_vars["switch_mode"] == GPA.pc.DOING_HISTORY:
            switch_phrase = "DOING_HISTORY"
        elif self.member_vars["switch_mode"] == GPA.pc.DOING_FIXED_SWITCH:
            switch_phrase = "DOING_FIXED_SWITCH"
            switch_number = GPA.pc.get_n_fixed_switch_num()
            if GPA.pc.get_perforated_backpropagation():
                p_switch_number = GPA.pc.get_p_fixed_switch_num()
        elif self.member_vars["switch_mode"] == GPA.pc.DOING_NO_SWITCH:
            switch_phrase = "DOING_NO_SWITCH"
        else:
            print(
                "A switch mode must be set.  Check your settings for GPA.pc.set_switch_mode()."
            )
            pdb.set_trace()
        if not GPA.pc.get_silent():
            if(GPA.pc.get_perforated_backpropagation()):
                print(
                    f'Checking PAI switch with mode {self.member_vars["mode"]}, '
                    f'switch mode {switch_phrase}, epoch {self.member_vars["num_epochs_run"]}, '
                    f'last improved epoch {self.member_vars["epoch_last_improved"]}, '
                    f'last switch epoch {self.member_vars["last_switch"]}, '
                    f'total epochs {self.member_vars["total_epochs_run"]}, '
                    f'n: {switch_number}, p: {p_switch_number}, '
                    f'num_cycles: {self.member_vars["num_cycles"]}'
                )
            else:
                print(
                    f'Checking PAI switch with mode {self.member_vars["mode"]}, '
                    f'switch mode {switch_phrase}, epoch {self.member_vars["num_epochs_run"]}, '
                    f'last improved epoch {self.member_vars["epoch_last_improved"]}, '
                    f'last switch epoch {self.member_vars["last_switch"]}, '
                    f'total epochs {self.member_vars["total_epochs_run"]}, '
                    f'n: {switch_number}, num_cycles: {self.member_vars["num_cycles"]}'
                )
            print(
                f'  Score tracking: current_n_set_global_best={self.member_vars["current_n_set_global_best"]}, '
                f'global_best={self.member_vars["global_best_validation_score"]:.4f}, '
                f'current_best={self.member_vars["current_best_validation_score"]:.4f}'
            )
        if GPA.pc.get_perforated_backpropagation():
            # this will fill in epoch last improved
            TPB.best_pai_score_improved_this_epoch(self)  ## CLOSED ONLY
        if self.member_vars["switch_mode"] == GPA.pc.DOING_NO_SWITCH:
            if not GPA.pc.get_silent():
                print("Returning False - doing no switch mode")
            return False

        if self.member_vars["switch_mode"] == GPA.pc.DOING_SWITCH_EVERY_TIME:
            if not GPA.pc.get_silent():
                print("Returning True - switching every time")
            return True

        # Block mode switches while binary search LR sweep is in progress
        if GPA.pc.get_verbose():
            print("=== LR Binary Search Check ===")
            print(f'  mode == "n": {self.member_vars["mode"] == "n"}')
            print(f"  get_learn_dendrites_live(): {GPA.pc.get_learn_dendrites_live()}")
            print(f'  committed_to_initial_rate: {GPA.pai_tracker.member_vars["committed_to_initial_rate"]}')
            print(f"  get_dont_give_up_unless_learning_rate_lowered(): {GPA.pc.get_dont_give_up_unless_learning_rate_lowered()}")
            print(f'  lr_search phase: {_lr_search_state["phase"]}')
            print(f'  lr_search best_position: {_lr_search_state["best_position"]}')
            _N = self.member_vars["last_max_learning_rate_steps"]
            _depth = GPA.pc.get_lr_binary_search_max_depth()
            _gran = math.ceil(_N / (2 ** _depth)) if _N > 0 else 0
            print(
                f'  lr_search lr_steps_this_test / lr_step_budget: '
                f'{_lr_search_state["lr_steps_this_test"]} / {_lr_search_state["lr_step_budget"]}'
            )
            print(
                f"  budget formula: 2 * max(1, ceil(N({_N}) / 2^depth({_depth})={2**_depth})={_gran})"
                f" = {_lr_search_state['lr_step_budget']}"
            )
            print("==============================")

        if _lr_search_is_eligible():
            if not GPA.pc.get_silent():
                print(
                    f"Returning False - LR binary search in progress. "
                    f'Phase: {_lr_search_state["phase"]}, '
                    f'best pos so far: {_lr_search_state["best_position"]}, '
                    f'lr_step {_lr_search_state["lr_steps_this_test"]} of {_lr_search_state["lr_step_budget"]}.'
                )
            return False

        if len(self.member_vars["switch_epochs"]) == 0:
            this_count = self.member_vars["num_epochs_run"]
        else:
            this_count = (
                self.member_vars["num_epochs_run"]
                - self.member_vars["switch_epochs"][-1]
            )
        cap_switch = False
        if GPA.pc.get_perforated_backpropagation():
            cap_switch = TPB.check_cap_switch(self, this_count)

        if self.member_vars["switch_mode"] == GPA.pc.DOING_HISTORY and (
            (
                (self.member_vars["mode"] == "n")
                and (
                    self.member_vars["num_epochs_run"]
                    - self.member_vars["epoch_last_improved"]
                    >= GPA.pc.get_n_epochs_to_switch()
                )
                and this_count
                >= GPA.pc.get_initial_history_after_switches()
                + GPA.pc.get_n_epochs_to_switch()
            )
            or (GPA.pc.get_perforated_backpropagation() and TPB.history_switch(self))
            or cap_switch
        ):
            if not GPA.pc.get_silent():
                print("Returning True - History and last improved is hit")
            return True

        if self.member_vars["switch_mode"] == GPA.pc.DOING_FIXED_SWITCH and (
            (
                (self.member_vars["mode"] == "n")
                and this_count >= GPA.pc.get_n_fixed_switch_num()
                and self.member_vars["num_epochs_run"]
                >= GPA.pc.get_first_fixed_switch_num() - 1
            )
            or (GPA.pc.get_perforated_backpropagation() and TPB.fixed_switch(self, this_count))
        ):
            if not GPA.pc.get_silent():
                print("Returning True - Fixed switch number is hit")
            return True

        if not GPA.pc.get_silent():
            print("Returning False - no triggers to switch have been hit")
        return False

    def steps_after_switch(self):
        """Based on settings, return value for steps since a switch.

        Different options for param vals setting determine what is returned.

        Parameters
        ----------
        None

        Returns
        -------
        int
            The number of epochs since the last switch, or total epochs run,
            depending on settings.

        """
        if self.member_vars["param_vals_setting"] == GPA.pc.PARAM_VALS_BY_TOTAL_EPOCH:
            return self.member_vars["num_epochs_run"]
        elif (
            self.member_vars["param_vals_setting"] == GPA.pc.PARAM_VALS_BY_UPDATE_EPOCH
        ):
            return self.member_vars["num_epochs_run"] - self.member_vars["last_switch"]
        elif (
            self.member_vars["param_vals_setting"]
            == GPA.pc.PARAM_VALS_BY_NEURON_EPOCH_START
        ):
            if self.member_vars["mode"] == "p":
                return (
                    self.member_vars["num_epochs_run"] - self.member_vars["last_switch"]
                )
            else:
                return self.member_vars["num_epochs_run"]
        else:
            print(
                f'{self.member_vars["param_vals_setting"]} is not a valid param vals option'
            )
            pdb.set_trace()

    def add_pai_neuron_module(self, new_module, initial_add=True):
        """Add neuron modules to internal vectors.

        Parameters
        ----------
        new_module : object
            The new module to add.
        initial_add : bool, optional
            Whether this is the initial addition rather than loading from file

        Returns
        -------
        None

        """

        # If it's a duplicate, ignore the second addition
        if new_module in self.neuron_module_vector:
            return
        self.neuron_module_vector.append(new_module)
        if self.member_vars["doing_pai"]:
            PA.set_wrapped_params(new_module)
        if initial_add:
            self.member_vars["best_scores"].append([])
            self.member_vars["current_scores"].append([])

    def add_tracked_neuron_module(self, new_module, initial_add=True):
        """Add tracked modules to internal vectors

        Parameters
        ----------
        new_module : object
            The new module to add.
        initial_add : bool, optional
            Whether this is the initial addition rather than loading from file

        Returns
        -------
        None

        """
        # If it's a duplicate, ignore the second addition
        if new_module in self.tracked_neuron_module_vector:
            return
        self.tracked_neuron_module_vector.append(new_module)
        if self.member_vars["doing_pai"]:
            PA.set_tracked_params(new_module)

    def reset_module_vector(self, net, load_from_restart):
        """Clear internal vectors and reset from network.

        Parameters
        ----------
        net : object
            The neural network model.
        load_from_restart : bool
            Whether loading from a restart file.

        Returns
        -------
        None

        """
        self.neuron_module_vector = []
        self.tracked_neuron_module_vector = []
        this_list = UPA.get_pai_modules(net, 0)
        for module in this_list:
            self.add_pai_neuron_module(module, initial_add=load_from_restart)
        this_list = UPA.get_tracked_modules(net, 0)
        for module in this_list:
            self.add_tracked_neuron_module(module, initial_add=load_from_restart)

    def reset_vals_for_score_reset(self):
        """Reset cycle scores for new cycle.

        Parameters
        ----------
        None

        Returns
        -------
        None
            This function does not return a value.
        """

        if GPA.pc.get_find_best_lr():
            self.member_vars["committed_to_initial_rate"] = False
            print("Resetting committed to initial rate to False")
        # If retaining all dendrties always say that the current dendrites set global best for saving and loading
        if GPA.pc.get_retain_all_dendrites():
            self.member_vars["current_n_set_global_best"] = True
            self.member_vars["global_best_validation_score"] = 0
        else:
            self.member_vars["current_n_set_global_best"] = False

        # Don't reset global best, but do reset current best
        self.member_vars["current_best_validation_score"] = 0
        self.member_vars["initial_lr_test_epoch_count"] = -1

    def set_dendrite_training(self):
        """Signal all layers to start dendrite training.

        Parameters
        ----------
        None

        Returns
        -------
        None
            This function does not return a value.
        """
        if GPA.pc.get_verbose():
            print("Calling set_dendrite_training")

        for layer in self.neuron_module_vector[:]:
            worked = layer.set_mode("p")
            """
            worked is False when a layer was added to the neuron module vector
            but then it's never actually been used. This can happen when
            you have set a layer to have requires_grad = False or when
            you have a module as a member variable but it's not actually
            part of the network. Should be moved to be a tracked layer
            rather than a neuron layer.
            """
            if not worked:
                self.neuron_module_vector.remove(layer)

        for layer in self.tracked_neuron_module_vector[:]:
            worked = layer.set_mode("p")

        self.create_new_dendrite_module()
        self.member_vars["mode"] = "p"
        self.member_vars["current_n_learning_rate_initial_skip_steps"] = 0

        if GPA.pc.get_learn_dendrites_live():
            self.reset_vals_for_score_reset()

        self.member_vars["last_max_learning_rate_steps"] = self.member_vars[
            "current_step_count"
        ]

        if GPA.pc.get_find_best_lr():
            _lr_search_initialize()

        GPA.pai_tracker.member_vars["current_cycle_lr_max_scores"] = []
        GPA.pai_tracker.member_vars["num_cycles"] += 1


    def set_neuron_training(self):
        """Signal all layers to start neuron training.

        Parameters
        ----------
        None

        Returns
        -------
        None
            This function does not return a value.
        """
        for module in self.neuron_module_vector:
            module.set_mode("n")
        for module in self.tracked_neuron_module_vector[:]:
            module.set_mode("n")

        # Commit this cycle's final best-candidate save position into the persistent history.
        for _lid, _save_idx in enumerate(self.member_vars["best_candidate_saved_at"]):
            if _save_idx >= 0:
                while len(self.member_vars["best_candidate_saved_at_all"]) <= _lid:
                    self.member_vars["best_candidate_saved_at_all"].append([])
                self.member_vars["best_candidate_saved_at_all"][_lid].append(_save_idx)
        # Reset per-cycle tracker for the next p-mode run.
        self.member_vars["best_candidate_saved_at"] = [-1] * len(
            self.member_vars["best_candidate_saved_at"]
        )

        self.member_vars["mode"] = "n"
        self.member_vars["num_dendrites_added"] += 1
        self.member_vars["current_n_learning_rate_initial_skip_steps"] = 0
        self.reset_vals_for_score_reset()

        self.member_vars["current_cycle_lr_max_scores"] = []
        if GPA.pc.get_learn_dendrites_live():
            self.member_vars["last_max_learning_rate_steps"] = self.member_vars[
                "current_step_count"
            ]

        if GPA.pc.get_find_best_lr():
            _lr_search_initialize()

        GPA.pai_tracker.member_vars["num_cycles"] += 1

        if GPA.pc.get_reset_best_score_on_switch():
            GPA.pai_tracker.member_vars["current_best_validation_score"] = 0
            GPA.pai_tracker.member_vars["running_accuracy"] = 0

    def start_epoch(self, internal_call=False):
        """Perform steps for when a new training epoch is about to begin.

        Parameters
        ----------
        internal_call : bool, optional
            Whether this is an internal call or manual call

        Returns
        -------
        None

        Notes
        -----
        If you ever need to call this manually, set internal_call to False.

        """
        if self.member_vars["manual_train_switch"] and internal_call:
            return

        if not internal_call and not self.member_vars["manual_train_switch"]:
            self.member_vars["manual_train_switch"] = True
            self.saved_time = 0
            self.member_vars["num_epochs_run"] = -1
            self.member_vars["total_epochs_run"] = -1

        end = time.time()
        if self.member_vars["manual_train_switch"]:
            if self.saved_time != 0:
                if self.member_vars["mode"] == "p":
                    self.member_vars["p_val_times"].append(end - self.saved_time)
                else:
                    self.member_vars["n_val_times"].append(end - self.saved_time)

        if self.member_vars["mode"] == "p":
            for layer in self.neuron_module_vector:
                for m in range(0, GPA.pc.get_global_candidates()):
                    with torch.no_grad():
                        if GPA.pc.get_verbose():
                            print(f"Resetting score for {layer.name}")
                        dv = layer.dendrite_module.dendrite_values[m]
                        # epoch_start_best_score and nodes_* only exist for covariance-based loss classes.
                        if hasattr(dv, 'epoch_start_best_score'):
                            # Snapshot best_score before reset so we can compute per-epoch improvement
                            dv.epoch_start_best_score.copy_(dv.best_score.detach())
                            dv.nodes_best_improved_this_epoch = (
                                dv.nodes_best_improved_this_epoch * 0
                            )
                            dv.nodes_improved_any = dv.nodes_improved_any * 0
                        # best_score_improved_this_epoch exists for all PBP loss classes;
                        # reset it every epoch so it reliably signals this-epoch saves.
                        if hasattr(dv, 'best_score_improved_this_epoch'):
                            dv.best_score_improved_this_epoch = (
                                dv.best_score_improved_this_epoch * 0
                            )
            if GPA.pc.get_perforated_backpropagation():
                self.member_vars["best_mean_score_improved_this_epoch"] = 0
        self.member_vars["num_epochs_run"] += 1
        self.member_vars["total_epochs_run"] = (
            self.member_vars["num_epochs_run"] + self.member_vars["overwritten_epochs"]
        )
        self.saved_time = end

        # Decoupled epoch-start hook.  Registered callbacks apply their own dendrite-mode
        # filter, so no mode check is placed here; the default list is empty (a no-op).
        for epoch_callback in GPA.pc.get_epoch_start_callbacks():
            epoch_callback(self)

    def stop_epoch(self, internal_call=False):
        """Perform steps when a training epoch has completed.

        Parameters
        ----------
        internal_call : bool, optional
            Whether this is an internal call or manual call

        Returns
        -------
        None

        Notes
        -----
        If you ever need to call this manually, set internal_call to False.

        """
        end = time.time()
        if self.member_vars["manual_train_switch"] and internal_call:
            return

        if self.member_vars["manual_train_switch"]:
            if self.member_vars["mode"] == "p":
                self.member_vars["p_train_times"].append(end - self.saved_time)
            else:
                self.member_vars["n_train_times"].append(end - self.saved_time)
        else:
            if self.member_vars["mode"] == "p":
                self.member_vars["p_epoch_times"].append(end - self.saved_time)
            else:
                self.member_vars["n_epoch_times"].append(end - self.saved_time)

        self.saved_time = end

        # Decoupled epoch-stop hook.  Registered callbacks apply their own dendrite-mode
        # filter, so no mode check is placed here; the default list is empty (a no-op).
        for epoch_callback in GPA.pc.get_epoch_stop_callbacks():
            epoch_callback(self)

    def initialize(
        self,
        model,
        doing_pai=True,
        save_name="PAI",
        making_graphs=True,
        maximizing_score=True,
        num_classes=10000,
        values_per_train_epoch=-1,
        values_per_val_epoch=-1,
        zooming_graph=True,
    ):
        """Setup the tracker with initial settings.


        Parameters
        ----------
        model : object
            The neural network model.
        doing_pai : bool, optional
            Whether to add dendrites, by default True.
        save_name : str, optional
            The name under which to save the model.
        making_graphs : bool, optional
            Whether to make graphs, by default True.
        maximizing_score : bool, optional
            Whether to maximize the score, by default True.
        num_classes : int, optional
            The number of classes in the dataset, unused
        values_per_train_epoch : int, optional
            The number of values to look back for graphing
            during training, by default -1 (all values).
        values_per_val_epoch : int, optional
            The number of values to look back for graphing
            during validation, by default -1 (all values).
        zooming_graph : bool, optional
            Whether to zoom on graphs, by default True.


        Returns
        -------
        nn.Module
            Converted model instance configured for the tracker settings.
        """
        model = UPA.convert_network(model)
        self.member_vars["doing_pai"] = doing_pai
        self.member_vars["maximizing_score"] = maximizing_score
        self.save_name = save_name
        self.zooming_graph = zooming_graph
        self.making_graphs = making_graphs

        if not self.loaded:
            self.member_vars["running_accuracy"] = (1.0 / num_classes) * 100

        self.values_per_train_epoch = values_per_train_epoch
        self.values_per_val_epoch = values_per_val_epoch

        if GPA.pc.get_testing_dendrite_capacity():
            if not GPA.pc.get_silent():
                print("Running a test of Dendrite Capacity.")
            GPA.pc.set_switch_mode(GPA.pc.DOING_SWITCH_EVERY_TIME)
            self.member_vars["switch_mode"] = GPA.pc.get_switch_mode()
            GPA.pc.set_retain_all_dendrites(True)
            GPA.pc.set_max_dendrite_tries(1000)
            GPA.pc.set_max_dendrites(1000)
            if GPA.pc.get_perforated_backpropagation():
                GPA.pc.set_initial_correlation_batches(1)
        else:
            if not GPA.pc.get_silent():
                print("Running Dendrite Experiment")
        return model

    def generate_accuracy_plots(self, ax, save_folder, extra_string):
        """
        Generate plots and csvs for accuracy

        Parameters
        ----------
        ax : object
            The matplotlib axis to plot on.
        save_folder : str
            The folder to save the plots and csvs in.
        extra_string : str
            An extra string to append to the filenames.

        Returns
        -------
        None

        """

        # If scores are being saved for epochs that get overwritten, plot them
        for list_id in range(len(self.member_vars["overwritten_extras"])):
            for extra_id in self.member_vars["overwritten_extras"][list_id]:
                ax.plot(
                    np.arange(
                        len(self.member_vars["overwritten_extras"][list_id][extra_id])
                    ),
                    self.member_vars["overwritten_extras"][list_id][extra_id],
                    color=_PAI_PALETTE["train"],
                    alpha=0.35,
                )
            ax.plot(
                np.arange(len(self.member_vars["overwritten_vals"][list_id])),
                self.member_vars["overwritten_vals"][list_id],
                color=_PAI_PALETTE["validation"],
                alpha=0.35,
            )

        # Determine which accuracy vector to use
        if GPA.pc.get_drawing_pai():
            accuracies = self.member_vars["accuracies"]
        else:
            accuracies = self.member_vars["n_accuracies"]

        # Get pointer to additional scores being saved
        extra_scores = self.member_vars["extra_scores"]

        # Plot the main accuracy scores
        ax.plot(
            np.arange(len(accuracies)),
            accuracies,
            label="Validation Scores",
            color=_PAI_PALETTE["validation"],
        )
        ax.plot(
            np.arange(len(self.member_vars["running_accuracies"])),
            self.member_vars["running_accuracies"],
            label="Validation Running Scores",
            color=_PAI_PALETTE["validation"],
            alpha=0.4,
        )

        # Plot additional scores
        for extra_index, extra_score in enumerate(extra_scores):
            ax.plot(
                np.arange(len(extra_scores[extra_score])),
                extra_scores[extra_score],
                label=extra_score,
                color=_pai_extra_score_color(extra_score, extra_index),
            )

        plt.title(save_folder + "/" + self.save_name + "Scores")
        plt.xlabel("Epochs")
        plt.ylabel("Score")

        # Add point at epoch last improved and best validation score
        if GPA.pc.get_drawing_pai():
            ax.plot(
                self.member_vars["epoch_last_improved"],
                self.member_vars["global_best_validation_score"],
                "o",
                color=_PAI_PALETTE["marker_best"],
                label="Global best (y)",
            )
            ax.plot(
                self.member_vars["epoch_last_improved"],
                accuracies[self.member_vars["epoch_last_improved"]],
                "o",
                color=_PAI_PALETTE["marker_improved"],
                label="Epoch Last Improved",
            )
        else:
            if self.member_vars["mode"] == "n":
                missed_time = (
                    self.member_vars["num_epochs_run"]
                    - self.member_vars["epoch_last_improved"]
                )
                ax.plot(
                    (len(self.member_vars["n_accuracies"]) - 1) - missed_time,
                    self.member_vars["n_accuracies"][-(missed_time + 1)],
                    "o",
                    color=_PAI_PALETTE["marker_improved"],
                    label="Epoch Last Improved",
                )

        # Generate csv file for the values graphed
        pd1 = pd.DataFrame(
            {"Epochs": np.arange(len(accuracies)), "Validation Scores": accuracies}
        )
        pd2 = pd.DataFrame(
            {
                "Epochs": np.arange(len(self.member_vars["running_accuracies"])),
                "Validation Running Scores": self.member_vars["running_accuracies"],
            }
        )
        pd1 = pd.concat([pd1, pd.DataFrame(pd2)], ignore_index=True)
        for extra_score in extra_scores:
            pd2 = pd.DataFrame(
                {
                    "Epochs": np.arange(len(extra_scores[extra_score])),
                    extra_score: extra_scores[extra_score],
                }
            )
            pd1 = pd.concat([pd1, pd.DataFrame(pd2)], ignore_index=True)
        extra_scores_without_graphing = self.member_vars[
            "extra_scores_without_graphing"
        ]
        for extra_score in extra_scores_without_graphing:
            pd2 = pd.DataFrame(
                {
                    "Epochs": np.arange(
                        len(extra_scores_without_graphing[extra_score])
                    ),
                    extra_score: extra_scores_without_graphing[extra_score],
                }
            )
            pd1 = pd.concat([pd1, pd.DataFrame(pd2)], ignore_index=True)
        pd1.to_csv(
            save_folder + "/" + self.save_name + extra_string + "Scores.csv",
            index=False,
        )
        del pd1, pd2

        # Set y min and max to zoom in on important part of axis
        if (
            len(self.member_vars["switch_epochs"]) > 0
            and self.member_vars["switch_epochs"][0] > 0
            and self.zooming_graph
        ):
            if GPA.pai_tracker.member_vars["maximizing_score"]:
                min_val = np.array(
                    accuracies[0 : self.member_vars["switch_epochs"][0]]
                ).mean()
                for extra_score in extra_scores:
                    min_pot = np.array(
                        extra_scores[extra_score][
                            0 : self.member_vars["switch_epochs"][0]
                        ]
                    ).mean()
                    if min_pot < min_val:
                        min_val = min_pot
                ax.set_ylim(ymin=min_val)
            else:
                max_val = np.array(
                    accuracies[0 : self.member_vars["switch_epochs"][0]]
                ).mean()
                for extra_score in extra_scores:
                    max_pot = np.array(
                        extra_scores[extra_score][
                            0 : self.member_vars["switch_epochs"][0]
                        ]
                    ).mean()
                    if max_pot > max_val:
                        max_val = max_pot
                ax.set_ylim(ymax=max_val)

        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        _pai_grid(ax)

        # Draw vertical lines for epochs where a dendrite switch occurred.
        # Colour by the phase being entered: dendrite/PAI phase -> teal,
        # normal phase -> orange, alternating starting with dendrite.
        if GPA.pc.get_drawing_pai() and self.member_vars["doing_pai"]:
            for i, switcher in enumerate(self.member_vars["switch_epochs"]):
                # Mode always starts at "n" and switch_epochs alternates
                # n->p->n->p..., so the first switch enters the dendrite
                # phase and every other one alternates from there.
                entering_p = (i % 2) == 0
                plt.axvline(
                    x=switcher,
                    ymin=0,
                    ymax=1,
                    color=_PAI_PALETTE["dendrite"]
                    if entering_p
                    else _PAI_PALETTE["normal"],
                )
        else:
            for switcher in self.member_vars["n_switch_epochs"]:
                plt.axvline(
                    x=switcher, ymin=0, ymax=1, color=_PAI_PALETTE["normal"]
                )

    def generate_time_plots(self, ax, save_folder, extra_string):
        """
        Generate plots and csvs for timing

        Parameters
        ----------
        ax : object
            The matplotlib axis to plot on.
        save_folder : str
            The folder to save the plots and csvs in.
        extra_string : str
            An extra string to append to the filenames.

        Returns
        -------
        None

        """
        if self.member_vars["manual_train_switch"]:
            ax.plot(
                np.arange(len(self.member_vars["n_train_times"])),
                self.member_vars["n_train_times"],
                label="Normal Epoch Train Times",
                color=_PAI_PALETTE["normal"],
            )
            ax.plot(
                np.arange(len(self.member_vars["p_train_times"])),
                self.member_vars["p_train_times"],
                label="PAI Epoch Train Times",
                color=_PAI_PALETTE["dendrite"],
            )
            ax.plot(
                np.arange(len(self.member_vars["n_val_times"])),
                self.member_vars["n_val_times"],
                label="Normal Epoch Val Times",
                color=_PAI_PALETTE["normal"],
                alpha=0.45,
            )
            ax.plot(
                np.arange(len(self.member_vars["p_val_times"])),
                self.member_vars["p_val_times"],
                label="PAI Epoch Val Times",
                color=_PAI_PALETTE["dendrite"],
                alpha=0.45,
            )

            plt.title(
                save_folder + "/" + self.save_name + "times (by train() and eval())"
            )
            plt.xlabel("Iteration")
            plt.ylabel("Epoch Time in Seconds ")
            ax.set_ylim(ymin=0)
            ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
            _pai_grid(ax)

            pd1 = pd.DataFrame(
                {
                    "Epochs": np.arange(len(self.member_vars["n_train_times"])),
                    "Normal Epoch Train Times": self.member_vars["n_train_times"],
                }
            )
            pd2 = pd.DataFrame(
                {
                    "Epochs": np.arange(len(self.member_vars["p_train_times"])),
                    "PAI Epoch Train Times": self.member_vars["p_train_times"],
                }
            )
            pd1 = pd.concat([pd1, pd.DataFrame(pd2)], ignore_index=True)

            pd2 = pd.DataFrame(
                {
                    "Epochs": np.arange(len(self.member_vars["n_val_times"])),
                    "Normal Epoch Val Times": self.member_vars["n_val_times"],
                }
            )
            pd1 = pd.concat([pd1, pd.DataFrame(pd2)], ignore_index=True)

            pd2 = pd.DataFrame(
                {
                    "Epochs": np.arange(len(self.member_vars["p_val_times"])),
                    "PAI Epoch Val Times": self.member_vars["p_val_times"],
                }
            )
            pd1 = pd.concat([pd1, pd.DataFrame(pd2)], ignore_index=True)

            pd1.to_csv(
                save_folder + "/" + self.save_name + extra_string + "Times.csv",
                index=False,
            )
            del pd1, pd2
        else:
            ax.plot(
                np.arange(len(self.member_vars["n_epoch_times"])),
                self.member_vars["n_epoch_times"],
                label="Normal Epoch Times",
                color=_PAI_PALETTE["normal"],
            )
            ax.plot(
                np.arange(len(self.member_vars["p_epoch_times"])),
                self.member_vars["p_epoch_times"],
                label="PAI Epoch Times",
                color=_PAI_PALETTE["dendrite"],
            )

            plt.title(
                save_folder + "/" + self.save_name + "times (by train() and eval())"
            )
            plt.xlabel("Iteration")
            plt.ylabel("Epoch Time in Seconds ")
            ax.set_ylim(ymin=0)
            ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
            _pai_grid(ax)

            pd1 = pd.DataFrame(
                {
                    "Epochs": np.arange(len(self.member_vars["n_epoch_times"])),
                    "Normal Epoch Times": self.member_vars["n_epoch_times"],
                }
            )
            pd2 = pd.DataFrame(
                {
                    "Epochs": np.arange(len(self.member_vars["p_epoch_times"])),
                    "PAI Epoch Times": self.member_vars["p_epoch_times"],
                }
            )
            pd1 = pd.concat([pd1, pd.DataFrame(pd2)], ignore_index=True)

            pd1.to_csv(
                save_folder + "/" + self.save_name + extra_string + "Times.csv",
                index=False,
            )
            del pd1, pd2

        if self.values_per_train_epoch != -1 and self.values_per_val_epoch != -1:
            ax2 = ax.twinx()  # Second axes sharing same x-axis
            ax2.set_ylabel("Single Datapoint Time in Seconds")

            ax2.plot(
                np.arange(len(self.member_vars["n_train_times"])),
                np.array(self.member_vars["n_train_times"])
                / self.values_per_train_epoch,
                linestyle="dashed",
                label="Normal Train Item Times",
                color=_PAI_PALETTE["normal"],
            )
            ax2.plot(
                np.arange(len(self.member_vars["p_train_times"])),
                np.array(self.member_vars["p_train_times"])
                / self.values_per_train_epoch,
                linestyle="dashed",
                label="PAI Train Item Times",
                color=_PAI_PALETTE["dendrite"],
            )
            ax2.plot(
                np.arange(len(self.member_vars["n_val_times"])),
                np.array(self.member_vars["n_val_times"]) / self.values_per_val_epoch,
                linestyle="dashed",
                label="Normal Val Item Times",
                color=_PAI_PALETTE["normal"],
                alpha=0.45,
            )
            ax2.plot(
                np.arange(len(self.member_vars["p_val_times"])),
                np.array(self.member_vars["p_val_times"]) / self.values_per_val_epoch,
                linestyle="dashed",
                label="PAI Val Item Times",
                color=_PAI_PALETTE["dendrite"],
                alpha=0.45,
            )
            ax2.tick_params(axis="y")
            ax2.set_ylim(ymin=0)
            ax2.legend(bbox_to_anchor=(1.05, 1), loc="upper left")

    def generate_learning_rate_plots(self, ax, save_folder, extra_string):
        """
        Generate plots and csvs for learning rate

        Parameters
        ----------
        ax : object
            The matplotlib axis to plot on.
        save_folder : str
            The folder to save the plots and csvs in.
        extra_string : str
            An extra string to append to the filenames.

        Returns
        -------
        None

        """
        ax.plot(
            np.arange(len(self.member_vars["training_learning_rates"])),
            self.member_vars["training_learning_rates"],
            label="learning_rate",
            color=_PAI_PALETTE["learning_rate"],
        )
        plt.title(save_folder + "/" + self.save_name + "learning_rate")
        plt.xlabel("Epochs")
        plt.ylabel("learning_rate")
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        _pai_grid(ax)

        pd1 = pd.DataFrame(
            {
                "Epochs": np.arange(len(self.member_vars["training_learning_rates"])),
                "learning_rate": self.member_vars["training_learning_rates"],
            }
        )
        pd1.to_csv(
            save_folder + "/" + self.save_name + extra_string + "learning_rate.csv",
            index=False,
        )
        del pd1

    def get_current_pb_scores(self):
        """
        Get the latest best PBScore of each dendrite layer, the same numbers
        written to the Best PBScores csv.

        Returns
        -------
        dict[str, Any]
            Layer name to score.  Empty outside of dendrite scoring phases,
            when no candidate dendrites are being scored.

        """
        if not self.member_vars["doing_pai"]:
            return {}
        if not GPA.pc.get_perforated_backpropagation():
            return {}
        # Scores only advance while candidate dendrites are being trained
        if (
            self.member_vars["mode"] != "p"
            and not GPA.pc.get_learn_dendrites_live()
        ):
            return {}

        scores = {}
        for layer_id in range(len(self.neuron_module_vector)):
            if layer_id >= len(self.member_vars["best_scores"]):
                continue
            layer_scores = self.member_vars["best_scores"][layer_id]
            if len(layer_scores) == 0:
                continue
            score = layer_scores[-1]
            if hasattr(score, "item"):
                score = score.item()
            score = float(score)
            if math.isnan(score) or math.isinf(score):
                continue
            scores[self.neuron_module_vector[layer_id].name] = score
        return scores

    def get_current_pb_scores_current(self):
        """
        Like :meth:`get_current_pb_scores` but returns the *current* (not best)
        PBScore of each dendrite layer - ``current_scores[layer][-1]`` - the
        dashed series in ``generate_dendrite_learning_plots``.

        Returns
        -------
        dict
            Layer name to score.  Empty outside of dendrite scoring phases.
        """
        if not self.member_vars["doing_pai"]:
            return {}
        if not GPA.pc.get_perforated_backpropagation():
            return {}
        if (
            self.member_vars["mode"] != "p"
            and not GPA.pc.get_learn_dendrites_live()
        ):
            return {}

        scores = {}
        for layer_id in range(len(self.neuron_module_vector)):
            if layer_id >= len(self.member_vars["current_scores"]):
                continue
            layer_scores = self.member_vars["current_scores"][layer_id]
            if len(layer_scores) == 0:
                continue
            score = layer_scores[-1]
            if hasattr(score, "item"):
                score = score.item()
            score = float(score)
            if math.isnan(score) or math.isinf(score):
                continue
            scores[self.neuron_module_vector[layer_id].name] = score
        return scores

    def generate_dendrite_learning_plots(self, ax, save_folder, extra_string):
        """
        Generate dendrite score plots for the tracker.
        Also saves csv files associated with the plots.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Axis used for plotting dendrite-learning curves.
        save_folder : str
            Directory where plot images and CSV summaries are written.
        extra_string : str
            Filename suffix used to distinguish this output set.

        Returns
        -------
        None
            Saves plots and score CSV files to disk.
        """
        if self.member_vars["doing_pai"]:
            pd1 = None
            pd2 = None
            num_colors = len(self.neuron_module_vector)

            layer_colors = [
                _PAI_DENDRITE_CYCLE[i % len(_PAI_DENDRITE_CYCLE)]
                for i in range(num_colors)
            ]

            for layer_id in range(len(self.neuron_module_vector)):
                color = layer_colors[layer_id]
                ax.plot(
                    np.arange(len(self.member_vars["best_scores"][layer_id])),
                    self.member_vars["best_scores"][layer_id],
                    label=self.neuron_module_vector[layer_id].name,
                    color=color,
                )

                # Collect indices to dot: all committed cycle-end saves plus the
                # current cycle's latest save (if any).  The current-cycle save is
                # in best_candidate_saved_at (a single int, -1 when no save yet);
                # previous cycles' saves are in best_candidate_saved_at_all.
                _saved_at_all = self.member_vars["best_candidate_saved_at_all"]
                _save_indices = list(_saved_at_all[layer_id]) if layer_id < len(_saved_at_all) else []
                _cur = self.member_vars["best_candidate_saved_at"]
                _cur_idx = _cur[layer_id] if layer_id < len(_cur) else -1
                if _cur_idx >= 0 and _cur_idx not in _save_indices:
                    _save_indices.append(_cur_idx)
                for _save_idx in _save_indices:
                    if 0 <= _save_idx < len(self.member_vars["best_scores"][layer_id]):
                        ax.plot(
                            _save_idx,
                            self.member_vars["best_scores"][layer_id][_save_idx],
                            "o",
                            color=color,
                            markersize=6,
                            zorder=5,
                        )

                pd2 = pd.DataFrame(
                    {
                        "Epochs": np.arange(
                            len(self.member_vars["best_scores"][layer_id])
                        ),
                        f"Best ever for all nodes Layer {self.neuron_module_vector[layer_id].name}": self.member_vars[
                            "best_scores"
                        ][
                            layer_id
                        ],
                    }
                )

                if pd1 is None:
                    pd1 = pd2
                else:
                    pd1 = pd.concat([pd1, pd.DataFrame(pd2)], ignore_index=True)

                if len(self.member_vars["current_scores"][layer_id]) != 0:
                    ax.plot(
                        np.arange(len(self.member_vars["current_scores"][layer_id])),
                        self.member_vars["current_scores"][layer_id],
                        label=f"Current:{self.neuron_module_vector[layer_id].name}",
                        color=color,
                        linestyle="--",
                    )

                pd2 = pd.DataFrame(
                    {
                        "Epochs": np.arange(
                            len(self.member_vars["current_scores"][layer_id])
                        ),
                        f"Best current for all nodes Layer {self.neuron_module_vector[layer_id].name}":
                            self.member_vars[
                                "current_scores"
                            ][
                                layer_id
                            ],
                    }
                )
                pd1 = pd.concat([pd1, pd.DataFrame(pd2)], ignore_index=True)

            plt.title(save_folder + "/" + self.save_name + " Best PBScores")
            plt.xlabel("Epochs")
            plt.ylabel("Best PBScore")
            ax.legend(
                bbox_to_anchor=(1.05, 1),
                loc="upper left",
                ncol=max(1, math.ceil(len(self.neuron_module_vector) / 30)),
            )
            _pai_grid(ax)
            for switcher in self.member_vars["p_switch_epochs"]:
                plt.axvline(
                    x=switcher, ymin=0, ymax=1, color=_PAI_PALETTE["dendrite"]
                )

            if self.member_vars["mode"] == "p":
                missed_time = (
                    self.member_vars["num_epochs_run"]
                    - self.member_vars["epoch_last_improved"]
                )
                plt.axvline(
                    x=(len(self.member_vars["best_scores"][0]) - (missed_time + 1)),
                    ymin=0,
                    ymax=1,
                    color=_PAI_PALETTE["normal"],
                )

            # pd1 here will be none if no PB layers are created
            if pd1 is not None:
                pd1.to_csv(
                    save_folder
                    + "/"
                    + self.save_name
                    + extra_string
                    + "Best PBScores.csv",
                    index=False,
                )
            del pd1, pd2

    def generate_extra_csv_files(self, save_folder, extra_string):
        """
        Generate additional csvs

        Parameters
        ----------
        save_folder : str
            The folder to save the plots and csvs in.
        extra_string : str
            An extra string to append to the filenames.

        Returns
        -------
        None

        """
        pd1 = pd.DataFrame(
            {
                "Switch Number": np.arange(len(self.member_vars["switch_epochs"])),
                "Switch Epoch": self.member_vars["switch_epochs"],
            }
        )
        pd1.to_csv(
            save_folder + "/" + self.save_name + extra_string + "switch_epochs.csv",
            index=False,
        )
        del pd1

        pd1 = pd.DataFrame(
            {
                "Switch Number": np.arange(len(self.member_vars["param_counts"])),
                "Param Count": self.member_vars["param_counts"],
            }
        )
        pd1.to_csv(
            save_folder + "/" + self.save_name + extra_string + "param_counts.csv",
            index=False,
        )
        del pd1

        """
        Create best_arch_scores.csv file
        When working with dendrites there is a tradeoff between additional param count and score improvement.
        This file will help track that tradeoff by recording the best scores for all extra_scores
        and extra_scores_without_graphing for each architecture version.
        The scores recorded here are from the epoch when the best validation score was found
        within each switch_epoch boundary.
        """
        switch_counts = len(self.member_vars["switch_epochs"])
        best_valid = []
        associated_params = []
        
        # Initialize dictionaries to store best scores for each extra score type
        best_extra_scores = {}
        for score_name in self.member_vars["extra_scores"]:
            best_extra_scores[score_name] = []
        for score_name in self.member_vars["extra_scores_without_graphing"]:
            best_extra_scores[score_name] = []

        for switch in range(0, switch_counts, 2):
            start_index = 0
            if switch != 0:
                start_index = self.member_vars["switch_epochs"][switch - 1] + 1
            end_index = self.member_vars["switch_epochs"][switch] + 1

            if GPA.pai_tracker.member_vars["maximizing_score"]:
                best_valid_index = start_index + np.argmax(
                    self.member_vars["accuracies"][start_index:end_index]
                )
            else:
                best_valid_index = start_index + np.argmin(
                    self.member_vars["accuracies"][start_index:end_index]
                )

            best_valid_score = self.member_vars["accuracies"][best_valid_index]
            best_valid.append(best_valid_score)
            
            # Get corresponding scores from all extra_scores
            for score_name in self.member_vars["extra_scores"]:
                if best_valid_index < len(self.member_vars["extra_scores"][score_name]):
                    best_extra_scores[score_name].append(
                        self.member_vars["extra_scores"][score_name][best_valid_index]
                    )
                else:
                    best_extra_scores[score_name].append(None)
            
            # Get corresponding scores from all extra_scores_without_graphing
            for score_name in self.member_vars["extra_scores_without_graphing"]:
                if best_valid_index < len(self.member_vars["extra_scores_without_graphing"][score_name]):
                    best_extra_scores[score_name].append(
                        self.member_vars["extra_scores_without_graphing"][score_name][best_valid_index]
                    )
                else:
                    best_extra_scores[score_name].append(None)
            
            if self.member_vars["doing_pai"]:
                associated_params.append(self.member_vars["param_counts"][switch])
            else:
                associated_params.append(self.member_vars["param_counts"][-1])

        # If in neuron training mode but not the very first epoch
        if self.member_vars["mode"] == "n" and (
            (len(self.member_vars["switch_epochs"]) == 0)
            or (
                self.member_vars["switch_epochs"][-1] + 1
                != len(self.member_vars["accuracies"])
            )
        ):
            start_index = 0
            if len(self.member_vars["switch_epochs"]) != 0:
                start_index = self.member_vars["switch_epochs"][-1] + 1

            if GPA.pai_tracker.member_vars["maximizing_score"]:
                best_valid_index = start_index + np.argmax(
                    self.member_vars["accuracies"][start_index:]
                )
            else:
                best_valid_index = start_index + np.argmin(
                    self.member_vars["accuracies"][start_index:]
                )

            best_valid_score = self.member_vars["accuracies"][best_valid_index]
            best_valid.append(best_valid_score)
            
            # Get corresponding scores from all extra_scores
            for score_name in self.member_vars["extra_scores"]:
                if best_valid_index < len(self.member_vars["extra_scores"][score_name]):
                    best_extra_scores[score_name].append(
                        self.member_vars["extra_scores"][score_name][best_valid_index]
                    )
                else:
                    best_extra_scores[score_name].append(None)
            
            # Get corresponding scores from all extra_scores_without_graphing
            for score_name in self.member_vars["extra_scores_without_graphing"]:
                if best_valid_index < len(self.member_vars["extra_scores_without_graphing"][score_name]):
                    best_extra_scores[score_name].append(
                        self.member_vars["extra_scores_without_graphing"][score_name][best_valid_index]
                    )
                else:
                    best_extra_scores[score_name].append(None)
            
            associated_params.append(self.member_vars["param_counts"][-1])

        # Build dataframe with all columns
        csv_data = {
            "Param Counts": associated_params,
            "Max Valid Scores": best_valid,
        }
        
        # Add columns for each extra score
        for score_name in best_extra_scores:
            csv_data[score_name] = best_extra_scores[score_name]
        
        pd1 = pd.DataFrame(csv_data)
        pd1.to_csv(
            save_folder + "/" + self.save_name + extra_string + "_best_arch_scores.csv",
            index=False,
        )
        del pd1

    def save_graphs(self, extra_string=""):
        """
        Save graphs and csvs for all the values the tracker records

        Parameters
        ----------
        extra_string : str
            An extra string to append to the filenames.

        Returns
        -------
        None

        """
        # If running DDP only save with rank 0
        if "RANK" in os.environ:
            if int(os.environ["RANK"]) != 0:
                return
        if not self.making_graphs:
            return

        save_folder = "./" + self.save_name + "/"

        plt.ioff()
        fig = plt.figure(figsize=(28, 14))

        # Plot with accuracy scores
        ax = plt.subplot(221)
        self.generate_accuracy_plots(ax, save_folder, extra_string)

        # Plot dendrite learning scores
        ax = plt.subplot(222)
        self.generate_dendrite_learning_plots(ax, save_folder, extra_string)

        if GPA.pc.get_drawing_extra_graphs():
            # Plot learning rates for each training epoch
            ax = plt.subplot(223)
            self.generate_learning_rate_plots(ax, save_folder, extra_string)

            # Plot the times for each training epoch
            ax = plt.subplot(224)
            self.generate_time_plots(ax, save_folder, extra_string)

        # Generate extra CSV files
        self.generate_extra_csv_files(save_folder, extra_string)

        fig.tight_layout()
        plt.savefig(save_folder + "/" + self.save_name + extra_string + ".png")
        plt.close("all")

    def add_loss(self, loss):
        """Add loss to tracking vectors.

        Parameters
        ----------
        loss : float or int
            The loss value to add.

        Returns
        -------
        None

        """
        if not isinstance(loss, (float, int)):
            loss = loss.item()
        self.member_vars["training_loss"].append(loss)

    def add_learning_rate(self, learning_rate):
        """Add learning rate to tracking vectors.

        Parameters
        ----------
        learning_rate : float or int
            The learning rate value to add.

        Returns
        -------
        None

        """
        if not isinstance(learning_rate, (float, int)):
            learning_rate = learning_rate.item()
        self.member_vars["training_learning_rates"].append(learning_rate)

    def add_extra_score(self, score, extra_score_name):
        """Add extra score to tracking vectors.

        Parameters
        ----------
        score : float or int
            The score value to add.

        extra_score_name : str
            The name of the extra score.

        Returns
        -------
        None

        """
        if not isinstance(score, (float, int)):
            try:
                score = score.item()
            except:
                print(
                    "Scores added for Perforated Backpropagation should be "
                    "float, int, or tensor, yours is a:"
                )
                print(type(score))
                pdb.set_trace()

        if GPA.pc.get_verbose():
            print(f"Adding extra score {extra_score_name} of {float(score)}")

        if extra_score_name not in self.member_vars["extra_scores"]:
            self.member_vars["extra_scores"][extra_score_name] = []
        self.member_vars["extra_scores"][extra_score_name].append(score)

        if self.member_vars["mode"] == "n":
            if extra_score_name not in self.member_vars["n_extra_scores"]:
                self.member_vars["n_extra_scores"][extra_score_name] = []
            self.member_vars["n_extra_scores"][extra_score_name].append(score)

    def add_extra_score_without_graphing(self, score, extra_score_name):
        """Add extra score without graphing to tracking vectors.

        Parameters
        ----------
        score : float or int
            The score value to add.

        extra_score_name : str
            The name of the extra score.

        Returns
        -------
        None

        """
        if not isinstance(score, (float, int)):
            try:
                score = score.item()
            except:
                print(
                    "Scores added for Perforated Backpropagation should be "
                    "float, int, or tensor, yours is a:"
                )
                print(type(score))
                print("in add_extra_score_without_graphing")
                pdb.set_trace()

        if GPA.pc.get_verbose():
            print(f"Adding extra score {extra_score_name} of {float(score)}")

        if extra_score_name not in self.member_vars["extra_scores_without_graphing"]:
            self.member_vars["extra_scores_without_graphing"][extra_score_name] = []
        self.member_vars["extra_scores_without_graphing"][extra_score_name].append(
            score
        )

    def add_test_score(self, score, extra_score_name):
        """Add test score to tracking vectors.

        Parameters
        ----------
        score : float or int
            The score value to add.

        extra_score_name : str
            The name of the extra score.

        Returns
        -------
        None

        Notes
        -----
        This function is a wrapper around `add_extra_score` that separates
        test score for adding to best_arch_scores.csv.

        """
        self.add_extra_score(score, extra_score_name)

        if not isinstance(score, (float, int)):
            try:
                score = score.item()
            except:
                print(
                    "Scores added for Perforated Backpropagation should be "
                    "float, int, or tensor, yours is a:"
                )
                print(type(score))
                print("in add_test_score")
                pdb.set_trace()

        if GPA.pc.get_verbose():
            print(f"Adding test score {extra_score_name} of {float(score)}")
        self.member_vars["test_scores"].append(score)


    def add_validation_score(
        self,
        accuracy,
        net,
        force_switch=False,
        save_name=None,
    ):
        """DDP-aware wrapper around add_validation_score_internal.

        Restructuring decisions mutate a single in-memory model and tracker, so
        under DistributedDataParallel only rank 0 calls
        add_validation_score_internal; letting every rank decide independently
        could diverge.  Rank 0 then broadcasts the restructured and
        training_complete flags.  Before that, every rank checks that the
        ranks still hold identical parameters and raises if not, which catches
        a model that was not wrapped in DDP again after a restructure.

        If nothing was restructured, rank 0's optimizer hyperparameters and
        scheduler state are copied to every rank, since the PAI scheduler is
        only stepped inside add_validation_score_internal.

        If the model was restructured, rank 0 saves its exact post-call state
        (model and tracker) as DDP_RESTRUCTURE_SYNC_LABEL and every rank,
        including rank 0, loads it, so all ranks end up with an identical
        architecture and tracker without relaunching the process.  As with the
        single-GPU path, the caller must then re-wrap the model in DDP and
        rebuild the optimizer and scheduler.

        When torch.distributed is not initialized (single GPU), this just
        calls add_validation_score_internal, so the same call site works in
        both modes.

        Parameters
        ----------
        accuracy : float or int
            The accuracy or loss value to add. Only used on rank 0; other
            ranks may pass any value, it is ignored.
        net : nn.Module or nn.parallel.DistributedDataParallel
            The network, optionally already wrapped in
            DistributedDataParallel.
        force_switch : bool, optional
            Whether to force a switch, by default False. Only honored on
            rank 0.
        save_name : str, optional
            Folder the restructure sync checkpoint is written to and loaded
            from. Defaults to GPA.pc.get_save_name().

        Returns
        -------
        net : nn.Module or nn.parallel.DistributedDataParallel
            The (possibly restructured) network. When not restructured, it is
            returned wrapped in DistributedDataParallel if and only if it was
            wrapped on input. When restructured, the unwrapped inner model is
            returned so the caller can re-wrap it with their own DDP kwargs;
            the old wrapper's autograd hooks are removed first, because they
            outlive the wrapper and would fire alongside the new wrapper's.
        restructured : bool
            Whether the model was restructured, agreed across all ranks.
        training_complete : bool
            Whether training is complete, agreed across all ranks.
        """
        if not (
            torch.distributed.is_available() and torch.distributed.is_initialized()
        ):
            return self.add_validation_score_internal(accuracy, net, force_switch=force_switch)

        rank = torch.distributed.get_rank()
        is_ddp = isinstance(net, nn.parallel.DistributedDataParallel)
        inner = net.module if is_ddp else net
        device = next(inner.parameters()).device
        save_name = save_name if save_name is not None else GPA.pc.get_save_name()
        _ddp_check_ranks_in_sync(inner, device)

        if rank == 0:
            inner, restructured, training_complete = self.add_validation_score_internal(
                accuracy, inner, force_switch=force_switch
            )
            # Not every restructure path writes a switch_N.pt (LR search restarts,
            # training complete), and switch_N.pt predates start_epoch and the
            # post-switch tracker updates, so snapshot rank 0's exact final state.
            if restructured:
                UPA.save_system(inner, save_name, DDP_RESTRUCTURE_SYNC_LABEL)
        else:
            restructured, training_complete = False, False

        flags = torch.tensor(
            [1 if restructured else 0, 1 if training_complete else 0], dtype=torch.int, device=device
        )
        torch.distributed.broadcast(flags, src=0)
        restructured = bool(flags[0].item())
        training_complete = bool(flags[1].item())

        if not restructured:
            _ddp_broadcast_optimizer_and_scheduler()
            inner = inner.to(device)
            if is_ddp:
                net.module = inner
                return net, restructured, training_complete
            return inner, restructured, training_complete

        # Barrier ensures rank 0 has finished writing the sync checkpoint before any rank reads it.
        torch.distributed.barrier()

        # All ranks (including rank 0) load from the checkpoint so every rank has
        # an identical architecture.  Rank 0's in-memory restructured model is
        # intentionally discarded here — the checkpoint is the authoritative copy.
        # switch_call=True: the snapshot was taken after start_epoch already ran.
        # reset_best_scores=False: the snapshot already holds rank 0's final scores.
        inner = UPA.load_system(
            inner,
            save_name,
            DDP_RESTRUCTURE_SYNC_LABEL,
            True,
            switch_call=True,
            reset_best_scores=False,
        )
        inner = inner.to(device)
        # Remove the old DDP reducer's C++ backward hooks from the parameters before
        # returning. The reducer holds shared_ptrs inside AccumulateGrad hooks that
        # survive Python GC — if we don't remove them explicitly, a new DDP wrapper
        # created by the caller would register its own hooks on the same parameters,
        # and both sets fire during the next backward, causing:
        #   "Encountered gradient which is undefined, but still allreduced by DDP reducer"
        if is_ddp:
            net._remove_autograd_hooks()
        # Return the unwrapped inner model when restructured so the caller can create
        # a single DDP wrapper with their own device_ids / broadcast_buffers / etc.
        return inner, restructured, training_complete

    def add_validation_score_internal(self, accuracy, net, force_switch=False):
        """Function to add the validation score.

        This is complex because it determines neuron and dendrite switching.

        Parameters
        ----------
        accuracy : float or int
            The accuracy or loss value to add.
        net : object
            The neural network model.
        force_switch : bool, optional
            Whether to force a switch, by default False.

        Returns
        -------
        net : object
            The potentially modified neural network model.
        restructured : bool
            Whether the model has been restructured.
        training_complete : bool
            Whether training is complete.

        Notes
        -----
        WARNING: Do not call self anywhere in this function. When systems
        get loaded the actual tracker you are working with can change.
        """

        _pai_log("info", f"Adding validation score {accuracy:.8f}")

        update_learning_rate()
        update_param_count(net)

        accuracy = check_input_problems(net, accuracy)

        if len(GPA.pai_tracker.member_vars["switch_epochs"]) == 0:
            epochs_since_cycle_switch = GPA.pai_tracker.member_vars["num_epochs_run"]
        else:
            epochs_since_cycle_switch = (
                GPA.pai_tracker.member_vars["num_epochs_run"]
                - GPA.pai_tracker.member_vars["switch_epochs"][-1]
            )

        update_running_accuracy(accuracy, epochs_since_cycle_switch)
        if GPA.pc.get_perforated_backpropagation():
            TPB.update_pb_scores(self)

        # Captured before any switch below flips the mode and reloads scores.
        # epoch_phase is sampled here too so the emitted epoch event's phase and
        # its pb_scores always describe the same side of a switch boundary.
        epoch_phase = GPA.pai_tracker.member_vars["mode"]
        epoch_pb_scores = self.get_current_pb_scores()
        epoch_pb_scores_current = self.get_current_pb_scores_current()

        GPA.pai_tracker.stop_epoch(internal_call=True)

        # If it is neuron training mode
        if (
            GPA.pai_tracker.member_vars["mode"] == "n"
            or GPA.pc.get_learn_dendrites_live()
        ):
            check_new_best(net, accuracy, epochs_since_cycle_switch)
        elif GPA.pc.get_perforated_backpropagation():
            TPB.check_best_pai_score_improvement()

            # Ask each layer's loss object whether its best candidate was saved this epoch.
            # DendriteLoss.score_improved_this_epoch() is the formal contract; every loss class
            # must implement it, so there is no hasattr fallback needed.
            for _lid, _layer in enumerate(self.neuron_module_vector):
                _loss = getattr(_layer.dendrite_module, "dendrite_loss", None)
                if _loss is None:
                    continue
                for _m in range(GPA.pc.get_global_candidates()):
                    _dv = _layer.dendrite_module.dendrite_values[_m]
                    if (
                        _loss.score_improved_this_epoch(_dv)
                        and _lid < len(self.member_vars["best_scores"])
                        and len(self.member_vars["best_scores"][_lid]) > 0
                    ):
                        while len(self.member_vars["best_candidate_saved_at"]) <= _lid:
                            self.member_vars["best_candidate_saved_at"].append(-1)
                        self.member_vars["best_candidate_saved_at"][_lid] = (
                            len(self.member_vars["best_scores"][_lid]) - 1
                        )

        # Save the latest model
        if GPA.pc.get_test_saves():
            UPA.save_system(net, GPA.pc.get_save_name(), "latest")
        if GPA.pc.get_pai_saves():
            UPA.pai_save_system(net, GPA.pc.get_save_name(), "latest")

        restructuring_status_value = NO_MODEL_UPDATE
        # If it is time to switch based on scores and counter or a manual switch
        if GPA.pai_tracker.switch_time() or force_switch:
            # If testing dendrite capacity switch after enough dendrites added
            if (
                (GPA.pai_tracker.member_vars["mode"] == "n")
                and (GPA.pai_tracker.member_vars["num_dendrites_added"] > 2)
                and GPA.pc.get_testing_dendrite_capacity()
            ):
                GPA.pai_tracker.save_graphs()
                _pai_log(
                    "info",
                    "Successfully added 3 dendrites with GPA.pc.set_testing_dendrite_capacity(True) (default). "
                    "You may now set that to False and run a real experiment.",
                )
                return net, False, True

            # If doing neuron training but this dendrite count didn't improve
            if (
                (GPA.pai_tracker.member_vars["mode"] == "n")
                or GPA.pc.get_learn_dendrites_live()
            ) and (GPA.pai_tracker.member_vars["current_n_set_global_best"] is False):
                new_restructuring_status_value, net = process_no_improvement(net)
                # if this was the final try return that training is complete
                if new_restructuring_status_value == TRAINING_COMPLETE:
                    if _dashboard_emitter is not None:
                        _dashboard_emitter.emit_run_end(
                            GPA.pc,
                            epoch_last_improved=GPA.pai_tracker.member_vars[
                                "epoch_last_improved"
                            ],
                            global_best_score=GPA.pai_tracker.member_vars[
                                "global_best_validation_score"
                            ],
                        )
                    return net, True, True
                else:
                    restructuring_status_value = update_restructuring_status(
                        restructuring_status_value, new_restructuring_status_value
                    )
            # Else if did improve, do a normal switch process
            else:
                if GPA.pc.get_verbose():
                    print(
                        f"Calling switch_mode with "
                        f'{GPA.pai_tracker.member_vars["current_n_set_global_best"]}, '
                        f'{GPA.pai_tracker.member_vars["current_n_learning_rate_initial_skip_steps"]}, '
                        f'{GPA.pai_tracker.member_vars["last_max_learning_rate_steps"]}, '
                        f'{GPA.pai_tracker.member_vars["last_max_learning_rate_value"]},'
                        f'{GPA.pc.get_max_dendrites()},'
                        f'{GPA.pai_tracker.member_vars["num_dendrites_added"]},'
                        f'{GPA.pai_tracker.member_vars["num_dendrite_tries"]},'
                    )
                # If the max number of dendrites has been hit, or not doing pai and cycle limit reached,
                # then return rather than adding more
                if (
                    (GPA.pai_tracker.member_vars["mode"] == "n")
                    and (
                        GPA.pc.get_max_dendrites()
                        == GPA.pai_tracker.member_vars["num_dendrites_added"]
                    )
                ) or (
                    GPA.pai_tracker.member_vars["doing_pai"] is False
                    and GPA.pai_tracker.member_vars["num_dendrites_added"] >= GPA.pc.get_max_dendrites()
                ):
                    if GPA.pc.get_verbose():
                        print(
                            "Max dendrites reached or not doing PAI, finishing training"
                        )
                    net = process_final_network(net)
                    # Increment integrated if we have dendrites (means they're integrated)
                    if GPA.pai_tracker.member_vars["num_dendrites_added"] > 0:
                        GPA.pai_tracker.member_vars["num_dendrites_integrated"] += 1
                        if GPA.pai_tracker.member_vars["doing_pai"]:
                            _pai_log("info", f"Final dendrites successfully integrated! Total integrated: {GPA.pai_tracker.member_vars['num_dendrites_integrated']}")
                        else:
                            _pai_log("info", "No dendrite run successfully complete.")
                        if _dashboard_emitter is not None:
                            _dashboard_emitter.emit_dendrite_added(
                                GPA.pc,
                                epoch_index=len(
                                    GPA.pai_tracker.member_vars["accuracies"]
                                ) - 1,
                                num_dendrites_integrated=GPA.pai_tracker.member_vars[
                                    "num_dendrites_integrated"
                                ],
                                param_count=UPA.count_params(net),
                            )
                    if _dashboard_emitter is not None:
                        _dashboard_emitter.emit_run_end(
                            GPA.pc,
                            epoch_last_improved=GPA.pai_tracker.member_vars[
                                "epoch_last_improved"
                            ],
                            global_best_score=GPA.pai_tracker.member_vars[
                                "global_best_validation_score"
                            ],
                        )
                    return net, True, True

                # Otherwise if its neuron training mode reset the counter of failed dendrites
                # Check if we should increment integrated count BEFORE change_learning_modes loads old state
                should_increment_integrated = False
                if GPA.pai_tracker.member_vars["mode"] == "n":
                    GPA.pai_tracker.member_vars["num_dendrite_tries"] = 0
                    if GPA.pc.get_verbose():
                        print(
                            "Adding new dendrites without resetting which means "
                            "the last ones improved. Resetting num_dendrite_tries"
                        )
                    # Remember to increment after change_learning_modes (which loads old tracker state)
                    if GPA.pai_tracker.member_vars["num_dendrites_added"] > 0:
                        should_increment_integrated = True

                GPA.pai_tracker.save_graphs(
                    f'_beforeSwitch_{len(GPA.pai_tracker.member_vars["switch_epochs"])}'
                )

                if GPA.pc.get_test_saves():
                    UPA.save_system(
                        net,
                        GPA.pc.get_save_name(),
                        f'beforeSwitch_{len(GPA.pai_tracker.member_vars["switch_epochs"])}',
                    )
                    # Copy current best model from this set of dendrites
                    # If running DDP only copy with rank 0
                    if "RANK" not in os.environ or int(os.environ["RANK"]) == 0:
                        shutil.copyfile(
                            f"{GPA.pc.get_save_name()}/best_model.pt",
                            f'{GPA.pc.get_save_name()}/best_model_beforeSwitch_{len(GPA.pai_tracker.member_vars["switch_epochs"])}.pt',
                        )

                if GPA.pc.get_dashboard_debug():
                    _pai_log(
                        "debug",
                        "[emitter/finding4] before change_learning_modes: "
                        f'len(accuracies)={len(GPA.pai_tracker.member_vars["accuracies"])} '
                        f'num_epochs_run={GPA.pai_tracker.member_vars["num_epochs_run"]}',
                    )
                net = UPA.change_learning_modes(
                    net,
                    GPA.pc.get_save_name(),
                    "best_model",
                    GPA.pai_tracker.member_vars["doing_pai"],
                )
                restructuring_status_value = NETWORK_RESTRUCTURED
                if GPA.pc.get_dashboard_debug():
                    _pai_log(
                        "debug",
                        "[emitter/finding4] after change_learning_modes: "
                        f'len(accuracies)={len(GPA.pai_tracker.member_vars["accuracies"])} '
                        f'num_epochs_run={GPA.pai_tracker.member_vars["num_epochs_run"]}',
                    )

                # Now increment after change_learning_modes has loaded the best model
                # This ensures the increment persists and doesn't get overwritten
                if should_increment_integrated:
                    GPA.pai_tracker.member_vars["num_dendrites_integrated"] += 1
                    _pai_log("info", f"Dendrites successfully integrated! Total integrated: {GPA.pai_tracker.member_vars['num_dendrites_integrated']}")
                    if _dashboard_emitter is not None:
                        _dashboard_emitter.emit_dendrite_added(
                            GPA.pc,
                            epoch_index=len(
                                GPA.pai_tracker.member_vars["accuracies"]
                            ) - 1,
                            num_dendrites_integrated=GPA.pai_tracker.member_vars[
                                "num_dendrites_integrated"
                            ],
                            param_count=UPA.count_params(net),
                        )

            # If restructured is true, clear scheduler/optimizer before saving
            if restructuring_status_value != NETWORK_RESTRUCTURED:
                print(
                    "Restructured should always be triggered here, let us know if you encounter this situation"
                )
                pdb.set_trace()

            # Since there is a restructuring optimizer and scheduler must be reinitialized after return
            GPA.pai_tracker.clear_optimizer_and_scheduler()

            # Save the model from after the switch
            UPA.save_system(
                net,
                GPA.pc.get_save_name(),
                f'switch_{len(GPA.pai_tracker.member_vars["switch_epochs"])}',
            )

        # If not time to switch and you have a scheduler, perform the update step
        elif GPA.pai_tracker.member_vars["scheduler"] is not None:
            new_restructuring_status_value, net = process_scheduler_update(
                net, accuracy, epochs_since_cycle_switch
            )
            restructuring_status_value = update_restructuring_status(
                restructuring_status_value, new_restructuring_status_value
            )

        GPA.pai_tracker.start_epoch(internal_call=True)
        if _dashboard_emitter is not None:
            _mv = GPA.pai_tracker.member_vars
            _lr = _mv["training_learning_rates"][-1] if _mv["training_learning_rates"] else None
            # epoch_index is the committed coordinate: len(accuracies) - 1,
            # captured after update_running_accuracy appends and after any reload
            # truncation in switch handling. Independent of num_epochs_run.
            _epoch_index = len(_mv["accuracies"]) - 1
            if GPA.pc.get_dashboard_debug():
                _pai_log(
                    "debug",
                    "[emitter/finding4] emit_epoch: "
                    f"epoch_index={_epoch_index} "
                    f'true_epoch={_mv["num_epochs_run"]} '
                    f'restructured={restructuring_status_value != NO_MODEL_UPDATE} '
                    f'tail_accuracies={_mv["accuracies"][-4:]}',
                )
            # Phase captured at the top of the method (pre-switch), matching the
            # point pb_scores were sampled - see Finding 2, ticket 06.
            _phase = epoch_phase
            # scores: validation (reported), running (checkpointed member var),
            # then every add_extra_score name verbatim.
            _scores = {
                "validation": accuracy,
                "running": _mv["running_accuracies"][-1] if _mv["running_accuracies"] else None,
            }
            for _name, _vals in _mv["extra_scores"].items():
                if _vals:
                    _scores[_name] = _vals[-1]
            _n_times = _mv["n_epoch_times"] or [(_mv["n_train_times"][-1] + _mv["n_val_times"][-1]) if (_mv["n_train_times"] and _mv["n_val_times"]) else None]
            _p_times = _mv["p_epoch_times"] or [(_mv["p_train_times"][-1] + _mv["p_val_times"][-1]) if (_mv["p_train_times"] and _mv["p_val_times"]) else None]
            _dashboard_emitter.emit_epoch(
                GPA.pc,
                epoch_index=_epoch_index,
                phase=_phase,
                scores=_scores,
                learning_rate=_lr,
                normal_time=_n_times[-1] if _phase == "n" else None,
                pai_time=_p_times[-1] if _phase == "p" else None,
                pb_scores=epoch_pb_scores,
                pb_scores_current=epoch_pb_scores_current,
            )
        GPA.pai_tracker.save_graphs()

        if restructuring_status_value == NETWORK_RESTRUCTURED:
            GPA.pai_tracker.member_vars["epoch_last_improved"] = (
                GPA.pai_tracker.member_vars["num_epochs_run"]
            )
            if GPA.pc.get_verbose():
                print(
                    f"Setting epoch last improved to "
                    f'{GPA.pai_tracker.member_vars["epoch_last_improved"]}'
                )

            now = datetime.now()
            dt_string = now.strftime("_%d.%m.%Y.%H.%M.%S")

            if GPA.pc.get_verbose():
                print("Not saving restructure right now")

            """
            This block of code helped with a save issue with safetensors and huggingface, but it breaks DDP.  
            Temporarily removing it to avoid DDP issues, but if you encounter save issues try adding it back in.
            for param in net.parameters():
                param.data = param.data.contiguous()
            """
        if GPA.pc.get_verbose():
            print(
                f"Completed adding score. Restructured is {restructuring_status_value}, "
                f"\ncurrent switch list is:"
            )
            print(GPA.pai_tracker.member_vars["switch_epochs"])

        if _dashboard_emitter is not None and restructuring_status_value == NETWORK_RESTRUCTURED:
            _param_count = UPA.count_params(net)
            _dashboard_emitter.emit_switch(
                GPA.pc,
                # switch_epochs was already appended in change_learning_modes,
                # so subtract 1 for a 0-based ordinal (matches matplotlib's
                # np.arange(len(switch_epochs)) labelling) - Finding 1, ticket 06.
                switch_ordinal=len(GPA.pai_tracker.member_vars["switch_epochs"]) - 1,
                epoch_index=len(GPA.pai_tracker.member_vars["accuracies"]) - 1,
                param_count=_param_count,
                switch_type=GPA.pai_tracker.member_vars["mode"],
            )

        # Always False for training complete if nothing triggered that training is over
        return net, restructuring_status_value != NO_MODEL_UPDATE, False

    def clear_all_processors(self):
        """Clear all processors from modules.

        Parameters
        ----------
        None

        Returns
        -------
        None
            This function does not return a value.
        """
        for module in self.neuron_module_vector:
            module.clear_processors()

    def create_new_dendrite_module(self):
        """Add dendrite module to all neuron modules.

        Parameters
        ----------
        None

        Returns
        -------
        None
            This function does not return a value.
        """
        for module in self.neuron_module_vector:
            module.create_new_dendrite_module()

    def set_create_dendrite_global(self, fn):
        """Call set_create_dendrite(fn) on every tracked PAINeuronModule."""
        for module in self.neuron_module_vector:
            module.set_create_dendrite(fn)

    def apply_pb_grads(self):
        """Apply perforated backpropagation gradients to all modules.

        Parameters
        ----------
        None

        Returns
        -------
        None
            This function does not return a value.
        """
        if self.member_vars["mode"] == "p":
            for module in self.neuron_module_vector:
                module.apply_pb_grads()

    def apply_pb_zero(self):
        """Apply perforated backpropagation zero gradients to all modules.

        Parameters
        ----------
        None

        Returns
        -------
        None
            This function does not return a value.
        """
        if self.member_vars["mode"] == "p":
            for module in self.neuron_module_vector:
                module.apply_pb_zero()