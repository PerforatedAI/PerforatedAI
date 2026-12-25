"""
The dendrite trainer: a class whose methods hold the code that creates and trains candidate dendrites.

DendriteTrainer has the methods that work with and without the licensed package perforatedbp.
perforatedbp adds a subclass, CovarianceDendriteTrainer (perforatedbp.dendrite_training.dendrite_trainer_pbp),
with the methods that need perforatedbp.
create_dendrite_trainer returns that subclass when perforatedbp is installed, and a DendriteTrainer otherwise.

These methods read and change no global state themselves (GPA.pc, GPA.pai_tracker and module variables):
    create_dendrite, set_create_dendrite, ends_dendrite_training_at_once, skips_neuron_training, on_epoch_stop,
    accept_best_candidate and end_dendrite_training.
They get every setting and every value of the tracker that they use as an argument.
The code that calls such a method reads the values just before the call. If the method returns values to store,
that code stores them right after the call.

These methods still read or change global state themselves. Each has the name and the parameters of the function that it
took its code from, and that function now only calls the method:
    filter_backward, set_dendrite_loss_class, create_new_dendrite_module, reset_candidate_scores_at_epoch_start
    and register_epoch_hooks.

Some functions that the methods call still read settings themselves, for example the constructor of DendriteValueTracker.

The functions of this package that the code was taken from, such as candidate_creation.create_new_dendrite_module,
keep their names and parameters, and call the methods.

A trainer keeps no data of its own, so every trainer object behaves the same.
The tracker (PAINeuronModuleTracker) creates one trainer in its constructor and keeps it as self.dendrite_trainer.
Other code finds the trainer with get_dendrite_trainer.
"""

from __future__ import annotations

import pdb
import sys
from typing import TYPE_CHECKING, Iterator

import torch
import torch.nn as nn

from perforatedai import globals_perforatedai as GPA
from perforatedai.dendrite_training import candidate_creation
from perforatedai.dendrite_training import epoch_events
from perforatedai.dendrite_training import licensed_adapter

if TYPE_CHECKING:
    from perforatedai import modules_perforatedai as MPA
    from perforatedai import tracker_perforatedai as TPA
    from perforatedbp.dendrite_losses.dendrite_loss_pbp import DendriteLoss

__all__ = [
    "DendriteTrainer",
    "create_dendrite_trainer",
    "get_dendrite_trainer",
]


class DendriteTrainer:
    """The methods that create and train candidate dendrites, with the code of the functions of the same names."""

    def ends_dendrite_training_at_once(self, perforated_backpropagation: bool, no_extra_n_modes: bool) -> bool:
        """Tell whether a switch to dendrite training (mode "p") goes straight back to neuron training (mode "n").

        Without perforated backpropagation the candidates are never trained on their own, so there is nothing to do
        in mode "p".

        Args:
            perforated_backpropagation: The setting perforated_backpropagation.
            no_extra_n_modes: The setting no_extra_n_modes.

        Returns:
            True when the next switch follows at once.
        """
        return (not perforated_backpropagation) or no_extra_n_modes

    def skips_neuron_training(self, perforated_backpropagation: bool, no_extra_n_modes: bool) -> bool:
        """Tell whether a switch to neuron training (mode "n") goes straight back to dendrite training (mode "p").

        Args:
            perforated_backpropagation: The setting perforated_backpropagation.
            no_extra_n_modes: The setting no_extra_n_modes.

        Returns:
            True when the next switch follows at once.
        """
        return perforated_backpropagation and no_extra_n_modes

    def filter_backward(self, grad_out, values, module=None):
        """Filter backward pass for gradient processing.

        This function processes gradients during the backward pass,
        ensuring correct input dimensions,and applying perforated backpropagation if enabled.

        Parameters
        ----------
        grad_out : torch.Tensor
            The gradient output tensor from the backward pass.
        values : DendriteValueTracker
            A DendriteValueTracker instance containing values associated with the module being processed.
        module : PAINeuronModule, optional
            The owning PAINeuronModule instance. When provided and PBP is disabled,
            the hook deregisters itself after the one-time initialization completes,
            eliminating per-batch Python overhead on all subsequent backward passes.

        Returns
        -------
        None
        """
        if GPA.pc.get_extra_verbose():
            print(f"{values[0].layer_name} calling backward")

        with torch.no_grad():
            val = grad_out.detach()
            # Fast path: Python bool set after first backward in this process.
            # Fallback: current_d_init is a saved buffer — survives checkpoint reload
            # even when _fb_init_done resets to False in a fresh process.
            already_init = (module is not None and module._fb_init_done) or values[
                0
            ].current_d_init.item()
            if not already_init:
                # If input dimensions and gradient don't have same shape trigger error and quit
                if len(values[0].this_output_dimensions) != len(grad_out.shape):
                    print(
                        "The following module has not properly set this_output_dimensions"
                    )
                    print(values[0].layer_name)
                    print("it is expecting:")
                    print(values[0].this_output_dimensions)
                    print("but received")
                    print(grad_out.shape)
                    print(
                        "to check these all at once set GPA.pc.set_debugging_output_dimensions(1)"
                    )
                    print(
                        f"Call MODEL_VARIABLE{values[0].layer_name}.set_this_output_dimensions([...]) on this module after perforate_model"
                    )
                    print(
                        "where the ... is replaced with the correct vector as described in section 4 of customization.md"
                    )
                    if not GPA.pc.get_debugging_output_dimensions():
                        sys.exit(0)
                    else:
                        GPA.pc.set_debugging_output_dimensions(2)
                        return
                # Make sure that the input dimensions are correct
                for i in range(len(values[0].this_output_dimensions)):
                    if values[0].this_output_dimensions[i] == GPA.NODE_AXIS:
                        continue
                    # Make sure all input dimensions are either REDUCE_AXIS (reduce),
                    # NOT_REDUCE_OR_NODE_AXIS (retain), or exact values (old format)
                    if (
                        not (grad_out.shape[i] == values[0].this_output_dimensions[i])
                        and not values[0].this_output_dimensions[i] == GPA.REDUCE_AXIS
                        and not values[0].this_output_dimensions[i]
                        == GPA.NOT_REDUCE_OR_NODE_AXIS
                    ):
                        print(
                            "The following module has not properly set this_output_dimensions with this incorrect shape"
                        )
                        print(values[0].layer_name)
                        print("it is expecting:")
                        print(values[0].this_output_dimensions)
                        print("but received")
                        print(grad_out.shape)
                        print(
                            "to check these all at once set GPA.pc.set_debugging_output_dimensions(1)"
                        )
                        if not GPA.pc.get_debugging_output_dimensions():
                            sys.exit(0)
                        else:
                            GPA.pc.set_debugging_output_dimensions(2)
                            return
                # Setup the arrays with the now known shape
                with torch.no_grad():
                    if GPA.pc.get_verbose():
                        print("setting d shape for")
                        print(values[0].layer_name)
                        print(val.size())

                    values[0].set_out_channels(val.size())
                    ndim = len(values[0].this_output_dimensions)
                    storage_shape = [1] * ndim
                    for _i in range(ndim):
                        if (
                            values[0].this_output_dimensions[_i]
                            == GPA.NOT_REDUCE_OR_NODE_AXIS
                        ):
                            storage_shape[_i] = val.shape[_i]
                    storage_shape[values[0].this_node_index.item()] = values[0].out_channels
                    values[0].setup_arrays(storage_shape)
                # Flag that it has been setup (both the GPU tensor and the fast Python bool)
                values[0].current_d_init[0] = 1
                if module is not None:
                    module._fb_init_done = True
                    # When PBP is disabled this hook has no further work to do.
                    # Deregister it so it never fires again, eliminating per-batch
                    # Python overhead on all subsequent backward passes.
                    if (
                        not GPA.pc.get_perforated_backpropagation()
                        and module._fb_hook_handle is not None
                    ):
                        module._fb_hook_handle.remove()
                        module._fb_hook_handle = None
            if GPA.pc.get_perforated_backpropagation():
                licensed_adapter.filter_backward_pb(val, values)

    def set_dendrite_loss_class(self, dendrite_module) -> "DendriteLoss":
        # TODO currently every PAIDendriteModule has the same loss class, should instead have more customizability
        loss_class = licensed_adapter.get_global_dendrite_loss_class()
        return loss_class()

    def create_dendrite(self, dendrite_module, parent_module):
        """Create a dendrite module from the parent module.

        Override this function via set_create_dendrite to control how the dendrite
        module is created (e.g. to avoid a deep copy).

        Parameters
        ----------
        parent_module : nn.Module
            The module to create a dendrite from.

        Returns
        -------
        nn.Module
            The new dendrite module.
        """
        # Imported here, not at module level: utils_perforatedai imports modules_perforatedai, which
        # imports this module (section 4.5).
        from perforatedai import utils_perforatedai as UPA

        if dendrite_module._create_dendrite_fn is not None:
            return dendrite_module._create_dendrite_fn(parent_module)
        return UPA.deep_copy_pai(parent_module)

    def set_create_dendrite(self, dendrite_module, fn):
        """Set a custom function for creating dendrite modules.

        Call this on a PAIDendriteModule instance to override how dendrites are
        created from the parent module. The function receives the parent module
        and must return a new nn.Module.

        Parameters
        ----------
        fn : callable
            A function with signature fn(parent_module) -> nn.Module.

        Returns
        -------
        None
        """
        dendrite_module._create_dendrite_fn = fn

    def create_new_dendrite_module(self, dendrite_module, neuron_main_module):
        """Add a new set of dendrites.

        Parameters
        ----------
        neuron_main_module : Any
            PyTorch module to be used for dendritic learning.
                Typically a copy of the original neuron module.

        Returns
        -------
        None
            This function does not return a value.
        """
        # Imported here, not at module level: modules_perforatedai imports this module (section 4.5).
        from perforatedai.modules_perforatedai import set_parameter_type

        # Candidate module
        dendrite_module.candidate_module = nn.ModuleList([])
        # Copy that is unused for open source version
        dendrite_module.best_candidate_module = nn.ModuleList([])
        if GPA.pc.get_verbose():
            print(dendrite_module.name)
            print("Setting candidate processors")
        dendrite_module.candidate_processors = []
        with torch.no_grad():
            for i in range(0, GPA.pc.get_global_candidates()):

                new_module = dendrite_module.create_dendrite(dendrite_module.parent_module)
                new_module.requires_grad_(True)
                candidate_creation.init_params(new_module, neuron_main_module)
                dendrite_module.candidate_module.append(new_module)
                best = dendrite_module.create_dendrite(new_module)
                best.requires_grad_(False)
                dendrite_module.best_candidate_module.append(best)
                if (
                    type(dendrite_module.parent_module)
                    in GPA.pc.get_modules_with_processing()
                ):
                    module_index = GPA.pc.get_modules_with_processing().index(
                        type(dendrite_module.parent_module)
                    )
                    dendrite_module.candidate_processors.append(
                        GPA.pc.get_modules_processing_classes()[module_index]()
                    )
                elif (
                    type(dendrite_module.parent_module).__name__
                    in GPA.pc.get_module_names_with_processing()
                ):
                    module_index = GPA.pc.get_module_names_with_processing().index(
                        type(dendrite_module.parent_module).__name__
                    )
                    dendrite_module.candidate_processors.append(
                        GPA.pc.get_module_by_name_processing_classes()[module_index]()
                    )
                set_parameter_type(dendrite_module.candidate_module[i], "candidate")
                set_parameter_type(dendrite_module.best_candidate_module[i], "ignored")

        for i in range(0, GPA.pc.get_global_candidates()):
            dendrite_module.candidate_module[i].to(GPA.pc.get_device())
            dendrite_module.best_candidate_module[i].to(GPA.pc.get_device())

        # Reset the dendrite_values objects
        for j in range(0, GPA.pc.get_global_candidates()):
            dendrite_module.dendrite_values[j].reinitialize_for_pai()

        # If there are already dendrites initialize the dendrite to dendrite connections
        if dendrite_module.num_dendrites > 0:
            dendrite_module.dendrites_to_candidates = nn.ParameterList()
            for j in range(0, GPA.pc.get_global_candidates()):
                dendrite_module.dendrites_to_candidates.append(
                    nn.Parameter(
                        torch.zeros(
                            (dendrite_module.num_dendrites, dendrite_module.out_channels),
                            device=GPA.pc.get_device(),
                            dtype=GPA.pc.get_d_type(),
                        ),
                        requires_grad=True,
                    )
                )
                if GPA.pc.get_perforated_backpropagation():
                    licensed_adapter.init_candidates(dendrite_module, j)
            set_parameter_type(dendrite_module.dendrites_to_candidates, "candidate")
            # Initialize best_dendrites_to_candidates_saved to snapshot peak-correlation weights at epoch boundaries
            dendrite_module.best_dendrites_to_candidates_saved = []
            for j in range(0, GPA.pc.get_global_candidates()):
                dendrite_module.best_dendrites_to_candidates_saved.append(
                    torch.zeros(
                        (dendrite_module.num_dendrites, dendrite_module.out_channels),
                        device=GPA.pc.get_device(),
                        dtype=GPA.pc.get_d_type(),
                    )
                )

    def accept_best_candidate(self, dendrite_module: nn.Module, global_candidates: int) -> int:
        """Say which candidate of a dendrite module becomes its new permanent dendrite.

        Choosing between several candidates does not exist yet. With more than one candidate, this method prints
        two messages and stops in the debugger, and then accepts candidate 0, as it does with one candidate.

        Args:
            dendrite_module: The layer's dendrite module, a PAIDendriteModule.
            global_candidates: The setting global_candidates, the number of candidates of each layer.

        Returns:
            The number of the accepted candidate, which today is always 0.
        """
        if global_candidates > 1:
            print(
                "This was a flag that will be needed if using multiple candidates. "
                "It's not set up yet but nice work finding it."
            )
            print(
                "Note: with multiple candidates, best-score ranking in new_best() uses "
                "unnormalized covariance (prev_dendrite_candidate_correlation) rather than "
                "the normalized correlation coefficient. Candidates with larger output "
                "magnitude will be favored regardless of true correlation quality. "
                "Fix by tracking running sigma_V and sigma_E and dividing in new_best()."
            )
            pdb.set_trace()
        return 0

    def end_dendrite_training(
        self, neuron_module: nn.Module, learn_dendrites_live: bool
    ) -> torch.Tensor | None:
        """Return the weights with which a layer's new permanent dendrite starts, when dendrite training ends.

        When learning live, the candidate's output already has a learned weight, candidate_to_top.
        The new dendrite keeps it.

        Args:
            neuron_module: The layer, a PAINeuronModule.
            learn_dendrites_live: The layer's setting learn_dendrites_live.

        Returns:
            A copy of candidate_to_top when learning live. Otherwise None: the caller then starts with zeros.
        """
        if learn_dendrites_live:
            return neuron_module.candidate_to_top.detach().clone()
        return None

    def reset_candidate_scores_at_epoch_start(self, tracker: TPA.PAINeuronModuleTracker) -> None:
        """
        Reset each candidate's scores for the new epoch, at the start of an epoch in mode "p".

        Moved unchanged from ``PAINeuronModuleTracker.start_epoch``, which calls it only in mode "p".
        For every layer and candidate it copies ``best_score`` into ``epoch_start_best_score``, and sets
        ``best_score_improved_this_epoch``, ``nodes_best_improved_this_epoch`` and ``nodes_improved_any``
        to zero. Then, if perforated backpropagation is on, it sets
        ``member_vars["best_mean_score_improved_this_epoch"]`` to 0.
        """
        # Imported at call time (not module top level) to avoid a circular import
        from perforatedai import globals_perforatedai as GPA

        for layer in tracker.neuron_module_vector:
            for m in range(0, GPA.pc.get_global_candidates()):
                with torch.no_grad():
                    if GPA.pc.get_verbose():
                        print(f"Resetting score for {layer.name}")
                    # Snapshot best_score before reset so we can compute per-epoch improvement
                    layer.dendrite_module.dendrite_values[
                        m
                    ].epoch_start_best_score.copy_(
                        layer.dendrite_module.dendrite_values[
                            m
                        ].best_score.detach()
                    )
                    layer.dendrite_module.dendrite_values[
                        m
                    ].best_score_improved_this_epoch = (
                        layer.dendrite_module.dendrite_values[
                            m
                        ].best_score_improved_this_epoch
                        * 0
                    )
                    layer.dendrite_module.dendrite_values[
                        m
                    ].nodes_best_improved_this_epoch = (
                        layer.dendrite_module.dendrite_values[
                            m
                        ].nodes_best_improved_this_epoch
                        * 0
                    )
                    layer.dendrite_module.dendrite_values[
                        m
                    ].nodes_improved_any = (
                        layer.dendrite_module.dendrite_values[
                            m
                        ].nodes_improved_any
                        * 0
                    )
        if GPA.pc.get_perforated_backpropagation():
            tracker.member_vars["best_mean_score_improved_this_epoch"] = 0

    def on_epoch_stop(self, neuron_modules: list[nn.Module], tracker: TPA.PAINeuronModuleTracker) -> None:
        """Tell every layer's loss object that an epoch in dendrite training (mode "p") has ended.

        First it calls on_epoch_stop(tracker) of every layer's loss object. Then, in a second pass over the layers,
        it calls on_epoch_stop_dendrite(value_tracker) with the layer's first value tracker.

        Args:
            neuron_modules: The layers, each a PAINeuronModule.
            tracker: The tracker, which this method only hands to the loss objects.
        """
        for dendrite_loss in self._dendrite_losses(neuron_modules=neuron_modules):
            dendrite_loss.on_epoch_stop(tracker)
        for dendrite_loss, value_tracker in self._dendrite_losses_and_value_trackers(neuron_modules=neuron_modules):
            dendrite_loss.on_epoch_stop_dendrite(value_tracker)

    @staticmethod
    def _dendrite_losses(neuron_modules: list[nn.Module]) -> Iterator[DendriteLoss]:
        """Yield each layer's loss object, in the order of neuron_modules.

        A layer whose dendrite module has no attribute dendrite_loss is skipped.

        Args:
            neuron_modules: The layers, each a PAINeuronModule.

        Yields:
            The loss object of a layer's dendrite module.
        """
        for neuron_module in neuron_modules:
            dendrite_loss: DendriteLoss | None = getattr(neuron_module.dendrite_module, "dendrite_loss", None)
            if dendrite_loss is not None:
                yield dendrite_loss

    @staticmethod
    def _dendrite_losses_and_value_trackers(
        neuron_modules: list[nn.Module],
    ) -> Iterator[tuple[DendriteLoss, MPA.DendriteValueTracker]]:
        """Yield each layer's loss object with the layer's first value tracker, in the order of neuron_modules.

        A layer without a loss object, or without value trackers, is skipped.

        Args:
            neuron_modules: The layers, each a PAINeuronModule.

        Yields:
            The pair (dendrite_loss, dendrite_values[0]) of a layer's dendrite module.
        """
        for neuron_module in neuron_modules:
            dendrite_module: MPA.PAIDendriteModule = neuron_module.dendrite_module
            dendrite_loss: DendriteLoss | None = getattr(dendrite_module, "dendrite_loss", None)
            if dendrite_loss is None:
                continue
            dendrite_values: nn.ModuleList | None = getattr(dendrite_module, "dendrite_values", None)
            if not dendrite_values:  # attribute missing, or the ModuleList is empty
                continue
            yield dendrite_loss, dendrite_values[0]

    def register_epoch_hooks(self) -> None:
        # Imported at call time (not module top level) to avoid a circular import
        from perforatedai import globals_perforatedai as GPA
        start = GPA.pc.get_epoch_start_callbacks()
        stop = GPA.pc.get_epoch_stop_callbacks()
        start.clear();
        stop.clear()  # so repeats do not accumulate
        start.append(epoch_events.notify_epoch_start)
        stop.append(epoch_events.notify_epoch_stop)


def create_dendrite_trainer() -> DendriteTrainer:
    """Create a dendrite trainer.

    Returns:
        A CovarianceDendriteTrainer when perforatedbp is installed, otherwise a DendriteTrainer.
    """
    licensed_trainer = licensed_adapter.create_licensed_dendrite_trainer()
    if licensed_trainer is not None:
        return licensed_trainer
    return DendriteTrainer()


# The trainer that get_dendrite_trainer returns while GPA.pai_tracker has no trainer.
_trainer_without_tracker: DendriteTrainer | None = None


def get_dendrite_trainer() -> DendriteTrainer:
    """Return the dendrite trainer.

    Returns:
        The tracker's trainer, GPA.pai_tracker.dendrite_trainer, when GPA.pai_tracker has one.
        Otherwise a trainer that the first such call creates and keeps in _trainer_without_tracker.
        That happens, for example, before UPA.perforate_model creates the tracker, while GPA.pai_tracker is an empty list.
    """
    global _trainer_without_tracker
    if hasattr(GPA.pai_tracker, "dendrite_trainer"):
        return GPA.pai_tracker.dendrite_trainer
    if _trainer_without_tracker is None:
        _trainer_without_tracker = create_dendrite_trainer()
    return _trainer_without_tracker
