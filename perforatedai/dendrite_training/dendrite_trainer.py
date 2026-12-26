"""
The dendrite trainer: a class whose methods hold the code that creates and trains candidate dendrites.

DendriteTrainer has the methods that work with and without the licensed package perforatedbp.
perforatedbp adds a subclass, CovarianceDendriteTrainer (perforatedbp.dendrite_training.dendrite_trainer_pbp),
with the methods that need perforatedbp.
create_dendrite_trainer returns that subclass when perforatedbp is installed, and a DendriteTrainer otherwise.

The methods read and change no global state themselves (GPA.pc, GPA.pai_tracker and module variables).
They get every setting and every value of the tracker that they use as an argument.
The code that calls such a method reads the values just before the call. If the method returns values to store,
that code stores them right after the call.

Some functions that the methods call still read settings themselves, for example the constructor of DendriteValueTracker.

The functions of this package that the code was taken from, such as candidate_creation.create_new_dendrite_module,
keep their names and parameters, and call the methods.

A trainer keeps no data of its own, so every trainer object behaves the same.
The tracker (PAINeuronModuleTracker) creates one trainer in its constructor and keeps it as self.dendrite_trainer.
Other code finds the trainer with get_dendrite_trainer.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Iterator

import torch
import torch.nn as nn

from perforatedai import globals_perforatedai as GPA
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
    """The methods that create and train candidate dendrites, with the code of the functions of the same names.

    keep_candidate_weights, score_and_keep_candidates and score_epoch do not come from such functions.
    score_and_keep_candidates works only in a subclass that defines score_epoch.
    reset_candidate_scores does nothing here. A subclass whose scoring stores values for each epoch defines it again.
    """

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

    def prepare_layer(
        self,
        dendrite_module: nn.Module,
        global_candidates: int,
        verbose: bool,
        perforated_backpropagation: bool,
        default_random_pai_to_candidates: bool | None,
    ) -> None:
        """Give a new dendrite module what candidate training needs.

        It adds one value tracker for each candidate to dendrite_module.dendrite_values. With perforated
        backpropagation on, it first calls create_extra_tensors (a method of the subclass of perforatedbp), and at the
        end it creates the loss object, dendrite_module.dendrite_loss. For that it calls
        dendrite_module.set_dendrite_loss_class(), which reads the installed loss class.

        Args:
            dendrite_module: The layer's dendrite module, a PAIDendriteModule that is being constructed.
            global_candidates: The setting global_candidates, the number of candidates of each layer.
            verbose: The setting verbose. When True, the method prints a line for each value tracker.
            perforated_backpropagation: The setting perforated_backpropagation.
            default_random_pai_to_candidates: The setting default_random_pai_to_candidates, or None when
                perforated_backpropagation is off.
        """
        # Imported here, not at module level: dendrite_value_tracker is loaded by modules_perforatedai, which imports this module.
        from perforatedai.dendrite_training.dendrite_value_tracker import DendriteValueTracker

        if perforated_backpropagation:
            self.create_extra_tensors(
                dendrite_module=dendrite_module,
                default_random_pai_to_candidates=default_random_pai_to_candidates,
            )
        for j in range(0, global_candidates):
            if verbose:
                print(f"creating dendrite Values for {dendrite_module.name}")
            dendrite_module.dendrite_values.append(
                DendriteValueTracker(
                    False,
                    dendrite_module.activation_function_value,
                    dendrite_module.name,
                    dendrite_module.this_output_dimensions,
                )
            )
        if perforated_backpropagation:
            dendrite_module.dendrite_loss = dendrite_module.set_dendrite_loss_class()

    def set_dendrite_loss_class(self, dendrite_module: nn.Module, loss_class: type[DendriteLoss]) -> DendriteLoss:
        """Create the loss object of a dendrite module.

        Args:
            dendrite_module: The layer's dendrite module, a PAIDendriteModule.
            loss_class: The installed candidate-loss class.

        Returns:
            A new object of loss_class.
        """
        # TODO currently every PAIDendriteModule has the same loss class, should instead have more customizability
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

    def create_candidates(
        self,
        dendrite_module: nn.Module,
        neuron_main_module: nn.Module,
        global_candidates: int,
        verbose: bool,
        modules_with_processing: list[type],
        modules_processing_classes: list[type],
        module_names_with_processing: list[str],
        module_by_name_processing_classes: list[type],
        device: torch.device | str,
        d_type: torch.dtype,
        candidate_weight_init_by_main: bool,
        candidate_weight_initialization_multiplier: float,
        perforated_backpropagation: bool,
    ) -> None:
        """Create a dendrite module's new candidates, when a layer switches to mode "p".

        For each candidate it creates a copy of the layer's module with small random weights, a second copy that will
        hold its best version, and a processor if the layer's type has one. Then it moves the copies to the device and
        resets the value trackers. If the layer already has permanent dendrites, it also creates the weights from
        those dendrites to each candidate.

        Args:
            dendrite_module: The layer's dendrite module, a PAIDendriteModule.
            neuron_main_module: The layer's main module, whose weights can set the size of the random weights.
            global_candidates: The setting global_candidates, the number of candidates of each layer.
            verbose: The setting verbose. When True, the method prints two lines first.
            modules_with_processing: The setting modules_with_processing, the layer types with a processor.
            modules_processing_classes: The setting modules_processing_classes, the processor class of each of them.
            module_names_with_processing: The setting module_names_with_processing, layer type names with a processor.
            module_by_name_processing_classes: The setting module_by_name_processing_classes, the processor class of
                each of them.
            device: The setting device.
            d_type: The setting d_type, the data type of the weights from permanent dendrites to candidates.
            candidate_weight_init_by_main: The setting candidate_weight_init_by_main.
            candidate_weight_initialization_multiplier: The setting candidate_weight_initialization_multiplier.
            perforated_backpropagation: The setting perforated_backpropagation.
        """
        # Imported here, not at module level: modules_perforatedai imports this module.
        from perforatedai.modules_perforatedai import set_parameter_type

        # Candidate module
        dendrite_module.candidate_module = nn.ModuleList([])
        # Copy that is unused for open source version
        dendrite_module.best_candidate_module = nn.ModuleList([])
        if verbose:
            print(dendrite_module.name)
            print("Setting candidate processors")
        dendrite_module.candidate_processors = []
        with torch.no_grad():
            for i in range(0, global_candidates):

                self._add_candidate(
                    dendrite_module=dendrite_module,
                    neuron_main_module=neuron_main_module,
                    candidate_weight_init_by_main=candidate_weight_init_by_main,
                    candidate_weight_initialization_multiplier=candidate_weight_initialization_multiplier,
                )
                self._add_candidate_processor(
                    dendrite_module=dendrite_module,
                    modules_with_processing=modules_with_processing,
                    modules_processing_classes=modules_processing_classes,
                    module_names_with_processing=module_names_with_processing,
                    module_by_name_processing_classes=module_by_name_processing_classes,
                )
                set_parameter_type(dendrite_module.candidate_module[i], "candidate")
                set_parameter_type(dendrite_module.best_candidate_module[i], "ignored")

        for i in range(0, global_candidates):
            dendrite_module.candidate_module[i].to(device)
            dendrite_module.best_candidate_module[i].to(device)

        # Reset the dendrite_values objects
        for j in range(0, global_candidates):
            dendrite_module.dendrite_values[j].reinitialize_for_pai()

        # If there are already dendrites initialize the dendrite to dendrite connections
        if dendrite_module.num_dendrites > 0:
            self._create_dendrite_connections(
                dendrite_module=dendrite_module,
                global_candidates=global_candidates,
                device=device,
                d_type=d_type,
                perforated_backpropagation=perforated_backpropagation,
            )

    def _add_candidate(
        self,
        dendrite_module: nn.Module,
        neuron_main_module: nn.Module,
        candidate_weight_init_by_main: bool,
        candidate_weight_initialization_multiplier: float,
    ) -> None:
        """Create one candidate with small random weights, and the copy that will hold its best version.

        Both are appended to the lists of dendrite_module.

        Args:
            dendrite_module: The layer's dendrite module, a PAIDendriteModule.
            neuron_main_module: The layer's main module.
            candidate_weight_init_by_main: The setting candidate_weight_init_by_main. When True, the size of the main
                module's weights sets the size of the random weights.
            candidate_weight_initialization_multiplier: The setting candidate_weight_initialization_multiplier, a
                factor for the random weights.
        """
        new_module = dendrite_module.create_dendrite(dendrite_module.parent_module)
        new_module.requires_grad_(True)
        self.initialize_candidate_weights(
            module=new_module,
            neuron_main_module=neuron_main_module,
            candidate_weight_init_by_main=candidate_weight_init_by_main,
            candidate_weight_initialization_multiplier=candidate_weight_initialization_multiplier,
        )
        dendrite_module.candidate_module.append(new_module)
        best = dendrite_module.create_dendrite(new_module)
        best.requires_grad_(False)
        dendrite_module.best_candidate_module.append(best)

    @staticmethod
    def _add_candidate_processor(
        dendrite_module: nn.Module,
        modules_with_processing: list[type],
        modules_processing_classes: list[type],
        module_names_with_processing: list[str],
        module_by_name_processing_classes: list[type],
    ) -> None:
        """Create a processor for one candidate, if the layer's type has one.

        Args:
            dendrite_module: The layer's dendrite module, a PAIDendriteModule.
            modules_with_processing: The setting modules_with_processing, the layer types with a processor.
            modules_processing_classes: The setting modules_processing_classes, the processor class of each of them.
            module_names_with_processing: The setting module_names_with_processing, layer type names with a processor.
            module_by_name_processing_classes: The setting module_by_name_processing_classes, the processor class of
                each of them.
        """
        if (
            type(dendrite_module.parent_module)
            in modules_with_processing
        ):
            module_index = modules_with_processing.index(
                type(dendrite_module.parent_module)
            )
            dendrite_module.candidate_processors.append(
                modules_processing_classes[module_index]()
            )
        elif (
            type(dendrite_module.parent_module).__name__
            in module_names_with_processing
        ):
            module_index = module_names_with_processing.index(
                type(dendrite_module.parent_module).__name__
            )
            dendrite_module.candidate_processors.append(
                module_by_name_processing_classes[module_index]()
            )

    @staticmethod
    def _create_dendrite_connections(
        dendrite_module: nn.Module,
        global_candidates: int,
        device: torch.device | str,
        d_type: torch.dtype,
        perforated_backpropagation: bool,
    ) -> None:
        """Create the weights from the permanent dendrites to each candidate, and the place for their best values.

        Args:
            dendrite_module: The layer's dendrite module, a PAIDendriteModule.
            global_candidates: The setting global_candidates, the number of candidates of each layer.
            device: The setting device.
            d_type: The setting d_type, the data type of the weights.
            perforated_backpropagation: The setting perforated_backpropagation. When True, the trained weights get
                their starting values from init_candidates.
        """
        # Imported here, not at module level: modules_perforatedai imports this module.
        from perforatedai.modules_perforatedai import set_parameter_type

        dendrite_module.dendrites_to_candidates = nn.ParameterList()
        for j in range(0, global_candidates):
            dendrite_module.dendrites_to_candidates.append(
                nn.Parameter(
                    torch.zeros(
                        (dendrite_module.num_dendrites, dendrite_module.out_channels),
                        device=device,
                        dtype=d_type,
                    ),
                    requires_grad=True,
                )
            )
            if perforated_backpropagation:
                licensed_adapter.init_candidates(dendrite_module, j)
        set_parameter_type(dendrite_module.dendrites_to_candidates, "candidate")
        # Initialize best_dendrites_to_candidates_saved to snapshot peak-correlation weights at epoch boundaries
        dendrite_module.best_dendrites_to_candidates_saved = []
        for j in range(0, global_candidates):
            dendrite_module.best_dendrites_to_candidates_saved.append(
                torch.zeros(
                    (dendrite_module.num_dendrites, dendrite_module.out_channels),
                    device=device,
                    dtype=d_type,
                )
            )

    def keep_candidate_weights(self, candidates: list[tuple[nn.Module, int]]) -> None:
        """Save a copy of the current weights of the given candidates. The saved copy becomes the permanent dendrite.

        It does not decide which candidates to save. The scoring method does that.

        Args:
            candidates: For each candidate, the layer's dendrite module (a PAIDendriteModule) and the candidate's number.
        """
        with torch.no_grad():
            for dendrite_module, candidate_index in candidates:
                # TODO, this actually is copying the entire module if any nodes are improved.  Perhaps in the future we should do node by node if possible.
                dendrite_module.best_candidate_module[candidate_index] = copy.deepcopy(
                    dendrite_module.candidate_module[candidate_index]
                )
                # Also save the weights of the connections from the permanent dendrites to this candidate
                if dendrite_module.num_dendrites > 0:
                    dendrite_module.best_dendrites_to_candidates_saved[candidate_index].copy_(
                        dendrite_module.dendrites_to_candidates[candidate_index].data
                    )

    def score_and_keep_candidates(self, **scoring_inputs) -> tuple[bool, int | None]:
        """Score the candidates at the end of an epoch, and save the weights of those that improved.

        Args:
            **scoring_inputs: The arguments of the subclass's method score_epoch.

        Returns:
            Whether training improved in this epoch, and the value that the caller must store in
            member_vars["epoch_last_improved"], or None when that entry must stay as it is.
        """
        improved, epoch_last_improved, improved_candidates = self.score_epoch(**scoring_inputs)
        self.keep_candidate_weights(candidates=improved_candidates)
        return improved, epoch_last_improved

    def score_epoch(self, **scoring_inputs) -> tuple[bool, int | None, list[tuple[nn.Module, int]]]:
        """Decide which candidates improved in this epoch. Each subclass that trains candidates defines it.

        Returns:
            Whether training improved; the value that the caller must store in member_vars["epoch_last_improved"], or
            None when that entry must stay as it is; and the candidates that improved, each as the layer's dendrite
            module and the candidate's number.
        """
        raise NotImplementedError(f"{type(self).__name__} must define score_epoch")

    def initialize_candidate_weights(
        self,
        module: nn.Module,
        neuron_main_module: nn.Module,
        candidate_weight_init_by_main: bool,
        candidate_weight_initialization_multiplier: float,
    ) -> None:
        """Randomize a new candidate's weights.

        Args:
            module: The new candidate.
            neuron_main_module: The layer's main module.
            candidate_weight_init_by_main: The setting candidate_weight_init_by_main. When True, the random weights
                are multiplied by the average absolute value of the main module's weights.
            candidate_weight_initialization_multiplier: The setting candidate_weight_initialization_multiplier, a
                factor for the random weights.
        """
        for param in module.parameters():
            if param.dtype == torch.uint8:
                param.data = torch.randint(0, 256, param.size(), dtype=torch.uint8)
            else:
                # If factoring in the main modules weights multiply the randn()
                #  by the average abs value of the main modules weights
                if candidate_weight_init_by_main:
                    multiplier = self._average_absolute_weight(neuron_main_module=neuron_main_module)
                else:
                    multiplier = 1.0
                param.data = (
                    torch.randn(param.size(), dtype=param.dtype)
                    * candidate_weight_initialization_multiplier
                    * multiplier
                )

    @staticmethod
    def _average_absolute_weight(neuron_main_module: nn.Module) -> float:
        """Compute the average absolute value of the main module's weights, or 1.0 when it has no weights.

        Args:
            neuron_main_module: The layer's main module.

        Returns:
            The average, or 1.0 when the module has no weights.
        """
        main_module_abs = 0
        total_main_params = 0
        for main_param in neuron_main_module.parameters():
            main_module_abs += main_param.abs().sum().item()
            total_main_params += main_param.numel()
        if total_main_params > 0:
            main_module_abs /= total_main_params
        else:
            main_module_abs = 1.0
        return main_module_abs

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

    def reset_candidate_scores(
        self,
        neuron_modules: list[nn.Module],
        global_candidates: int,
        verbose: bool,
    ) -> None:
        """Clear what the scoring stored for one epoch, at the start of the next epoch in mode "p".

        This class stores nothing for each epoch, so the method does nothing. A subclass whose scoring stores such
        values defines the method again and clears them.

        Args:
            neuron_modules: The layers, each a PAINeuronModule.
            global_candidates: The setting global_candidates, the number of candidates of each layer.
            verbose: The setting verbose.
        """

    def on_epoch_start(self, neuron_modules: list[nn.Module], tracker: TPA.PAINeuronModuleTracker) -> None:
        """Tell every layer's loss object that an epoch in dendrite training (mode "p") starts.

        First it calls on_epoch_start(tracker) of every layer's loss object. Then, in a second pass over the layers,
        it calls on_epoch_start_dendrite(value_tracker) with the layer's first value tracker.

        Args:
            neuron_modules: The layers, each a PAINeuronModule.
            tracker: The tracker, which this method only hands to the loss objects.
        """
        for dendrite_loss in self._dendrite_losses(neuron_modules=neuron_modules):
            dendrite_loss.on_epoch_start(tracker)
        for dendrite_loss, value_tracker in self._dendrite_losses_and_value_trackers(neuron_modules=neuron_modules):
            dendrite_loss.on_epoch_start_dendrite(value_tracker)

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
