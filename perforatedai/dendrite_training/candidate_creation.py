"""Creation of candidate dendrites: ``init_params`` and the bodies of four ``PAIDendriteModule`` methods.

Moved from ``perforatedai.modules_perforatedai`` by step 5.5 of
``perforatedbp/isolating_dendrite_training.md``.

* ``init_params`` is unchanged; ``modules_perforatedai`` re-exports it.
* ``create_new_dendrite_module``, ``create_dendrite``, ``set_create_dendrite`` and
  ``set_dendrite_loss_class`` hold the bodies of the ``PAIDendriteModule`` methods of the same names,
  with ``self`` renamed to ``dendrite_module``. The methods stay on the class with their signatures
  and docstrings, and each calls its function here. Calls from one of these functions to another go
  through the object (``dendrite_module.create_dendrite(...)``), so that a function installed with
  ``set_create_dendrite`` and a method overridden in a subclass keep working. Every attribute stays
  on the dendrite module.

The calls into the licensed ``perforatedbp`` package go through ``licensed_adapter``.
``set_parameter_type`` and ``utils_perforatedai`` are imported inside the functions that use them,
because ``modules_perforatedai`` imports this module at module level (section 4.5 of the plan).
"""

import torch
import torch.nn as nn

from perforatedai import globals_perforatedai as GPA
from perforatedai.dendrite_training import licensed_adapter

__all__ = [
    "init_params",
    "create_new_dendrite_module",
    "create_dendrite",
    "set_create_dendrite",
    "set_dendrite_loss_class",
]


def init_params(module, neuron_main_module):
    """Randomize weights after duplicating the main module for the next set of dendrites.

    Parameters
    ----------
    module : nn.Module
        The new dendrite module to initialize.
    neuron_main_module : nn.Module
        The main module of the neuron for potential weight scaling.


    Returns
    -------
    None
        This function does not return a value.
    """
    for param in module.parameters():
        if param.dtype == torch.uint8:
            param.data = torch.randint(0, 256, param.size(), dtype=torch.uint8)
        else:
            # If factoring in the main modules weights multiply the randn()
            #  by the average abs value of the main modules weights
            if GPA.pc.get_candidate_weight_init_by_main():
                main_module_abs = 0
                total_main_params = 0
                for main_param in neuron_main_module.parameters():
                    main_module_abs += main_param.abs().sum().item()
                    total_main_params += main_param.numel()
                if total_main_params > 0:
                    main_module_abs /= total_main_params
                else:
                    main_module_abs = 1.0
                multiplier = main_module_abs
            else:
                multiplier = 1.0
            param.data = (
                torch.randn(param.size(), dtype=param.dtype)
                * GPA.pc.get_candidate_weight_initialization_multiplier()
                * multiplier
            )


def create_new_dendrite_module(dendrite_module, neuron_main_module):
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
            init_params(new_module, neuron_main_module)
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


def create_dendrite(dendrite_module, parent_module):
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


def set_create_dendrite(dendrite_module, fn):
    """Set a custom function for creating dendrite modules.

    Call this on a PAIDendriteModule instance to override how dendrites are
    created from the parent module. The function receives the parent module
    and must return a new nn.Module.

    Parameters
    ----------
    fn : callable
        A function with signature ``fn(parent_module) -> nn.Module``.

    Returns
    -------
    None
    """
    dendrite_module._create_dendrite_fn = fn


def set_dendrite_loss_class(dendrite_module) -> "DendriteLoss":
    # TODO currently every PAIDendriteModule has the same loss class, should instead have more customizability
    loss_class = licensed_adapter.get_global_dendrite_loss_class()
    return loss_class()
