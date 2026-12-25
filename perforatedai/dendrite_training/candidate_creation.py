"""
Creation of candidate dendrites - init_params and the bodies of four PAIDendriteModule methods.

Moved from perforatedai.modules_perforatedai.

* init_params is unchanged, modules_perforatedai re-exports it.
* create_new_dendrite_module, create_dendrite, set_create_dendrite and set_dendrite_loss_class
  hold the bodies of the PAIDendriteModule methods of the same names,
  with self renamed to dendrite_module. The methods stay on the class with their signatures and docstrings,
  and each calls its function here. Calls from one of these functions to another go
  through the object (dendrite_module.create_dendrite(...)), so that a function installed with
  set_create_dendrite and a method overridden in a subclass keep working.
  Every attribute stays on the dendrite module.

The calls into the licensed perforatedbp package go through licensed_adapter.
set_parameter_type and utils_perforatedai are imported inside the functions that use them,
because modules_perforatedai imports this module at module level.

The code of create_new_dendrite_module, create_dendrite, set_create_dendrite and set_dendrite_loss_class is now in the
methods of the same names of the dendrite trainer (perforatedai.dendrite_training.dendrite_trainer.DendriteTrainer).
The PAIDendriteModule methods call those trainer methods, and each of the four functions here calls the trainer method of its name.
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
    """Call the method create_new_dendrite_module of the dendrite trainer, which holds the code of this function."""
    from perforatedai.dendrite_training.dendrite_trainer import get_dendrite_trainer
    return get_dendrite_trainer().create_new_dendrite_module(dendrite_module, neuron_main_module)


def create_dendrite(dendrite_module, parent_module):
    """Call the method create_dendrite of the dendrite trainer, which holds the code of this function."""
    from perforatedai.dendrite_training.dendrite_trainer import get_dendrite_trainer
    return get_dendrite_trainer().create_dendrite(dendrite_module, parent_module)


def set_create_dendrite(dendrite_module, fn):
    """Call the method set_create_dendrite of the dendrite trainer, which holds the code of this function."""
    from perforatedai.dendrite_training.dendrite_trainer import get_dendrite_trainer
    return get_dendrite_trainer().set_create_dendrite(dendrite_module, fn)


def set_dendrite_loss_class(dendrite_module) -> "DendriteLoss":
    """Read the installed loss class and call the method set_dendrite_loss_class of the dendrite trainer, which holds the code of this function."""
    from perforatedai.dendrite_training.dendrite_trainer import get_dendrite_trainer
    return get_dendrite_trainer().set_dendrite_loss_class(
        dendrite_module=dendrite_module,
        loss_class=licensed_adapter.get_global_dendrite_loss_class(),
    )
