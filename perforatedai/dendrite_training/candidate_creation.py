"""
Creation of candidate dendrites - init_params and the bodies of four PAIDendriteModule methods.

Moved from perforatedai.modules_perforatedai.

* init_params keeps its name and parameters, modules_perforatedai re-exports it.
* create_new_dendrite_module, create_dendrite, set_create_dendrite and set_dendrite_loss_class
  hold the bodies of the PAIDendriteModule methods of the same names,
  with self renamed to dendrite_module. The methods stay on the class with their signatures and docstrings,
  and each calls its function here. Calls from one of these functions to another go
  through the object (dendrite_module.create_dendrite(...)), so that a function installed with
  set_create_dendrite and a method overridden in a subclass keep working.
  Every attribute stays on the dendrite module.

The calls into the licensed perforatedbp package go through licensed_adapter.

The code of all five functions is now in methods of the dendrite trainer
(perforatedai.dendrite_training.dendrite_trainer.DendriteTrainer): create_new_dendrite_module in create_candidates,
init_params in initialize_candidate_weights, and the other three in the methods of their names.
The PAIDendriteModule methods call those trainer methods, and each of the five functions here calls its trainer method.
"""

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
    # The code of this function is in the method initialize_candidate_weights of the dendrite trainer
    from perforatedai.dendrite_training.dendrite_trainer import get_dendrite_trainer
    get_dendrite_trainer().initialize_candidate_weights(
        module=module,
        neuron_main_module=neuron_main_module,
        candidate_weight_init_by_main=GPA.pc.get_candidate_weight_init_by_main(),
        candidate_weight_initialization_multiplier=GPA.pc.get_candidate_weight_initialization_multiplier(),
    )


def create_new_dendrite_module(dendrite_module, neuron_main_module):
    """Read the settings and call the method create_candidates of the dendrite trainer, which holds the code of this function."""
    from perforatedai.dendrite_training.dendrite_trainer import get_dendrite_trainer
    return get_dendrite_trainer().create_candidates(
        dendrite_module=dendrite_module,
        neuron_main_module=neuron_main_module,
        global_candidates=GPA.pc.get_global_candidates(),
        verbose=GPA.pc.get_verbose(),
        modules_with_processing=GPA.pc.get_modules_with_processing(),
        modules_processing_classes=GPA.pc.get_modules_processing_classes(),
        module_names_with_processing=GPA.pc.get_module_names_with_processing(),
        module_by_name_processing_classes=GPA.pc.get_module_by_name_processing_classes(),
        device=GPA.pc.get_device(),
        d_type=GPA.pc.get_d_type(),
        candidate_weight_init_by_main=GPA.pc.get_candidate_weight_init_by_main(),
        candidate_weight_initialization_multiplier=GPA.pc.get_candidate_weight_initialization_multiplier(),
        perforated_backpropagation=GPA.pc.get_perforated_backpropagation(),
    )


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
