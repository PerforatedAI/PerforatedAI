"""
filter_backward: the hook on each layer output that sizes the value buffers and passes the error on.

Moved from perforatedai.modules_perforatedai.
The function is unchanged, except that its call into the licensed perforatedbp package goes through licensed_adapter.
PAINeuronModule.forward registers it on the layer output, by the name that perforatedai.modules_perforatedai re-exports.

The code of filter_backward is now in the method filter_backward of the dendrite trainer
(perforatedai.dendrite_training.dendrite_trainer.DendriteTrainer). PAINeuronModule.forward registers a hook that calls
that method, and the function here calls it too.
"""

import sys

import torch

from perforatedai import globals_perforatedai as GPA
from perforatedai.dendrite_training import licensed_adapter

__all__ = ["filter_backward"]


def filter_backward(grad_out, values, module=None):
    """Call the method filter_backward of the dendrite trainer, which holds the code of this function."""
    from perforatedai.dendrite_training.dendrite_trainer import get_dendrite_trainer
    return get_dendrite_trainer().filter_backward(grad_out, values, module)
