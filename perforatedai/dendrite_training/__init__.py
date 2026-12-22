"""
Code that creates and trains candidate dendrites, gathered from the other perforatedai modules.

The modules of this package hold the dendrite training code
(the machinery candidates need, candidate creation, and the calls into the licensed perforatedbp package).
The old module paths re-export every moved public name, so existing imports keep working.

This file imports nothing, not even the modules of the package.
perforatedai.modules_perforatedai imports names from the modules of this package,
and those modules must be importable first without starting an import cycle. __all__ therefore lists module names as strings only.
"""

__all__: list[str] = [
    "licensed_adapter",
    "axis_codes",
    "epoch_events",
    "value_names",
    "dendrite_value_tracker",
    "backward_filter",
    "candidate_creation",
    "dendrite_trainer",
]
