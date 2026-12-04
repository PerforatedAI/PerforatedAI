"""Compatibility re-exports: the axis codes now live in ``perforatedai.dendrite_training.axis_codes``.

This module was moved by step 5.2 of ``perforatedbp/isolating_dendrite_training.md``. It keeps the old
import path working for outside code. Like the module it re-exports, it starts no import cycle,
because ``perforatedai.dendrite_training`` and ``axis_codes`` import nothing.
"""

from perforatedai.dendrite_training.axis_codes import (
    NODE_AXIS,
    NOT_REDUCE_OR_NODE_AXIS,
    REDUCE_AXIS,
)

# Compatibility re-exports of the names moved to perforatedai.dendrite_training.axis_codes.
__all__ = ["REDUCE_AXIS", "NODE_AXIS", "NOT_REDUCE_OR_NODE_AXIS"]
