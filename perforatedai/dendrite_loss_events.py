"""Compatibility re-exports: the epoch hooks now live in ``perforatedai.dendrite_training.epoch_events``.

This module was moved by step 5.2 of ``perforatedbp/isolating_dendrite_training.md``. It keeps the old
import path working for outside code. The two helpers whose names begin with an underscore are used
only inside the moved module and are not re-exported.
"""

from perforatedai.dendrite_training.epoch_events import (
    notify_epoch_start,
    notify_epoch_stop,
    register_epoch_hooks,
)

# Compatibility re-exports of the names moved to perforatedai.dendrite_training.epoch_events.
__all__ = ["register_epoch_hooks", "notify_epoch_start", "notify_epoch_stop"]
