"""``DendriteValueTracker``: the values that each set of dendrites keeps between batches.

Moved from ``perforatedai.modules_perforatedai`` by step 5.3 of
``perforatedbp/isolating_dendrite_training.md``. The class is unchanged, except that its call into the
licensed ``perforatedbp`` package goes through ``licensed_adapter``.

Every saved model contains objects of this class, and a pickled object names the module of its class.
The line after the class body therefore keeps the old class path,
``perforatedai.modules_perforatedai.DendriteValueTracker`` (decision 5 of the plan), where the class
is re-exported, so that models saved before and after the move load with either version.
"""

import pdb
import sys

import torch
import torch.nn as nn

from perforatedai import globals_perforatedai as GPA
from perforatedai.dendrite_training import licensed_adapter
from perforatedai.dendrite_training.value_names import (
    DENDRITE_INIT_VALUES,
    get_DENDRITE_REINIT_VALUES,
    get_DENDRITE_SINGLE_VALUES,
    get_DENDRITE_TENSOR_VALUES,
    get_VALUE_TRACKER_ARRAYS,
)

__all__ = ["DendriteValueTracker"]


class DendriteValueTracker(nn.Module):
    """Tracker object that maintains certain values for each set of dendrites."""

    def __init__(
        self,
        initialized,
        activation_function_value,
        name,
        output_dimensions,
        out_channels=-1,
    ):
        """Initialize DendriteValueTracker.

        This function sets up the value tracker to maintain statistics and values
        for each set of dendrites.

        Parameters
        ----------
        initialized : int
            Whether the dendrite has been initialized (1) or not (0).
        activation_function_value : float
            A value associated with the activation function.
        name : str
            The name of the associated neuron module.
        output_dimensions : vector
            The dimensions of the input vector.
        out_channels : int
            The number of output channels
        """
        super(DendriteValueTracker, self).__init__()

        self.layer_name = name
        for val_name in DENDRITE_INIT_VALUES:
            self.register_buffer(
                val_name,
                torch.zeros(1, device=GPA.pc.get_device(), dtype=GPA.pc.get_d_type()),
            )
        self.initialized[0] = initialized
        self.activation_function_value = activation_function_value
        self.register_buffer(
            "this_output_dimensions", output_dimensions.clone().detach()
        )
        if (self.this_output_dimensions == GPA.NODE_AXIS).sum() != 1:
            print(f"3 need exactly one 0 in the input dimensions: {self.layer_name}")
            print(self.this_output_dimensions)
            sys.exit(-1)
        self.register_buffer(
            "this_node_index",
            (output_dimensions == GPA.NODE_AXIS).nonzero(as_tuple=True)[0],
        )
        if out_channels != -1:
            ndim = len(output_dimensions)
            init_shape = [1] * ndim
            init_shape[
                (output_dimensions == GPA.NODE_AXIS).nonzero(as_tuple=True)[0].item()
            ] = out_channels
            self.setup_arrays(init_shape)
        else:
            self.out_channels = -1

    def print(self):
        """Print value tracker information.

        Parameters
        ----------
        None

        Returns
        -------
        None
            This function does not return a value.
        """
        total_string = "Value Tracker:"
        for val_name in DENDRITE_INIT_VALUES:
            total_string += f"\t{val_name}:\n\t\t"
            total_string += getattr(self, val_name).__repr__()
            total_string += "\n"
        for val_name in get_DENDRITE_TENSOR_VALUES():
            if getattr(self, val_name, None) is not None:
                total_string += f"\t{val_name}:\n\t\t"
                total_string += getattr(self, val_name).__repr__()
                total_string += "\n"
        print(total_string)

    def set_this_output_dimensions(self, new_output_dimensions):
        """Set input dimensions for value tracker

        Signals to this DendriteValueTracker that its input dimensions are different
        than the global default.

        Parameters
        ----------
        new_output_dimensions : list
            A list or tensor specifying the new input dimensions.
        Returns
        -------
        None

        """
        if type(new_output_dimensions) is list:
            new_output_dimensions = torch.tensor(new_output_dimensions)
        device = self.this_output_dimensions.device
        delattr(self, "this_output_dimensions")
        self.register_buffer(
            "this_output_dimensions", new_output_dimensions.detach().clone().to(device)
        )
        if (new_output_dimensions == GPA.NODE_AXIS).sum() != 1:
            print(f"4 need exactly one 0 in the input dimensions: {self.layer_name}")
            print(new_output_dimensions)
            sys.exit(-1)
        self.this_node_index.copy_(
            (new_output_dimensions == GPA.NODE_AXIS).nonzero(as_tuple=True)[0][0]
        )

    def set_out_channels(self, shape_values):
        """Set output channels based on shape values and saved node index

        Parameters
        ----------
        shape_values : list or torch.Size
            A list or tensor specifying the shape values.

        Returns
        -------
        None
        """
        # DESIGN ASSUMPTION (spatially resolved covariance): each target layer is
        # assumed to emit a fixed H x W on every batch. The spatially resolved
        # covariance buffers (shape N x H x W) are sized once, from the H and W read
        # off this same shape_values at setup time, and are never resized afterward.
        # A layer whose spatial size varies across batches would therefore fail to
        # broadcast against these fixed-size buffers; supporting variable spatial
        # sizes would require a mismatch policy here and in setup_arrays.
        if type(shape_values) == torch.Size:
            self.out_channels = int(shape_values[self.this_node_index])
        else:
            self.out_channels = int(shape_values[self.this_node_index].item())

    def setup_arrays(self, storage_shape):
        """Setup arrays for value tracker.

        Parameters
        ----------
        storage_shape : list
            Shape for the tracking tensors: 1 at every dim except the channel
            dim (this_node_index), which holds out_channels.  E.g. [1, 5] for
            a linear layer with 5 outputs.
        Returns
        -------
        None

        """
        # storage_shape is a list with 1 at every dim except the channel dim.
        # Passed in directly from filter_backward so it is always derived from
        # the live gradient — not from out_channels, which is not saved/loaded.
        self.out_channels = storage_shape[self.this_node_index.item()]
        self.register_buffer(
            "dendrite_storage_shape",
            torch.tensor(storage_shape, dtype=torch.long, device=GPA.pc.get_device()),
        )
        for val_name in get_DENDRITE_TENSOR_VALUES():
            self.register_buffer(
                val_name,
                torch.zeros(
                    storage_shape, device=GPA.pc.get_device(), dtype=GPA.pc.get_d_type()
                ),
            )

        for name in get_VALUE_TRACKER_ARRAYS():
            setattr(self, name, {})
            count = 1
            if torch.cuda.device_count() > count:
                count = torch.cuda.device_count()
            for i in range(count):
                getattr(self, name)[i] = []
        for val_name in get_DENDRITE_SINGLE_VALUES():
            self.register_buffer(
                val_name,
                torch.zeros(1, device=GPA.pc.get_device(), dtype=GPA.pc.get_d_type()),
            )

    def reinitialize_for_pai(self):
        """Reinitialize value tracker to add the next set of dendrites

        Parameters
        ----------
        None

        Returns
        -------
        None
            This function does not return a value.
        """

        if self.out_channels == -1:
            print("You have a perforated module that was never initialized")
            print("This likely means it is not being added to the autograd graph")
            print("Check your forward function that it is actually being used")
            print("If its not you should really delete it, but you can also add")
            print(self.layer_name)
            print("with:")
            print("GPA.pc.append_module_ids_to_track(['" + self.layer_name + "'])")
            print("This can also happen while testing_dendrite_capacity if you")
            print(
                "run a validation cycle and try to add Dendrites before doing any training.\n"
            )
            pdb.set_trace()

        self.initialized[0] = 0
        if GPA.pc.get_perforated_backpropagation():
            licensed_adapter.reinitialize_for_pb(self)
        else:
            for val_name in get_DENDRITE_REINIT_VALUES():
                setattr(self, val_name, getattr(self, val_name) * 0)


# Keep the class path that saved models contain (decision 5; section 3.6 of the plan).
DendriteValueTracker.__module__ = "perforatedai.modules_perforatedai"
