"""
filter_backward: the hook on each layer output that sizes the value buffers and passes the error on.

Moved from perforatedai.modules_perforatedai.
The function is unchanged, except that its call into the licensed perforatedbp package goes through licensed_adapter.
PAINeuronModule.forward registers a hook on the layer output that calls it, by the name that perforatedai.modules_perforatedai re-exports.

It is a function and not a method of the dendrite trainer, because it changes a setting (debugging_output_dimensions),
and it also runs when no candidates are trained. With perforated backpropagation on, it passes the error on to
perforatedbp, where the method store_neuron_error of the dendrite trainer stores it for the candidates.
"""

import sys

import torch

from perforatedai import globals_perforatedai as GPA
from perforatedai.dendrite_training import licensed_adapter

__all__ = ["filter_backward"]


def filter_backward(grad_out, values, module=None):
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
