"""
Finding Structure in Time: Elman's Simple Recurrent Network from Scratch in NumPy

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - srn_step
import numpy as np

def srn_step(params, x, context):
    """
    Perform one forward step of Elman's Simple Recurrent Network (SRN).

    Parameters
    ----------
    params : dict
        Dictionary containing the network's weight matrices and bias vectors:
        W_xh: Input-to-hidden weights.
        W_ch: Context-to-hidden weights.
        b_h: Hidden-layer bias.
        W_hy: Hidden-to-output weights.
        b_y: Output-layer bias.

    x : numpy.ndarray
        Current input vector of shape (n_in,).

    context : numpy.ndarray
        Previous hidden state (context vector) of shape (n_hidden,).

    Returns
    -------
    tuple
        hidden : numpy.ndarray
            Current hidden-layer activations of shape (n_hidden,).

        output : numpy.ndarray
            Output-layer activations of shape (n_out,).
    """

    # Compute the hidden-layer pre-activation.
    hidden_input = (
        params["W_xh"] @ x
        + params["W_ch"] @ context
        + params["b_h"]
    )

    # Apply the sigmoid activation function.
    hidden = sigmoid(hidden_input)

    # Compute the output-layer pre-activation.
    output_input = params["W_hy"] @ hidden + params["b_y"]

    # Apply the sigmoid activation function.
    output = sigmoid(output_input)

    return hidden, output

# Step 2 - srn_grads
def srn_grads(params, x, context, hidden, output, target):
    """
    Calculate the gradients of the SRN parameters for one time step.

    The loss function is:
        E = 0.5 * sum((output - target) ** 2)

    Context is treated as a fixed input. No gradients are propagated
    backward through previous time steps.

    Parameters
    ----------
    params : dict
        Dictionary containing the SRN weight matrices and bias vectors.

    x : numpy.ndarray
        Current input vector of shape (n_in,).

    context : numpy.ndarray
        Previous hidden state of shape (n_hidden,).

    hidden : numpy.ndarray
        Current hidden-layer activations of shape (n_hidden,).

    output : numpy.ndarray
        Current output-layer activations of shape (n_out,).

    target : numpy.ndarray
        Desired output vector of shape (n_out,).

    Returns
    -------
    dict
        Gradients of all five trainable parameters, with the same
        keys and shapes as the original parameter dictionary.
    """

    # Calculate the output-layer error gradient.
    delta_output = (output - target) * output * (1.0 - output)

    # Calculate the hidden-layer error gradient.
    delta_hidden = (
        params["W_hy"].T @ delta_output
    ) * hidden * (1.0 - hidden)

    # Calculate gradients for all trainable parameters.
    grads = {
        "W_xh": np.outer(delta_hidden, x),
        "W_ch": np.outer(delta_hidden, context),
        "b_h": delta_hidden,
        "W_hy": np.outer(delta_output, hidden),
        "b_y": delta_output
    }

    return grads

