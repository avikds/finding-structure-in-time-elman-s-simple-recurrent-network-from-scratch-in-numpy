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

