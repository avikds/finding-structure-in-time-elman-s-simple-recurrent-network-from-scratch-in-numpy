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

# Step 3 - run_srn
def run_srn(params, inputs, context0=0.5):
    """
    Run a frozen Simple Recurrent Network over an input sequence.

    At each time step:
    1. Compute the hidden state and output using srn_step().
    2. Copy the current hidden state into the context units.
    3. Use this context for the next time step.

    No weights are updated during execution.

    Parameters
    ----------
    params : dict
        Dictionary containing the SRN weights and biases.

    inputs : numpy.ndarray or list
        Input sequence of shape (n, n_in), containing one input
        vector per time step.

    context0 : float, optional
        Initial value assigned to every context unit before the
        first time step. Defaults to 0.5.

    Returns
    -------
    tuple
        H : numpy.ndarray
            Hidden states for all time steps, shape (n, n_hidden).

        Y : numpy.ndarray
            Output predictions for all time steps, shape (n, n_out).
    """

    # Determine the number of time steps and network dimensions.
    n = len(inputs)
    n_hidden = params["b_h"].shape[0]
    n_out = params["b_y"].shape[0]

    # Initialize the context units with the specified initial value.
    context = np.full(n_hidden, context0, dtype=float)

    # Allocate arrays to store hidden states and outputs.
    H = np.empty((n, n_hidden), dtype=float)
    Y = np.empty((n, n_out), dtype=float)

    # Process the input sequence one time step at a time.
    for t, x in enumerate(inputs):

        # Perform one forward step using the current context.
        hidden, output = srn_step(params, x, context)

        # Store the current hidden state and output.
        H[t] = hidden
        Y[t] = output

        # Copy the hidden state into the context units for the next step.
        context = hidden.copy()

    return H, Y

# Step 4 - train_srn
def train_srn(params, inputs, targets, lr, passes, context0=0.5):
    """
    Train Elman's Simple Recurrent Network using online backpropagation.

    The network processes one time step at a time, calculates the
    prediction error, updates its parameters, and copies the current
    hidden state into the context units.

    The context is initialized only once and persists across passes.
    No gradients are propagated through previous time steps.

    Parameters
    ----------
    params : dict
        Dictionary containing the SRN weights and biases.

    inputs : numpy.ndarray
        Input sequence of shape (n, n_in).

    targets : numpy.ndarray
        Desired output sequence of shape (n, n_out).

    lr : float
        Learning rate used for gradient descent.

    passes : int
        Number of complete passes through the input sequence.

    context0 : float, optional
        Initial value assigned to every context unit.
        Defaults to 0.5.

    Returns
    -------
    tuple
        new_params : dict
            Updated network parameters. The original params remain unchanged.

        errors : list
            Mean per-step squared error for each training pass.
    """

    # Create independent copies of the original parameters.
    # This ensures that the input dictionary remains unchanged.
    new_params = {
        key: value.copy()
        for key, value in params.items()
    }

    # Determine the number of time steps and hidden units.
    n = len(inputs)
    n_hidden = new_params["b_h"].shape[0]

    # Initialize the context only once before training begins.
    context = np.full(n_hidden, context0, dtype=float)

    # Store the mean squared error for each training pass.
    errors = []

    # Perform the specified number of training passes.
    for _ in range(passes):

        # Reset the total error for the current pass.
        total_error = 0.0

        # Process the input sequence one time step at a time.
        for x, target in zip(inputs, targets):

            # Step 1: Perform the forward pass.
            hidden, output = srn_step(
                new_params, x, context
            )

            # Step 2: Accumulate the squared prediction error
            # before updating the network parameters.
            total_error += np.sum((output - target) ** 2)

            # Step 3: Calculate gradients using the current parameters.
            grads = srn_grads(
                new_params,
                x,
                context,
                hidden,
                output,
                target
            )

            # Step 4: Update all trainable parameters using
            # the gradients calculated before any parameter update.
            for key in new_params:
                new_params[key] -= lr * grads[key]

            # Step 5: Copy the current hidden state into the context.
            # This context carries over to the next time step
            # and is preserved when the next pass begins.
            context = hidden.copy()

        # Calculate the mean per-step squared error for this pass.
        errors.append(total_error / n)

    return new_params, errors

# Step 5 - xor_sequence
def xor_sequence(n_triples, rng):
    """
    Generate the input stream for the temporal XOR experiment.

    Each triple consists of:
        1. A randomly generated binary value a.
        2. A randomly generated binary value b.
        3. The XOR of a and b.

    Both random bits are independently sampled with equal
    probability of being 0 or 1.

    Parameters
    ----------
    n_triples : int
        Number of XOR triples to generate.

    rng : numpy.random.Generator
        Random number generator used to generate the binary values.

    Returns
    -------
    numpy.ndarray
        One-dimensional integer array of length 3 * n_triples,
        containing consecutive XOR triples.
    """

    # Generate two independent random bits for every triple.
    bits = rng.integers(
        low=0,
        high=2,
        size=(n_triples, 2)
    )

    # Calculate the XOR of the two bits in each triple.
    xor_bits = bits[:, 0] ^ bits[:, 1]

    # Combine the original bits and their XOR into triples.
    triples = np.column_stack((bits, xor_bits))

    # Flatten the triples into a one-dimensional sequence.
    return triples.reshape(-1)

# Step 6 - error_by_phase
def error_by_phase(sq_err, period):
    """
    Calculate the mean squared prediction error for each phase
    of a repeating sequence.

    The error sq_err[t] corresponds to the prediction of the
    next stream element, t + 1. Therefore, its phase is:

        (t + 1) % period

    Parameters
    ----------
    sq_err : numpy.ndarray or list
        One-dimensional sequence of squared prediction errors.

    period : int
        Length of the repeating cycle.

    Returns
    -------
    list
        A list of Python floats containing the mean squared error
        for each phase, from phase 0 to phase period - 1.
        An empty phase is represented by NaN.
    """

    # Convert the input errors into a NumPy array.
    sq_err = np.asarray(sq_err, dtype=float)

    # Ensure the cycle length is positive.
    if period <= 0:
        raise ValueError("period must be a positive integer.")

    # Store the average error for each phase.
    phase_errors = []

    # Group errors according to the phase of the predicted element.
    for p in range(period):

        # Identify time steps belonging to the current phase.
        indices = np.arange(len(sq_err))
        mask = ((indices + 1) % period) == p

        # Extract the corresponding squared errors.
        errors = sq_err[mask]

        # Calculate the mean, handling phases with no observations.
        mean_error = (
            float(np.mean(errors))
            if errors.size > 0
            else float("nan")
        )

        phase_errors.append(mean_error)

    return phase_errors

# Step 7 - letter_sequence
def letter_sequence(n_consonants, rng):
    """
    Generate the consonant-vowel letter stream for Elman's
    letter-sequence experiment.

    Each randomly selected consonant is expanded into:
        b -> ba
        d -> dii
        g -> guuu

    Each letter is represented using six binary phonetic features
    in the order:
        Consonant, Vowel, Interrupted, High, Back, Voiced.

    Parameters
    ----------
    n_consonants : int
        Number of consonants to generate.

    rng : numpy.random.Generator
        Random number generator used to select consonants.

    Returns
    -------
    tuple
        text : str
            Concatenated letter sequence without spaces.

        X : numpy.ndarray
            Float array of shape (len(text), 6), containing
            one feature vector per letter.
    """

    # Define the correct six-dimensional feature vectors.
    features = {
        "b": [1, 0, 1, 0, 0, 1],
        "d": [1, 0, 1, 1, 0, 1],
        "g": [1, 0, 1, 0, 1, 1],
        "a": [0, 1, 0, 0, 1, 1],
        "i": [0, 1, 0, 1, 0, 1],
        "u": [0, 1, 0, 1, 1, 1]
    }

    # Define the consonant-to-unit mapping.
    units = {
        "b": "ba",
        "d": "dii",
        "g": "guuu"
    }

    # Randomly select consonants with equal probability.
    consonants = rng.choice(
        ["b", "d", "g"],
        size=n_consonants
    )

    # Expand and concatenate the consonant-vowel units.
    text = "".join(units[c] for c in consonants)

    # Convert every letter into its corresponding feature vector.
    X = np.array(
        [features[ch] for ch in text],
        dtype=float
    ).reshape(len(text), 6)

    return text, X

# Step 8 - error_by_position
def error_by_position(sq_err, unit_lengths):
    """
    Calculate the mean prediction error for each position within
    a sequence of consecutive units.

    The error sq_err[t] corresponds to the prediction of stream
    element t + 1. The sequence wraps around, so the final
    prediction corresponds to element 0.

    Parameters
    ----------
    sq_err : numpy.ndarray or list
        One-dimensional sequence of squared prediction errors.

    unit_lengths : list or iterable
        Lengths of the consecutive units in the stream.

    Returns
    -------
    list
        A list of Python floats containing the mean squared
        prediction error for each within-unit position.
    """

    # Convert the squared errors into a NumPy array.
    sq_err = np.asarray(sq_err, dtype=float)

    # Ensure the errors form a one-dimensional array.
    if sq_err.ndim != 1:
        raise ValueError("sq_err must be a one-dimensional array.")

    # Convert unit lengths into a list.
    unit_lengths = list(unit_lengths)

    # Handle an empty sequence.
    if not unit_lengths:
        if sq_err.size != 0:
            raise ValueError("sq_err length must equal sum(unit_lengths).")
        return []

    # Ensure all units have positive lengths.
    if any(length <= 0 for length in unit_lengths):
        raise ValueError("All unit lengths must be positive.")

    # Verify that the total unit length matches the error sequence.
    if len(sq_err) != sum(unit_lengths):
        raise ValueError("sq_err length must equal sum(unit_lengths).")

    # Record the within-unit position of every stream element.
    positions = np.concatenate([
        np.arange(length) for length in unit_lengths
    ])

    # Each error belongs to the next stream element.
    # Roll the positions to account for the one-step prediction
    # and the wrap-around from the final element to the first.
    target_positions = np.roll(positions, -1)

    # Calculate the mean squared error for each unit position.
    max_length = max(unit_lengths)
    position_errors = []

    for p in range(max_length):

        # Select errors whose predicted targets occupy position p.
        errors = sq_err[target_positions == p]

        # Calculate the average error for the current position.
        position_errors.append(float(np.mean(errors)))

    return position_errors

# Step 9 - encode_letters
def encode_letters(text):
    """
    Encode lowercase English letters as five-bit binary vectors.

    Each letter is represented by its alphabetical position:
        a = 1, b = 2, ..., z = 26.

    The binary representation uses five bits, ordered from
    most significant bit to least significant bit.

    Parameters
    ----------
    text : str
        String containing lowercase English letters (a-z).

    Returns
    -------
    numpy.ndarray
        Float array of shape (len(text), 5), containing
        one five-bit binary vector per letter.
    """

    # Convert each letter into its alphabetical position (1 to 26).
    values = np.array(
        [ord(ch) - ord('a') + 1 for ch in text],
        dtype=int
    )

    # Define bit positions from most significant to least significant.
    bit_positions = np.arange(4, -1, -1)

    # Extract the five binary bits for each letter.
    encoded = (values[:, np.newaxis] >> bit_positions) & 1

    # Return the encoded representation as a float array.
    return encoded.astype(float)

# Step 10 - word_start_guesses
def word_start_guesses(sq_err):
    """
    Identify potential word beginnings using prediction errors.

    The error sq_err[t] corresponds to the prediction of letter
    t + 1. The sequence wraps around, meaning sq_err[-1]
    represents the prediction error for letter 0.

    A letter is considered a possible word beginning when its
    prediction error is strictly greater than the mean error.

    Parameters
    ----------
    sq_err : numpy.ndarray or list
        One-dimensional sequence of squared prediction errors.

    Returns
    -------
    numpy.ndarray
        Sorted one-dimensional integer array containing the
        positions of the guessed word beginnings.
    """

    # Convert the prediction errors into a NumPy array.
    sq_err = np.asarray(sq_err, dtype=float)

    # Handle an empty prediction-error sequence.
    if sq_err.size == 0:
        return np.array([], dtype=int)

    # Calculate the mean prediction error across the entire stream.
    mean_error = np.mean(sq_err)

    # Shift the errors so that position k contains the error
    # associated with predicting letter k.
    # This automatically handles wrap-around for letter 0.
    letter_errors = np.roll(sq_err, 1)

    # Identify letter positions whose prediction error
    # is strictly greater than the overall mean error.
    guesses = np.flatnonzero(letter_errors > mean_error)

    return guesses.astype(int)

# Step 11 - make_sentences
def make_sentences(n, rng):
    """
    Generate random sentences using predefined word categories
    and sentence templates.

    For each sentence:
        1. Select a template uniformly at random from TEMPLATES.
        2. Fill each template slot with a uniformly selected word
           from its corresponding category in CATEGORIES.

    All random selections use the supplied random generator.

    Parameters
    ----------
    n : int
        Number of sentences to generate.

    rng : numpy.random.Generator
        Random number generator used for template and word selection.

    Returns
    -------
    list
        A list containing n sentences. Each sentence is a list
        of 2 or 3 word strings.
    """

    sentences = []

    # Generate the requested number of sentences.
    for _ in range(n):

        # Select a template uniformly at random.
        # Using an integer index supports templates of different lengths.
        template_index = rng.integers(len(TEMPLATES))
        template = TEMPLATES[template_index]

        # Fill each template slot with a random word
        # from its corresponding grammatical category.
        sentence = [
            str(rng.choice(CATEGORIES[slot]))
            for slot in template
        ]

        # Store the completed sentence.
        sentences.append(sentence)

    return sentences

# Step 12 - mean_hidden_by_word
def mean_hidden_by_word(H, word_ids, n_words):
    """
    Calculate the mean hidden-state representation for each word.

    For each word index w, average all hidden states H[t] for
    which word_ids[t] equals w.

    Words that never occur in the sequence receive a zero vector.

    Parameters
    ----------
    H : numpy.ndarray
        Hidden-state matrix of shape (n, n_hidden), where each
        row represents the hidden state at one time step.

    word_ids : numpy.ndarray or list
        Sequence of length n containing the vocabulary index
        of the word presented at each time step.

    n_words : int
        Total number of words in the vocabulary.

    Returns
    -------
    numpy.ndarray
        Float array of shape (n_words, n_hidden), where each
        row contains the mean hidden-state representation
        for the corresponding word.
    """

    # Convert inputs into NumPy arrays.
    H = np.asarray(H, dtype=float)
    word_ids = np.asarray(word_ids)

    # Determine the number of hidden units.
    n_hidden = H.shape[1]

    # Initialize the result with zeros.
    # Words that never occur will retain their zero vectors.
    mean_hidden = np.zeros((n_words, n_hidden), dtype=float)

    # Calculate the mean hidden state for each vocabulary word.
    for w in range(n_words):

        # Identify time steps where the current word was presented.
        mask = word_ids == w

        # Calculate the average hidden state if the word occurs.
        if np.any(mask):
            mean_hidden[w] = np.mean(H[mask], axis=0)

    return mean_hidden

# Step 13 - cluster_tree
def cluster_tree(vectors, linkage="complete"):
    """
    Perform agglomerative hierarchical clustering using Euclidean distance.

    Initially, every input vector forms its own cluster. At each iteration,
    the two closest clusters are merged into a new cluster with a unique ID.

    Supported linkage methods:
        complete: Maximum pairwise distance between cluster members.
        average:  Mean pairwise distance between cluster members.
        single:   Minimum pairwise distance between cluster members.

    Parameters
    ----------
    vectors : numpy.ndarray
        Input data of shape (n, d), where n is the number of observations
        and d is the number of features.

    linkage : str, optional
        Linkage criterion: "complete", "average", or "single".
        Defaults to "complete".

    Returns
    -------
    list
        A list of n - 1 tuples, each containing:
            (a, b, distance)

        a and b are the IDs of the merged clusters, with a < b.
        distance is their linkage distance as a Python float.
        Newly created cluster IDs start at n and increase sequentially.
    """

    # Convert the input vectors into a floating-point NumPy array.
    vectors = np.asarray(vectors, dtype=float)

    # Validate the input dimensions.
    if vectors.ndim != 2:
        raise ValueError("vectors must be a 2-dimensional array.")

    # Validate the linkage method.
    if linkage not in ("complete", "average", "single"):
        raise ValueError(
            "linkage must be 'complete', 'average', or 'single'."
        )

    # Determine the number of observations.
    n = vectors.shape[0]

    # No merges are required for zero or one observation.
    if n <= 1:
        return []

    # Calculate the pairwise Euclidean distance matrix.
    differences = vectors[:, np.newaxis, :] - vectors[np.newaxis, :, :]
    distances = np.linalg.norm(differences, axis=2)

    # Initially, every observation is an independent cluster.
    # Each cluster ID maps to its original member indices.
    clusters = {
        i: [i] for i in range(n)
    }

    # New cluster IDs begin after the original observation IDs.
    next_id = n

    # Store the sequence of cluster merges.
    merges = []

    # Perform exactly n - 1 merges to build the full hierarchy.
    for _ in range(n - 1):

        # Sort current cluster IDs to ensure deterministic tie-breaking.
        cluster_ids = sorted(clusters.keys())

        # Store the best merge found during this iteration.
        best_merge = None

        # Examine every possible pair of current clusters.
        for i, a in enumerate(cluster_ids):
            for b in cluster_ids[i + 1:]:

                # Extract all pairwise distances between the two clusters.
                pair_distances = distances[
                    np.ix_(clusters[a], clusters[b])
                ]

                # Calculate the distance according to the linkage method.
                if linkage == "complete":
                    distance = float(np.max(pair_distances))

                elif linkage == "average":
                    distance = float(np.mean(pair_distances))

                else:  # single linkage
                    distance = float(np.min(pair_distances))

                # Compare candidates by distance, then by cluster IDs.
                # This provides deterministic tie-breaking.
                candidate = (distance, a, b)

                if best_merge is None or candidate < best_merge:
                    best_merge = candidate

        # Retrieve the two clusters and their merge distance.
        distance, a, b = best_merge

        # Record the merge using Python integers and a Python float.
        merges.append((int(a), int(b), float(distance)))

        # Combine the members of both clusters into a new cluster.
        new_members = clusters[a] + clusters[b]

        # Remove the old clusters.
        del clusters[a]
        del clusters[b]

        # Assign the next available cluster ID to the merged cluster.
        clusters[next_id] = new_members

        # Increment the cluster ID for the next merge.
        next_id += 1

    return merges

# Step 14 - cut_tree
def cut_tree(merges, n, k):
    """
    Cut a hierarchical clustering tree into k clusters.

    Replays the first n - k merges from the clustering history.
    Each merge combines two existing clusters into a new cluster
    with ID n + j, where j is the merge index.

    Final cluster labels are assigned according to the smallest
    original point index contained in each cluster.

    Parameters
    ----------
    merges : list
        List of n - 1 merge tuples (a, b, distance), as returned
        by cluster_tree().

    n : int
        Number of original data points.

    k : int
        Desired number of clusters, where 1 <= k <= n.

    Returns
    -------
    numpy.ndarray
        One-dimensional integer array of length n.
        Each element contains the cluster label of its
        corresponding original data point, ranging from 0 to k - 1.
    """

    # Validate the number of data points and requested clusters.
    if n == 0 and k == 0:
        return np.array([], dtype=int)

    if n <= 0 or k < 1 or k > n:
        raise ValueError("k must be between 1 and n.")

    # Determine how many merges are required to obtain k clusters.
    n_merges = n - k

    # Ensure that the merge history contains enough operations.
    if len(merges) < n_merges:
        raise ValueError("Insufficient merge history.")

    # Initially, every data point belongs to its own cluster.
    # The dictionary maps cluster IDs to their original members.
    clusters = {
        i: [i] for i in range(n)
    }

    # Replay only the first n - k merges.
    for j, (a, b, _) in enumerate(merges[:n_merges]):

        # Verify that both clusters currently exist.
        if a not in clusters or b not in clusters:
            raise ValueError("Invalid merge history.")

        # Combine the original members of both clusters.
        merged_members = clusters[a] + clusters[b]

        # Remove the two merged clusters.
        del clusters[a]
        del clusters[b]

        # Assign the new cluster its sequential ID.
        new_id = n + j
        clusters[new_id] = merged_members

    # Sort the remaining clusters by their smallest original member.
    # This ensures deterministic cluster-label assignment.
    sorted_clusters = sorted(
        clusters.values(),
        key=min
    )

    # Initialize the output array with integer labels.
    labels = np.empty(n, dtype=int)

    # Assign labels from 0 to k - 1.
    for label, members in enumerate(sorted_clusters):
        labels[members] = label

    return labels

