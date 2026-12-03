"""
Finding Structure in Time: Elman's Simple Recurrent Network from Scratch in NumPy scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Finding Structure in Time: Elman's simple recurrent network from scratch in NumPy (Elman, 1990).

Story: one small network, trained only to predict the next item of a stream, run on the
paper's four streams. [1] XOR triples: the error dips on every third bit, the only
predictable one. [2] Consonant-vowel units: high error on the consonants, low on the vowels,
and on a consonant the network gets the Consonant feature right but not the High feature.
[3] Letters of sentences with no spaces: the error peaks at word starts. [4] Two- and
three-word sentences: the hidden states averaged per word cluster into nouns and verbs, and a
new word used in place of "man" lands among the human nouns. About a minute on a CPU.
"""
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def init_srn(n_in, n_hidden, n_out, rng, scale=0.5):
    return {
        "W_xh": rng.uniform(-scale, scale, (n_hidden, n_in)),
        "W_ch": rng.uniform(-scale, scale, (n_hidden, n_hidden)),
        "b_h": rng.uniform(-scale, scale, n_hidden),
        "W_hy": rng.uniform(-scale, scale, (n_out, n_hidden)),
        "b_y": rng.uniform(-scale, scale, n_out),
    }


STORY_SUBJECTS = [["a", "boy"], ["a", "girl"], ["the", "boy"], ["the", "girl"], ["they"],
                  ["a", "boy", "and", "girl"], ["the", "boy", "and", "girl"]]
STORY_VERBS = ["lived", "played", "swam"]


def make_story(n_sentences, rng):
    out = []
    while len(out) < n_sentences:
        s = ["many", "years", "ago"] if rng.random() < 0.5 else []
        s = s + STORY_SUBJECTS[rng.integers(len(STORY_SUBJECTS))] + [STORY_VERBS[rng.integers(len(STORY_VERBS))]]
        if rng.random() < 0.5:
            s = s + ["by", "the", "sea"]
        if rng.random() < 0.5:
            s = s + ["happily"]
        if 4 <= len(s) <= 9:
            out.append(s)
    return out


CATEGORIES = {
    "NOUN-HUM": ["man", "woman", "boy", "girl"],
    "NOUN-ANIM": ["cat", "mouse", "dog"],
    "NOUN-INANIM": ["book", "rock", "car"],
    "NOUN-AGRESS": ["dragon", "monster", "lion"],
    "NOUN-FRAG": ["glass", "plate"],
    "NOUN-FOOD": ["cookie", "bread", "sandwich"],
    "VERB-INTRAN": ["think", "sleep", "exist"],
    "VERB-TRAN": ["see", "chase", "like"],
    "VERB-AGPAT": ["move", "break"],
    "VERB-PERCEPT": ["smell", "see"],
    "VERB-DESTROY": ["break", "smash"],
    "VERB-EAT": ["eat"],
}
TEMPLATES = [
    ["NOUN-HUM", "VERB-EAT", "NOUN-FOOD"], ["NOUN-HUM", "VERB-PERCEPT", "NOUN-INANIM"],
    ["NOUN-HUM", "VERB-DESTROY", "NOUN-FRAG"], ["NOUN-HUM", "VERB-INTRAN"],
    ["NOUN-HUM", "VERB-TRAN", "NOUN-HUM"], ["NOUN-HUM", "VERB-AGPAT", "NOUN-INANIM"],
    ["NOUN-HUM", "VERB-AGPAT"], ["NOUN-ANIM", "VERB-EAT", "NOUN-FOOD"],
    ["NOUN-ANIM", "VERB-TRAN", "NOUN-ANIM"], ["NOUN-ANIM", "VERB-AGPAT", "NOUN-INANIM"],
    ["NOUN-ANIM", "VERB-AGPAT"], ["NOUN-INANIM", "VERB-AGPAT"],
    ["NOUN-AGRESS", "VERB-DESTROY", "NOUN-FRAG"], ["NOUN-AGRESS", "VERB-EAT", "NOUN-HUM"],
    ["NOUN-AGRESS", "VERB-EAT", "NOUN-ANIM"], ["NOUN-AGRESS", "VERB-EAT", "NOUN-FOOD"],
]
NOUNS = ["man", "woman", "boy", "girl", "cat", "mouse", "dog", "lion", "dragon", "monster",
         "book", "rock", "car", "glass", "plate", "cookie", "bread", "sandwich"]
VERBS = ["think", "sleep", "exist", "see", "chase", "like", "move", "break", "smell", "smash", "eat"]
VOCAB = NOUNS + VERBS


def sq_errors(Y, X):
    """Squared error of each step's prediction of the next element (the stream wraps around)."""
    return ((Y - np.roll(X, -1, axis=0)) ** 2).sum(axis=1)


def tree_lines(merges, names, node, depth=0):
    n = len(names)
    if node < n:
        return [" " * (6 + 2 * depth) + names[node]]
    a, b, d = merges[node - n]
    return ([" " * (6 + 2 * depth) + f"+ {d:.2f}"] + tree_lines(merges, names, a, depth + 1)
            + tree_lines(merges, names, b, depth + 1))


def smallest_pure_cut(merges, is_noun):
    """Smallest k for which every cluster of the k-cluster cut holds only nouns or only verbs."""
    n = len(is_noun)
    for k in range(2, n + 1):
        labels = cut_tree(merges, n, k)
        if all(len(set(is_noun[labels == c].tolist())) == 1 for c in range(k)):
            return k


def main():
    summary = []

    # ---- 1. Temporal XOR ----
    rng = np.random.default_rng(0)
    bits = xor_sequence(1000, rng).astype(float)[:, None]
    params, errors = train_srn(init_srn(1, 2, 1, rng), bits, np.roll(bits, -1, axis=0), 0.5, 100)
    print("[1] temporal XOR: 1 input, 2 hidden + 2 context, 1 output; 3000 bits, 100 passes")
    print("    mean squared error, passes 1, 21, 41, 61, 81, 100:", [round(e, 3) for e in errors[::20] + errors[-1:]])
    test = xor_sequence(1000, np.random.default_rng(1)).astype(float)[:, None]
    H, Y = run_srn(params, test)
    err = sq_errors(Y, test)
    print("    error over 12 steps of a new stream:", [round(v, 2) for v in error_by_phase(err, 12)])
    xor = error_by_phase(err, 3)
    print(f"    by target: first bit {xor[0]:.3f}, second bit {xor[1]:.3f}, XOR bit {xor[2]:.3f}   (best possible: 0.25, 0.25, 0)")
    same = np.r_[False, test[1:, 0] == test[:-1, 0]]
    for j in range(2):
        print(f"    hidden unit {j}: mean activation after a repeated bit {H[same, j].mean():.2f}, after a change {H[~same, j].mean():.2f}")
    summary.append(f"XOR: error on the random bits {xor[0]:.3f} / {xor[1]:.3f}, on the XOR bit {xor[2]:.3f}")

    # ---- 2. Letter sequences ----
    rng = np.random.default_rng(2)
    text, X = letter_sequence(1000, rng)
    params, errors = train_srn(init_srn(6, 20, 6, rng), X, np.roll(X, -1, axis=0), 0.3, 20)
    print(f"\n[2] letters: {len(text)} letters (b -> ba, d -> dii, g -> guuu), 6 in, 20 hidden + 20 context, 6 out, 20 passes")
    print("    first letters:", text[:40])
    text2, X2 = letter_sequence(500, np.random.default_rng(3))
    H, Y = run_srn(params, X2)
    err = sq_errors(Y, X2)
    lengths = [{"b": 2, "d": 3, "g": 4}[c] for c in text2 if c in "bdg"]
    by_pos = error_by_position(err, lengths)
    print("    new stream, error by position of the target: consonant {:.3f}, vowels {}".format(by_pos[0], [round(v, 3) for v in by_pos[1:]]))
    target_is_consonant = np.roll(np.array([c in "bdg" for c in text2]), -1)
    bit_err = (Y - np.roll(X2, -1, axis=0)) ** 2
    c1, c4 = bit_err[target_is_consonant, 0].mean(), bit_err[target_is_consonant, 3].mean()
    print(f"    predicting a consonant: error on bit 1 (Consonant) {c1:.3f}, on bit 4 (High) {c4:.3f}")
    summary.append(f"letters: consonant error {by_pos[0]:.3f}, vowel errors <= {max(by_pos[1:]):.3f}; Consonant bit {c1:.3f} vs High bit {c4:.3f}")

    # ---- 3. Words from letters ----
    rng = np.random.default_rng(4)
    words = [w for s in make_story(200, rng) for w in s]
    text = "".join(words)
    X = encode_letters(text)
    params, errors = train_srn(init_srn(5, 20, 5, rng), X, np.roll(X, -1, axis=0), 0.3, 10)
    H, Y = run_srn(params, X)
    err = sq_errors(Y, X)
    print(f"\n[3] words: 200 sentences, {len(words)} words, {len(text)} letters, 5 in, 20 hidden + 20 context, 5 out, 10 passes")
    by_pos = error_by_position(err, [len(w) for w in words])
    print("    error by position of the target in its word:", [round(v, 2) for v in by_pos])
    starts = set(np.cumsum([0] + [len(w) for w in words[:-1]]).tolist())
    guesses = set(word_start_guesses(err).tolist())
    hit = len(guesses & starts)
    print(f"    word starts guessed from the error: {len(guesses)} guesses, {hit} right, precision {hit / len(guesses):.2f}, recall {hit / len(starts):.2f}")
    on_letter = np.roll(err, 1)
    print("    error on each letter (| marks a real word start):")
    line = ""
    for i in range(48):
        line += ("|" if i in starts else " ") + text[i]
    print("     " + line)
    print("     " + "".join(f"{min(9, int(on_letter[i] * 5)):>2d}" for i in range(48)) + "   (error x 5, capped at 9)")
    summary.append(f"words: error at word start {by_pos[0]:.2f}, later letters <= {max(by_pos[1:]):.2f}; boundaries precision {hit / len(guesses):.2f} recall {hit / len(starts):.2f}")

    # ---- 4. Lexical classes from word order ----
    rng = np.random.default_rng(5)
    sentences = make_sentences(3000, rng)
    ids = np.array([VOCAB.index(w) for s in sentences for w in s])
    X = np.eye(31)[ids]
    params0 = init_srn(31, 150, 31, rng)
    params, errors = train_srn(params0, X, np.roll(X, -1, axis=0), 0.1, 6)
    print(f"\n[4] lexical classes: 3000 sentences, {len(ids)} words, 31 in, 150 hidden + 150 context, 31 out, 6 passes")
    print("    mean squared error per pass:", [round(e, 3) for e in errors], "(all outputs off would give 1.0)")
    is_noun = np.array([w in NOUNS for w in VOCAB])
    cuts = {}
    for name, p in (("untrained", params0), ("trained", params)):
        H, _ = run_srn(p, X)
        C = mean_hidden_by_word(H, ids, 29)
        for link in ("complete", "average"):
            cuts[name, link] = smallest_pure_cut(cluster_tree(C, link), is_noun)
        print(f"    {name:9s}: fewest clusters in which no cluster mixes nouns and verbs: "
              f"complete linkage {cuts[name, 'complete']}, average linkage {cuts[name, 'average']} (of 29 words)")
    merges = cluster_tree(C, "complete")
    top = cut_tree(merges, 29, cuts["trained", "complete"])
    for c in range(top.max() + 1):
        group = [VOCAB[i] for i in range(29) if top[i] == c]
        print(f"      {'nouns' if is_noun[top == c].all() else 'verbs'}: {' '.join(group)}")
    fine = cut_tree(merges, 29, 8)
    print("    the same tree cut into 8 clusters:")
    for c in range(8):
        print("      " + " ".join(VOCAB[i] for i in range(29) if fine[i] == c))
    print("    the tree (complete linkage):")
    print("\n".join(tree_lines(merges, VOCAB, 2 * 29 - 2)))
    dist = ((H[:, None, :] - C[None, :, :]) ** 2).sum(axis=-1)
    tokens = float((dist.argmin(axis=1) == ids).mean())
    print(f"    tokens whose nearest word average is their own word: {tokens:.3f}")
    zog_sents = make_sentences(3000, np.random.default_rng(6))
    zog_ids = np.array([29 if w == "man" else VOCAB.index(w) for s in zog_sents for w in s])
    Hz, _ = run_srn(params, np.eye(31)[zog_ids])
    Cz = mean_hidden_by_word(Hz, zog_ids, 30)
    names = VOCAB + ["zog"]
    keep = [i for i in range(30) if names[i] != "man"]
    d = np.sqrt(((Cz[keep] - Cz[29]) ** 2).sum(axis=1))
    nearest = [names[keep[i]] for i in np.argsort(d)[1:5]]
    print("    zog (a new bit, used wherever man would be, no retraining): nearest words", nearest)
    summary.append(f"classes: pure noun/verb cut at k = {cuts['trained', 'complete']} trained vs {cuts['untrained', 'complete']} untrained; "
                   f"tokens {tokens:.3f}; zog nearest {nearest[:3]}")

    print("\nSUMMARY")
    for s in summary:
        print("  " + s)


if __name__ == "__main__":
    main()

