# Finding Structure in Time: Elman's Simple Recurrent Network from Scratch in NumPy

Finding Structure in Time (Elman, 1990), rebuilt in NumPy. Build the paper's simple recurrent network: a layer of logistic hidden units that sees the current input together with a set of context units, where the context units hold an exact copy of the hidden units from the previous time step. The copy has a fixed weight of 1 and is never trained, and the network learns with plain back-propagation on each step's prediction error, so no gradient travels back through time. Its only job is to predict the next item of a stream. Then repeat the paper's four experiments at a size that runs in about a minute on a CPU. In a stream of XOR triples the error falls on every third bit, the only one that can be predicted. In letters made of consonant-vowel units the error is high on each consonant and near zero on the vowels that follow it. In a stream of letters with no spaces the error peaks where words start, and those peaks mark word boundaries. In a stream of two- and three-word sentences, the hidden states averaged per word and grouped by hierarchical clustering separate nouns from verbs, and a new word used in place of man lands next to the other human nouns without any retraining.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** srn_step
- [x] **2.** srn_grads
- [x] **3.** run_srn
- [x] **4.** train_srn
- [x] **5.** xor_sequence
- [x] **6.** error_by_phase
- [x] **7.** letter_sequence
- [x] **8.** error_by_position
- [x] **9.** encode_letters
- [x] **10.** word_start_guesses
- [x] **11.** make_sentences
- [x] **12.** mean_hidden_by_word
- [x] **13.** cluster_tree
- [x] **14.** cut_tree

---

Built on Deep-ML.
