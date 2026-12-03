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

## Results

```
[1] temporal XOR: 1 input, 2 hidden + 2 context, 1 output; 3000 bits, 100 passes
    mean squared error, passes 1, 21, 41, 61, 81, 100: [np.float64(0.255), np.float64(0.243), np.float64(0.241), np.float64(0.24), np.float64(0.24), np.float64(0.24)]
    error over 12 steps of a new stream: [0.26, 0.26, 0.2, 0.25, 0.25, 0.19, 0.26, 0.27, 0.19, 0.25, 0.27, 0.19]
    by target: first bit 0.257, second bit 0.264, XOR bit 0.191   (best possible: 0.25, 0.25, 0)
    hidden unit 0: mean activation after a repeated bit 0.07, after a change 0.26
    hidden unit 1: mean activation after a repeated bit 0.08, after a change 0.02

[2] letters: 3002 letters (b -> ba, d -> dii, g -> guuu), 6 in, 20 hidden + 20 context, 6 out, 20 passes
    first letters: guuubababadiiguuudiibadiidiiguuuguuuguuu
    new stream, error by position of the target: consonant 0.452, vowels [0.001, 0.003, 0.011]
    predicting a consonant: error on bit 1 (Consonant) 0.000, on bit 4 (High) 0.236

[3] words: 200 sentences, 1319 words, 4874 letters, 5 in, 20 hidden + 20 context, 5 out, 10 passes
    error by position of the target in its word: [0.67, 0.02, 0.08, 0.28, 0.03, 0.02, 0.0]
    word starts guessed from the error: 942 guesses, 765 right, precision 0.81, recall 0.58
    error on each letter (| marks a real word start):
     |t h e|b o y|a n d|g i r l|p l a y e d|h a p p i l y|a|g i r l|p l a y e d|h a p p i l y|a|g i r
      6 4 1 6 0 0 0 0 5 0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 3 4 1 2 0 2 0 0 0 0 0 1 0 0 0 0 0 0 3 4 1 2   (error x 5, capped at 9)

[4] lexical classes: 3000 sentences, 8263 words, 31 in, 150 hidden + 150 context, 31 out, 6 passes
    mean squared error per pass: [np.float64(0.944), np.float64(0.903), np.float64(0.885), np.float64(0.87), np.float64(0.858), np.float64(0.849)] (all outputs off would give 1.0)
    untrained: fewest clusters in which no cluster mixes nouns and verbs: complete linkage 27, average linkage 27 (of 29 words)
    trained  : fewest clusters in which no cluster mixes nouns and verbs: complete linkage 3, average linkage 4 (of 29 words)
      nouns: man woman boy girl cat mouse dog lion dragon monster book rock car glass plate
      nouns: cookie bread sandwich
      verbs: think sleep exist see chase like move break smell smash eat
    the same tree cut into 8 clusters:
      man woman boy girl cat mouse dog
      lion dragon monster
      book rock car
      glass plate
      cookie bread sandwich
      think sleep exist see chase like move break smell
      smash
      eat
    the tree (complete linkage):
      + 2.13
        + 0.91
          bread
          + 0.80
            cookie
            sandwich
        + 1.91
          + 1.55
            smash
            + 1.47
              eat
              + 1.12
                + 0.99
                  like
                  + 0.93
                    sleep
                    exist
                + 1.12
                  + 1.02
                    move
                    + 0.87
                      see
                      smell
                  + 1.08
                    break
                    + 0.93
                      think
                      chase
          + 1.68
            + 0.98
              dragon
              + 0.83
                lion
                monster
            + 1.42
              + 0.90
                glass
                plate
              + 1.22
                + 1.04
                  + 0.95
                    woman
                    + 0.92
                      girl
                      mouse
                  + 0.98
                    boy
                    + 0.87
                      cat
                      + 0.86
                        man
                        dog
                + 1.04
                  rock
                  + 0.89
                    book
                    car
    tokens whose nearest word average is their own word: 0.970
    zog (a new bit, used wherever man would be, no retraining): nearest words ['boy', 'girl', 'woman', 'mouse']

SUMMARY
  XOR: error on the random bits 0.257 / 0.264, on the XOR bit 0.191
  letters: consonant error 0.452, vowel errors <= 0.011; Consonant bit 0.000 vs High bit 0.236
  words: error at word start 0.67, later letters <= 0.28; boundaries precision 0.81 recall 0.58
  classes: pure noun/verb cut at k = 3 trained vs 27 untrained; tokens 0.970; zog nearest ['boy', 'girl', 'woman']
```
