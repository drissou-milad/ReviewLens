# ReviewLens — Robustness Error Explanation

## 1. Objective

This report analyzes the eight misclassified examples from the handcrafted Robustness V2 benchmark.

The analysis uses feature contributions from the TF-IDF and calibrated Linear SVM model. It aims to identify lexical patterns associated with classification errors, not to establish causal explanations of linguistic behavior.

## 2. Summary of misclassifications

Eight out of the 42 labeled benchmark examples were misclassified.

| Category | Misclassified examples | Errors |
|---|---|---:|
| Sarcasm | SAR001, SAR004, SAR006, SAR007, SAR008, SAR009 | 6 |
| Complex | COM001, COM002 | 2 |
| Other categories | None | 0 |
| **Total** | **8 examples** | **8** |

All six sarcasm-category errors were false positives (expected label 0, predicted label 1).

The two complex-category errors occurred in opposite directions:

- COM001: false negative (expected 1, predicted 0).
- COM002: false positive (expected 0, predicted 1).

These results describe this particular diagnostic benchmark and must not be interpreted as representative category-level performance.

## 3. Sarcasm-related errors

Six examples in the sarcasm category were misclassified. The category contains nine intended sarcasm examples and one literal positive control (SAR010). The results should therefore be interpreted with this distinction in mind.

The feature-contribution analysis identified positive lexical features such as:

- "five stars"
- "amazing"
- "love"
- "best"
- "perfect"

These features sometimes contributed positively to the SVM decision score, even when the overall sentence was labeled negative.

### Example: SAR004

For SAR004:

- "five stars": +1.4020
- "coming here": -0.1490
- Calibrated positive probability: 0.9989
- Expected label: 0
- Predicted label: 1

This example illustrates how a strongly positive lexical feature can dominate the linear decision score despite the intended negative meaning of the complete expression.

The high calibrated probability also illustrates that probability calibration does not guarantee correct predictions on individual sarcastic or otherwise difficult examples.

## 4. Complex sentence errors

Two examples from the complex category were misclassified.

### 4.1 COM001 — Contrast and comparative wording

Text:

"I expected much worse, but the experience turned out to be surprisingly pleasant."

Expected label: 1
Predicted label: 0
Calibrated positive probability: 0.1685

Positive contributing terms included:

| Feature | Contribution |
|---|---:|
| much worse | +0.5354 |
| surprisingly | +0.4627 |
| pleasant | +0.3759 |
| out to | +0.1674 |
| turned out | +0.1186 |

Negative contributing terms included:

| Feature | Contribution |
|---|---:|
| worse | -0.7292 |
| expected much | -0.5319 |
| i expected | -0.1880 |
| to be | -0.1504 |
| turned | -0.1210 |

The model detected positive and negative lexical signals, but the negative contributions dominated the final decision score.

This example illustrates a limitation in handling comparative wording and contrastive sentence structure.

### 4.2 COM002 — Negation and positive lexical association

Text:

"Hardly the best restaurant in town."

Expected label: 0
Predicted label: 1
Calibrated positive probability: 0.8675

Positive contributing terms included:

| Feature | Contribution |
|---|---:|
| best | +1.0581 |
| town | +0.2159 |
| the best | +0.1438 |

Negative contributing terms included:

| Feature | Contribution |
|---|---:|
| hardly | -0.6834 |
| restaurant in | -0.1305 |

The positive contribution associated with "best" outweighed the negative contribution associated with "hardly".

This illustrates a difficulty in interpreting how negation and qualifying expressions modify the meaning of nearby positive terms.

## 5. Feature contribution interpretation

The explanations are based on individual TF-IDF feature contributions to the underlying linear SVM decision score.

They show which features contributed positively or negatively to that score for each example.

Important distinctions:

- Contributions are not calibrated probabilities.
- They are not causal explanations of human language.
- They do not fully represent interactions between words or sentence-level meaning.
- A feature can contribute positively or negatively depending on the learned model weights and its TF-IDF value.

The calibrated probability is reported separately as the output of the probability-calibration procedure.

## 6. Scientific limitations

The following limitations apply:

1. The benchmark contains only 60 manually constructed examples.
2. Only 42 examples have binary reference labels; 18 ambiguous examples are excluded from standard accuracy and F1 calculations.
3. The benchmark is diagnostic and is not a statistically representative sample of real-world reviews.
4. The category-level sample sizes are small.
5. The examples were not used for model training or tuning.
6. The annotations come from a single annotator; inter-annotator agreement has not been established.
7. Feature contributions describe the linear SVM decision score and do not establish causal linguistic explanations.
8. Probability calibration on the evaluation distribution does not establish reliable confidence on sarcastic or out-of-distribution inputs.

The sarcasm category contains nine intended sarcasm examples and one literal positive control (SAR010). The reported category metrics include all ten labeled examples and should therefore not be interpreted as a pure measure of performance on genuine sarcasm. The nine intended sarcasm examples have not been independently validated.

## 7. Conclusion and future work

The observed errors suggest that the TF-IDF and Linear SVM approach has difficulty with some examples involving sarcasm, contrast, comparative wording, and negation.

The analysis also shows that the model can detect positive and negative lexical features simultaneously without consistently resolving their contextual meaning.

These findings are limited to the handcrafted diagnostic benchmark. They do not establish that the model generally fails on sarcasm or complex language.

A contextual language model could be investigated as a separate experimental candidate. Any comparison should use a clearly defined evaluation protocol and data that have not been used for training or model selection.
