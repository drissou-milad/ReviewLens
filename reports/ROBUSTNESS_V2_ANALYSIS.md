# ReviewLens — Robustness V2 Analysis



## 1. Objective



This report analyzes the behavior of the calibrated ReviewLens sentiment classifier on a manually constructed robustness benchmark (V2).



The benchmark was designed to examine linguistic challenges that may affect sentiment classification, including negation, short reviews, mixed opinions, sarcasm, and complex expressions.



The purpose is diagnostic: to identify model strengths and weaknesses on selected examples, not to estimate performance on real-world customer reviews.



## 2. Benchmark overview



The V2 benchmark contains 60 manually constructed examples distributed across six categories:



| Category | Total examples |

|---|---:|

| Negation | 10 |

| Short | 10 |

| Mixed | 10 |

| Sarcasm | 10 |

| Complex | 10 |

| Ambiguous | 10 |

| **Total** | **60** |



Of the 60 examples:

- 42 have binary sentiment labels.

- 18 are marked as ambiguous and excluded from standard accuracy and F1 calculations.

- The benchmark was not used to train or tune the model.



The labels represent overall sentiment:

- `0`: Negative

- `1`: Positive

- Empty: No sufficiently reliable binary sentiment label



## 3. Overall results



The calibrated classifier was evaluated on the 42 labeled examples.



| Metric | Result |

|---|---:|

| Accuracy | 0.8095 |

| Precision | 0.6316 |

| Recall | 0.9231 |

| F1-score | 0.7500 |



The classifier correctly classified 34 of the 42 labeled examples and misclassified 8.



These results describe performance on this specific handcrafted benchmark only. They should not be interpreted as estimates of generalization performance on real customer reviews.



## 4. Category-level results



| Category | Labeled examples | Accuracy | F1-score |

|---|---:|---:|---:|

| Short | 10 | 1.0000 | 1.0000 |

| Mixed | 7 | 1.0000 | 1.0000 |

| Negation | 6 | 1.0000 | 1.0000 |

| Complex | 9 | 0.7778 | 0.6667 |

| Sarcasm | 10 | 0.4000 | 0.2500 |

| Ambiguous | 0 | N/A | N/A |



### Interpretation



**Short reviews**



All ten labeled short examples were classified correctly. This is an encouraging result for the selected examples, but the sample is too small to establish reliable performance on short reviews in general.



**Mixed opinions**



All seven labeled examples were classified correctly. Three additional examples were left unlabeled because their overall sentiment was not sufficiently clear.



**Negation**



All six labeled examples were classified correctly. Four other examples were marked ambiguous, reflecting the difficulty of assigning a reliable overall polarity to certain indirect negations.



**Complex expressions**



The classifier achieved an accuracy of 0.7778 and an F1-score of 0.6667 on nine labeled examples. The two observed misclassifications indicate difficulty with expressions in which local positive and negative terms interact with the overall meaning.



**Sarcasm**



This was the weakest category, with an accuracy of 0.4000 and an F1-score of 0.2500. Six misclassifications were observed in the sarcasm error analysis.



The sarcasm category contains nine intended sarcasm examples and one literal positive control (SAR010). The reported category metrics include all ten labeled examples and should therefore not be interpreted as a pure measure of performance on genuine sarcasm. The nine intended sarcasm examples have not been independently validated.



**Ambiguous examples**



The ten examples in this category have no binary reference labels. Therefore, accuracy and F1-score cannot be calculated for them.



## 5. Analysis of ambiguous examples



The benchmark contains 18 unlabeled examples across the categories.



The classifier's predictions were:



| Prediction | Number of examples |

|---|---:|

| Negative | 17 |

| Positive | 1 |

| **Total** | **18** |



The mean maximum-class probability was approximately 0.9310.



This indicates that the classifier often produced high-confidence predictions even when the examples had deliberately been left without reliable binary labels.



However, this result does not establish that all 18 predictions are incorrect or that the model is miscalibrated on these examples. Without reliable reference labels, predictive correctness cannot be determined.



It does highlight a potential limitation: high model confidence does not necessarily imply that an expression has an objectively clear sentiment.



## 6. Error analysis



Eight labeled examples were misclassified:

- Six from the sarcasm category.

- Two from the complex-expression category.



The detailed feature-contribution analysis is documented separately in `ROBUSTNESS_ERROR_EXPLANATION.md`.



The analysis examines the contribution of TF-IDF features to the underlying Linear SVM decision score.



It illustrates how lexical features such as positive words or phrases can dominate contextual meaning in some examples.



These contributions explain aspects of the SVM decision score; they are not direct explanations of the calibrated probabilities.



The observed errors suggest that the current TF-IDF and Linear SVM approach has limitations when interpreting irony, sarcasm, and contextual polarity.



## 7. Limitations



The robustness benchmark has important limitations:



1. **Small sample size:** It contains only 60 manually constructed examples.

2. **Non-representative data:** The examples are not a random sample of real customer reviews.

3. **Single annotator:** The labels do not establish inter-annotator agreement.

4. **Unequal labeled counts:** Some categories contain fewer than ten labeled examples.

5. **Subjective interpretation:** Sarcasm and complex expressions can involve subjective judgments.

6. **Diagnostic purpose:** The benchmark was not designed to provide a statistically reliable estimate of real-world performance.

7. **No training or tuning:** The benchmark was reserved for diagnostic evaluation and was not used to train or tune the classifier.



Perfect scores in some categories must therefore be interpreted cautiously. They describe only the selected examples.



## 8. Future improvements



Potential future work includes:



- Evaluating contextual language models to improve the interpretation of sarcasm and complex expressions.

- Investigating selective prediction and abstention mechanisms for uncertain or ambiguous reviews.

- Expanding the robustness benchmark with independently annotated examples.

- Measuring inter-annotator agreement before drawing stronger conclusions about subjective categories.

- Evaluating improvements on a separate, independently collected test set.



Any future model comparison should use a clearly defined evaluation protocol and avoid tuning on the final test data.



## 9. Conclusion



The V2 robustness benchmark provides a diagnostic view of ReviewLens behavior across selected linguistic challenges.



The classifier performed well on the selected short, mixed, and negation examples, while sarcasm and complex expressions revealed notable weaknesses.



The ambiguous examples also illustrate that high predictive confidence does not guarantee that a review has a clear binary sentiment.



These findings identify concrete directions for improvement, but the benchmark's size and manual construction prevent broad generalization. Further evaluation on larger, independently annotated datasets is necessary.
