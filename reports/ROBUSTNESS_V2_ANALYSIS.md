

\# ReviewLens — Robustness Benchmark V2 Analysis



\## 1. Objective



Evaluate the behavior of the calibrated TF-IDF + Linear SVM model

on manually constructed linguistic challenge cases.



\## 2. Benchmark composition



\- Total examples: 60

\- Negative annotations: 29

\- Positive annotations: 13

\- Unlabeled / ambiguous examples: 18

\- Categories: negation, short, mixed, sarcasm, complex, ambiguous



Only 42 labeled examples were included in standard classification metrics.



\## 3. Overall results



| Metric | Result |

|---|---:|

| Accuracy | 0.8095 |

| Precision | 0.6316 |

| Recall | 0.9231 |

| F1-score | 0.7500 |



Correct predictions: 34 / 42

Incorrect predictions: 8 / 42



\## 4. Category-level results



| Category | Labeled cases | Accuracy | F1 |

|---|---:|---:|---:|

| Short | 10 | 1.0000 | 1.0000 |

| Mixed | 7 | 1.0000 | 1.0000 |

| Negation | 6 | 1.0000 | 1.0000 |

| Complex | 9 | 0.7778 | 0.6667 |

| Sarcasm | 10 | 0.4000 | 0.2500 |

| Ambiguous | 0 | N/A | N/A |



\## 5. Ambiguous case analysis



\- Total ambiguous cases: 18

\- Predicted negative: 17

\- Predicted positive: 1

\- Mean maximum predicted-class probability: 0.9310



These examples have no reliable binary ground-truth labels.

They are excluded from accuracy and F1 calculations.



High confidence on ambiguous examples does not establish

prediction correctness or reliable uncertainty estimation.



\## 6. Main observations



\- Sarcasm is the weakest evaluated category.

\- Complex linguistic expressions also reduce performance.

\- Short, mixed, and simple negation examples were classified correctly

&#x20; in this small benchmark.

\- The benchmark is manually curated and not statistically representative.



\## 7. Limitations



\- Only 60 manually constructed examples.

\- A single annotator.

\- No inter-annotator agreement measurement.

\- Category sizes are small.

\- Results are exploratory and diagnostic.

\- The benchmark was not used for training or model tuning.

\- No broad generalization claim can be made from these results.



\## 8. Conclusion



The calibrated TF-IDF + Linear SVM model provides a useful baseline

for binary sentiment classification.



The diagnostic benchmark identifies sarcasm and complex language

as important limitations.



Future work should investigate contextual language models and

selective prediction / abstention mechanisms, using independent

training and validation procedures.
