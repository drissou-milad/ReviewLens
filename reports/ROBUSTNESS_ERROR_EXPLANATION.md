

\# ReviewLens — Robustness Error Explanation



\## Objective



Analyze the eight misclassified examples from the handcrafted

Robustness V2 benchmark using the TF-IDF and calibrated Linear SVM model.



\## Main findings



\### 1. Sarcasm



Six sarcasm-category examples were misclassified.



The model frequently assigned strong positive contributions to

expressions such as:

\- "five stars"

\- "amazing"

\- "love"

\- "best"

\- "perfect"



Negative expressions were sometimes detected but did not sufficiently

counterbalance the positive features.



SAR004 was particularly notable: "five stars" contributed +1.4020,

while "coming here" contributed -0.1490.



\### 2. Complex sentences



Two complex examples were misclassified.



\- COM001: The model struggled with contrast and comparative wording.

\- COM002: The positive feature "best" outweighed the negative contribution

&#x20; of "hardly".



\### 3. Feature contribution analysis



The analysis shows that the model can detect positive and negative

features simultaneously.



However, the final linear decision may be dominated by misleading

lexical associations.



\## Scientific limitations



\- The benchmark contains only 60 handcrafted examples.

\- The eight errors are diagnostic cases, not a representative sample

&#x20; of real-world performance.

\- Feature contributions describe the linear SVM score, not causal

&#x20; linguistic explanations.

\- Calibrated probabilities do not guarantee reliable confidence

&#x20; on sarcasm or out-of-distribution examples.

\- No benchmark examples were used for model training.



\## Conclusion



The main observed limitation is contextual interpretation.

The TF-IDF and Linear SVM approach is effective on the main Yelp

test dataset, but struggles with sarcasm, contrast, and nuanced

expressions in this diagnostic benchmark.



A contextual language model should be investigated as a separate

experimental candidate, with evaluation performed on data that was

not used for training or model selection.
