\# ReviewLens Robustness Benchmark V2



\## Purpose

Evaluate the behavior of ReviewLens on selected linguistic challenges.

This benchmark is diagnostic and is not statistically representative

of real-world customer reviews.



\## Labels

\- 0: Negative overall sentiment.

\- 1: Positive overall sentiment.

\- Empty: No sufficiently reliable binary sentiment label.



\## Categories

\- negation: Negation and polarity reversal.

\- short: Very short reviews.

\- mixed: Reviews containing positive and negative aspects.

\- sarcasm: Sarcastic or ironic expressions.

\- complex: Indirect and linguistically complex expressions.

\- ambiguous: Neutral, unclear, or conflicting sentiment.



\## Annotation rules

1\. Annotate the overall sentiment, not isolated keywords.

2\. Do not infer positive sentiment from the absence of negative words.

3\. Do not infer negative sentiment from the absence of positive words.

4\. Leave the label empty when the overall polarity cannot be determined reliably.

5\. Keep contrast examples in their relevant category.

6\. Record a short justification for every annotation.



\## Evaluation limitations

\- The benchmark contains 60 manually constructed examples.

\- The examples are not a random sample of real customer reviews.

\- Results are exploratory and diagnostic.

\- Ambiguous examples are excluded from standard accuracy and F1 calculations.

\- The benchmark must not be used to train or tune the model.

\- A single annotator's labels do not establish annotation agreement.
