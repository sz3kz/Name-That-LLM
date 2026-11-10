## The 3 Iteration Analysis:
* model2model (all)
* corp2corp
* model2model (intra-corp)

## Dataset meta
* Shape, columns, dtypes
* Missing values
* Duplicate IDs, duplicate prompt IDs
* Label counts per iteration (18 / 6 / per org) and the imbalance ratio
* Train vs. test: length and formatting comparison, vocabulary overlap, prompt_id overlap
* Adversarial validation with ROC-AUC on train vs test for understanding leaderboard 

## Feature engineering (every feature as a ratio or a count)
* Length stats (averages)
* Punctuation
* Special characters
* Emoji
* Unicode oddities
* Markdown and formatting
* Opening and closing patterns (first and last 5 words, most common per class)
* Possible Truncation?

## Text analysis
* Character n-grams
* Word n-grams
* same prompt output model2model comparison
* (?) Embeddings + topics analysis
* (?) PairWise Separability

## Findings
* Wnioski jakieś


moacierz errorów
Klasyfkiacja hierarchicna
PREZENTACJA
zgadaj się z kubusiem
odnośnie eda'y z nowych danych z kaggle'a
