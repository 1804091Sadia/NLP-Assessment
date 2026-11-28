# Entity-Level Twitter Sentiment Analysis

Classifying how a tweet feels about a named entity (a game, brand or company) using NLTK preprocessing, TF-IDF features and four scikit-learn classifiers. Completed as the NLP assessment of the *AI and Machine Learning with Python* course at CUET IT Business Incubator (2026). The task brief is in [`NLP Assessment - Read me Document.pdf`](NLP%20Assessment%20-%20Read%20me%20Document.pdf).

## What I did

1. **Loaded the data:** 74,682 training tweets and 1,000 validation tweets, each labelled *Positive*, *Negative*, *Neutral* or *Irrelevant* for one of 32 entities.
2. **Cleaned the text:** lower-cased each tweet; removed URLs, @mentions, hashtags, digits and punctuation; tokenised with NLTK `word_tokenize`; removed English stopwords.
3. **Vectorised:** TF-IDF with the 5,000 most frequent terms.
4. **Trained four classifiers:** Linear SVM, Decision Tree, Random Forest (100 trees) and Multinomial Naive Bayes.
5. **Tuned:** grid search over the SVM regularisation parameter `C` (0.1, 1, 10) with 3-fold cross-validation.
6. **Evaluated** on the validation set with accuracy, per-class precision/recall/F1, a confusion matrix and a model-comparison chart.

## Results (validation set, 1,000 tweets)

| Model | Accuracy |
|---|---:|
| Random Forest (100 trees) | **96.4%** |
| Decision Tree | 94.8% |
| Linear SVM, default `C = 1` | 82.0% |
| Linear SVM, `C = 0.1` (best in grid search) | 77.2% |
| Multinomial Naive Bayes | trained; output not saved in the notebook |

Random Forest was selected as the best model.

## An important note about these numbers

When I checked the data, I found that **591 of the 1,000 validation tweets (59%) have exactly the same text as a tweet in the training set** (after lower-casing and removing punctuation), and every validation tweet ID also appears in the training file. The dataset contains several slightly edited copies of each original tweet, so tree models can simply memorise them. The 95–96% scores are therefore optimistic, and accuracy on truly unseen tweets is likely to be lower. A fair estimate needs the overlap removed first (see next steps).

## Next steps

- Evaluate on a split grouped by tweet ID, so all copies of a tweet stay on the same side, or remove overlapping tweets before testing.
- Merge *Irrelevant* into *Neutral* as the brief specifies (this notebook keeps all four labels).
- Read the CSV header correctly (`header=0`); it is currently loaded as one extra data row.

## How to run

1. Open the notebook in Google Colab or Jupyter.
2. Set `DATA_PATH` to the folder that contains `twitter_training.csv` and `twitter_validation.csv` (both are in this repository). The notebook mounts Google Drive by default.
3. Install the requirements if needed: `pip install pandas nltk scikit-learn matplotlib seaborn`

## Files

| File | Contents |
|---|---|
| `Sadia Islam Nova_Online_NLP Project.ipynb` | Full notebook with outputs |
| `twitter_training.csv`, `twitter_validation.csv` | Twitter entity sentiment dataset |
| `NLP Assessment - Read me Document.pdf` | Assessment brief |

## Author

**Sadia Islam Nova** · [Portfolio](https://1804091sadia.github.io) · [LinkedIn](https://www.linkedin.com/in/sadia-islam-nova)
