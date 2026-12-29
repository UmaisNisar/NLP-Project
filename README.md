# Sentiment Analysis on Amazon Food Reviews

A Jupyter notebook that scores Amazon food reviews with two sentiment models, a word-list model (VADER) and a RoBERTa transformer, and compares both with the star rating the reviewer gave. University NLP course project, done in a group of three.

![Python](https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white)
![Hugging Face Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black)
![NLTK](https://img.shields.io/badge/NLTK-VADER-4B8BBE)

## What it does

Everything is in [main.ipynb](main.ipynb):

1. Loads `Reviews.csv` (568,454 rows, 10 columns) and keeps the first 500 rows.
2. Plots how many reviews there are for each star rating.
3. Scores every review with NLTK's VADER and plots the scores by star rating.
4. Scores the same reviews with a pretrained RoBERTa classifier, applying softmax to get negative, neutral and positive probabilities.
5. Draws a pair plot of the six scores, coloured by star rating.
6. Sorts for disagreements, such as 5-star reviews that a model scores as negative.
7. Tries the default Hugging Face `sentiment-analysis` pipeline on a few short sentences.

No model is trained here. Both are used as they come.

## Results in the saved outputs

- **The sample is skewed.** Roughly 340 of the 500 reviews are 5-star, read from the bar chart.
- **VADER follows the star rating on average.** Its mean compound score rises at every step, from about -0.1 for 1-star reviews to about 0.75 for 5-star reviews.
- **RoBERTa is more decisive.** In the pair plot its scores bunch near 0 and 1, while VADER rates most text as largely neutral.
- **One review, both models.** For "This oatmeal is not good. Its mushy, soft, I don't like it. Quaker Oats is the way to go.":

  | Model | Negative | Neutral | Positive |
  |---|---|---|---|
  | VADER | 0.220 | 0.780 | 0.000 |
  | RoBERTa | 0.976 | 0.021 | 0.003 |

- **Word lists miss context.** The 5-star review VADER rates most negative is a happy one: "this was sooooo deliscious but too bad i ate em too fast and gained 2 pds! my fault".
- Two of the 500 reviews (ids 83 and 187) raised a `RuntimeError` in the comparison loop and were skipped.

The comparison is visual. The notebook does not calculate accuracy, F1 or any other metric.

## Run it locally

```
pip install notebook pandas numpy matplotlib seaborn nltk scipy tqdm ipywidgets transformers torch
jupyter notebook main.ipynb
```

The dataset is not in the repo. Download the Amazon Fine Food Reviews dataset and put `Reviews.csv` next to the notebook.

**The saved notebook does not run top to bottom as it is.** It uses `example`, `tokenizer` and `model`, but the cells that defined them were not saved. Add this after the first code cell:

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

example = df["Text"].iloc[0]   # any review text
MODEL = "cardiffnlp/twitter-roberta-base-sentiment"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL)
```

The notebook does not record which RoBERTa checkpoint produced the saved outputs. The one above is a suggestion that uses the same negative, neutral, positive label order, so your numbers may differ.

## Status

Finished coursework, not maintained. The obvious next steps would be a larger, balanced sample and a real metric against the star ratings.
