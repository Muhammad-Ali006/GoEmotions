# GoEmotions Multi-Label Emotion Detection

NLP semester project comparing text representations for multi-label emotion detection on a preprocessed GoEmotions dataset.

- **Dataset:** 54,263 Reddit comments
- **Labels:** `anger`, `disgust`, `fear`, `joy`, `sadness`, `surprise`, `neutral`
- **Task:** multi-label classification with one independent sigmoid output per emotion
- **Primary metric:** macro-F1

A comment can have one, two, three, or more emotions. The project therefore predicts every emotion independently instead of forcing a single softmax class.

## Task

- One comment can contain multiple emotions, so the problem is genuinely multi-label.
- The dataset is imbalanced: `joy` and `neutral` are common, while `fear` and `disgust` are rare.
- Per-label thresholds are tuned on the validation split only and then applied unchanged to the test split.

## Models compared

| Model | Text representation | Classifier / training | Pretrained resource |
|---|---|---|---|
| TF-IDF | Word and bigram features | One-vs-rest logistic regression | None, trained from scratch |
| Word2Vec | Mean-pooled word vectors | One-vs-rest logistic regression | `word2vec-google-news-300` |
| FastText | Mean-pooled subword vectors | One-vs-rest logistic regression | `fasttext-wiki-news-subwords-300` |
| GloVe | Mean-pooled word vectors | One-vs-rest logistic regression | `glove-wiki-gigaword-100` |
| BERT | Contextual token representations | Fine-tuned `bert-base-uncased` | `bert-base-uncased` |

## Dataset

`data/goemotions_preprocessed.csv` contains 54,263 comments with official train/validation/test splits.

| Split | Comments |
|---|---:|
| Train | 43,410 |
| Validation | 5,426 |
| Test | 5,427 |

Multi-label counts:

- 49,469 comments with 1 label
- 4,682 comments with 2 labels
- 112 comments with 3 labels

Empty text handling:

- `clean_text`: 118 empty rows removed for TF-IDF and embedding models
  - Train 43,317 / Validation 5,411 / Test 5,417
- `bert_text`: 1 empty row removed for BERT
  - Train 43,409 / Validation 5,426 / Test 5,427

## Workflow

```text
CSV -> validate and split -> train model
    -> predict validation probabilities
    -> tune per-label thresholds on validation
    -> evaluate test with fixed thresholds
    -> save metrics, predictions, figures
    -> compare all models
```

## Project layout

```text
src/
  config.py        paths, labels, hyperparameters
  data.py          CSV loading, validation, text/target extraction
  evaluate.py      multi-label metrics and per-label reports
  thresholds.py    default vs tuned thresholds, top-1 fallback
  results.py       saving metrics, predictions, and thresholds
  experiment.py    shared evaluation loop
  models.py        scikit-learn multi-label wrapper
  classical.py     TF-IDF + logistic regression
  embeddings.py    Word2Vec/FastText/GloVe representation and head
  inference.py     shared new-text scoring and prediction helpers
  transformer.py   BERT fine-tuning with multi-label loss
scripts/
  run_tfidf.py
  run_embeddings.py
  run_bert.py
  compare_models.py
  viva_demo.py
notebooks/
  kaggle_runner.ipynb
  kaggle_embedding_rerun.ipynb
tests/
  test_core.py
  test_embedding_artifacts.py
```

## Setup

Python 3.10 or newer is required.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

Run commands from the project root:

```powershell
python -m scripts.run_tfidf
python -m scripts.run_embeddings --embedding word2vec
python -m scripts.run_embeddings --embedding fasttext
python -m scripts.run_embeddings --embedding glove
python -m scripts.run_bert --model bert-base-uncased
python -m scripts.compare_models
```

Run every configured embedding model:

```powershell
python -m scripts.run_embeddings --embedding all
```

Pass attached vector files on Kaggle with:

```powershell
python -m scripts.run_embeddings --embedding word2vec --vectors-path /kaggle/input/<dataset>/<file>
```

Configuration defaults live in `src/config.py`. These environment variables override paths:

```text
DATA_DIR=...
OUTPUT_DIR=...
EMBEDDINGS_DIR=...
```

## Demo

```powershell
python -m scripts.viva_demo --model tfidf --text "I am so happy and grateful, but I also feel sad that it is over."
```

The demo prints all seven probabilities, which labels pass their thresholds, and the final prediction.

Example output:

```text
sadness    0.9677  YES
joy        0.8860  YES
neutral    0.0381
fear       0.0203
surprise   0.0106
disgust    0.0084
anger      0.0074
------------------------------------------------------------------------
Above 0.50: joy, sadness
Final prediction (top1 fallback): joy, sadness
```

Options:

```powershell
python -m scripts.viva_demo --model tfidf --text "I feel happy but also sad." --fallback none
python -m scripts.viva_demo --model word2vec --text "I feel happy but also sad."
python -m scripts.viva_demo --model fasttext --text "I feel happy but also sad."
python -m scripts.viva_demo --model glove --text "I feel happy but also sad."
python -m scripts.viva_demo --model bert-base-uncased --text "I feel happy but also sad."
```

For local embedding vector files:

```powershell
python -m scripts.viva_demo --model word2vec --vectors-path C:\path\to\vectors.kv --text "I feel happy but also sad."
```

The raw demo input is not cleaned automatically. TF-IDF and embedding models were trained on `clean_text`; BERT was trained on `bert_text`. Raw input still works but may produce different probabilities from preprocessed input.

The first embedding run may download the pretrained vector table through gensim. The head files are small; the vector tables are not included.

## Trained models and outputs

| Model | Status |
|---|---|
| TF-IDF | Saved locally at `outputs/checkpoints/tfidf_logreg.joblib` |
| BERT | Best checkpoint is on Kaggle; not downloaded locally |
| Word2Vec | Lightweight head at `outputs/checkpoints/word2vec_meanpool_head.joblib` |
| FastText | Lightweight head at `outputs/checkpoints/fasttext_meanpool_head.joblib` |
| GloVe | Lightweight head at `outputs/checkpoints/glove_meanpool_head.joblib` |

Embedding heads contain the scaler, classifier, label order, embedding source, and vector size. They do not contain the full pretrained vector table, which is loaded separately at inference time.

Local output folders:

- `outputs/metrics/` — local TF-IDF metrics
- `outputs/predictions/` — local TF-IDF predictions and thresholds
- `outputs/figures/` — charts
- `outputs/checkpoints/` — saved TF-IDF model and embedding heads
- `outputs/kaggle_run/metrics/` — final Kaggle metrics and per-label reports
- `outputs/kaggle_run/figures/` — final comparison figures

The full Kaggle output archive, including the BERT checkpoint, remains on Kaggle at:

https://www.kaggle.com/code/ali8035/goemotions-runner

## Results

Final test results from the completed Kaggle run:

| Model | Macro-F1 default | Macro-F1 tuned | Micro-F1 tuned | Subset accuracy tuned |
|---|---:|---:|---:|---:|
| `bert-base-uncased` | 0.6201 | **0.6355** | **0.7050** | 0.5598 |
| TF-IDF + logistic regression | 0.5343 | 0.5473 | 0.6122 | 0.3987 |
| FastText + mean-pooled logistic regression | 0.4045 | 0.4639 | 0.5714 | 0.3417 |
| Word2Vec + mean-pooled logistic regression | 0.3996 | 0.4642 | 0.5660 | 0.3452 |
| GloVe + mean-pooled logistic regression | 0.3512 | 0.3861 | 0.5083 | 0.2671 |

BERT per-label test F1 with tuned thresholds:

| Label | F1 |
|---|---:|
| `anger` | 0.5752 |
| `disgust` | 0.4571 |
| `fear` | 0.6825 |
| `joy` | 0.8306 |
| `sadness` | 0.6021 |
| `surprise` | 0.6121 |
| `neutral` | 0.6887 |

`disgust` is the hardest label because it is rare and often subtle. `joy` is the easiest because it is common and usually explicit.

See `outputs/kaggle_run/metrics/model_comparison.csv` for the complete comparison.

## Evaluation metrics

The project reports:

- Macro-F1 (primary)
- Micro-F1
- Weighted-F1
- Subset accuracy
- Hamming loss
- Macro precision and recall
- Per-label precision, recall, F1, and support

## Tests

```powershell
python -m unittest discover -s tests -v
```

The tests cover threshold decoding, top-1 fallback, no-fallback behaviour, multi-label metrics, per-label reports, empty prediction handling, and lightweight embedding head save/load.

## Running on Kaggle

1. Open `notebooks/kaggle_runner.ipynb`.
2. Enable **GPU T4 x2** and **Internet**.
3. The notebook clones `https://github.com/Muhammad-Ali006/GoEmotions.git` into `GoEmotions`.
4. It installs `requirements.txt` and runs the experiments.
5. It creates `outputs.zip` and `embedding_heads.zip` for download before the session ends.

For an embedding-only rerun, use `notebooks/kaggle_embedding_rerun.ipynb`. It runs Word2Vec, FastText, and GloVe, checks their metrics against the final Kaggle run, smoke-tests new-text inference, and creates `embedding_heads.zip`. It does not need a GPU.

If the repository is private or internet is disabled, attach the project as a Kaggle Dataset and unzip it into `/kaggle/working`.

## Notes

- BERT uses a maximum token length of 64, so long comments are truncated.
- Static embedding models use mean pooling, which loses word order.
- The best BERT checkpoint must be downloaded from Kaggle for local BERT inference.
- The embedding heads are saved locally after the embedding rerun; the pretrained vector tables are loaded separately by gensim.
- The project is a command-line workflow; it does not include a GUI.
- This project is not intended for medical, mental-health, or diagnostic use.
