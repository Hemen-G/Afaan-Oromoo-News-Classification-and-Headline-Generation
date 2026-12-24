# Afaan Oromoo News Headline Generation

## 1. Project Overview

This component of the Afaan Oromoo News Classification and Headline Generation project focuses on automatically generating headlines from Afaan Oromoo news articles.

The system uses a fine-tuned NLLB-200 Distilled 600M Transformer model with Optuna hyperparameter optimization.

## 2. Dataset and Preprocessing

The dataset contains 5,138 article–headline pairs collected from Afaan Oromoo news sources.

| Dataset | Articles |
|---|---:|
| Training | 4,106 |
| Validation | 514 |
| Testing | 514 |

Four near-duplicate training articles were removed to reduce data leakage.

### Preprocessing and Tokenization

- Text cleaning and punctuation normalization.
- Removal of invisible characters.
- Near-duplicate detection using TF-IDF similarity.
- NLLB tokenizer with language code gaz_Latn.
- Maximum input length: 512 tokens.
- Maximum headline length: 64 tokens.

## 3. Model Training and Hyperparameter Tuning

The pretrained model facebook/nllb-200-distilled-600M was fine-tuned using Hugging Face Transformers.

Optuna was used to optimize the training hyperparameters.

### Selected Hyperparameters

| Hyperparameter | Value |
|---|---:|
| Learning rate | 0.00014071 |
| Label smoothing | 0.06714 |
| Dropout | 0.07622 |
| Weight decay | 0.09395 |
| Best Optuna trial | 10 |
| Best validation ROUGE-L | 47.96% |

The final model was selected using validation performance.

## 4. Evaluation Results

The final model was evaluated on 514 held-out test articles.

### Before and After Tuning

| Metric | Before Tuning | After Tuning |
|---|---:|---:|
| ROUGE-1 | 46.80 | 47.92 |
| ROUGE-2 | 33.56 | 34.58 |
| ROUGE-L | 45.51 | 46.81 |
| chrF | 60.55 | 60.63 |

### Baseline Comparison

| Model | ROUGE-L |
|---|---:|
| First-sentence baseline | 41.21 |
| Initial fine-tuned model | 45.51 |
| Final tuned model | 46.81 |

The final tuned model achieved a 5.60-point improvement in ROUGE-L over the first-sentence baseline.

## 5. Limitations

- Generated headlines may omit important information.
- Numerical information and named entities require verification.
- Human evaluation is recommended.
- Performance may vary across different news sources.

---

Afaan Oromoo NLP Research Team
