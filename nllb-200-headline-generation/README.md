# Afaan Oromoo news headline generation with NLLB-200

Fine-tuning `facebook/nllb-200-distilled-600M` to generate headlines for Afaan Oromoo
(Afan Oromo) news articles. Class project.

## Data
- 5,138 article-headline pairs from merged Afaan Oromoo news sources (the data is not
  included in this repository; check the sources' licences before redistributing).
- Cleaning: unusual characters (dashes, curly quotes, ellipsis, invisible characters) were
  normalized because the NLLB tokenizer could not represent them (<unk> share in headlines
  dropped from 0.39% to 0%, and 0 of 4,106 headlines fail a tokenizer round trip).
- Split 80/10/10 with a fixed seed: 4,106 train / 514 validation / 514 test. Four training
  articles that nearly duplicated a test article (TF-IDF cosine > 0.8) were removed.

## Method
- Tokenizer: the NLLB tokenizer (language code `gaz_Latn`). On our text it needs 2.22 tokens
  per word; see `analysis/tokenizer_comparison.csv` for a comparison with other tokenizers.
- Input truncated to the first 512 tokens, headlines to 64. We truncate and do not chunk:
  there is one headline per article, so a chunk from the middle of an article would be paired
  with a headline it does not support. In only 4.3% of articles does the sentence that best
  matches the headline start after token 512.
- Training: learning rate 5e-5, effective batch size 16, fp16, up to 5 epochs on one Tesla T4,
  best checkpoint chosen by validation ROUGE-L. Generation: 4 beams, max 64 tokens.
- Baseline: the first sentence of the article used as the headline.

## Results (test set, 514 articles)
Model: checkpoint after epoch 2 (the epoch-4 model was lost when a Google Drive save failed;
its validation ROUGE-L was 0.4676 against 0.4675 for epoch 2, and its test ROUGE-L was 0.4567).

| | ROUGE-1 | ROUGE-2 | ROUGE-L | chrF |
|---|---|---|---|---|
| First-sentence baseline | 0.425 | 0.304 | 0.410 | 60.35 |
| Fine-tuned NLLB-200 (600M) | 0.468 | 0.336 | 0.455 | 60.55 |

The ROUGE-L gain over the baseline is 0.044 (95% paired bootstrap
interval 0.033 to 0.056).

## What the model does
The generated headlines overlap the article's first sentence at ROUGE-L 0.69, while the human reference headlines overlap it at 0.41. Average length: generated 12.7 words, reference 10.2, first sentence 17.5. The model is therefore more extractive than the human headline writers. A rough spelling check flagged 0.7% of generated words (not in the article or the training data); this is only a signal and not a quality score.

## Human evaluation
Pending. A reader of Afaan Oromoo rates 50 random test headlines for fluency and faithfulness
(1 to 5). ROUGE and chrF cannot measure whether the language is natural.

## Limitations
- One training run and one seed; the bootstrap measures only test-set sampling noise.
- The test set comes from the same sources as the training data, so scores may be lower on
  other outlets.
- ROUGE underrates correct but differently inflected Oromo words.
- Small gains over the baseline: the task is largely extractive.

## Reproducing
Run the notebook in this repository on a GPU runtime. The data, splits, checkpoints and model
are not in the repository.
