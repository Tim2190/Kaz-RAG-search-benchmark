# Saidzoda Kazakh EmbeddingGemma-300M — retrieval results

Evaluation of [`Tohirju/Saidzoda-Kazakh-EmbeddingGemma-300M`](https://huggingface.co/Tohirju/Saidzoda-Kazakh-EmbeddingGemma-300M)
(Saidzoda AI Lab; fine-tune of `google/embeddinggemma-300m`, described in
arXiv:2611.16399) on this benchmark's two test sets, with the benchmark's own harness.

**Setup:** named prompts from the model config (`query` / `document`), float32,
`max_seq_len 512`, cosine similarity; metrics and paired bootstrap (10 000 resamples)
are the same as for every other system. Reproduce with
[`../../notebooks/saidzoda_colab.md`](../../notebooks/saidzoda_colab.md).

## Files

| File | Content |
|------|---------|
| `dense_saidzoda_kk_wiki.json` | Kazakh Wikipedia (n=300): overall and per-category metrics |
| `runs_dense_saidzoda_kk_wiki.json` | Wikipedia per-query rankings (for significance tests) |
| `dense_saidzoda_kk_akorda.json` | Akorda (n=244): metrics + per-query rankings (top-100) |
| `hybrid_saidzoda_kk_akorda.json` | Akorda RRF hybrid, BM25+stemmer ⊕ this model (k=60): metrics, significance, pre-registered criteria |

## Licence note

The model is gated and distributed under the Saidzoda model licence and the Gemma
Terms of Use. This folder contains evaluation outputs only (scores and rankings over
the benchmark's own passages), not model weights or embeddings.
