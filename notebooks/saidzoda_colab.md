# Saidzoda Kazakh EmbeddingGemma-300M — retrieval benchmark (Colab)

Runs `Tohirju/Saidzoda-Kazakh-EmbeddingGemma-300M` through the benchmark's own harness
on both datasets: Kazakh Wikipedia (n=300) and Akorda (n=244), plus the Akorda
RRF hybrid with BM25+stemmer. Outputs go to `results/saidzoda/`.

**Requirements:** Colab with a GPU runtime (T4 is enough), and a Hugging Face token
whose account has been granted access to the gated model repo (access form:
https://ai.saidzoda.com/access). The Saidzoda HTTP API is not used: it has no
text-embeddings endpoint.

**Setup that matters for comparability:**
- named prompts from the model's own config: `prompt_name="query"` for queries,
  `prompt_name="document"` for passages (as on the model card);
- float32 (the model is stored and was trained in fp32);
- `max_seq_len 512`, cosine similarity, same metrics and paired bootstrap as every
  other system in the benchmark.

Each block below is one Colab cell.

---

### 1. Clone the repo, install dependencies

```python
from getpass import getpass
import os

if not os.path.exists('/content/Kaz-RAG-search-benchmark'):
    # the repo is public — just press Enter
    tok = getpass('GitHub token (Enter if the repo is public): ').strip()
    url = (f'https://{tok}@github.com/Tim2190/Kaz-RAG-search-benchmark.git'
           if tok else 'https://github.com/Tim2190/Kaz-RAG-search-benchmark.git')
    !git clone -q {url} /content/Kaz-RAG-search-benchmark

%cd /content/Kaz-RAG-search-benchmark
!git fetch -q origin && git checkout -q claude/laughing-ramanujan-LsMa8 && git pull -q
# EmbeddingGemma (Gemma 3) needs recent sentence-transformers / transformers
!pip -q install -U "sentence-transformers>=5.0" "transformers>=4.56"

import torch
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE — switch the runtime to GPU')
```

### 2. Hugging Face token (from Colab secrets)

Store the token as a Colab secret named `HF_TOKEN` (🔑 panel) with *Notebook access* on.

```python
import os
from google.colab import userdata
from huggingface_hub import login

os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')   # Colab secret name
login(token=os.environ['HF_TOKEN'], add_to_git_credential=False)
```

### 3. Smoke test: access, prompts, dtype, one query/passage pair

```python
from sentence_transformers import SentenceTransformer

MODEL_ID = 'Tohirju/Saidzoda-Kazakh-EmbeddingGemma-300M'
m = SentenceTransformer(MODEL_ID, device='cuda')
print('dtype:', next(m.parameters()).dtype)
print('prompts:', m.prompts)
assert 'query' in m.prompts and 'document' in m.prompts, 'named prompts missing — stop and check the model config'

q = m.encode(['Қазақстанның астанасы қай қала?'], prompt_name='query', normalize_embeddings=True)
p = m.encode(['Астана Қазақстан Республикасының астанасы.',
              'Алматы — Қазақстанның ең ірі қаласы.'], prompt_name='document', normalize_embeddings=True)
print('dim:', q.shape[1], '| scores:', (q @ p.T).round(3))   # the first passage should score higher
del m; torch.cuda.empty_cache()
```

If this cell fails with 401/403, the HF account has not been granted access yet.

### 4. Wikipedia (n=300)

```python
!python -m src.eval.run_dense \
    --model saidzoda-kk \
    --batch-size 32 \
    --max-seq-len 512 \
    --emb-cache results/saidzoda/emb_saidzoda_kk_wiki \
    --out results/saidzoda/dense_saidzoda_kk_wiki.json \
    --runs-out results/saidzoda/runs_dense_saidzoda_kk_wiki.json
```

### 5. Akorda (n=244)

```python
!python -m src.eval.run_akorda \
    --system saidzoda-kk \
    --out results/saidzoda/dense_saidzoda_kk_akorda.json
```

### 6. Akorda hybrid: BM25+stemmer ⊕ Saidzoda (RRF k=60)

The BM25+stemmer run is already in the repo, so the stemmer service is not called.

```python
!python -m src.eval.run_akorda \
    --system hybrid-saidzoda-kk \
    --bm25-runs  results/akorda/bm25_kazakh_full.json \
    --dense-runs results/saidzoda/dense_saidzoda_kk_akorda.json \
    --dense-label saidzoda-kk \
    --out results/saidzoda/hybrid_saidzoda_kk_akorda.json
```

### 7. Summary and download

```python
import json, shutil
from google.colab import files

w = json.load(open('results/saidzoda/dense_saidzoda_kk_wiki.json'))
a = json.load(open('results/saidzoda/dense_saidzoda_kk_akorda.json'))
h = json.load(open('results/saidzoda/hybrid_saidzoda_kk_akorda.json'))
print(f"Wiki   nDCG@10: {w['overall']['ndcg@10']:.4f}")
for c, mm in w['by_category'].items(): print(f"   {c}: {mm['ndcg@10']:.4f}")
print(f"Akorda nDCG@10: {a['overall']['ndcg@10']:.4f}")
for c, mm in a['by_category'].items(): print(f"   {c}: {mm['ndcg@10']:.4f}")
print(f"Akorda hybrid nDCG@10: {h['criteria']['all_hybrid_ndcg10']:.4f}  criteria: "
      f"{h['criteria']['all_hybrid_ge_max_channel']} / {h['criteria']['low_overlap_hybrid_ge_bm25']}")

# JSON results only (the .npy embedding cache stays out)
shutil.make_archive('/content/saidzoda_results', 'zip', 'results/saidzoda')
files.download('/content/saidzoda_results.zip')
```

The archive holds four JSON files; their contents are described in
[`../results/saidzoda/README.md`](../results/saidzoda/README.md).
