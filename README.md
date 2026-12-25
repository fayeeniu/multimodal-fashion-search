# multimodal-fashion-search

Search 181,461 fashion products by text or by photo. CLIP image–text embeddings with a FAISS index, compared with BM25 and TF-IDF keyword search on the Fashion200k catalogue.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-grid-dark.png">
  <img alt="Top five results for 'flowy blue dress with ruffle sleeves'. BM25 returns ruffled sleeves in red, orange and floral prints; CLIP returns blue ruffled dresses." src="assets/results-grid-light.png" width="640">
</picture>

Top five results for "flowy blue dress with ruffle sleeves".

## Results

| Task | Keyword search | CLIP |
|---|---|---|
| Find the exact product from its description (Recall@10, 500 queries) | **0.980** TF-IDF, 0.978 BM25 | 0.082 |
| Find a same-category product from a photo (Success@10, 100 photos) | Not possible | **0.930** |
| Mean latency per query on CPU | 29 ms TF-IDF, 793 ms BM25 | 21 ms |

I expected CLIP to win. It didn't: each text query was the catalogue description itself, so exact word overlap favoured keyword search. CLIP is still the only method that can search from a photo. The recommendation is a hybrid: keyword search for known-item lookup, CLIP for image-led and semantic search.

Two hybrids were tested. BM25 re-ranking of CLIP's top 50 raised Recall@10 from 0.082 to 0.134. WordNet query expansion lowered it to 0.064, because general synonyms added noise to fashion queries. All numbers are in [`results/metrics.json`](results/metrics.json).

## Run locally

Use Python 3.11. A Hugging Face token is optional.

```bash
pip install -r requirements.txt
cp .env.example .env
python scripts/download_data.py
jupyter notebook notebooks/multimodal_fashion_search.ipynb
```

The first run encodes the full catalogue and takes 25–40 minutes on a CPU. Later runs reuse the cached FAISS index and finish in about 30 seconds.

## Project structure

- `notebooks/multimodal_fashion_search.ipynb`: the final run, with outputs, for all five methods.
- `src/`: data validation, embeddings, search and evaluation modules.
- `scripts/`: dataset download and an Optuna hyperparameter search.
- `config.yaml`: every parameter and path.

## Next steps

The vocabulary-gap claim needs its own test: 50–100 paraphrased, user-style queries with human relevance labels. A fashion-specific synonym list and a vision-language re-ranker are the next improvements to try.

## About

Individual project for the Deep Learning module, MSc Applied AI, University of Warwick, 2026. Marked at Distinction (74). Fashion200k (Han et al., 2017) is not redistributed here; product images in the figure come from it. MIT licence.
