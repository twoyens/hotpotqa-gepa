# HotpotQA FullWiki with GEPA

A multi-hop question answering experiment using BM25 retrieval, Qwen3-8B served by vLLM, and GEPA-style reflective prompt optimization. The [notebook](hotpotqa_gepa.ipynb) contains the retrieval pipeline, prompt search, evaluation, and resumable run logic.

## Recorded result

| Run on the same 300 held-back questions | Exact Match | Correct |
| --- | ---: | ---: |
| Original instructions | 37.67% | 113 |
| Validation-selected instructions | **57.00%** | **171** |

The recorded single-seed run improved Exact Match by **19.33 percentage points**. The 150/300/300 train, validation, and evaluation subsets come from **HotpotQA FullWiki's training split**. Candidate 15 was selected on validation at 58.33% EM and frozen before the paired evaluation. Scores are from the recorded Kaggle experiment on this internal split.

## Pipeline

1. Retrieve seven candidates for the first hop from the 2017 Wikipedia abstracts BM25 index.
2. Summarize first-hop evidence, generate the second-hop query, and summarize the retrieved second-hop evidence.
3. Generate an answer with the two evidence summaries.
4. Use feedback to propose instruction edits, compare candidates on validation, and checkpoint search progress and cached inference.

## Reproduce the experiment

1. Import `hotpotqa_gepa.ipynb` into Kaggle and choose a **GPU T4 ×2** accelerator with internet access. The notebook provisions vLLM and DSPy in its setup cell and downloads the public model, data, and corpus from their sources.
2. Run the cells in order. The recorded implementation uses vLLM 0.34.0, DSPy 3.4.1, and Qwen3-8B in FP16 with tensor parallelism of two. The model defaults to revision `b968826d9c46dd6066d109eabc6255188de91218`. On a different host, use a compatible Linux CUDA setup with two GPUs and make space for model weights, the BM25 index, and caches.
3. Preserve the Kaggle output directory between sessions for resumable runs. On Linux outside Kaggle, the notebook uses `artifacts/` for generated files and `inputs/` for optional restored artifacts.

The recorded run took approximately nine hours through baseline evaluation. The published notebook was checked for valid structure and Python syntax. The table reports the saved experiment.

The recorded environment also used PyTorch 2.14.0, Transformers 5.20.2, Tokenizers 0.23.3, Datasets 4.8.5, bm25s 0.2.14, and Hugging Face Hub 1.33.0. Subsequent sessions reuse an environment lock written by the setup cell.

## References

- [HotpotQA dataset and processed Wikipedia corpus](https://hotpotqa.github.io/)
- [GEPA paper](https://arxiv.org/abs/2507.19457) and [GEPA reproduction artifact](https://github.com/gepa-ai/gepa-artifact)
- [Qwen3-8B model card](https://huggingface.co/Qwen/Qwen3-8B)
- [Third-party notices](THIRD_PARTY_NOTICES.md)
