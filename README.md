# EfficRAG: Target large language model feedback for efficient retrieval augmented generation

## Citation
If you use this code in your research, please cite our paper:
```bibtex
@article{GUAN2027117078,
title = {EfficRAG: Target large language model feedback for efficient retrieval augmented generation},
journal = {Applied Soft Computing},
volume = {208},
pages = {117078},
year = {2027},
issn = {1568-4946},
doi = {https://doi.org/10.1016/j.asoc.2026.117078},
url = {https://www.sciencedirect.com/science/article/pii/S1568494626025263},
author = {Wenbo Guan and Ming Zhang and Jiale Li and Jun Zhou and Xiaoqian Li and Jiayi Zhong and Meilin Wan},
}
```

Highlights:
- Feedback from the target LLM (FFL) quantifies task-specific context utility.
- Multi-granularity FFL trains a lightweight selector for context compression.
- EfficRAG achieves a favorable trade-off between performance and resource use.


## Project Structure
The public repository contains the code and metadata required to understand and reproduce the released experimental pipeline. 

| file | path | purpose |
| --- | --- | --- |
| `prepare_data.py` | `src/multigranularity_ablation/prepare_data.py` | Prepare the fixed training, validation, and test sets and check for overlap. |
| `run_ffl_mfqa150_.py` | `src/run_ffl_mfqa150_v3_promptalign.py` | Score MFQA-e passages with Llama-2, select context, generate answers, and compute F1. |
| `multigranularity_run_stage.py` | `src/multigranularity_ablation/run_stage1.py` | Generate and cache FFL supervision at chunk sizes of 64, 256, and 512 tokens. |
| `train_selector_run_stage.py` | `src/multigranularity_ablation/run_stage2.py` | Train Contriever with KL distillation under single-granularity, sequential, and joint schedules. |
| `selection_evaluationrun_stage.py` | `src/multigranularity_ablation/run_stage3.py` | Evaluate dynamic Top-K selection and context ordering using answer F1. |
| `qwen_ffl_transfer_run_grid.py` | `src/Qwen2.5-7B/ffl_transfer/run_grid.py` | Evaluate Qwen2.5-7B using context selected by Llama-2 FFL. |
| `run_efficiency.py` | `src/efficiency_pipeline/run_efficiency_v1.py` | Measure offline cost, online latency, throughput, and peak GPU memory, and estimate the break-even query count. |

## Requirements
We recommend using Python 3.10 or later.
Install the released dependencies with:

```bash
pip install -r requirements.txt
```

Use Linux, Python 3.10, CUDA-enabled PyTorch, and Hugging Face Transformers. Place the datasets under `data/` and the required model weights and tokenizers under `models/`. Pass `--root /path/to/EfficRAG` to scripts that accept it.

Prepare the datasets and run the direct FFL baseline first. Generate teacher labels in Stage 1, train the selector in Stage 2, and evaluate answers in Stage 3. The scripts validate dataset manifests and prior experiment outputs.

Training also requires `audit_teacher_temperature_v1.py` and its audit output. Qwen transfer requires `src/Qwen2.5-7B/no_context/run_full.py`, its setup and baseline outputs, and matching Llama-2 FFL predictions. Efficiency profiling uses the selected checkpoints, frozen evaluation outputs, and original training and labeling logs.

## Get Involved
If you have questions about the released code or encounter reproducibility issues, please open a GitHub issue.
More files and documentation may be added after publication.
