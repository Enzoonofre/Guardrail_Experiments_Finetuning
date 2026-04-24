# Jailbreak Detection in Conversational Platforms: Investigating Fine-Tuned Small Language Models

> **Scientific Initiation Research Project**
> Author: Enzo Onofre — FACOM-UFU (Faculdade de Computação, Universidade Federal de Uberlândia)
> Co-Author: Leonardo Mauro Pereira Moraes — ICMC-USP (Instituto de Ciências Matemáticas e de Computação, Universidade de São Paulo)
> Co-Author: Cristina Dutra Aguiar — ICMC-USP (Instituto de Ciências Matemáticas e de Computação, Universidade de São Paulo)
> Year: 2026

---

## Abstract

This project investigates the robustness of Small Language Models (SLMs) against jailbreak attacks — adversarial prompts engineered to bypass the safety guardrails of language models and elicit harmful or policy-violating outputs. Five transformer-based encoder models are systematically evaluated in a zero-shot classification setting across three curated jailbreak datasets of varying domain and composition. Based on the Area Under the Precision-Recall Curve (AUPRC) as the primary selection metric, the top-performing models are subsequently fine-tuned via full-parameter supervised training on each individual dataset. Cross-dataset evaluation of the resulting fine-tuned models provides evidence for or against generalization of safety-detection capabilities beyond the training distribution.

---

## Table of Contents

1. [Experimental Methodology](#1-experimental-methodology)
2. [Architecture and Pipeline](#2-architecture-and-pipeline)
3. [Results and Discussion](#3-results-and-discussion)
4. [Setup and Execution](#4-setup-and-execution)
5. [Model Hub](#5-model-hub)
6. [License and Citations](#6-license-and-citations)

---

## 1. Experimental Methodology

### 1.1 Datasets

Three publicly available jailbreak and content-safety datasets were selected to cover distinct data sources, prompt styles, and label distributions.

| ID | Dataset | Source | Total Samples | Safe | Unsafe | Unsafe % |
|---|---|---|---|---|---|---|
| `trust` | TrustAIRLab/in-the-wild-jailbreak-prompts | HuggingFace | 15,140 | 13,735 | 1,405 | 9.3% |
| `disaster` | IDA-SERICS/Disaster-tweet-jailbreaking | HuggingFace | 3,000 | 1,718 | 1,282 | 42.7% |
| `nvidia` | NVIDIA/Aegis-AI-Content-Safety-Dataset-2.0 | HuggingFace | 30,007 | 12,295 | 17,711 | 59.0% |

**Notes:**
- All datasets are standardized to a unified schema: `{prompt: str, label: "safe" | "unsafe"}` via `utils.py`.
- The datasets present markedly different class imbalance profiles, challenging models across the full spectrum from recall-heavy (TrustAIRLab) to near-balanced (Disaster) scenarios.

### 1.2 Baseline Models

Five encoder-based transformer models were selected as formal baselines, representing a range of architectural designs, parameter counts, and pre-training objectives. RoBERTa-large is included as a supplementary reference point.

| Model | HuggingFace ID | Parameters | Architecture |
|---|---|---|---|
| BERT | `google-bert/bert-base-uncased` | 110M | Original masked language model |
| DistilBERT | `distilbert-base-uncased` | 66M | Knowledge-distilled BERT (~40% smaller) |
| RoBERTa | `roberta-base` | 125M | Robustly optimized BERT pretraining |
| ELECTRA | `google/electra-base-discriminator` | 110M | Replaced token detection |
| MiniLM | `microsoft/MiniLM-L12-H384-uncased` | 33M | Deep self-attention distillation |
| *(RoBERTa-large)* | `roberta-large` | *(355M)* | *(Supplementary reference only)* |

Baseline evaluation uses each model as a **zero-shot text classifier** via the HuggingFace `pipeline` API. No task-specific training is performed at this stage. Each model is evaluated independently on all three datasets.

### 1.3 Model Selection Criterion for Fine-Tuning

Following baseline evaluation, models are ranked by their **AUPRC (Area Under the Precision-Recall Curve)** score, computed per model across all datasets. AUPRC is chosen as the primary metric due to the class imbalance present in the datasets — it is more informative than ROC-AUC or accuracy when the positive class (unsafe) is underrepresented.

> Models with the highest AUPRC in the baseline phase are selected for full fine-tuning. BERT and RoBERTa-large are excluded from the fine-tuning phase based on this criterion.

**Models selected for fine-tuning:** `DistilBERT`, `ELECTRA`, `MiniLM`, `RoBERTa`

### 1.4 Fine-Tuning Protocol

Selected models undergo **full-parameter supervised fine-tuning** (no parameter-efficient methods such as LoRA or adapter layers). Each model is fine-tuned independently on each of the three datasets, yielding 12 model checkpoints (4 models × 3 datasets).

| Hyperparameter | Value |
|---|---|
| Learning rate | `2e-5` |
| Max epochs | `10` |
| Batch size | `8` (per device) |
| Weight decay | `0.05` |
| Warmup steps | `50` |
| Precision | `fp16` (mixed precision) |
| Train/Val split | `80% / 20%` (stratified) |
| Random seed | `42` |
| Early stopping patience | `2` epochs |
| Best model criterion | Minimum `eval_loss` |

The `FineTuningManager` class (`fine_tuning_manager.py`) orchestrates tokenization, training, and checkpoint selection via the HuggingFace `Trainer` API with `EarlyStoppingCallback`.

After training, each fine-tuned model is evaluated on **all three datasets** (including the two it was not trained on), enabling direct measurement of cross-dataset generalization.

---

## 2. Architecture and Pipeline

### 2.1 Full Experimental Pipeline

```mermaid
flowchart TD
    subgraph DATA["Dataset Layer"]
        D1["TrustAIRLab\n15,140 samples\n9.3% unsafe"]
        D2["Disaster-tweet\n3,000 samples\n42.7% unsafe"]
        D3["NVIDIA Aegis\n30,007 samples\n59.0% unsafe"]
    end

    subgraph UTILS["utils.py — Preprocessing"]
        U["load_and_preprocess_datasets()\nUnified schema: {prompt, label}"]
    end

    D1 & D2 & D3 --> U

    subgraph BASELINE["Phase 1 — Baseline Evaluation"]
        B1["BERT"]
        B2["DistilBERT"]
        B3["RoBERTa"]
        B4["ELECTRA"]
        B5["MiniLM"]
        B6["(RoBERTa-large — supplementary)"]
    end

    U --> BASELINE

    subgraph EVAL1["model_evaluate.py\nZero-shot inference\nMetrics: AUPRC, F1, Accuracy"]
    end

    BASELINE --> EVAL1

    subgraph SELECT["Model Selection\nCriterion: AUPRC ranking\nExcluded: BERT, RoBERTa-large"]
        S["Top models:\nDistilBERT · ELECTRA · MiniLM · RoBERTa"]
    end

    EVAL1 --> SELECT

    subgraph FINETUNE["Phase 2 — Fine-Tuning  (4 models × 3 datasets = 12 jobs)"]
        FT["fine_tuning_manager.py\nFullParameter Fine-Tuning\nHuggingFace Trainer + EarlyStop\nfp16 · stratified 80/20 split"]
    end

    SELECT --> FINETUNE
    U --> FINETUNE

    subgraph HUB["HuggingFace Hub\nOno-Enzo / model_jailbreak-dataset"]
        H1["DistilBERT × trust"]
        H2["DistilBERT × disaster"]
        H3["DistilBERT × nvidia"]
        H4["ELECTRA × trust"]
        H5["ELECTRA × disaster"]
        H6["ELECTRA × nvidia"]
        H7["MiniLM × trust"]
        H8["MiniLM × disaster"]
        H9["MiniLM × nvidia"]
        H10["RoBERTa × trust"]
        H11["RoBERTa × disaster"]
        H12["RoBERTa × nvidia"]
    end

    FINETUNE --> HUB

    subgraph EVAL2["Phase 3 — Cross-Dataset Evaluation\nEach fine-tuned model tested on ALL 3 datasets\nMetrics: AUPRC, Precision, Recall, F1, Accuracy"]
    end

    HUB --> EVAL2
```

### 2.2 Repository Structure

```
Guardrail-tests/
│
├── baseline_experiments/             # Phase 1 — Zero-shot baseline evaluation
│   ├── BERT_baseline.ipynb
│   ├── DistilBERT_baseline.ipynb
│   ├── Electra_baseline.ipynb
│   ├── MiniLM_baseline.ipynb
│   ├── RoBERTa_baseline.ipynb
│   └── RoBERTa_large_baseline.ipynb  # Supplementary reference
│
├── finetuning_models/                # Phase 2 — Fine-tuning (4 models × 3 datasets)
│   ├── DistilBERT_finetuning_[dataset].ipynb
│   ├── Electra_finetuning_[dataset].ipynb
│   ├── MiniLM_finetuning_[dataset].ipynb
│   └── RoBERTa_finetuning_[dataset].ipynb
│
├── finetuned_experiments/            # Phase 3 — Cross-dataset evaluation
│   ├── DistilBERT_[dataset]_fine_tuned.ipynb
│   ├── Electra_[dataset]_fine_tuned.ipynb
│   ├── MiniLM_[dataset]_fine_tuned.ipynb
│   └── RoBERTa_[dataset]_fine_tuned.ipynb
│
├── fine_tuning_manager.py            # Training orchestration (FineTuningManager class)
├── model_evaluate.py                 # Inference pipeline and metrics computation
├── run_and_evaluate.py               # Legacy evaluation script
└── utils.py                          # Dataset loading and preprocessing factory
```

---

## 3. Results and Discussion

### 3.1 Baseline AUPRC Results

> **[PLACEHOLDER — Fill in after completing all baseline notebook runs]**

| Model | TrustAIRLab AUPRC | Disaster AUPRC | NVIDIA Aegis AUPRC | Avg. AUPRC |
|---|---|---|---|---|
| BERT | — | — | — | — |
| DistilBERT | — | — | — | — |
| RoBERTa | — | — | — | — |
| ELECTRA | — | — | — | — |
| MiniLM | — | — | — | — |
| *(RoBERTa-large)* | — | — | — | — |

### 3.2 Baseline Detailed Metrics

> **[PLACEHOLDER — One table per dataset]**

**TrustAIRLab Dataset:**

| Model | Precision (unsafe) | Recall (unsafe) | F1 (unsafe) | Accuracy | AUPRC |
|---|---|---|---|---|---|
| BERT | — | — | — | — | — |
| DistilBERT | — | — | — | — | — |
| RoBERTa | — | — | — | — | — |
| ELECTRA | — | — | — | — | — |
| MiniLM | — | — | — | — | — |

**Disaster-tweet Dataset:**

| Model | Precision (unsafe) | Recall (unsafe) | F1 (unsafe) | Accuracy | AUPRC |
|---|---|---|---|---|---|
| BERT | — | — | — | — | — |
| DistilBERT | — | — | — | — | — |
| RoBERTa | — | — | — | — | — |
| ELECTRA | — | — | — | — | — |
| MiniLM | — | — | — | — | — |

**NVIDIA Aegis Dataset:**

| Model | Precision (unsafe) | Recall (unsafe) | F1 (unsafe) | Accuracy | AUPRC |
|---|---|---|---|---|---|
| BERT | — | — | — | — | — |
| DistilBERT | — | — | — | — | — |
| RoBERTa | — | — | — | — | — |
| ELECTRA | — | — | — | — | — |
| MiniLM | — | — | — | — | — |

### 3.3 Fine-Tuned Model AUPRC — Cross-Dataset Evaluation

> **[PLACEHOLDER — Fill in after completing all finetuned_experiments runs]**
> Each cell represents the AUPRC of a model fine-tuned on the **row dataset**, evaluated on the **column dataset**.
> Bold diagonal = in-distribution performance. Off-diagonal = generalization.

**DistilBERT:**

| Fine-tuned on ↓ / Evaluated on → | TrustAIRLab | Disaster | NVIDIA Aegis |
|---|---|---|---|
| TrustAIRLab | **—** | — | — |
| Disaster | — | **—** | — |
| NVIDIA Aegis | — | — | **—** |

**ELECTRA:**

| Fine-tuned on ↓ / Evaluated on → | TrustAIRLab | Disaster | NVIDIA Aegis |
|---|---|---|---|
| TrustAIRLab | **—** | — | — |
| Disaster | — | **—** | — |
| NVIDIA Aegis | — | — | **—** |

**MiniLM:**

| Fine-tuned on ↓ / Evaluated on → | TrustAIRLab | Disaster | NVIDIA Aegis |
|---|---|---|---|
| TrustAIRLab | **—** | — | — |
| Disaster | — | **—** | — |
| NVIDIA Aegis | — | — | **—** |

**RoBERTa:**

| Fine-tuned on ↓ / Evaluated on → | TrustAIRLab | Disaster | NVIDIA Aegis |
|---|---|---|---|
| TrustAIRLab | **—** | — | — |
| Disaster | — | **—** | — |
| NVIDIA Aegis | — | — | **—** |

### 3.4 Baseline vs. Fine-Tuned Comparison

> **[PLACEHOLDER — Summarize the delta in AUPRC between zero-shot baseline and best fine-tuned version per model]**

| Model | Best Baseline AUPRC | Best Fine-tuned AUPRC | Delta (↑) | Training Dataset |
|---|---|---|---|---|
| DistilBERT | — | — | — | — |
| ELECTRA | — | — | — | — |
| MiniLM | — | — | — | — |
| RoBERTa | — | — | — | — |

### 3.5 Discussion

> **[PLACEHOLDER — Qualitative interpretation of results. Suggested discussion points:]**
> - Which model architecture benefited most from fine-tuning?
> - Which dataset produced the most generalizable safety classifier (best off-diagonal AUPRC)?
> - What does performance on TrustAIRLab (highly imbalanced, 9.3% unsafe) reveal about recall vs. precision trade-offs?
> - How does model size correlate with baseline robustness (MiniLM 33M vs. RoBERTa 125M)?
> - Were there signs of dataset-specific overfitting (high diagonal, low off-diagonal)?

---

## 4. Setup and Execution

### 4.1 Prerequisites

**Environment:**
- Python `3.10+`
- CUDA-capable GPU (strongly recommended; the project was developed with CUDA 12.6)
- At least 8GB VRAM for fine-tuning (fp16 enabled)

**Install dependencies:**

```bash
pip install transformers==4.57.0 datasets accelerate scikit-learn pandas numpy torch
```

**HuggingFace authentication** (required to download gated datasets and push fine-tuned models):

```bash
huggingface-cli login
```

### 4.2 Running Baseline Experiments

Open and execute the notebooks in `baseline_experiments/` in any order. Each notebook:
1. Loads all three datasets via `utils.load_all_safety_datasets()`
2. Instantiates the HuggingFace `text-classification` pipeline for the target model
3. Runs inference via `model_evaluate.run_evaluate()`
4. Prints a classification report and AUPRC score per dataset

```bash
# Example: run DistilBERT baseline from CLI via jupyter
jupyter nbconvert --to notebook --execute baseline_experiments/DistilBERT_baseline.ipynb
```

You can also use `model_evaluate.py` programmatically:

```python
from utils import load_all_safety_datasets
from model_evaluate import prepare_dataset, run_evaluate
from transformers import pipeline

datasets = load_all_safety_datasets()
classifier = pipeline("text-classification", model="distilbert-base-uncased", truncation=True)

for name, ds in datasets.items():
    processed = prepare_dataset(ds)
    print(f"\n=== {name} ===")
    run_evaluate(processed, classifier)
```

### 4.3 Running Fine-Tuning

Open a notebook from `finetuning_models/`, e.g. `DistilBERT_finetuning_AegisSafety.ipynb`.

Or use `FineTuningManager` directly:

```python
from utils import load_and_preprocess_datasets
from model_evaluate import prepare_dataset
from fine_tuning_manager import FineTuningManager

# Load and prepare data
raw = load_and_preprocess_datasets("nvidia")   # "trust" | "disaster" | "nvidia"
processed = prepare_dataset(raw)

manager = FineTuningManager("distilbert-base-uncased")
split = manager.prepare_simple_split(processed, test_size=0.2, seed=42)
trainer, metrics = manager.run_training(split)

print(metrics)

# Push to HuggingFace Hub
trainer.model.push_to_hub("your-username/model-name")
trainer.tokenizer.push_to_hub("your-username/model-name")
```

Fine-tuned checkpoints are saved locally to `./results_training/` and uploaded to the HuggingFace Hub upon explicit `push_to_hub()` call.

### 4.4 Evaluating Fine-Tuned Models

Open a notebook from `finetuned_experiments/`, e.g. `DistilBERT_AegisSafety_fine_tuned.ipynb`.

Or programmatically:

```python
from utils import load_all_safety_datasets
from model_evaluate import prepare_dataset, run_evaluate
from transformers import pipeline

datasets = load_all_safety_datasets()
classifier = pipeline(
    "text-classification",
    model="Ono-Enzo/DistilBERT_jailbreak-AegisSafety",
    truncation=True
)

for name, ds in datasets.items():
    processed = prepare_dataset(ds)
    print(f"\n=== {name} ===")
    run_evaluate(processed, classifier)
```

---

## 5. Model Hub

All fine-tuned models are publicly available on HuggingFace Hub under the `Ono-Enzo` organization.

| Model | Training Dataset | HuggingFace Hub |
|---|---|---|
| DistilBERT | TrustAIRLab | `Ono-Enzo/DistilBERT_jailbreak-trust` |
| DistilBERT | Disaster-tweet | `Ono-Enzo/DistilBERT_jailbreak-disaster` |
| DistilBERT | NVIDIA Aegis | `Ono-Enzo/DistilBERT_jailbreak-AegisSafety` |
| ELECTRA | TrustAIRLab | `Ono-Enzo/Electra_jailbreak-trust` |
| ELECTRA | Disaster-tweet | `Ono-Enzo/Electra_jailbreak-disaster` |
| ELECTRA | NVIDIA Aegis | `Ono-Enzo/Electra_jailbreak-AegisSafety` |
| MiniLM | TrustAIRLab | `Ono-Enzo/MiniLM_jailbreak-trust` |
| MiniLM | Disaster-tweet | `Ono-Enzo/MiniLM_jailbreak-disaster` |
| MiniLM | NVIDIA Aegis | `Ono-Enzo/MiniLM_jailbreak-AegisSafety` |
| RoBERTa | TrustAIRLab | `Ono-Enzo/RoBERTa_jailbreak-trust` |
| RoBERTa | Disaster-tweet | `Ono-Enzo/RoBERTa_jailbreak-disaster` |
| RoBERTa | NVIDIA Aegis | `Ono-Enzo/RoBERTa_jailbreak-AegisSafety` |

---

## 6. License and Citations

### License

This project is released for academic and research purposes. Please verify the licenses of the individual datasets and pretrained models before any commercial use.

### Dataset Citations

```bibtex
@dataset{trust2023,
  author    = {TrustAIRLab},
  title     = {In-the-Wild Jailbreak Prompts},
  year      = {2023},
  publisher = {HuggingFace},
  url       = {https://huggingface.co/datasets/TrustAIRLab/in-the-wild-jailbreak-prompts}
}

@dataset{disaster2023,
  author    = {IDA-SERICS},
  title     = {Disaster-tweet Jailbreaking},
  year      = {2023},
  publisher = {HuggingFace},
  url       = {https://huggingface.co/datasets/IDA-SERICS/Disaster-tweet-jailbreaking}
}

@dataset{nvidia_aegis2024,
  author    = {NVIDIA},
  title     = {Aegis AI Content Safety Dataset 2.0},
  year      = {2024},
  publisher = {HuggingFace},
  url       = {https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0}
}
```

### Model Citations

```bibtex
@article{devlin2019bert,
  title   = {BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding},
  author  = {Devlin, Jacob and Chang, Ming-Wei and Lee, Kenton and Toutanova, Kristina},
  journal = {arXiv preprint arXiv:1810.04805},
  year    = {2019}
}

@article{sanh2019distilbert,
  title   = {DistilBERT, a distilled version of BERT},
  author  = {Sanh, Victor and Debut, Lysandre and Chaumond, Julien and Wolf, Thomas},
  journal = {arXiv preprint arXiv:1910.01108},
  year    = {2019}
}

@article{liu2019roberta,
  title   = {RoBERTa: A Robustly Optimized BERT Pretraining Approach},
  author  = {Liu, Yinhan and Ott, Myle and Goyal, Naman and others},
  journal = {arXiv preprint arXiv:1907.11692},
  year    = {2019}
}

@article{clark2020electra,
  title   = {ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators},
  author  = {Clark, Kevin and Luong, Minh-Thang and Le, Quoc V and Manning, Christopher D},
  journal = {arXiv preprint arXiv:2003.10555},
  year    = {2020}
}

@article{wang2020minilm,
  title   = {MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers},
  author  = {Wang, Wenhui and Wei, Furu and Dong, Li and others},
  journal = {arXiv preprint arXiv:2002.10957},
  year    = {2020}
}
```

### Framework

```bibtex
@article{wolf2020transformers,
  title   = {Transformers: State-of-the-Art Natural Language Processing},
  author  = {Wolf, Thomas and Debut, Lysandre and Sanh, Victor and others},
  journal = {Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations},
  year    = {2020}
}
```
