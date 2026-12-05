# Department of AI & Data Science — Capstone Project Evaluation Rubric

## Section 1.1: Problem Statement & Novelty (Page 1)

All capstone project proposals must address a clearly defined, real-world engineering or scientific problem with identifiable target users and measurable operational impact. Proposals must explicitly compare their approach against at least one established baseline or existing industry/academic solution.

- **Novelty Threshold:** Trivial CRUD (Create, Read, Update, Delete) web applications, basic wrapper dashboards around off-the-shelf APIs without algorithmic or systems contribution, or unoriginal tutorial clones MUST be scored **below 6/10** and cannot receive an unconditional `APPROVE` verdict.
- **Target User Clarity:** Proposals must specify who benefits from the system, their workflow constraints, and why existing tools fall short.

## Section 2.1: Technical Architecture & Feasibility (Page 1)

Every proposal must include a coherent end-to-end system architecture specifying data ingestion, model or algorithmic pipeline, storage, and serving layers.

- **Dataset Specification:** Teams must name concrete datasets (public benchmarks, synthetic generation pipelines, or approved departmental corpora), including expected sample counts and licensing terms.
- **Hardware Feasibility:** Inference and training workloads must be demonstrated as feasible on approved departmental hardware (such as on-premise NVIDIA RTX 3060 12 GB VRAM workstations) within the academic semester timeline. Models requiring multi-node training or >24 GB VRAM without quantization/LoRA justification are flagged as high technical risk.

## Section 3.1: Evaluation Metrics & Validation Plan (Page 2)

Proposals MUST specify **at least two quantitative evaluation metrics** (e.g., F1-score, mAP@0.5, RMSE, BLEU/ROUGE, or p95 inference latency in milliseconds) alongside a concrete validation methodology (such as k-fold cross-validation, held-out test split, or ablation study).

- **Incomplete Evidence Trigger:** Omitting quantitative evaluation metrics, listing only vague qualitative goals (e.g., "the system should be accurate and fast"), or failing to describe how baselines will be benchmarked automatically triggers an **`Incomplete Evidence`** finding and blocks unconditional approval.
- **Reproducibility:** Teams must document random seeds, evaluation scripts, and failure-case analysis plans in their milestone deliverables.
