# AI & Data Science Lab — Compute & Resource Allocation Catalog

## Section 1.1: Reimbursement & Funding Caps (Page 1)

The department provides seed funding for approved capstone projects subject to strict financial caps and prior audit by the Budget Review Committee.

- **Maximum Departmental Grant:** The maximum reimbursable departmental grant is **INR 10,000 per team**.
- **Rejection Rule for Excess Budget:** Any proposal requesting a total budget **above INR 10,000** MUST be **rejected** (`REJECT`) unless official written proof of external industry or research-grant sponsorship covering the excess amount is attached to the submission.
- **Itemized Receipts:** All approved reimbursements require GST-compliant invoices; lump-sum miscellaneous estimates exceeding 10% of the total budget are disallowed.

## Section 2.1: Approved On-Premise Compute (Page 1)

To minimize cloud expenditure and maximize reproducibility, the AI & Data Science Lab operates an on-premise GPU cluster reserved for registered student project teams.

- **Standard Allocation:** The lab provides **free NVIDIA RTX 3060 (12 GB VRAM)** workstations at **INR 0 cost** to all eligible teams, pre-configured with CUDA, PyTorch, Docker, and local Ollama inference runtimes.
- **Scheduling Policy:** Teams may book up to 20 GPU-hours per week on the on-premise RTX 3060 nodes through the lab portal at zero charge, making local fine-tuning (e.g., QLoRA) and medium-scale vision/NLP inference completely free.

## Section 2.4: Cloud GPUs & Paid Third-Party APIs (Page 2)

Requests for commercial cloud compute or metered proprietary APIs are strictly regulated to prevent runaway billing.

- **Cloud GPUs (A100 / H100):** Provisioning cloud **A100 or H100 GPUs** (AWS, GCP, Azure, RunPod, Lambda) is **disallowed** unless explicitly pre-approved by the Lab Coordinator AND capped **under INR 3,000** total. Unapproved A100/H100 requests must be rejected or redirected to on-premise RTX 3060 workstations.
- **Paid Proprietary LLM APIs:** Expenditures on paid proprietary LLM APIs (e.g., OpenAI GPT-4o, Anthropic Claude, commercial Gemini tiers) **above INR 1,500 total** are **disallowed**. Teams exceeding INR 1,500 must switch to open-weight models hosted on lab hardware (Ollama/vLLM) or verified free-tier APIs.
