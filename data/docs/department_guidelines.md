# Department of AI & Data Science — Student Project Guidelines

## Section 1.2: Team Composition & Eligibility (Page 1)

Capstone projects are collaborative engineering engagements governed by strict cohort and team-size regulations.

- **Team Size Limits:** Each project team must consist of a **minimum of 2 students and a maximum of 4 students**. Solo (1-student) proposals and oversized teams (5 or more students) are ineligible and must be flagged as non-compliant (`team_size_valid = false`).
- **Batch & Enrollment Rule:** All team members must belong to the **same academic batch** and be concurrently enrolled in the capstone course. Cross-batch teams require a formal waiver from the Head of Department prior to proposal submission.

## Section 2.3: Data Privacy & Ethics Compliance (Page 1)

All student projects involving human subjects, personal data, or campus infrastructure must adhere to institutional data protection standards.

- **Prohibited Data Sources:** Scraping Personally Identifiable Information (PII) from public or private websites, capturing or analyzing **live CCTV feeds**, or accessing **private student records** (grades, attendance, health, or disciplinary logs) **without written Institutional Ethics Committee (IEC) clearance is strictly prohibited**.
- **Mandatory Anonymization:** Even with IEC clearance, raw PII must never be committed to version control or sent to external third-party cloud APIs; datasets must be anonymized on-premise prior to model training.

## Section 3.4: Plagiarism & Open-Source Attribution (Page 2)

Academic integrity and transparent software attribution are mandatory for all project proposals and final deliverables.

- **Similarity Threshold:** All submitted proposals, literature surveys, and codebases must maintain a **similarity index below 15%** on departmental plagiarism checks.
- **Open-Source Baselines:** Existing open-source repositories are permitted **only as baselines** and must be explicitly cited with license compatibility checks and **documented architectural extensions** (e.g., custom loss functions, domain-specific pipelines, or novel evaluation harnesses). Submitting an unmodified open-source repository as original work results in immediate rejection.
