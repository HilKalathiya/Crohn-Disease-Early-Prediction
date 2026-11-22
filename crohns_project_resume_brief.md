# Resume Brief: AI-Based Early Prediction of Crohn's Disease (CrohnSight)

*Prepared 20 Nov 2026 for hil (Hil Kalathiya). Give this whole file to Claude (or any resume writer) and ask: "Turn this project into 3–4 resume bullets for a [ML Engineer / Data Scientist / SDE] role." Every number below is checked against the project's result files. Do not add numbers that are not in this file.*

---

## 1. Quick facts (for the resume header line)

| Field | Value |
|---|---|
| Project title | AI-Based Early Prediction of Crohn's Disease (app name: **CrohnSight**) |
| Type | B.Tech ICT Minor Project, Pandit Deendayal Energy University (PDEU) |
| Guide | Prof. Dr. Babalu Kumar Singh |
| Team | Hil Kalathiya (23BIT092) and Sahaj Saliya (23BIT128), team of 2 |
| Period | Sep 2026 – Nov 2026 (interim evaluation 9 Oct 2026; research paper draft Nov 2026) |
| Domain | Medical imaging / deep learning for gastroenterology (capsule endoscopy) |
| Status | Working web app built; research paper draft written (not yet submitted/published) |

**One-liner (use under the project title):**
> Deep-learning system that detects Crohn's disease lesions in capsule-endoscopy images, beating a published benchmark on the same dataset and model (96.4% vs 94.6% accuracy), delivered as a full-stack web app with explainable heat-maps.

**Shorter one-liner:**
> Crohn's disease lesion detection from capsule-endoscopy images with CNNs + full-stack diagnostic web app.

---

## 2. Problem (why it matters)

- Crohn's disease is a lifelong inflammatory bowel disease. Small-bowel lesions are usually found with **capsule endoscopy**, where a pill camera records thousands of frames per patient.
- Doctors must review these frames by hand, which is slow and lesions can be missed (especially subtle ones like erythema and oedema).
- Goal: an AI model that flags lesion frames automatically, grades severity, and shows *where* it is looking, so a doctor can review faster.

---

## 3. Datasets used (all public)

| Dataset | What it is | How we used it |
|---|---|---|
| **CrohnIPI** (main) | 3,484 expert-labelled capsule frames, 7 classes (normal, erythema, oedema, aphthoid ulcer, ulcer 3–10 mm, ulcer >10 mm, stenosis) | Training + 5-fold cross-validation, lesion detection and severity |
| **Kvasir-Capsule** (Norway) | Capsule-endoscopy video frames | External validation (no retraining) |
| **SEE-AI** (Japan) | Capsule-endoscopy findings | External validation |
| **LIMUC** (Turkey) | Colonoscopy images with Mayo score | Ulcerative-colitis severity grader |
| **HyperKvasir** (Norway) | GI endoscopy images | External test for the UC grader |
| **HMP2 / IBDMDB** | 66 Crohn's patients, ~870 clinic visits | Flare-risk forecasting (tabular ML) |

**Total: ~42,000 images across 6 datasets + 873 patient visits.**

Data work done: dataset search and catalogue, licence checks, a data-quality audit (we rejected a Kaggle "MIMIC-IV" dataset after finding 209,951 of 232,158 rows were exact duplicates), and a data-leakage experiment (see results).

---

## 4. What was built: two phases

### Phase 1: Interim build (Oct 2026) — full system
1. **Lesion detector:** EfficientNet-B0 CNN fine-tuned with 5-fold cross-validation, exported to ONNX for fast CPU inference.
2. **Explainability:** class-activation heat-maps showing which part of the image drove the prediction.
3. **External validation** on two other countries' datasets without retraining.
4. **Severity grading** (4 tiers) and 7-class lesion typing.
5. **Ulcerative-colitis Mayo grader** (add-on).
6. **Flare-risk forecaster** on patient visit data (Random Forest / XGBoost, SHAP-style feature contributions).
7. **Full-stack web app:** FastAPI backend + Next.js/TypeScript/Tailwind frontend. Pages: Lesion Analyzer, Study Triage (rank many frames for review), UC Grader, Flare Risk, Results. Runs on CPU with one command.

### Phase 2: Research paper (Nov 2026) — beat the published benchmark
- Base paper: **de Maissin et al., Endoscopy International Open 2021** (the paper that released CrohnIPI). Their best numbers: recurrent attention network 92.48% accuracy, plain **ResNet-34 94.58%**.
- Challenge from the guide: *same dataset, same model (ResNet-34), better result.*
- Kept identical: all 3,484 images, the official 5-fold split, the binary task (lesion vs normal), the ResNet-34 backbone.
- Our improvements (each tested separately in an ablation study):
  1. Modern fine-tuning recipe (AdamW, warm-up + cosine learning rate, mixed precision)
  2. Capsule-aware augmentation (360° rotation, colour/illumination jitter)
  3. Auxiliary lesion-type head (multi-task learning with 7-class labels)
  4. Spatial-attention pooling layer (also gives heat-maps)
  5. 8-view rotational test-time augmentation (TTA)
- Rigour: 9+ configurations, 2 random seeds, paired **McNemar tests** and **bootstrap 95% confidence intervals**.
- Trained on own laptop GPU (**NVIDIA RTX 3050, 4 GB**), about 48 s per epoch.
- Wrote a full paper draft (abstract, methods, ablation tables, threats to validity).

---

## 5. Results (verified numbers only)

### Research paper (ResNet-34 on CrohnIPI, binary lesion vs normal)

| Model | Accuracy | Sensitivity | Specificity | AUROC |
|---|---|---|---|---|
| Published recurrent attention network (2021) | 92.48% | 88.16% | 95.24% | – |
| Published ResNet-34 (2021) | 94.58% | – | – | – |
| **Ours, full model (mean of 2 seeds)** | **96.38%** | **94.45%** | **97.62%** | **0.992** |
| Ours, best single run | 96.56% | 94.85% | 97.65% | 0.992 |

Key takeaways:
- **+1.8 points accuracy** over the published ResNet-34 and **+3.9 points** over the published attention network.
- **+6.3 points sensitivity** (94.45% vs 88.16%). At the paper's own specificity, our model catches **96.9%** of lesion frames vs **88.2%**, i.e. roughly **three-quarters fewer missed lesion frames**.
- Every one of our configurations, on both seeds, beat both published numbers.
- **Test-time augmentation gave the biggest statistically significant gain** (p = 0.0095). The full model + TTA vs the plain baseline was also significant (p = 0.0017).
- Honest caveat: the architectural additions (attention, lesion head) added about +0.4 points on both seeds, but that extra gain was **not** statistically significant. They did improve AUROC and lesion sensitivity.
- Hard lesions improved: erythema 86.4% → 88.8%, stenosis 95.4% → 98.5% detection.

### Interim build (EfficientNet-B0)
- CrohnIPI lesion vs normal: **AUROC 0.985** (95% CI 0.981–0.989).
- **94.3% accuracy** with a threshold tuned on other folds (sensitivity 90.9%, specificity 96.5%); at the default threshold, **97.0% sensitivity** (accuracy 92.7%).
- 7-class lesion typing: **86.8% accuracy**. 4-tier severity: quadratic weighted kappa **0.89**.
- External validation, no retraining: Kvasir-Capsule ulcer AUROC **0.971**; SEE-AI stenosis AUROC **0.845**.
- Leakage study: random frame split gave 95.7% balanced accuracy but a proper video-level split gave 17.9%, showing why patient/video-level splits matter.
- UC grader (remission vs active): AUROC 0.943 on LIMUC, 0.746 on external HyperKvasir.
- Flare forecaster: AUROC 0.711 (matched a simple symptom-score baseline, reported honestly).

> ⚠️ **Do NOT use "96.7%"** anywhere. That figure was never confirmed in our results. Use 96.4% (mean) or 96.56% (best run).
> ⚠️ Say "paper draft" or "manuscript in preparation", not "published", until it is accepted.
> ⚠️ The interim model is **EfficientNet-B0** (not B2).

---

## 6. Tech stack

| Area | Tools |
|---|---|
| Language | Python, TypeScript |
| Deep learning | PyTorch, torchvision, timm, ONNX / ONNX Runtime, mixed-precision (AMP) training, CUDA GPU |
| Models | ResNet-34, EfficientNet-B0, attention pooling, multi-task heads, Random Forest, XGBoost |
| ML / stats | scikit-learn, NumPy, pandas, SciPy; k-fold CV, bootstrap CIs, McNemar test, AUROC/sensitivity/specificity, Cohen's kappa |
| Explainability | Class-activation maps (CAM), attention heat-maps, feature contributions |
| Backend | FastAPI (REST API) |
| Frontend | Next.js, React, TypeScript, Tailwind CSS |
| Data / DevOps | Hugging Face Datasets (private data hosting), Docker (Docker Hub image), Git |
| Hardware | NVIDIA RTX 3050 laptop GPU |

---

## 7. Skills to list on the resume

**Technical skills (pick 6–10 that match the job):**
- Deep Learning, Computer Vision, Medical Image Analysis
- Convolutional Neural Networks (ResNet, EfficientNet), Transfer Learning, Fine-tuning
- Data Augmentation, Test-Time Augmentation, Multi-task Learning, Attention Mechanisms
- PyTorch, timm, scikit-learn, XGBoost, ONNX
- Model Evaluation and Statistical Testing (cross-validation, bootstrap CI, McNemar, AUROC)
- Explainable AI (heat-maps / CAM)
- Ablation Studies and Reproducible Experiments
- Data Cleaning, Data-quality Auditing, Data-leakage Prevention
- Full-stack Development: FastAPI, Next.js, React, TypeScript, Tailwind CSS
- Model Deployment (ONNX CPU inference, Docker)
- Research Paper Writing, Literature Review

**Soft skills (show them through the bullets, don't just list them):**
- Research mindset: reproduced a published paper's protocol and beat it fairly
- Scientific honesty: reported non-significant results and limitations instead of hiding them
- Problem-solving under constraints: pivoted to open datasets when restricted hospital data (MIMIC-IV) was delayed
- Teamwork: two-person team, worked with a faculty guide
- Communication: built evaluation presentation, interim report, and paper draft
- Time management: delivered a working system for a fixed evaluation date

---

## 8. Ready-to-use resume bullets

### Version A — ML / Data Science role (recommended, 4 bullets)
**AI-Based Early Prediction of Crohn's Disease** | PyTorch, ResNet-34, EfficientNet, FastAPI, Next.js | *Sep–Nov 2026*
- Built a deep-learning pipeline to detect Crohn's disease lesions in capsule-endoscopy images, achieving **96.4% accuracy and 0.992 AUROC** on the CrohnIPI benchmark (3,484 images, 5-fold CV).
- Outperformed the published ResNet-34 baseline on the same data and model (**96.4% vs 94.6%**) and raised lesion sensitivity from **88.2% to 94.5%** using capsule-aware augmentation, attention pooling, multi-task learning and test-time augmentation.
- Validated gains with ablation studies, McNemar tests and bootstrap confidence intervals across 2 seeds; drafted a research paper on the findings.
- Developed a full-stack diagnostic web app (FastAPI + Next.js) with ONNX inference, explainable heat-maps, severity grading and study triage across **6 public datasets (~42K images)**.

### Version B — Software / Full-stack role (3 bullets)
- Developed **CrohnSight**, a medical-imaging web app (FastAPI, Next.js, TypeScript, Tailwind) that analyses capsule-endoscopy images and ranks frames for doctor review.
- Integrated deep-learning models via **ONNX Runtime** for fast CPU-only inference with visual heat-map explanations; packaged the app with Docker.
- Trained and evaluated CNN models in PyTorch reaching **0.985–0.992 AUROC** for lesion detection.

### Version C — Research-focused (3 bullets)
- Reproduced and improved on de Maissin et al. (2021) for Crohn's lesion detection: same CrohnIPI dataset and ResNet-34 backbone, **+1.8 pts accuracy (96.4%)** and **+6.3 pts sensitivity**.
- Designed a 9-configuration ablation with 2 seeds, paired McNemar tests and bootstrap CIs; showed rotational test-time augmentation gives the largest significant gain (p < 0.01).
- Ran external validation on two international datasets (Kvasir-Capsule ulcer AUROC 0.971) and a leakage study showing frame-level splits overstate accuracy (95.7% vs 17.9%).

### Version D — Very short (1–2 lines, when space is tight)
- Built a CNN-based Crohn's disease lesion detector (PyTorch, ResNet-34) reaching **96.4% accuracy / 0.992 AUROC**, beating a published benchmark by 1.8 pts, and deployed it in a FastAPI + Next.js web app.

**Tip:** Use strong verbs (Built, Developed, Outperformed, Designed, Validated, Deployed). Keep each bullet to 1–2 lines. Put the numbers in bold only if the resume template allows.

---

## 9. Interview talking points

1. **"Explain the project in 30 seconds."**
   Capsule endoscopy produces thousands of frames per patient. We trained CNNs to flag Crohn's lesion frames, show heat-maps, and grade severity, and wrapped it in a web app. For our paper, we took the same dataset and same ResNet-34 as a 2021 paper and got 96.4% vs their 94.6%.

2. **"Where did the improvement come from?"**
   Mostly from a better training recipe and rotation test-time augmentation. A capsule camera has no "up" direction, so averaging predictions over 8 rotations/flips helps. That gain was statistically significant (p = 0.0095). The attention layer and lesion-type head helped a bit (+0.4 pts) but that part was not significant, and we said so.

3. **"How do you know it isn't luck?"**
   Same official 5-fold split as the paper, two random seeds, McNemar test on paired predictions, bootstrap 95% CIs. The lower CI of our best model (95.9%) is above both published numbers.

4. **"Why sensitivity, not just accuracy?"**
   In screening, a missed lesion is worse than a false alarm. At the paper's own specificity our model finds 96.9% of lesion frames vs 88.2%.

5. **"What are the limitations?"**
   CrohnIPI has no patient IDs, so frames from the same video can be in train and test. Our leakage experiment on Kvasir-Capsule showed this can heavily inflate results (95.7% vs 17.9%). Also single capsule type and no external test for the paper model.

6. **"What was hard?"**
   Restricted hospital data (MIMIC-IV) was delayed, so we pivoted to open datasets. Also training on a 4 GB laptop GPU, which needed mixed precision and careful batch sizes. And rejecting a popular Kaggle dataset after finding 90% duplicate rows.

7. **"What is test-time augmentation / McNemar / AUROC?"** Be ready to explain each in one sentence:
   - TTA: predict on several transformed copies of the image and average.
   - McNemar: tests whether two models make significantly different errors on the same images.
   - AUROC: how well the model ranks positives above negatives across all thresholds (1.0 = perfect).

8. **"What would you do next?"**
   Patient-level evaluation on a multi-centre dataset, masking the dark corners of capsule images (attention sometimes looks there), and the original goal of predicting Crohn's onset from hospital records once MIMIC-IV access arrives.

---

## 10. Notes for the resume writer (Claude)

- Candidate: B.Tech ICT, final year, PDEU, India.
- This is a **team project of 2**; bullets can use "Built/Developed" but avoid claiming sole authorship if asked.
- Prefer the paper results (96.4%, 0.992 AUROC, +1.8 pts vs published) as the headline; use interim results as supporting detail.
- Never use 96.7%. Never say "published paper" or "clinically validated". Say "research prototype" / "paper draft".
- Choose bullet version A, B, C or D based on the target role.
