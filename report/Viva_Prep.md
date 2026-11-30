# Resumatch — Final Evaluation / Viva Prep

**Read this before the TA viva.** It is written so you can answer out loud: what you built, why you chose it, what the numbers mean, and what you would say if challenged.

| Links | |
|---|---|
| Repo | https://github.com/Suf-7/Resumatch |
| Weights | https://huggingface.co/Suf7/resumatch-models |
| App | `make app` → http://localhost:8501 |
| Reports | `report/Resumatch_Deliverable{1,2,3}.pdf` |

**Team:** Muhammad Sufyan (24L-2601), Muaaz Fahad (24L-2563), Hanan Ishaque (24L-2537) — BSDS-5B, Track A.

---

## 0. One-minute pitch (memorize this)

> Resumatch is a resume–job matching app for the Pakistani market. A candidate uploads a CV and gets the **top 3 Rozee.pk jobs** with an apply link, a learned MatchNet score, a rule-based ATS score, and the skills they are missing. Recruiters paste a JD and several CVs and get a ranked shortlist.
>
> We use a **two-stage** design: a fine-tuned MiniLM **bi-encoder** shortlists 20 postings by cosine similarity (fast, embeddings can be precomputed), then **MatchNet** (a small PyTorch MLP) re-ranks using embedding interactions plus ten interpretable features.
>
> On our occupation-level test pairs MatchNet reaches **AUC 0.86**; on external human fit labels **AUC 0.77**, beating ATS rules, TF-IDF, pretrained MiniLM, and gradient boosting. Hard negatives (related occupations) are still the main failure. A bias check shows at most **1.7%** of decisions flip when gender, origin, or university is swapped.

---

## 1. Problem and product (Phase 1)

### What problem?

Hiring is two-sided matching. Candidates send generic CVs; recruiters get more applications than they can read. Keyword ATS tools reward stuffing and miss people who phrase skills differently. Our data showed a vocabulary gap: many skills requested in jobs never appear in any resume.

### What did we ship?

| Mode | Input | Output |
|---|---|---|
| **Candidate** | Resume (PDF/TXT/DOCX) | Top-3 open (or demo) Rozee.pk postings: apply URL, MatchNet %, ATS 0–100, matched/missing skills |
| **Recruiter** | Job description + several resumes | Ranked shortlist with the same scores |

### Why Track A (app), not pure research?

The course track is Application Development. The product requirement drove the architecture: ranking thousands of jobs must be fast → bi-encoder retrieval; explaining skills to the user → explicit ATS features in MatchNet.

### Likely TA questions

**Q: Why not just ChatGPT / an LLM API for matching?**  
A: LLMs are expensive and non-deterministic for bulk ranking, hard to evaluate with AUC/F1, and the brief wants *our* trained models. We use LLMs only optionally for labelling/synthetic data. Inference is local PyTorch.

**Q: Why Rozee.pk?**  
A: Pakistani market, apply URLs and closing dates exist so we can show jobs the user can still apply to. LinkedIn Kaggle data is for *training* only (postings already closed).

**Q: What is an ATS score?**  
A: Rule-based 0–100 weighted mean: skills 0.50, experience 0.20, title 0.15, structure 0.15. Components the job does not specify are skipped and weights rescaled. It is a baseline *and* a feature inside MatchNet, and it powers the skill-gap UI.

---

## 2. Data (Phase 2) — know the counts

| Asset | Number | Role |
|---|---|---|
| Cleaned resumes | **2,632** | Train/eval + app input |
| Cleaned jobs | **28,088** (27,740 LinkedIn + 348 Rozee.pk) | LinkedIn = train; Rozee = live pool |
| Weak pairs | **15,755** (≈50% pos, hard + random neg) | Task A training/eval |
| Human fit pairs | **8,000** (train+val+test from HF dataset) | Task B eval |
| Open-jobs pool | up to **348** Rozee with URLs | Product ranking |

### Cleaning (say the pipeline)

Empty/non-English drop → encoding/HTML cleanup → exact + near-duplicate removal (TF-IDF > 0.95) → length outliers → PII mask (email, phone, URL).

### Splits — this is a favourite TA topic

**70 / 15 / 15 by entity (resume and posting), not by pair.**  
If the same resume appeared in train and test with different jobs, the model could memorize the person. Pairs are only formed *within* a split.

**Task B:** official test file kept; validation = 15% of *training job descriptions* (`GroupShuffleSplit`), so val/test measure generalization to unseen JDs. Caveat: almost all test *resumes* also appear in train with other jobs — so Task B tests new postings more than new people. Say this honestly.

### Weak labels vs human labels

- **Task A (weak):** positive = same occupation category. Easy to game by “detecting IT vs HR.” Necessary but not sufficient for fit.
- **Task B (human):** No / Potential / Good Fit → binary = Potential or Good. Harder and more meaningful.

**Q: Isn’t Task A circular?**  
A: Partly — that is why we also report Task B and why hard negatives (related occupations) are the real stress test. On hard negatives MatchNet is still weak (~0.49 error rate).

---

## 3. Architecture (draw this on the board)

```
Resume text ──┐
              ├──► Shared MiniLM-L6 encoder ──► u, v (384-d, L2-norm)
Job texts  ───┘         │
                        ▼
              cosine(u, v) → top-20 shortlist
                        │
        ┌───────────────┴───────────────┐
        │  [u, v, |u−v|, u⊙v] (1536)    │  10 ATS features
        │  Linear → ReLU → Dropout      │  Linear 10→32 → ReLU
        └───────────────┬───────────────┘
                        ▼
              concat → Linear → ReLU → Dropout → logit → σ
                        ▼
              MatchNet score + ATS score + skill gaps → top 3
```

### Stage 1 — Bi-encoder

| Piece | Choice | Why |
|---|---|---|
| Base | `all-MiniLM-L6-v2` | Small (22.7M), fast on M1, strong sentence embeddings |
| Pooling | Mean + L2 | Standard for cosine retrieval |
| Max length | **256** tokens | Median resume is long; 128 was clearly worse in the grid |
| Loss | Multiple-negatives ranking + 1 hard negative, scale 20 | Directly optimizes “pick the right job in the batch”; hard negatives teach related occupations |
| Optimizer | AdamW, wd 0.01, 10% warmup, linear decay, clip 1.0 | Standard for transformers |
| Hardware | PyTorch MPS, gradient checkpointing | Fit 16 GB Mac |

**Selected config:** lr **1e-4**, batch **32**, len **256**, best epoch **3**.  
Raised val AUC (hard) **0.54 → 0.72**, P@3 **0.43 → 0.63**.

**Why not a cross-encoder for everything?**  
Cross-encoder (joint [resume; job]) is more accurate per pair but O(n) forwards for n jobs. Product needs ranking over hundreds of postings → bi-encoder + shortlist is the industry pattern (retrieval then re-rank).

### Stage 2 — MatchNet

| Piece | Choice | Why |
|---|---|---|
| Interaction | `[u, v, \|u−v\|, u⊙v]` | Classic matching MLP; captures difference and agreement |
| Features | tfidf_cos, skill_cov, skill_jacc, log skill counts, years_fit/missing, title_match, structure, ats_score | Explainable to user; skill gap UI |
| Loss | BCEWithLogits + `pos_weight` | Handles class imbalance in gradient |
| Regularization | Dropout + early stop on **val AUC** (patience 6) | AUC = ranking quality the product needs; loss can rise while AUC is still fine |

**Selected Task A:** lr 1e-3, batch 64, dropout 0.3, H=256 (val AUC 0.860).  
**Selected Task B:** lr 1e-3, batch 64, dropout 0.5, H=128 (val AUC 0.807) — smaller data → stronger dropout, smaller net.

### Ablations (say these)

| Ablation | Task A val AUC | Task B val AUC | Meaning |
|---|---|---|---|
| Full MatchNet | **0.860** | **0.807** | — |
| Pretrained embeddings (no fine-tune) | 0.783 | **0.820** | Fine-tuning helps A a lot; on B pretrained is slightly *better* (encoder overfit to occupations) |
| No ATS feature branch | 0.834 | 0.800 | Features help a bit; embeddings carry most of the load |

**Honest line for TA:** We keep one fine-tuned encoder for the product. Fine-tuning on occupation labels does not fully transfer to human fit labels — that is a limitation and future work (fine-tune on graded fit).

---

## 4. Metrics — why not accuracy?

| Metric | Why we use it |
|---|---|
| **Precision** | Of jobs we recommend, how many are real matches — bad precision wastes applications |
| **Recall** | Of real matches, how many we find |
| **F1** | Harmonic mean; threshold chosen on **val** (max F1), frozen on test |
| **AUC-ROC** | Threshold-free ranking quality; primary metric |
| **PR-AUC** | Better when positives are rare in deployment |
| **P@3** | Matches the product (three recommendations) |

Accuracy is reported only for completeness: in production almost every job is a non-match for a given resume.

**Bootstrap:** 1,000 resamples → 95% CIs on test AUC/F1.

---

## 5. Results you must know cold

### Classification (test)

| Model | Task A AUC | Task A F1 | Task B AUC | Task B F1 |
|---|---|---|---|---|
| ATS rules | 0.59 | 0.66 | 0.54 | 0.68 |
| TF-IDF cosine | 0.57 | 0.70 | 0.61 | 0.66 |
| MiniLM pretrained | 0.66 | 0.69 | 0.58 | 0.67 |
| Bi-encoder fine-tuned | 0.79 | 0.74 | 0.63 | 0.70 |
| Gradient boosting | 0.83 | 0.76 | 0.70 | 0.71 |
| **MatchNet** | **0.86** | **0.78** | **0.77** | **0.74** |

**Talking points**
- ATS alone is near chance on ranking (high recall, accepts almost everything).
- Fine-tuning the encoder is the big jump on Task A retrieval/classification.
- MatchNet beats the best classical baseline (gradient boosting) on both tasks.
- Task B is harder; gains are smaller but still clear.

### Retrieval P@3 (occupation relevance)

| Ranker | P@3 |
|---|---|
| Random | 0.05 |
| TF-IDF | 0.41 |
| MiniLM pretrained | 0.42 |
| Fine-tuned bi-encoder | **0.63** |
| + MatchNet re-rank | **0.64** |

Re-ranking adds little on *occupation* P@3 (already solved by the bi-encoder) but gives a calibrated score and skill features for the UI.

### Error analysis

- Hard-negative error **0.49** vs positive **0.12** / random **0.11** → main failure = related occupations.
- Worst categories by F1: Automobile, Banking, BPO. Best: Advocate, HR, Business Development.
- False positives often have high title/skill overlap with the *wrong* job.
- Task B: error falls No Fit → Potential → Good (Potential is the ambiguous middle).

### Bias check (300 pairs)

| Test | Mean Δ | Decisions flipped |
|---|---|---|
| Gender (name) | +0.010 | 0.7% |
| Origin (name) | −0.014 | 1.7% |
| University | ~0 | 1.3% |
| Pronouns | ~0 | 0% |

**Line:** Statistically detectable name effects exist but are tiny; they almost never change accept/reject. University and pronouns do nothing measurable.

---

## 6. App & deployment (Phase 5)

- **Streamlit** (`app/streamlit_app.py`) → `MatchScorer` in `src/predict.py` (same code as evaluation).
- Loads bi-encoder + MatchNet once (`st.cache_resource`).
- If all live jobs expired → demo pool (full Rozee scrape) + warning; `make refresh` updates.
- Weights **not** in Git (>100MB rule) → Hugging Face `Suf7/resumatch-models`; `make weights`.

**Q: Is the app “hosted”?**  
A: Runnable locally with one command; weights on HF; repo public. For viva demo: `make weights && make app`.

**Demo script:** Candidate tab → Use sample resume → Find matches → show apply link, meters, missing skills. Optionally Recruiter tab with a pasted JD.

---

## 7. Reproducibility & Git (they will ask)

```bash
make setup && make weights          # or make train (~1.5 h on M1)
make evaluate error-analysis bias-check
make app                            # UI
make report3                        # final PDF
```

- `requirements.txt` pins torch, sentence-transformers, sklearn, streamlit, pypdf.
- Seed 42 everywhere.
- No GitHub web “Upload files” — CLI commits (course rule).
- Contribution table maps modules: Sufyan = models/train/eval/app/reports; Muaaz = `error_analysis.py`; Hanan = `bias_check.py`.

---

## 8. Limitations (always volunteer these — looks mature)

1. Task A labels = occupation, not seniority/skill fit.  
2. Hard negatives ≈ chance for MatchNet.  
3. Fine-tuning on occupations does not help Task B as much as hoped.  
4. Live Rozee pool expires in ~a week; demo may show closed links.  
5. Inputs truncated at 256 tokens.  
6. Task B test resumes largely seen in train (new JDs, not new people).

**Future work (if asked):** fine-tune on graded fit; harder negative mining; refresh/crawl more categories; longer context or hierarchical encoding; optional LLM bullet rewrites (planned, not core matcher).

---

## 9. Rapid-fire Q&A bank

**Frameworks?** PyTorch + sentence-transformers for deep models; scikit-learn for baselines and metrics.

**Why AdamW not SGD?** Adaptive rates + decoupled weight decay work better for transformers / small MLPs with sparse text features.

**Why early stop on AUC not loss?** Product cares about ranking; BCE can get worse while ranking stays good (overconfidence).

**Why batch 32 for bi-encoder?** Memory on MPS; also sets number of in-batch negatives. Grid also tried 16 (more steps) and length 128 (worse).

**What is a hard negative?** Job with similar text but *different* occupation — mined in Deliverable 1. Separating these is the hard problem.

**pos_weight?** `n_neg / n_pos` in BCE so minority class isn’t ignored.

**Why not K-fold?** Fine-tuning MiniLM × folds × grid is too expensive; entity split + bootstrap CIs is enough.

**Leakage controls?** Entity splits; scalers/TF-IDF/encoder fine-tune only see train; test thresholds frozen from val.

**Skill extraction?** ESCO gazetteer (dictionary), not a trained NER — simple, explainable; Phase 3 optional NER was deprioritized for the matcher.

**Streaming inference latency?** Encode resume once; jobs can be pre-embedded; shortlist 20 → MatchNet is tiny (milliseconds after embedding).

**Why MatchNet over only cosine?** Cosine ignores explicit skills/years; MatchNet + ATS features improves AUC and produces skill gaps for the UI.

**Difference Task A vs B numbers?** A is easier (category). B needs real fit judgment. Always cite both.

**If MatchNet score is ~100% often?** On the demo Rozee pool the model can be over-confident; ATS score and missing skills still show gaps — say that and point to hard-negative weakness.

**Ethics / bias?** Anonymized resumes; counterfactual name/university/pronoun tests; small score shifts, low flip rate.

**What would you change with more time?** Fit-label fine-tuning, better hard negatives, live crawl refresh, longer context, user study on the UI.

---

## 10. File map (if they ask “where is X?”)

| Thing | Path |
|---|---|
| Bi-encoder train | `src/models/bi_encoder.py`, `src/train_bi_encoder.py` |
| MatchNet | `src/models/matchnet.py`, `src/train_matchnet.py` |
| Inference / recommend | `src/predict.py` |
| Eval + metrics | `src/evaluate.py`, `src/retrieval_eval.py` |
| Error analysis | `src/error_analysis.py` |
| Bias check | `src/bias_check.py` |
| Streamlit app | `app/streamlit_app.py` |
| Data pipeline | `data_scripts/` |
| Numbers for reports | `report/stats/*.json` |

---

## 11. Closing line

> We treated matching as retrieval plus explainable re-ranking, measured it on weak and human labels with proper entity splits, documented failures and bias, and shipped a Streamlit app that uses the same `MatchScorer` as the evaluation — so the demo and the numbers are the same system.

---

*Generated for Resumatch final evaluation. Numbers match `report/stats/` as of Deliverable 3.*
