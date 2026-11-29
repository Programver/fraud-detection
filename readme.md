# Graph-Feature AML Detection — IBM HI-Small

> A single transaction rarely looks illicit. A *subgraph* of transactions often does.

**[▶ Live demo: AML alert triage viewer](https://graph-aml-triage.streamlit.app/)**: browse scored alerts, the SHAP reasons behind each score, and the account's transaction subgraph. It reads saved batch predictions and does not score transactions live.

Anti-money-laundering transaction monitoring on the IBM synthetic AML dataset. The project
tests one claim: that **graph-derived features** — fan-out, fan-in, cycles, layering,
community structure — detect laundering that a conventional row-wise tabular model misses,
and it tests it with a controlled ablation rather than asserting it.

The methodological core is not the model. It is the **temporal contract**: structural
features are computed on lagged daily graph snapshots so that no transaction can ever
contribute to its own features, and the train/val/test split is purged so that no laundering
ring appears on both sides of a boundary.

Full design: [architecture.md](architecture.md). Working agreement: [project_info.md](project_info.md).

---

## At a glance

| | |
|---|---|
| Data | 5,078,345 transactions · 515,088 accounts · **1 illicit in 981** |
| Graph | 10 daily snapshots · 647,316 collapsed edges · features read at a **D−1 lag** |
| Features | 87 total, of which **37 come from the graph** |
| Best result | **0.5054 AUPRC**, 455× a random ranker |
| Graph contribution | **+0.0833 AUPRC (+19.7%)**, confidence intervals disjoint |
| Operational | **551 alerts/day at 43.4% precision** — one real case per two alerts |
| Guardrails | 189 tests · purged temporal split · every feature declares a causality class |

---

## Headline result

LightGBM across three arms. Test window days 7-9, 1,345,565 rows, 1,495 illicit
(prevalence 0.1111 %), so a random ranker scores AUPRC = 0.0011.

| Arm | Features | test AUPRC | 95 % CI | lift | alerts/day @ 90 % recall |
|---|---|---|---|---|---|
| **E1** tabular only | 18 | 0.0585 | [0.0495, 0.0690] | 53× | 214,896 |
| **E3** + account counters | 50 | 0.4221 | [0.3944, 0.4442] | 380× | 50,256 |
| **E2** + graph structure | 87 | **0.5054** | **[0.4812, 0.5285]** | **455×** | **38,312** |

**The graph lift is E2 − E3 = +0.0833 AUPRC (+19.7% relative), with non-overlapping
confidence intervals.** We deliberately do *not* report E2 − E1 as "the graph lift": Block B
is per-account running counters with no graph structure in it at all, and it alone accounts
for most of the gap. Crediting graph features with that aggregation effect would overstate
the result roughly six-fold. The honest control is E3.

Graph features cut the alert queue **23.8%** at identical recall.

### Two operating points, because one of them is misleading on its own

The 90% recall target is the worst part of this model's curve. Both thresholds are chosen on
validation and applied unchanged to test:

| Arm | @ 90% recall | @ 50% recall |
|---|---|---|
| E1 | 214,896/day, 0.22% precision | 6,770/day, 3.6% precision |
| E3 | 50,256/day, 0.90% precision | 722/day, 32.3% precision |
| **E2** | 38,312/day, 1.17% precision | **551/day, 43.4% precision** |

At 50% recall **E2 returns one genuine laundering case per two alerts**, at 551 alerts a day.
Reporting only the 90% point makes a usable model look unusable.

**Caveat stated up front:** this is synthetic data whose laundering patterns were inserted by
a generator, so measured performance is an upper bound on real bank traffic.

### Best single model (reported separately from the ablation)

A 60-trial random search, selected on validation, gives **test AUPRC 0.5325**
[0.5087, 0.5558] — 29,880 alerts/day at 90 % recall, or **500/day at 48.8 % precision** at
the 50 % operating point.

That gain is **not statistically separable** from the untuned model (the intervals overlap),
and only 11 of 60 random draws beat the hand-picked defaults. It is also deliberately **not**
used for the ablation above: comparing a tuned E2 against an untuned E3 would fold the tuning
gain into the reported graph lift. Config: `config/experiments/graph_tuned.yaml`.

### A measured ceiling, not a guessed one

Error analysis on the E2 misses found that **18.7% of illicit test rows sit in
(sender, receiver) pairs that also carry licit rows** — 279 illicit alongside 885 licit. Any
model built on transaction, account or graph features must rank those identically, so
catching them costs 885 false positives by construction. 47% of that ambiguity comes from
five very-high-volume sender accounts, led by the hub described in `architecture.md` 2.1.

That is the quantified reason precision collapses at high recall, and it bounds what further
feature engineering can achieve.

### Secondary finding: only boosting could use the graph features

Test AUPRC for all four model rungs across the three arms:

| Model | E1 | E3 | E2 |
|---|---|---|---|
| Logistic regression | 0.0133 | 0.0068 | 0.0158 |
| Decision tree | 0.0434 | 0.2327 | 0.0717 |
| Random forest | 0.0599 | 0.2635 | 0.2935 |
| **LightGBM** | **0.0585** | **0.4221** | **0.5054** |

Adding 37 graph columns made the depth-capped decision tree substantially *worse*
(0.2327 → 0.0717) and moved the forest only modestly. Logistic regression is barely above
chance throughout — median-imputing heavy-tailed, mostly-cold-start counters destroys a
linear model, and we kept it as the interpretable floor rather than tuning it.

The graph signal is real but **sparse and interaction-heavy** — the cycle features are zero
for ~99 % of rows — so it needs a model that can compose many weak features. Running all four
rungs is what exposed this; a single-model submission would have missed it.

---

## Dataset

**IBM Transactions for Anti Money Laundering (AML)** — synthetic, generated by IBM Research
via a multi-agent virtual-world simulation of banks, individuals and companies.

- **Link:** <https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml>
- **Licence:** **CDLA-Sharing-1.0** (Community Data License Agreement — Sharing, v1.0)
- **Variant used:** `HI-Small` only. The full dataset is ~41.6 GB across all variants; the
  Medium and Large variants are explicitly out of scope.

Data is **not committed to this repository** — `data/` is gitignored. It is ~510 MB,
licensed, and fully regenerable from Kaggle. The commands below are the only recovery path,
so treat them as part of the setup rather than as an appendix.

---

## Setup

### 1. Interpreter

**Python 3.12.x is required, not merely recommended.** Three pinned dependencies
(`numpy`, `shap`, `python-igraph`) publish no wheels for 3.13+, so the environment cannot be
reconstructed on a newer interpreter. Built and verified on **3.12.14**.

Using [uv](https://docs.astral.sh/uv/) (recommended — it can fetch the interpreter too):

```bash
uv python install 3.12
uv venv --python 3.12
uv pip install -r requirements.txt
uv pip install -e .
```

Or with stock tooling, assuming `python` is already 3.12:

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows;  source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
pip install -e .
```

Verify:

```bash
pytest -q                     # expect: 189 passed
```

### 2. Dataset

Requires a Kaggle account and an API token (`kaggle.json` → `~/.kaggle/kaggle.json`; it is
gitignored here). Then:

```bash
mkdir -p data/raw
kaggle datasets download -d ealtman2019/ibm-transactions-for-anti-money-laundering-aml \
    -f HI-Small_Trans.csv    -p data/raw --unzip
kaggle datasets download -d ealtman2019/ibm-transactions-for-anti-money-laundering-aml \
    -f HI-Small_Patterns.txt -p data/raw --unzip
```

Optional — only needed if experiment E5 shows the account reference file earns its place:

```bash
kaggle datasets download -d ealtman2019/ibm-transactions-for-anti-money-laundering-aml \
    -f HI-Small_accounts.csv -p data/raw --unzip
```

Expected afterwards:

```
data/raw/HI-Small_Trans.csv        ~475 MB, 5,078,345 rows
data/raw/HI-Small_Patterns.txt     370 laundering-attempt blocks
```

The ingest stage asserts the row count, so a partial or wrong-variant download fails loudly
rather than producing quietly wrong numbers.

---

## Reproducing the results

Each stage is idempotent and cached by a hash of the config subset that produced it, so
re-running a stage with unchanged config is a no-op. Run in order:

```bash
python scripts/00_ingest.py                    # raw -> canonical parquet        (~30 s)
python scripts/01_graph.py                     # 10 daily snapshot graphs        (~30 s)
python scripts/01_graph.py --verify-backend    # igraph vs networkx checkpoint
python scripts/02_features.py                  # feature matrix + manifest    (~90 s)
python scripts/03_train.py                     # 4 model rungs + predictions   (~5 min)
python scripts/04_evaluate.py                  # F1-F5 + metrics summary      (~1 min)
python scripts/05_walkforward.py               # F6, rolling-origin           (~7 min)
python scripts/06_demo_bundle.py               # data slice for the viewer     (~10 s)
```

### Demo viewer

```bash
streamlit run app/streamlit_app.py
```

Opens on <http://localhost:8501>. A **results viewer over batch predictions** — it reads the
saved bundle and never scores a transaction live.

Transactions are sorted into three triage tiers built from the two validated thresholds:
**PRIORITY** (the high-precision queue), **REVIEW** (the broad sweep), and **CLEAR**. Select
any one to see its risk score, the SHAP drivers behind that score, and the account's
transaction neighbourhood drawn from the graph snapshot the model actually read.

Requires `scripts/06_demo_bundle.py` to have been run for the `ablation_graph` arm.

The ablation is three runs of the same code path against different configs — this is what
makes "graph features caused the lift" a measurement rather than a claim:

```bash
# E1 -- tabular only          E3 -- + account counters      E2 -- + graph structure
for arm in ablation_tabular ablation_streaming ablation_graph; do
    python scripts/02_features.py --experiment $arm
    python scripts/03_train.py    --experiment $arm
done
```

All randomness flows from a single `seed` in [config/default.yaml](config/default.yaml).

---

## Layout

```
config/          single source of truth; experiments/ holds the ablation config diffs
src/aml/         all logic — ingest, graph, features, models, evaluate, viz
scripts/         thin CLI wrappers, one per pipeline stage
notebooks/       narrative only; nothing important is defined here
tests/           guards on the contracts where a silent failure would invalidate a result
report/          methodology and results write-up
data/            gitignored — see Dataset above
artifacts/       gitignored — regenerable outputs, keyed by config hash
```

`src/aml/` holds the truth; `scripts/` and `notebooks/` only orchestrate and narrate. That
separation is what makes "reproduce our results" a real claim rather than a hopeful one.

---

## Build status

Eight phases, each ending at a reviewable checkpoint. **189 tests** guard the contracts where
a silent failure would invalidate a result — leakage, split boundaries, join coverage, cache
staleness.

| Phase | Components | Status |
|---|---|---|
| 0 — Foundation | config, io, tests | ✅ complete |
| 1 — Data | ingest, interner, patterns, EDA | ✅ complete |
| 2 — Graph | backend, snapshots, snapshot CLI, exploration | ✅ complete |
| 3 — Features (cheap) | tabular + streaming blocks, causality assertions | ✅ complete |
| 4 — First model | purged split, sampling, 4 model rungs, AUPRC | ✅ complete |
| 5 — The thesis | structural + motif features, headline ablation | ✅ complete |
| 6 — Evaluation depth | per-typology recall, SHAP, figures, walk-forward | ✅ complete |
| 7 — Results viewer | Streamlit alert-triage demo | ✅ complete |
| 8 — Deliverables | report + demo video | ⬜ next |

## Scope

Deliberately **not** built: live or streaming inference, a deployed API, graph neural
networks, exact betweenness centrality, the Medium/Large dataset variants, or more than 3–4
base models. Production architecture is documented in `architecture.md` §14 as design — it
is not implemented, and the report says so.
