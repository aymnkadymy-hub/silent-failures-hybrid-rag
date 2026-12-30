# Silent Failures in Hybrid Retrieval-Augmented Generation: Cost, Detection, Localization and Containment

Code, stored results and data descriptions supporting the manuscript. The revised manuscript has been submitted to *Advances in Distributed Computing and Artificial Intelligence Journal* (ADCAIJ); it is not accepted or published.

The study asks what happens when one part of a hybrid lexical/dense retriever fails silently: the system still returns results, but relevant passages can disappear. It examines the cost of those failures, how to detect and localize them, and how to limit their effects.

## Start here

- **Read the evidence:** the [X1 summary](dead_arm/results/x1_summary.txt) covers the frozen classical-Arabic testbed; the [X2 replication](dead_arm/X2_quran_qa_replication/README.md) explains the public Qur'an QA experiment and its limitations.
- **Review the controller:** see the [repository map](#repository-map), then the [first-phase hypotheses](controller/results/hypotheses.md) and [second-phase verdicts](controller/results/v2/hypotheses_v2.json) (including unsupported hypotheses).
- **Check a result:** the [paper evidence index](#paper-evidence-index) links reported tables and figures to their stored outputs and producing scripts. [Reproduction steps](#reproducing) distinguish checks that need no external dataset from full reruns.

### Two results at a glance

On the 213 answer-bearing Qur'an QA questions (X2), input lists of length 48 gave the following recall@20. The working system combines lexical BM25 retrieval and dense retrieval; a silent failure can produce a ranked list even when the dense component stops providing useful scores.

| X2 retrieval condition | Recall@20 |
|---|---:|
| Working hybrid | 76.1% |
| Hybrid with collapsed tokenizer | 40.8% |
| BM25 alone | 49.8% |

Source: [stored X2 results](dead_arm/results/x2_results.json). These values are specific to X2.

On the confirmatory ArguAna testbed (T4), the query-scoped controller CIFC-Q had mean damage per 1,000 fault queries of 143.1, compared with 189.0 for the circuit-breaker baseline across 14 faults (H20). Its minimum availability outside the store fault was 98.40%; the availability hypothesis H21 was not supported. See the [second-phase verdicts](controller/results/v2/hypotheses_v2.json).

The data sources, checksums and access restrictions are documented in [data/README.md](data/README.md) and [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md). The frozen T1 package and raw INT8 reranker runs are not redistributed. The repository is public for manuscript review, not offered under an open-source license. All rights reserved.

## Repository map

| Folder | Contents |
|---|---|
| [`dead_arm/X1_fault_injection/`](dead_arm/X1_fault_injection) | Fault injection into the dense arm on the frozen Arabic package T1: encoding, dense lists, reranking, analysis (`x1_steps.py`, `x1_analyze.py`, `x1_extra.py`, `run_steps.sh`) |
| [`dead_arm/X2_quran_qa_replication/`](dead_arm/X2_quran_qa_replication) | The replication on Qur'an QA 2023, with the predictions written before the run (`PREDICTIONS.md`, `x2_run.py`) |
| [`dead_arm/linking/`](dead_arm/linking) | Weighted RRF, the protected merge and the worst-case band on T1 (`extra.py`) |
| [`dead_arm/results/`](dead_arm/results) | Stored outputs of X1, X2 and the linking runs, including the stored dense lists and query vectors of X1 |
| [`controller/src/`](controller/src) | The controller (CIFC, its query-scoped variant CIFC-Q, the baselines), the testbed builders and the replay harness |
| [`controller/results/`](controller/results) | Stored outputs of every controller run: per-scenario aggregates and per-stream rows for T1 to T4, certificates, separability, registered hypotheses, frozen constants |
| [`controller/run_all.sh`](controller/run_all.sh) | The order in which the controller study was run |
| [`figures/`](figures) | Scripts that draw Figures 1 to 4 and Figure S1 from the stored results |
| [`verification/`](verification) | Independent recomputations: Proposition 1 and the merge guarantee by simulation, the Clopper-Pearson bounds, the ArguAna damage table, the per-question halving check |
| [`data/`](data) | Hashes and sources of the data that are not redistributed here (see `data/README.md`) |

### Code reading path

The controller experiments start in [run_all.sh](controller/run_all.sh). The testbed-specific [tb_run.py](controller/src/tb_run.py) consumes precomputed tables and writes per-scenario results; it uses the replay harness in [t1_run.py](controller/src/t1_run.py) and [t1_precompute.py](controller/src/t1_precompute.py). Core ranked-list fusion is in [frg_core.py](controller/src/frg_core.py); controller policy and localization logic live in [governor.py](controller/src/governor.py) and [cafi.py](controller/src/cafi.py). For the first-phase experiments, [analysis.py](controller/src/analysis.py) reads the stored aggregate files to produce the [summary](controller/results/summary.md), while [hypotheses.py](controller/src/hypotheses.py) computes the verdicts.

## Paper evidence index

Table and figure numbers below follow the manuscript numbering recorded for this repository; the manuscript itself is not included.

| In the paper | Stored result | Produced by |
|---|---|---|
| Proposition 1 and the protected-merge bound (Section 4) | simulation output of [`verification/v2_math.py`](verification/v2_math.py) | [`verification/v2_math.py`](verification/v2_math.py) |
| Table 4, hit rate at each stage on T1 | [`dead_arm/results/x1_summary.txt`](dead_arm/results/x1_summary.txt), [`per_question.json`](dead_arm/results/per_question.json) | [`dead_arm/X1_fault_injection/x1_analyze.py`](dead_arm/X1_fault_injection/x1_analyze.py) |
| Figure 2, halving rule; Section 7.2 | [`dead_arm/results/x1_extra.json`](dead_arm/results/x1_extra.json) (`halving`), [`x2_results.json`](dead_arm/results/x2_results.json) | [`x1_extra.py`](dead_arm/X1_fault_injection/x1_extra.py), [`x2_run.py`](dead_arm/X2_quran_qa_replication/x2_run.py); drawn by [`figures/make_dead_arm_figs.py`](figures/make_dead_arm_figs.py) |
| Figure 3, detection probability; Section 7.3 | [`dead_arm/results/x1_detect.json`](dead_arm/results/x1_detect.json), [`x1_extra.json`](dead_arm/results/x1_extra.json) (`labelled`) | [`x1_analyze.py`](dead_arm/X1_fault_injection/x1_analyze.py), [`x1_extra.py`](dead_arm/X1_fault_injection/x1_extra.py) |
| Table S9, label-free overlap monitor | [`dead_arm/results/x1_extra.json`](dead_arm/results/x1_extra.json) (`monitor`), [`x1_probes.json`](dead_arm/results/x1_probes.json) | [`x1_extra.py`](dead_arm/X1_fault_injection/x1_extra.py) |
| Table 5, Qur'an QA 2023 replication | [`dead_arm/results/x2_results.json`](dead_arm/results/x2_results.json), [`x2_per_question.json`](dead_arm/results/x2_per_question.json) | [`dead_arm/X2_quran_qa_replication/x2_run.py`](dead_arm/X2_quran_qa_replication/x2_run.py) |
| Table S10 and Section 7.5, permanent protection | [`dead_arm/results/extra.json`](dead_arm/results/extra.json) | [`dead_arm/linking/extra.py`](dead_arm/linking/extra.py) |
| Table 6, controller on Qur'an QA (T2) | [`controller/results/tb_quran/`](controller/results/tb_quran) (files matching `test_pool_*.json` and `test_rerank_*.json`) | [`controller/src/tb_run.py`](controller/src/tb_run.py) |
| Table 7, localization, exposure and cost | [`controller/results/tb_quran/`](controller/results/tb_quran), [`controller/results/`](controller/results) (files matching `distinguish_*.json`) | [`tb_run.py`](controller/src/tb_run.py), [`distinguish.py`](controller/src/distinguish.py) |
| Figure S1, cost against exposure | [`controller/results/tb_quran/`](controller/results/tb_quran) | [`figures/make_result_figs.py fig3`](figures/make_result_figs.py) |
| Figure 4 and Section 7.8, protected-merge certificate | [`controller/results/t1_certify.json`](controller/results/t1_certify.json), [`controller/results/`](controller/results) (files matching `tb_*/certify.json`) | [`t1_run.py`](controller/src/t1_run.py), [`tb_run.py`](controller/src/tb_run.py); drawn by [`make_result_figs.py fig2`](figures/make_result_figs.py); recomputed by [`verification/v3_clopper.py`](verification/v3_clopper.py) |
| Table S1, SciFact and NFCorpus | [`controller/results/tb_scifact/`](controller/results/tb_scifact), [`tb_nfcorpus/`](controller/results/tb_nfcorpus) | [`tb_run.py`](controller/src/tb_run.py) |
| Table S2, registered hypotheses | [`controller/results/hypotheses.json`](controller/results/hypotheses.json), [`hypotheses.md`](controller/results/hypotheses.md), [`v2/hypotheses_v2.json`](controller/results/v2/hypotheses_v2.json) | [`hypotheses.py`](controller/src/hypotheses.py), [`hypotheses_v2.py`](controller/src/hypotheses_v2.py) |
| Table 8 and Tables S3 to S7, second phase | [`controller/results/v2/`](controller/results/v2) | [`tb_run.py`](controller/src/tb_run.py) with `POLSET=v2`; Table 8 recomputed by [`verification/v1_arguana_damage.py`](verification/v1_arguana_damage.py) |
| Table S8 and Note S1, probes under the INT8 reranker | [`controller/results/v2/rprobe_tolerance.json`](controller/results/v2/rprobe_tolerance.json), [`int8_probe_noise.json`](controller/results/v2/int8_probe_noise.json) | [`rprobe_tolerance.py`](controller/src/rprobe_tolerance.py), [`int8_probe_noise.py`](controller/src/int8_probe_noise.py) |
| Probe noise on a GPU (Section 7.10) | [`controller/results/tb_quran/probe_noise.json`](controller/results/tb_quran/probe_noise.json) | [`probe_noise.py`](controller/src/probe_noise.py) |
| Constants fixed before the confirmatory runs | [`controller/results/frozen_params.json`](controller/results/frozen_params.json) | |

## Reproducing

### Environment

GPU steps (encoding, reranking, testbed builds) were run with Python 3.12, PyTorch 2.14 (CUDA 13), Transformers 5.17 and Tokenizers 0.23. Replays and analysis were run with Python 3.14, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11. See [requirements.txt](requirements.txt) for the recorded versions. The numerical checks that use Python’s standard library do not require the GPU environment.

Models, from the Hugging Face Hub (the exact revisions used are given; set the environment variables to a local copy if needed):

| Variable | Model | Revision |
|---|---|---|
| `ARCTIC_MODEL` | `Snowflake/snowflake-arctic-embed-l-v2.0` | `ac6544c8a46e00af67e330e85a9028c66b8cfd9a` |
| `MINILM_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | `e8f8c211226b894fcb81acc59f3b34ba3efd5f42` |
| `MMARCO_MODEL` | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | `1427fd652930e4ba29e8149678df786c240d8825` |

### Data

Place the data as described in [data/README.md](data/README.md). The scripts use environment variables for data, input and output paths, including: `T1_DIR`, `QURAN_QA_DIR`, `BEIR_DIR`, `RUNS_DIR`, `X1_RESULTS_DIR`, `BAKEOFF_DIR`, `LINK_RESULTS_DIR`, `INT8_RUNS_DIR`.

### Without any data: checks from the stored results

Run the following from the repository root. No external datasets or model weights are needed; the first three scripts use Python's standard library, while the independent per-question check needs NumPy and SciPy.

```bash
python3 verification/v2_math.py              # sampled checks of Proposition 1 and prefix-constrained merge
python3 verification/v3_clopper.py           # certificate bounds recomputed from stored counts
python3 verification/v1_arguana_damage.py    # ArguAna damage recomputed from per-stream rows
python3 verification/independent_check.py dead_arm/results dead_arm/results
```

The checks print numerical comparisons rather than asserting that every manuscript claim is correct. To regenerate the first-phase hypotheses table and plots, use a separate checkout or output directory: these commands write files (the hypotheses script writes into `RUNS_DIR`, by default `controller/results`).

```bash
(cd controller/src && python3 hypotheses.py)
(cd figures && python3 make_result_figs.py fig2 && python3 make_result_figs.py fig3 && python3 fig1_architecture.py \
   && python3 make_dead_arm_figs.py ../dead_arm/results ../dead_arm/results .)
```

The figure scripts draw Figures 1 to 4 and Figure S1 from the recorded data. They use Times New Roman; other fonts or plotting-library versions can change the rendered output. These commands are not a full rerun of the retrieval experiments.

### With the data: the full runs

These commands require the datasets and model environment described above; the raw INT8 reranker runs referenced in Table S8 come from a separate study and are not included. Use a separate checkout to preserve the committed results.

```bash
bash dead_arm/X1_fault_injection/run_steps.sh        # needs T1
python3 dead_arm/X2_quran_qa_replication/x2_run.py    # needs Qur'an QA 2023
python3 dead_arm/linking/extra.py                     # needs T1
bash controller/run_all.sh                            # needs T1, Qur'an QA 2023 and BEIR
```

Replays are seeded; `SEEDS` controls the number of streams per scenario. The [recorded run script](controller/run_all.sh) uses 100 by default for T1 and sets 100 for the first-phase Qur'an QA runs, 50 for SciFact and NFCorpus, and 50 for the second phase.

## Authors and affiliations

1. **Ali Hassan Khudaier** (first and corresponding author) — Department of Artificial Intelligence Engineering, Al-Safwa University, Karbala, Iraq. [ORCID: 0000-0001-7802-3825](https://orcid.org/0000-0001-7802-3825)
2. **Dunya Hakim Hammood** — Department of Computer Science, College of Computer Science and Information Technology, University of Kerbala, Karbala, Iraq.
3. **Ayman Kazim Yousef** — Department of Artificial Intelligence Engineering, Al-Safwa University, Karbala, Iraq. [ORCID: 0009-0006-7409-9367](https://orcid.org/0009-0006-7409-9367) · [GitHub: aymnkadymy-hub](https://github.com/aymnkadymy-hub)

## Author contributions

- **Ali Hassan Khudaier:** Conceptualization, Methodology, Formal analysis (the theoretical framework, the equations and the proofs).
- **Dunya Hakim Hammood:** Formal analysis (the mathematical equations, the mathematical proofs and the theory of the algorithms).
- **Ayman Kazim Yousef:** Software, Investigation, Validation, Data curation (the implementation and the testing of all experiments).

## Citation

Please cite the manuscript as:

> Khudaier, A. H., Hammood, D. H., & Yousef, A. K. (2026). *Silent Failures in Hybrid Retrieval-Augmented Generation: Cost, Detection, Localization and Containment* [Unpublished manuscript]. Submitted to *Advances in Distributed Computing and Artificial Intelligence Journal* (ADCAIJ).

BibTeX:

```bibtex
@unpublished{khudaier2026silent,
  author = {Khudaier, Ali Hassan and Hammood, Dunya Hakim and Yousef, Ayman Kazim},
  title = {Silent Failures in Hybrid Retrieval-Augmented Generation: Cost, Detection, Localization and Containment},
  year = {2026},
  note = {Unpublished manuscript submitted to Advances in Distributed Computing and Artificial Intelligence Journal (ADCAIJ)},
  url = {https://github.com/aymnkadymy-hub/silent-failures-hybrid-rag}
}
```

Machine-readable software and manuscript citation metadata is provided in [CITATION.cff](CITATION.cff).
