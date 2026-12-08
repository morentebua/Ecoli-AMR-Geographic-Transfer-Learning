# Geographic Generalization & Clinical Transfer Learning for *Escherichia coli* Antimicrobial Resistance (AMR) Prediction

> **Clinical & Regulatory Disclaimer:** *Research Use Only (RUO). This software, its pretrained model weights, and its calibration thresholds are intended strictly for computational biology research, epidemiological modeling, and educational benchmarking. They have not been clinically validated under IVDR/FDA frameworks and must not be used to guide patient diagnostics or antimicrobial prescribing.*

A comprehensive Deep Learning and comparative genomics pipeline investigating **epidemiological domain shift** when deploying an antimicrobial resistance (AMR) neural network trained on UK *Escherichia coli* whole-genome sequencing (WGS) data onto an external Spanish clinical cohort. Using **Sequence Type (ST) clonal-grouped evaluation (`GroupShuffleSplit`)**, **class-weighted transfer learning**, **validation-driven clinical threshold calibration**, and **2,000-replicate ST cluster bootstrapping**, this repository quantifies cross-border model degradation and demonstrates statistically significant reduction of Very Major Errors (false negatives) across major antibiotic classes.

---

## Table of Contents
1. [Biological & Clinical Motivation](#1-biological--clinical-motivation)
2. [Cohort Curation & Pan-Genome Feature Engineering](#2-cohort-curation--pan-genome-feature-engineering)
3. [Neural Network Architecture & Mathematical Formulation](#3-neural-network-architecture--mathematical-formulation)
4. [Clonal-Leak-Free Validation & Transfer Learning Protocol](#4-clonal-leak-free-validation--transfer-learning-protocol)
5. [Experimental Results & Statistical Uncertainty (Independent Spanish Test Cohort)](#5-experimental-results--statistical-uncertainty-independent-spanish-test-cohort)
6. [Clinical Interpretation, Trade-Offs & Methodological Limitations](#6-clinical-interpretation-trade-offs--methodological-limitations)
7. [Repository Architecture & File Manifest](#7-repository-architecture--file-manifest)
8. [Installation & End-to-End Reproduction](#8-installation--end-to-end-reproduction)
9. [References & Data Provenance](#9-references--data-provenance)

---

## 1. Biological & Clinical Motivation

Traditional phenotypic antimicrobial susceptibility testing (AST) requires 24 to 48 hours of bacterial culture and minimum inhibitory concentration (MIC) determination, forcing clinicians to initiate empirical broad-spectrum therapy in critical syndromes such as bloodstream infections and urosepsis. Whole-genome sequencing (WGS) paired with machine learning promises *in silico* resistance profiling directly from bacterial DNA within hours.

However, machine learning models trained on genomic cohorts from a single healthcare system frequently fail to generalize across geographic borders due to **epidemiological domain shift**:
* **Clonal Population Structure:** Regional expansion of specific high-risk lineages (e.g., *E. coli* ST131 subclades *H*30R/*H*30Rx, ST1193, ST410, or ST38) creates spurious correlations between neutral accessory genes and resistance phenotypes that break down when clonal frequencies shift in another country.
* **Mobile Genetic Elements & Allelic Drift:** Resistance determinants (such as extended-spectrum $\beta$-lactamases like *bla*CTX-M-15, *bla*CTX-M-14, or *bla*SHV-12) reside on diverse regional plasmid backbones (IncF, IncI1, IncN) and accumulate point mutations that alter sequence homology.
* **Prevalence & Prior Shift:** Differences in national antimicrobial stewardship and baseline resistance prevalence alter posterior probability calibration, rendering standard `0.50` classification cutoffs clinically unsafe.

In clinical microbiology, error asymmetry is paramount:
* **Very Major Error (VME — False Negative):** Predicting a resistant pathogen as susceptible ($\hat{y}=0 \mid y=1$). This is the most dangerous failure mode, risking administration of an inactive antibiotic and clinical treatment failure. Clinical microbiology standards (ISO 20776-2 / FDA) typically target $\text{VME} \le 1.5\%\text{--}5.0\%$.
* **Major Error (ME — False Positive):** Predicting a susceptible pathogen as resistant ($\hat{y}=1 \mid y=0$), which leads to unnecessary escalation toward last-line agents (e.g., carbapenems).

---

## 2. Cohort Curation & Pan-Genome Feature Engineering

### 2.1 Training Cohort: United Kingdom (*N* = 1,936)
* **Source:** Curated *E. coli* WGS dataset from Moradigaravand et al. (*PLOS Computational Biology*, 2018), comprising 1,936 clinical and surveillance isolates collected across the UK.
* **Genomic Representation:** Binary presence/absence matrix (`1` = gene present, `0` = gene absent) across **10,541 accessory pan-genome clusters** constructed via Roary, paired with binary phenotypic AST ground truth (`1` = Resistant, `0` = Susceptible) across five clinically critical antibiotics:
  1. **Ciprofloxacin (`CIP`)** — Fluoroquinolone
  2. **Cefotaxime (`CTX`)** — Third-generation cephalosporin
  3. **Ceftazidime (`CTZ`)** — Third-generation cephalosporin
  4. **Cefuroxime (`CXM`)** — Second-generation cephalosporin
  5. **Gentamicin (`GEN`)** — Aminoglycoside

### 2.2 External Validation Cohort: Spain (*N* = 540, 184 Sequence Types)
* **Source:** Queried programmatically via the **Bacterial and Viral Bioinformatics Resource Center (BV-BRC)** REST API (`Notebooks/03_descarga_espana_bvbrc.py`), filtering for human clinical *Escherichia coli* genome assemblies isolated in Spain with verified laboratory AST phenotypes (`Datos/ecoli_espana_bvbrc.csv`).
* **Clonal Diversity:** The 540 Spanish isolates span **184 distinct MLST Sequence Types (STs)**, capturing authentic hospital clonal heterogeneity.
* **Alignment-Free Canonical *k*-mer Pan-Genome Mapping (`Notebooks/06_descargar_y_mapear_espana_540.py`):**
  To project raw external Spanish FASTA assemblies onto the exact 10,541-dimensional feature space expected by the UK neural network without re-running computationally prohibitive *de novo* pan-genome clustering:
  1. Reference nucleotide sequences (`10,506` available reference pan-genome loci) were decomposed into canonical 17-mers ($k = 17$, taking $\min(\text{kmer}, \text{revcomp}(\text{kmer}))$ to ensure strand invariance).
  2. Each Spanish draft assembly was scanned across all contigs on both strands, extracting its canonical 17-mer set.
  3. For each reference gene $g$, *k*-mer coverage was computed as:
     $$\text{Coverage}(g) = \frac{\vert{}K_{17}(g) \cap K_{17}(\text{isolate})\vert{}}{\vert{}K_{17}(g)\vert{}}$$
  4. A gene was called present ($x_g = 1$) if $\text{Coverage}(g) \ge 0.35$ (**35% *k*-mer coverage threshold**), accommodating regional point mutations, short indels, and contig fragmentation while rejecting spurious short-motif matches.

---

## 3. Neural Network Architecture & Mathematical Formulation

The multi-task architecture (`AntibiogramaVirtualAMR`, centralized in `amr_utils.py`) learns a shared latent genomic representation across all five antimicrobial phenotypes simultaneously:

```text
Input Genomic Vector x ∈ {0, 1}^10541
       │
       ▼
┌────────────────────────────────────────────────────────┐
│ Shared Genomic Feature Extractor (extractor_genomico)  │
│  • Linear(10,541 → 384) + BatchNorm1d + ReLU           │
│  • Dropout(p = 0.50)                                   │
│  • Linear(384 → 128)    + BatchNorm1d + ReLU           │
│  • Dropout(p = 0.30)                                   │
└────────────────────────────────────────────────────────┘
       │  Shared Latent Embedding h ∈ ℝ^128
       ▼
┌────────────────────────────────────────────────────────┐
│ Multi-Task Clinical Output Head (cabeza_clinica)       │
│  • Linear(128 → 5) → Raw Logits z = [z_CIP, ..., z_GEN]│
└────────────────────────────────────────────────────────┘
       │
       ▼  Sigmoid Activation: p_j = σ(z_j) = 1 / (1 + exp(-z_j))
  Calibrated Decision Rule: ŷ_j = 𝟙[p_j ≥ τ_j*]
```

### Multi-Task Masked & Class-Weighted Loss Function
Because clinical AST panels occasionally lack susceptibility testing for individual drugs (notably Gentamicin, available in `157/210` test isolates), training masks missing labels ($m_{i,j} \in \{0, 1\}$) and applies positive class weighting ($w_j = \sqrt{N_{\text{neg}, j} / N_{\text{pos}, j}}$) to penalize false negatives on underrepresented resistant phenotypes:

$$\mathcal{L}(\theta) = \frac{1}{\sum_{i,j} m_{i,j}} \sum_{i=1}^{B} \sum_{j=1}^{5} m_{i,j} \left[ -w_j \, y_{i,j} \log \sigma(z_{i,j}) - (1 - y_{i,j}) \log (1 - \sigma(z_{i,j})) \right]$$

---

## 4. Clonal-Leak-Free Validation & Transfer Learning Protocol

### 4.1 Sequence Type (ST) Grouped Partitioning (`Notebooks/08_calibracion_clinica_y_figuras.py`)
Standard random splitting in bacterial genomics leaks clonal relatives across training and test sets, artificially inflating accuracy via lineage memorization. To enforce strict epidemiological independence:
1. Isolates were grouped by their MLST Sequence Type (`GroupShuffleSplit`, `random_state=42`). Isolates lacking an assigned ST were treated as unique singleton groups so unrelated unknown strains were never artificially merged.
2. Programmatic assertions (`assert len(st_train & st_test) == 0`) verify **zero clonal overlap** across all partitions:
   * **Spanish Sub-Train Set:** `n = 244` isolates across **`88 STs`** (`CIP: 98/244`, `CTX: 115/244`, `CTZ: 109/244`, `CXM: 126/244`, `GEN: 41/197` resistant).
   * **Spanish Validation Set:** `n = 86` isolates across **`22 STs`** (`CIP: 36/86`, `CTX: 31/86`, `CTZ: 28/86`, `CXM: 46/86`, `GEN: 12/71` resistant).
   * **Independent Spanish Test Set:** `n = 210` isolates across **`74 STs`** (`CIP: 111/210`, `CTX: 141/210`, `CTZ: 127/210`, `CXM: 133/210`, `GEN: 31/157` resistant) — **untouched until final evaluation**.

### 4.2 Two-Stage Clinical Adaptation
1. **Weighted Transfer Learning (Fine-Tuning):** Starting from the pretrained UK weights (`modelos/modelo_antibiograma_5ab.pth`), lower feature extraction layers were frozen while upper representation and classification layers were fine-tuned on the Spanish Sub-Train set using Adam (`lr=1e-4`, `weight_decay=1e-4`, `drop_last=True` to stabilize `BatchNorm1d`).
2. **Clinical Decision Threshold Calibration ($\tau_j^*$):** For each antibiotic $j$, predicted probabilities on the held-out **Validation set (`n = 86`)** were swept across $\tau \in [0.05, 0.95]$ to select the highest threshold satisfying the clinical safety target ($\text{VME}_{\text{val}} \le 5\%$, or minimum achievable VME), yielding calibrated thresholds:
   $$\tau^* = \{\text{CIP}: 0.44,\; \text{CTX}: 0.17,\; \text{CTZ}: 0.68,\; \text{CXM}: 0.07,\; \text{GEN}: 0.37\}$$

### 4.3 Cluster Bootstrap Statistical Inference
Because isolates within the same Sequence Type are phylogenetically correlated, standard i.i.d. confidence intervals underestimate variance. All test metrics and paired differences ($\Delta\text{VME} = \text{VME}_{\text{adapted}} - \text{VME}_{\text{zero-shot}}$) were evaluated using **2,000 cluster bootstrap resamples** over the `74` test STs (`amr_utils.py`).

---

## 5. Experimental Results & Statistical Uncertainty (Independent Spanish Test Cohort)

Evaluated strictly once on the independent Spanish test set (**`N = 210` isolates, `74` unseen Sequence Types**):

### Table A & B: UK Zero-Shot Baseline vs. Spain Weighted Fine-Tuning + Threshold Calibration

| Antibiotic | $N_{\text{eval}}$ ($N_R$) | Evaluation Mode | Decision Threshold | ROC-AUC (95% CI) | Accuracy (%) | Very Major Error / VME (95% CI) | Major Error / ME (95% CI) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Ciprofloxacin (CIP)** | 210 (111) | UK Zero-Shot | 0.50 | 0.938 [0.800–0.974] | 86.2 | 21.6% [8.5–62.1] | 5.1% [0.9–12.2] |
| **Ciprofloxacin (CIP)** | 210 (111) | **Spain FT + Calibrated** | **0.44** | **0.922 [0.769–0.967]** | **79.0** | **11.7% [4.0–40.9]** | 31.3% [15.4–47.2] |
| **Cefotaxime (CTX)** | 210 (141) | UK Zero-Shot | 0.50 | 0.805 [0.637–0.869] | 61.9 | 53.2% [37.5–92.2] | 7.2% [1.2–16.0] |
| **Cefotaxime (CTX)** | 210 (141) | **Spain FT + Calibrated** | **0.17** | **0.824 [0.614–0.897]** | **78.6** | **2.8% [0.4–11.3]** | 59.4% [40.0–78.9] |
| **Ceftazidime (CTZ)** | 210 (127) | UK Zero-Shot | 0.50 | 0.869 [0.718–0.927] | 70.5 | 43.3% [27.8–83.3] | 8.4% [2.3–16.2] |
| **Ceftazidime (CTZ)** | 210 (127) | **Spain FT + Calibrated** | **0.68** | **0.874 [0.703–0.932]** | **77.6** | **26.0% [13.2–61.4]** | 16.9% [7.6–27.3] |
| **Cefuroxime (CXM)** | 210 (133) | UK Zero-Shot | 0.50 | 0.876 [0.736–0.927] | 71.4 | 42.1% [27.0–79.7] | 5.2% [1.2–10.5] |
| **Cefuroxime (CXM)** | 210 (133) | **Spain FT + Calibrated** | **0.07** | **0.874 [0.706–0.930]** | **73.3** | **0.0% [0.0–0.0]** | 72.7% [52.5–89.3] |
| **Gentamicin (GEN)** | 157 (31) | UK Zero-Shot | 0.50 | 0.821 [0.749–0.925] | 81.5 | 71.0% [57.5–90.0] | 5.6% [1.0–10.2] |
| **Gentamicin (GEN)** | 157 (31) | **Spain FT + Calibrated** | **0.37** | **0.780 [0.679–0.878]** | **79.0** | **64.5% [35.0–83.3]** | 10.3% [3.6–22.1] |

### Table C: Paired VME Reduction ($\Delta\text{VME} = \text{VME}_{\text{adapted}} - \text{VME}_{\text{zero-shot}}$, 2,000 ST Cluster Bootstrap)

| Antibiotic | VME UK Zero-Shot (%) | VME Spain Adapted (%) | $\Delta\text{VME}$ (%) | $\Delta\text{VME}$ 95% CI | Statistically Significant ($\text{CI} < 0$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ciprofloxacin (CIP)** | 21.6 | 11.7 | **-9.9** | [-34.1, -2.4] | **Yes** |
| **Cefotaxime (CTX)** | 53.2 | 2.8 | **-50.4** | [-86.1, -36.1] | **Yes** |
| **Ceftazidime (CTZ)** | 43.3 | 26.0 | **-17.3** | [-33.3, -12.1] | **Yes** |
| **Cefuroxime (CXM)** | 42.1 | 0.0 | **-42.1** | [-79.7, -27.0] | **Yes** |
| **Gentamicin (GEN)** | 71.0 | 64.5 | -6.5 | [-40.0, +15.4] | No (crosses 0) |

### Figure 1: Multi-Antibiotic ROC Discrimination Curves (UK Zero-Shot vs. Spain Fine-Tuning)

![ROC Curves Comparison](Figuras/resultados_roc_espana.png)

### Figure 2: Clinical False Negative Reduction (Very Major Errors with 95% Cluster Bootstrap CI)

![Very Major Errors Reduction](Figuras/resultados_vme_espana.png)

---

## 6. Clinical Interpretation, Trade-Offs & Methodological Limitations

1. **Decoupling Discrimination (ROC-AUC) from Clinical Safety (Threshold Calibration):**
   In Zero-Shot deployment, the UK model preserved high ranking discrimination on unseen Spanish lineages ($\text{ROC-AUC} = 0.805\text{--}0.938$), yet its default `0.50` probability cutoff missed **21.6% to 71.0%** of resistant infections. This proves that geographic domain shift manifests primarily as **probability miscalibration** rather than complete loss of genetic signal.
2. **Statistically Significant Reduction of False Negatives in 4/5 Antibiotics:**
   Paired ST cluster bootstrapping demonstrates statistically significant VME reductions ($\text{95\% CI} < 0$) for **Cefotaxime (`-50.4%`, down to `2.8%`)**, **Cefuroxime (`-42.1%`, down to `0.0%`)**, **Ceftazidime (`-17.3%`)**, and **Ciprofloxacin (`-9.9%`)**.
3. **Sensitivity vs. Specificity Trade-Off (*Rule-Out* Triage Prototype):**
   Suppressing VME via lower probability cutoffs (`0.07–0.44`) substantially elevates Major Errors (false positives: `31.3%` on `CIP`, `59.4%` on `CTX`, `72.7%` on `CXM`). In a clinical setting, acting autonomously on high false-positive rates would drive excessive carbapenem use. Thus, this model is designed strictly as an early *in silico* **rule-out screening aid** pending gold-standard phenotypic confirmation.
4. **Finite Validation Size & Aminoglycoside Resistance Mechanisms:**
   * Enforcing strict ST grouping allocates whole clonal clusters to validation (`n = 86`, `22 STs`), introducing finite-sample variance during threshold selection (e.g., `CTZ` calibrated to `0.68` on validation, yielding `26.0%` VME on test). Cross-validated threshold calibration across the entire development split (`n = 330`, `110 STs`) is a natural next step.
   * **Gentamicin (`GEN`)** showed a non-significant $\Delta\text{VME}$ (`-6.5%`, 95% CI `[-40.0%, +15.4%]`), driven by limited resistant training/validation counts (`41` and `12` isolates) and the biological architecture of aminoglycoside resistance—which frequently depends on specific point mutations or compact mobile modifying enzyme cassettes (*aac(3)*, *ant(2'')*, *aph(3')*) poorly resolved by coarse accessory gene presence/absence alone.
5. **Cross-Method Feature Alignment:**
   Projecting external FASTA assemblies via 17-mer coverage ($\ge 35\%$) onto UK Roary pan-genome clusters introduces potential representation shift relative to Roary's paralog-aware clustering. Benchmarking *k*-mer concordance directly on UK assemblies and integrating targeted AMR databases (**CARD / ResFinder**) alongside core-genome SNPs (*gyrA*, *parC*, *ampC* promoter) will further strengthen cross-cohort robustness.

---

## 7. Repository Architecture & File Manifest

```text
Ecoli-AMR-Geographic-Transfer-Learning/
├── Datos/
│   └── ecoli_espana_bvbrc.csv                   # Curated metadata, MLST STs & AST labels (N=540 Spanish isolates)
├── Notebooks/
│   ├── 01_descarga_y_exploracion.ipynb          # UK pan-genome exploratory data analysis & class distribution
│   ├── 02_antibiograma_virtual_multilabel.ipynb # Base multi-task PyTorch model training on UK cohort (N=1,936)
│   ├── 03_descarga_espana_bvbrc.py              # BV-BRC REST API query & Spanish metadata curation
│   ├── 04_preparar_referencia_y_genomas.py      # Pan-genome reference FASTA extraction (10,506 loci)
│   ├── 05_evaluacion_zeroshot_espana.py         # Initial 10-isolate Spanish pilot zero-shot audit
│   ├── 06_descargar_y_mapear_espana_540.py      # Parallel BV-BRC FASTA download & canonical 17-mer mapping
│   ├── 07_zeroshot_vs_finetuning_espana.py      # Initial uncalibrated Zero-Shot vs. Transfer Learning benchmark
│   └── 08_calibracion_clinica_y_figuras.py      # ST-grouped split, pos-weighted FT, cluster bootstrap & plots
├── Figuras/
│   ├── resultados_roc_espana.png                # Multi-antibiotic ROC comparison figure (300 DPI)
│   └── resultados_vme_espana.png                # Very Major Error reduction bar chart with 95% CI (300 DPI)
├── Resultados/
│   └── *.csv                                    # Exported evaluation metrics & cluster bootstrap CI tables
├── modelos/
│   ├── modelo_cip_ecoli.pth                     # Single-antibiotic baseline checkpoint (Ciprofloxacin)
│   ├── modelo_antibiograma_5ab.pth              # Base multi-task UK model checkpoint
│   ├── modelo_antibiograma_espana_ft.pth        # Intermediate Spain fine-tuned weights (uncalibrated)
│   └── modelo_antibiograma_espana_calibrado.pth # Final Spain fine-tuned weights + calibrated thresholds
├── amr_utils.py                                 # Shared model class, checkpoint loader, ST splits & bootstrap
├── demo_hospital.py                             # CLI inference demo on held-out Spanish test isolates
├── requirements.txt                             # Python package dependencies
├── .gitignore                                   # Excludes large raw FASTA/npy binaries while tracking metadata
└── README.md                                    # Full scientific & technical documentation
```

---

## 8. Installation & End-to-End Reproduction

### 8.1 Environment Setup
```bash
conda create -n amr_bio python=3.10 -y
conda activate amr_bio
pip install -r requirements.txt
```

### 8.2 Reproducing the Pipeline & Clinical Inference Demo
```bash
# 1. Query BV-BRC metadata and download/map the 540 Spanish clinical assemblies (canonical 17-mers)
python Notebooks/03_descarga_espana_bvbrc.py
python Notebooks/06_descargar_y_mapear_espana_540.py

# 2. Run ST-grouped weighted fine-tuning, threshold calibration, 2,000-resample cluster bootstrap & figures
python Notebooks/08_calibracion_clinica_y_figuras.py

# 3. Run the CLI virtual antibiogram demo on held-out Spanish test isolates
python demo_hospital.py

# Optional: inspect a specific isolate ID or display N test isolates
python demo_hospital.py --n 5
```

---

## 9. References & Data Provenance

1. **UK Training Cohort & Pan-Genome Matrix:** Moradigaravand D., Palm M., Farewell A., Mustonen V., Warringer J., Parts L. *"Prediction of antibiotic resistance in Escherichia coli from large-scale pan-genome data."* **PLOS Computational Biology**, 14(12): e1006258, 2018.
2. **Spanish External Validation Cohort:** Olson R.D. et al. *"Introducing the Bacterial and Viral Bioinformatics Resource Center (BV-BRC): a resource combining PATRIC, IRD and ViPR."* **Nucleic Acids Research**, 51(D1): D678–D689, 2023. (Clinical *Escherichia coli* isolates collected in Spain).
3. **Clinical AST Breakpoint & Error Definitions:** European Committee on Antimicrobial Susceptibility Testing (**EUCAST**) & ISO 20776-2 / FDA Class II Special Controls Guidance for Antimicrobial Susceptibility Test Systems.