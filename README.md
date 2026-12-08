# Geographic Generalization & Clinical Transfer Learning for *Escherichia coli* AMR Prediction

A Deep Learning and comparative genomics pipeline evaluating how an antimicrobial resistance (AMR) neural network trained on UK *Escherichia coli* isolates generalizes to Spanish clinical isolates, demonstrating severe epidemiological domain shift and restoring clinical safety via class-weighted transfer learning and threshold calibration.

---

## 1. Executive Summary & Biological Motivation

Whole-genome sequencing (WGS) combined with machine learning enables rapid *in silico* antibiogram prediction within hours, bypassing the 24–48 hour turnaround of traditional phenotypic culture. However, genomic AMR classifiers trained on a single national cohort frequently suffer from **epidemiological domain shift** when deployed in another geographic region due to differences in circulating clonal complexes (e.g., ST131 subclades), plasmid architectures, regional allelic variants, and local antibiotic stewardship policies.

In clinical microbiology, the most critical failure mode is a **Very Major Error (VME)**—misclassifying a resistant pathogen as susceptible, which risks administering ineffective empirical therapy in severe infections such as bacteremia or sepsis.

### Project Objectives
1. **Base Model Training (UK Cohort):** Train a multi-task neural network (`AntibiogramaVirtualAMR`) on **1,936 UK *E. coli* isolates** across **10,541 pan-genome accessory gene features** to predict resistance to five clinically relevant antibiotics: **Ciprofloxacin (CIP)**, **Cefotaxime (CTX)**, **Ceftazidime (CTZ)**, **Cefuroxime (CXM)**, and **Gentamicin (GEN)**.
2. **External Geographic Audit (Spanish Cohort):** Curate **540 Spanish clinical *E. coli* genome assemblies** from **BV-BRC** and map them onto the reference pan-genome using alignment-free canonical *k*-mer indexing ($k=17$).
3. **Clinical Domain Adaptation:** Quantify **Zero-Shot** geographic degradation and apply **class-weighted Transfer Learning (Fine-Tuning) + validation-calibrated clinical thresholds** to bring Very Major Errors within clinical safety targets ($\text{VME} \le 5\%$).

---

## 2. Pipeline Architecture & Methodology

```text
Stage 1: Base Model (UK Cohort)
  UK Pan-Genome (N = 1,936, 10,541 genes) ──► AntibiogramaVirtualAMR (PyTorch)
                                                    │
Stage 2: External Geographic Audit                  ▼
  Spanish Clinical Genomes (BV-BRC, N = 540) ──► k-mer Mapping (k=17, ≥35% cov.)
                                                    │
                                                    ▼
                                            Zero-Shot Benchmark (UK → Spain)
                                                    │
Stage 3: Clinical Adaptation & Calibration          ▼
  60% Spain (48% Sub-Train + 12% Val) ──────► Weighted Fine-Tuning (pos_weight)
                                             + Clinical Threshold Calibration
                                                    │
                                                    ▼
                                       Independent Spanish Test Set (N = 216)
```

### Key Technical Components
* **Alignment-Free Genomic Feature Extraction:** Accessory gene presence/absence features (`10,541` genes) were derived from the UK *E. coli* pan-genome reference (Moradigaravand et al., *PLoS Comput Biol* 2018). For external Spanish FASTA assemblies, contigs were indexed across both forward and reverse-complement strands using canonical 17-mers ($k=17$) against `10,506` reference pan-genome sequences with a **35% *k*-mer coverage threshold** to tolerate regional point mutations and allelic divergence.
* **Neural Network Architecture (`AntibiogramaVirtualAMR`):**
  * **Genomic Feature Extractor (`extractor_genomico`):** `Linear(10541 → 384) → BatchNorm1d → ReLU → Dropout(0.5) → Linear(384 → 128) → BatchNorm1d → ReLU → Dropout(0.3)`
  * **Multi-Task Clinical Head (`cabeza_clinica`):** `Linear(128 → 5)` outputting raw resistance logits simultaneously for `CIP`, `CTX`, `CTZ`, `CXM`, and `GEN`.
* **Leak-Free Evaluation & Threshold Calibration:** The 540 Spanish isolates were partitioned into **60% Development (`N = 324`: 48% Sub-Train, 12% Validation)** and **40% Independent Test (`N = 216`)**. Early feature extraction layers were frozen while upper layers were fine-tuned with class-imbalance-weighted `BCEWithLogitsLoss` ($\text{pos\_weight} = \sqrt{N_{\text{neg}}/N_{\text{pos}}}$). Decision thresholds were calibrated strictly on the validation split targeting $\text{VME} \le 5\%$ before evaluating once on the untouched test cohort.

---

## 3. Experimental Results (Independent Spanish Test Cohort, N = 216)

### Performance Comparison: UK Zero-Shot vs. Spain Fine-Tuned + Calibrated

| Antibiotic | Evaluation Mode | Decision Threshold | ROC-AUC | Accuracy (%) | Very Major Error / False Neg (%) | Major Error / False Pos (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Ciprofloxacin (CIP)** | UK Zero-Shot | 0.50 | 0.940 | 84.7 | 28.0 | 4.3 |
| **Ciprofloxacin (CIP)** | **Spain FT + Calibrated** | **0.23** | **0.934** | **81.5** | **3.0** | 31.9 |
| **Cefotaxime (CTX)** | UK Zero-Shot | 0.50 | 0.817 | 67.1 | 58.0 | 2.1 |
| **Cefotaxime (CTX)** | **Spain FT + Calibrated** | **0.25** | **0.891** | **78.2** | **7.6** | 39.2 |
| **Ceftazidime (CTZ)** | UK Zero-Shot | 0.50 | 0.871 | 71.8 | 50.5 | 4.8 |
| **Ceftazidime (CTZ)** | **Spain FT + Calibrated** | **0.22** | **0.913** | **81.0** | **1.8** | 37.1 |
| **Cefuroxime (CXM)** | UK Zero-Shot | 0.50 | 0.831 | 67.1 | 54.5 | 4.3 |
| **Cefuroxime (CXM)** | **Spain FT + Calibrated** | **0.28** | **0.906** | **74.5** | **3.3** | 54.8 |
| **Gentamicin (GEN)** | UK Zero-Shot | 0.50 | 0.831 | 87.2 | 53.1 | 3.0 |
| **Gentamicin (GEN)** | **Spain FT + Calibrated** | **0.34** | **0.858** | **74.4** | **31.2** | 24.2 |

### ROC Discrimination Curves (UK Zero-Shot vs. Spain Fine-Tuning)

![ROC Curves Comparison](Figuras/resultados_roc_espana.png)

### Clinical False Negative Reduction (Very Major Errors)

![Very Major Errors Reduction](Figuras/resultados_vme_espana.png)

---

## 4. Clinical & Biological Discussion

1. **Severe Zero-Shot Domain Shift:** Although the UK-trained model retained strong ranking discrimination in Spain ($\text{ROC-AUC} = 0.817\text{--}0.940$), applying its default `0.50` probability cutoff yielded **28.0% to 58.0% Very Major Errors**, driven by higher third-generation cephalosporin resistance prevalence and distinct local plasmid backgrounds in Spanish hospitals.
2. **Recovery of Clinical Safety:** Local fine-tuning combined with validation-calibrated decision thresholds (`0.22–0.28`) reduced VME rates below the **5% clinical safety benchmark** for **Ceftazidime (1.8%)**, **Ciprofloxacin (3.0%)**, and **Cefuroxime (3.3%)**, and down to **7.6%** for **Cefotaxime**.
3. **Rule-Out Screening Trade-Off:** Lowering decision thresholds intentionally trades higher Major Errors (false positives, `24.2%–54.8%`), positioning the system as a rapid **clinical *rule-out* screening tool** immediately following sequencing while awaiting confirmatory phenotypic susceptibility testing.
4. **Gentamicin Limitations & Future Work:** Gentamicin VME dropped from `53.1%` to `31.2%` ($\text{ROC-AUC} = 0.858$), constrained by lower resistant sample counts in the Spanish validation split (`N_eval = 164` overall) and aminoglycoside resistance mechanisms driven by diverse modifying enzymes (`aac(3)`, `ant(2'')`) or ribosomal point mutations absent from binary accessory pan-genome matrices. Integrating targeted AMR databases (**CARD / ResFinder**) and core-genome SNPs is the natural next step.

---

## 5. Repository Structure

```text
Ecoli-AMR-Geographic-Transfer-Learning/
├── Notebooks/
│   ├── 01_descarga_y_exploracion.ipynb          # UK pan-genome exploratory data analysis
│   ├── 02_entrenamiento_red_neuronal.ipynb      # Base PyTorch model training on UK cohort
│   ├── 04_preparar_referencia_y_genomas.py      # Pan-genome reference FASTA extraction
│   ├── 05_evaluacion_zeroshot_espana.py         # Initial 10-isolate Spanish pilot audit
│   ├── 06_descargar_y_mapear_espana_540.py      # Parallel BV-BRC download & k-mer mapping (N=540)
│   ├── 07_zeroshot_vs_finetuning_espana.py      # Zero-Shot vs. Transfer Learning benchmark
│   └── 08_calibracion_clinica_y_figuras.py      # Pos-weighted FT, threshold calibration & 300 DPI plots
├── Figuras/
│   ├── resultados_roc_espana.png                # Multi-antibiotic ROC comparison figure
│   └── resultados_vme_espana.png                # Very Major Error reduction bar chart
├── modelos/
│   ├── modelo_antibiograma_5ab.pth              # Base UK model checkpoint
│   └── modelo_antibiograma_espana_calibrado.pth # Spain fine-tuned weights + calibrated thresholds
├── demo_hospital.py                             # CLI clinical inference demo on single isolates
├── .gitignore
└── README.md
```

---

## 6. Installation & Reproduction

### 1. Environment Setup
```bash
conda create -n amr_bio python=3.10 -y
conda activate amr_bio
pip install torch numpy pandas scikit-learn matplotlib
```

### 2. Reproducing the Spanish Cohort Pipeline & Clinical Inference
```bash
# Step 1: Download 540 Spanish clinical assemblies from BV-BRC and map 17-mers
python Notebooks/06_descargar_y_mapear_espana_540.py

# Step 2: Run weighted fine-tuning, clinical threshold calibration, and generate figures
python Notebooks/08_calibracion_clinica_y_figuras.py

# Step 3: Run single-isolate clinical antibiogram demo
python demo_hospital.py
```

---

## 7. References & Data Sources

* **UK Training Cohort:** Moradigaravand D. et al., *"Prediction of antibiotic resistance in Escherichia coli from large-scale pan-genome data"*, PLOS Computational Biology, 2018.
* **Spanish External Validation Cohort:** Bacterial and Viral Bioinformatics Resource Center (**BV-BRC**), clinical *Escherichia coli* isolates collected in Spain (2018–2022).
