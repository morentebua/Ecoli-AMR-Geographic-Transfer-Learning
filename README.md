# In Silico Antibiogram & Geographic Transfer Learning for *Escherichia coli* AMR Prediction

A Deep Learning and comparative genomics pipeline for predicting *Escherichia coli* antimicrobial resistance (AMR) from whole-genome assemblies, evaluating geographic domain shift between UK and Spanish clinical isolates, and restoring clinical safety via weighted transfer learning and threshold calibration.

---

## 1. Biological Motivation & Clinical Problem

Whole-genome sequencing (WGS) combined with deep learning enables rapid *in silico* antibiogram prediction within hours, avoiding the 24–48 hour turnaround of traditional phenotypic culture. However, genomic AMR classifiers trained on a single national cohort frequently suffer from **epidemiological domain shift** when deployed in another country due to differences in circulating clonal complexes (e.g., ST131 subclades), plasmid backbones, regional allelic variants, and local antibiotic stewardship policies.

In clinical microbiology, the most dangerous error is a **Very Major Error (VME)**—misclassifying a resistant isolate as susceptible, which risks administering an ineffective antibiotic in critical infections such as bacteremia or sepsis.

### Project Objectives
1. **Base Model Training (UK Cohort):** Train a multi-task neural network (`AntibiogramaVirtualAMR`) on **1,936 UK *E. coli* isolates** across **10,541 pan-genome accessory gene features** to predict resistance to five first-line and hospital antibiotics: **Ciprofloxacin (CIP)**, **Cefotaxime (CTX)**, **Ceftazidime (CTZ)**, **Cefuroxime (CXM)**, and **Gentamicin (GEN)**.
2. **External Geographic Audit (Spanish Cohort):** Curate **540 Spanish clinical *E. coli* genome assemblies** from **BV-BRC** and map them onto the reference pan-genome using alignment-free canonical *k*-mer indexing ($k=17$).
3. **Clinical Domain Adaptation:** Quantify **Zero-Shot** geographic degradation and apply **class-weighted Transfer Learning (Fine-Tuning) + validation-calibrated clinical thresholds** to drive Very Major Errors below the clinical safety benchmark ($\text{VME} \le 5\%$).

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