# Clinical Note Classification: Medical Specialty Prediction with ClinicalBERT

Portfolio project for Daniel Bandy focused on healthcare data science, clinical NLP, and medical text classification.

## Motivation

Healthcare analytics teams often need to route, summarize, classify, and quality-check clinical documentation at scale. This project fine-tunes ClinicalBERT on public medical transcription text to predict medical specialty from the clinical note. It is targeted toward Daniel's healthcare data science applications, including Cotiviti, Precision AQ, Baptist Health, and related clinical analytics roles.

## Dataset

Dataset: `mtsamples` medical transcription dataset.

Source attempted: Kaggle dataset `tboyle10/medicaltranscriptions`.

Fallback used if Kaggle auth is unavailable: public `mtsamples.csv` mirror from GitHub.

Current EDA stats:

- Shape: 4999 rows x 6 columns
- Usable rows with non-empty specialty and transcription: 4966
- Rows retained for top-10-specialty fine-tuning: 3631
- Average transcription character length: 3032.2
- Average transcription word count: 462.4
- Top 10 labels: Surgery, Consult - History and Phy., Cardiovascular / Pulmonary, Orthopedic, Radiology, General Medicine, Gastroenterology, Neurology, SOAP / Chart / Progress Notes, Urology

Top 10 specialties by count:

- Surgery: 1103
- Consult - History and Phy.: 516
- Cardiovascular / Pulmonary: 372
- Orthopedic: 355
- Radiology: 273
- General Medicine: 259
- Gastroenterology: 230
- Neurology: 223
- SOAP / Chart / Progress Notes: 166
- Obstetrics / Gynecology: 160

Full EDA summary: `eda_summary.txt`

## Model

- Base model: `emilyalsentzer/Bio_ClinicalBERT`
- Task: sequence classification
- Labels: top 10 medical specialties by count
- Split: 80/20 stratified train/validation
- Batch size: 16
- Epochs: 4
- Learning rate: 2e-5
- Metrics: validation accuracy and weighted F1

## Results

| Model | Classes | Validation Accuracy | Weighted F1 | Notes |
|---|---:|---:|---:|---|
| ClinicalBERT fine-tuned | 10 | [TBD after MCC run] | [TBD after MCC run] | Run `mcc_train.slurm` or `python3 train.py` |

The training script writes:

- `models/clinicalbert_finetuned/`
- `outputs/classification_report.txt`
- `outputs/metrics.json`

## Usage

```bash
cd /home/daniel/projects/clinical-icd10
python3 eda.py
python3 train.py
```

For MCC:

```bash
sbatch mcc_train.slurm
```

## Requirements

```bash
pip install pandas numpy scikit-learn transformers torch accelerate
```

## Portfolio Angle

This project connects directly to Daniel's ZED Lab clinical ML experience: public clinical text, healthcare labels, careful EDA, ClinicalBERT fine-tuning, and a clean evaluation report. It complements Daniel's existing EHR/readmission and healthcare analytics projects with a modern NLP project that is easy for recruiters to understand.
