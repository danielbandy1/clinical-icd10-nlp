#!/usr/bin/env python3
"""Fine-tune ClinicalBERT on mtsamples medical specialty classification."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


ROOT = Path(__file__).parent.resolve()
DATA = ROOT / "data" / "mtsamples.csv"
MODEL_DIR = ROOT / "models" / "clinicalbert_finetuned"
OUTPUTS = ROOT / "outputs"
MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"
SEED = 42


class ClinicalNotesDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=256):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return item


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> int:
    set_seed(SEED)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA.exists():
        raise SystemExit(f"Missing dataset: {DATA}")

    df = pd.read_csv(DATA)
    required = {"medical_specialty", "transcription"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Missing required columns: {sorted(missing)}")

    df = df[["medical_specialty", "transcription"]].copy()
    df["medical_specialty"] = df["medical_specialty"].fillna("").astype(str).str.strip()
    df["transcription"] = df["transcription"].fillna("").astype(str).str.strip()
    df = df[(df["medical_specialty"] != "") & (df["transcription"] != "")]

    top10 = df["medical_specialty"].value_counts().head(10).index
    df = df[df["medical_specialty"].isin(top10)].reset_index(drop=True)

    label_encoder = LabelEncoder()
    labels = label_encoder.fit_transform(df["medical_specialty"])
    label_names = list(label_encoder.classes_)

    train_texts, val_texts, train_y, val_y = train_test_split(
        df["transcription"].tolist(),
        labels,
        test_size=0.2,
        random_state=SEED,
        stratify=labels,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label_names),
        id2label={i: label for i, label in enumerate(label_names)},
        label2id={label: i for i, label in enumerate(label_names)},
    )

    train_ds = ClinicalNotesDataset(train_texts, train_y, tokenizer)
    val_ds = ClinicalNotesDataset(val_texts, val_y, tokenizer)

    def compute_metrics(eval_pred):
        logits, y_true = eval_pred
        y_pred = np.argmax(logits, axis=1)
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
        }

    args = TrainingArguments(
        output_dir=str(ROOT / "outputs" / "trainer"),
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=4,
        learning_rate=2e-5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="weighted_f1",
        greater_is_better=True,
        logging_steps=25,
        seed=SEED,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    pred = trainer.predict(val_ds)
    y_pred = np.argmax(pred.predictions, axis=1)
    acc = accuracy_score(val_y, y_pred)
    wf1 = f1_score(val_y, y_pred, average="weighted")
    print(f"Final val accuracy: {acc:.4f}")
    print(f"Final val weighted F1: {wf1:.4f}")

    report = classification_report(val_y, y_pred, target_names=label_names, digits=4)
    (OUTPUTS / "classification_report.txt").write_text(report, encoding="utf-8")
    (OUTPUTS / "metrics.json").write_text(
        json.dumps(
            {
                "model": MODEL_NAME,
                "num_classes": len(label_names),
                "classes": label_names,
                "train_rows": len(train_texts),
                "val_rows": len(val_texts),
                "val_accuracy": acc,
                "val_weighted_f1": wf1,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    trainer.save_model(str(MODEL_DIR))
    tokenizer.save_pretrained(str(MODEL_DIR))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
