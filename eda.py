#!/usr/bin/env python3
"""EDA for mtsamples clinical transcription dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).parent.resolve()
DATA = ROOT / "data" / "mtsamples.csv"
OUT = ROOT / "eda_summary.txt"


def main() -> int:
    lines: list[str] = []
    lines.append("# Clinical ICD-10 / Specialty Prediction EDA")
    lines.append("")
    lines.append(f"Dataset path: {DATA}")
    lines.append("")

    if not DATA.exists():
        lines.append("ERROR: mtsamples.csv not found.")
        OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
        return 1

    df = pd.read_csv(DATA)
    lines.append(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    lines.append("")
    lines.append("Columns:")
    lines.append(", ".join(df.columns.astype(str)))
    lines.append("")

    specialty_col = "medical_specialty" if "medical_specialty" in df.columns else None
    text_col = "transcription" if "transcription" in df.columns else None
    if specialty_col:
        vc = df[specialty_col].fillna("MISSING").astype(str).str.strip().value_counts().head(10)
        lines.append("Top 10 specialties by count:")
        for name, count in vc.items():
            lines.append(f"- {name}: {count}")
        lines.append("")
    else:
        lines.append("Top 10 specialties by count: unavailable; no medical_specialty column found.")
        lines.append("")

    if text_col:
        text_len = df[text_col].fillna("").astype(str).str.len()
        word_len = df[text_col].fillna("").astype(str).str.split().map(len)
        lines.append(f"Average transcription character length: {text_len.mean():.1f}")
        lines.append(f"Median transcription character length: {text_len.median():.1f}")
        lines.append(f"Average transcription word count: {word_len.mean():.1f}")
        lines.append(f"Median transcription word count: {word_len.median():.1f}")
        lines.append("")
    else:
        lines.append("Text length stats unavailable; no transcription column found.")
        lines.append("")

    lines.append("Null counts:")
    nulls = df.isna().sum()
    for col, count in nulls.items():
        lines.append(f"- {col}: {int(count)}")
    lines.append("")

    cleaned = df.copy()
    if specialty_col:
        cleaned[specialty_col] = cleaned[specialty_col].fillna("").astype(str).str.strip()
    if text_col:
        cleaned[text_col] = cleaned[text_col].fillna("").astype(str).str.strip()
    if specialty_col and text_col:
        usable = cleaned[(cleaned[specialty_col] != "") & (cleaned[text_col] != "")]
        top10 = usable[specialty_col].value_counts().head(10)
        lines.append(f"Usable rows with non-empty specialty and transcription: {len(usable)}")
        lines.append(f"Rows kept if limited to top 10 specialties: {int(usable[specialty_col].isin(top10.index).sum())}")
        lines.append(f"Top 10 specialty labels: {', '.join(map(str, top10.index.tolist()))}")
        lines.append("")

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
