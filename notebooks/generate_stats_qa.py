"""
generate_stats_qa.py

Generate glucosense_stats_qa_dataset.json dari BRFSS 2015 dataset.
Semua angka dihitung langsung dari CSV — tidak ada angka hardcoded/dikarang.

Cara run:
    python generate_stats_qa.py

Sesuaikan CSV_PATH dan OUTPUT_PATH di bawah kalau lokasi file kamu beda.
"""

import pandas as pd
import json
import os

# ==== SESUAIKAN PATH INI ====
CSV_PATH = "../raw dataset/diabetes_binary_health_indicators_BRFSS2015.csv"
OUTPUT_PATH = "../chatbot/data/glucosense_stats_qa_dataset.json"
# =============================

# Mapping kode BRFSS ke label manusiawi.
# Sumber: BRFSS 2015 codebook standar untuk dataset "Diabetes Health Indicators" (Kaggle).
# PENTING: cocokkan ulang mapping ini dengan file `codebook23_llcp-v2-508` di folder
# `raw dataset/` kamu sebelum dipakai produksi — mapping di bawah dari pengetahuan umum
# soal dataset ini, bukan dibaca langsung dari codebook PDF kamu.
AGE_MAP = {
    1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44",
    6: "45-49", 7: "50-54", 8: "55-59", 9: "60-64", 10: "65-69",
    11: "70-74", 12: "75-79", 13: "80+",
}
GENHLTH_MAP = {1: "Excellent", 2: "Very Good", 3: "Good", 4: "Fair", 5: "Poor"}


def pct(n, total):
    return round(100 * n / total, 1)


def build_qa_pairs(df):
    qa_pairs = []
    total = len(df)
    diabetic = df[df["Diabetes_binary"] == 1]
    non_diabetic = df[df["Diabetes_binary"] == 0]

    # 1. Overall prevalence
    n_diabetic = len(diabetic)
    qa_pairs.append({
        "question": "What percentage of people in the BRFSS 2015 dataset have diabetes or prediabetes?",
        "answer": (
            f"Out of {total:,} respondents in the BRFSS 2015 survey, {n_diabetic:,} "
            f"({pct(n_diabetic, total)}%) reported having diabetes or prediabetes, while "
            f"{len(non_diabetic):,} ({pct(len(non_diabetic), total)}%) did not."
        ),
    })

    # 2. Prevalence by binary risk factor columns
    binary_cols = {
        "HighBP": "high blood pressure",
        "HighChol": "high cholesterol",
        "Smoker": "being a smoker (100+ cigarettes lifetime)",
        "Stroke": "having had a stroke",
        "HeartDiseaseorAttack": "having coronary heart disease or a heart attack",
        "PhysActivity": "physical activity in the past 30 days",
        "HvyAlcoholConsump": "heavy alcohol consumption",
        "DiffWalk": "difficulty walking or climbing stairs",
    }
    for col, label in binary_cols.items():
        with_factor = df[df[col] == 1]
        if len(with_factor) == 0:
            continue
        rate = pct(with_factor["Diabetes_binary"].sum(), len(with_factor))
        without_factor = df[df[col] == 0]
        rate_without = pct(without_factor["Diabetes_binary"].sum(), len(without_factor)) if len(without_factor) else 0
        qa_pairs.append({
            "question": f"How does {label} relate to diabetes risk in the BRFSS 2015 data?",
            "answer": (
                f"Among respondents reporting {label}, {rate}% had diabetes or prediabetes, "
                f"compared to {rate_without}% among those without this factor. "
                f"This is based on {len(with_factor):,} respondents with this factor out of {total:,} total."
            ),
        })

    # 3. Prevalence by age group
    age_lines = []
    for code in sorted(df["Age"].dropna().unique()):
        label = AGE_MAP.get(int(code), f"code {int(code)}")
        subset = df[df["Age"] == code]
        rate = pct(subset["Diabetes_binary"].sum(), len(subset))
        age_lines.append(f"{label}: {rate}%")
    qa_pairs.append({
        "question": "What is the diabetes prevalence rate by age group in the BRFSS 2015 dataset?",
        "answer": "Diabetes/prediabetes prevalence by age group: " + "; ".join(age_lines) + ".",
    })

    # 4. Prevalence by general health self-rating
    genhlth_lines = []
    for code in sorted(df["GenHlth"].dropna().unique()):
        label = GENHLTH_MAP.get(int(code), f"code {int(code)}")
        subset = df[df["GenHlth"] == code]
        rate = pct(subset["Diabetes_binary"].sum(), len(subset))
        genhlth_lines.append(f"{label}: {rate}%")
    qa_pairs.append({
        "question": "How does self-reported general health relate to diabetes prevalence?",
        "answer": (
            "Diabetes/prediabetes prevalence by self-reported general health status: "
            + "; ".join(genhlth_lines) + "."
        ),
    })

    # 5. BMI comparison
    bmi_diabetic = round(diabetic["BMI"].mean(), 1)
    bmi_non_diabetic = round(non_diabetic["BMI"].mean(), 1)
    qa_pairs.append({
        "question": "What is the average BMI difference between people with and without diabetes in this dataset?",
        "answer": (
            f"In the BRFSS 2015 dataset, respondents with diabetes or prediabetes had an average BMI of "
            f"{bmi_diabetic}, compared to {bmi_non_diabetic} for respondents without diabetes."
        ),
    })

    # 6. Top correlated features (matches 01_eda.ipynb output)
    correlations = df.corr(numeric_only=True)["Diabetes_binary"].drop("Diabetes_binary").sort_values(ascending=False)
    top5 = correlations.head(5)
    top5_lines = [f"{feat} (r={val:.3f})" for feat, val in top5.items()]
    qa_pairs.append({
        "question": "Which health indicators are most strongly correlated with diabetes in the BRFSS 2015 dataset?",
        "answer": (
            "The features most strongly correlated with diabetes/prediabetes status, ranked by Pearson "
            "correlation coefficient, are: " + "; ".join(top5_lines) + "."
        ),
    })

    return qa_pairs


def main():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"CSV tidak ditemukan di {CSV_PATH} — cek path relatif terhadap lokasi script/notebook")

    df = pd.read_csv(CSV_PATH)
    qa_pairs = build_qa_pairs(df)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(qa_pairs, f, indent=2, ensure_ascii=False)

    print(f"Generated {len(qa_pairs)} stats QA pairs")
    print(f"Saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()