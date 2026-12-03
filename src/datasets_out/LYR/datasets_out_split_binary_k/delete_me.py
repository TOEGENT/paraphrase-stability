import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

path = r"src\datasets_out\LYR\datasets_out_split_binary_k\test.parquet"
df = pd.read_parquet(path)

print("=" * 80)
print("1. БАЗОВАЯ ИНФОРМАЦИЯ")
print("=" * 80)
print(f"shape: {df.shape}")
print(f"columns: {list(df.columns)}")
print(f"dtypes:\n{df.dtypes}")
print(f"\nN unique: {df['N'].unique()}")
print(f"k min/max: {df['k'].min()} / {df['k'].max()}")
print(f"k_over_N min/max: {df['k_over_N'].min()} / {df['k_over_N'].max()}")
print(f"correct_answer: notna={df['correct_answer'].notna().sum()}, "
      f"na={df['correct_answer'].isna().sum()}")
print(f"correct_answer unique: {sorted(df['correct_answer'].dropna().unique())}")

print("\n" + "=" * 80)
print("2. СРАВНЕНИЕ correct_answer С РАЗНЫМИ ПОРОГАМИ")
print("=" * 80)

ca = df["correct_answer"]
mask_notna = ca.notna()
sub = df.loc[mask_notna].copy()

print(f"Строк с непустым correct_answer: {len(sub)} из {len(df)}")

candidates = {
    "k/N >= 0.51": (sub["k_over_N"] >= 0.51).astype(float),
    "k/N >  0.51": (sub["k_over_N"] >  0.51).astype(float),
    "k/N >= 0.50": (sub["k_over_N"] >= 0.50).astype(float),
    "k == N (S=1.0)": (sub["k"] == sub["N"]).astype(float),
    "k >= ceil(0.51*N)": (sub["k"] >= np.ceil(0.51 * sub["N"])).astype(float),
}

for name, pred in candidates.items():
    agree = (pred == sub["correct_answer"]).mean()
    tp = int(((pred == 1) & (sub["correct_answer"] == 1)).sum())
    fp = int(((pred == 1) & (sub["correct_answer"] == 0)).sum())
    fn = int(((pred == 0) & (sub["correct_answer"] == 1)).sum())
    tn = int(((pred == 0) & (sub["correct_answer"] == 0)).sum())
    print(f"\n{name}:")
    print(f"  agreement = {agree:.4f}  ({agree*100:.2f}%)")
    print(f"  TP={tp} FP={fp} FN={fn} TN={tn}")
    print(f"  pred positive_rate = {pred.mean():.4f}")
    print(f"  true positive_rate = {sub['correct_answer'].mean():.4f}")

print("\n" + "=" * 80)
print("3. CROSSTAB: correct_answer vs (k == N)")
print("=" * 80)
print(pd.crosstab(sub["correct_answer"], (sub["k"] == sub["N"]).rename("k_eq_N"),
                  margins=True))

print("\n" + "=" * 80)
print("4. CROSSTAB: correct_answer vs (k/N >= 0.51)")
print("=" * 80)
print(pd.crosstab(sub["correct_answer"], (sub["k_over_N"] >= 0.51).rename("ge_051"),
                  margins=True))

print("\n" + "=" * 80)
print("5. РАСПРЕДЕЛЕНИЕ correct_answer ПО k")
print("=" * 80)
print(pd.crosstab(sub["k"], sub["correct_answer"], margins=True))

print("\n" + "=" * 80)
print("6. ДОЛИ ПО stratify_col")
print("=" * 80)
print(sub.groupby("stratify_col")["correct_answer"].agg(["count", "mean"]).rename(
    columns={"mean": "positive_rate"}))

print("\n" + "=" * 80)
print("7. positive_rate_true ПО ВСЕМ СТРОКАМ И ПО НЕПУСТЫМ")
print("=" * 80)
print(f"correct_answer.mean() по всем строкам (NaN как есть): {ca.mean():.4f}")
print(f"correct_answer.mean() по непустым:                   {sub['correct_answer'].mean():.4f}")
print(f"доля k == N по всем строкам:                          {(df['k'] == df['N']).mean():.4f}")
print(f"доля k/N >= 0.51 по всем строкам:                     {(df['k_over_N'] >= 0.51).mean():.4f}")

print("\n" + "=" * 80)
print("8. СТРОКИ, ГДЕ correct_answer РАСХОДИТСЯ С (k == N)")
print("=" * 80)
mismatch = sub[(sub["k"] == sub["N"]).astype(float) != sub["correct_answer"]]
print(f"Количество расхождений: {len(mismatch)}")
if len(mismatch):
    print(mismatch[["k", "N", "k_over_N", "correct_answer", "stratify_col"]].head(20))

print("\n" + "=" * 80)
print("9. СТРОКИ, ГДЕ correct_answer РАСХОДИТСЯ С (k/N >= 0.51)")
print("=" * 80)
mismatch2 = sub[(sub["k_over_N"] >= 0.51).astype(float) != sub["correct_answer"]]
print(f"Количество расхождений: {len(mismatch2)}")
if len(mismatch2):
    print(mismatch2[["k", "N", "k_over_N", "correct_answer", "stratify_col"]].head(20))

print("\n" + "=" * 80)
print("10. СВОДКА: NaN vs НЕ-NaN В correct_answer")
print("=" * 80)
df["has_answer"] = df["correct_answer"].notna()
summary = df.groupby("has_answer").agg(
    n=("k", "size"),
    k_mean=("k", "mean"),
    k_over_N_mean=("k_over_N", "mean"),
    share_k_eq_N=("k", lambda s: (s == df.loc[s.index, "N"]).mean()),
)
print(summary)