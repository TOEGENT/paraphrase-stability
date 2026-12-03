
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter


def analyze_k_stability(dataset_path: Path):
    path = Path(dataset_path)
    out_path = path.parent / "dataset_metrics"
    out_path.mkdir(parents=True, exist_ok=True)

    # Читаем данные из Parquet
    df = pd.read_parquet(path)

    k_data = df["k"].tolist()
    correct_data = df["correct_answer"].fillna(0).tolist()

    n_samples = len(k_data)
    unique_ks = sorted(set(k_data))

    # Текстовая аналитика
    report_lines = []
    report_lines.append(f"Всего примеров: {n_samples}")
    report_lines.append(f"Уникальные значения k: {unique_ks}")
    report_lines.append("")

    # Распределение k
    freqs = [k_data.count(k) for k in unique_ks]
    report_lines.append("Распределение k:")

    for k_val, freq in zip(unique_ks, freqs):
        report_lines.append(
            f"  k={k_val}: {freq} ({freq/n_samples*100:.1f}%)"
        )

    report_lines.append("")

    # Correct vs Incorrect
    correct_counts = Counter(correct_data)
    n_correct = sum(v for k, v in correct_counts.items() if k != 0)
    n_incorrect = correct_counts.get(0, 0)

    accuracy = n_correct / n_samples * 100 if n_samples > 0 else 0

    report_lines.append(f"Правильных: {n_correct} ({accuracy:.1f}%)")
    report_lines.append(f"Неправильных: {n_incorrect} ({100-accuracy:.1f}%)")
    report_lines.append("")

    # Accuracy by k
    report_lines.append("Точность по k:")
    k_accuracy = {}

    for k_val in unique_ks:
        indices = [i for i, k in enumerate(k_data) if k == k_val]

        if indices:
            correct_for_k = sum(
                1 for i in indices if correct_data[i] != 0
            )
            acc = correct_for_k / len(indices) * 100
            k_accuracy[k_val] = acc

            report_lines.append(
                f"  k={k_val}: {acc:.1f}% "
                f"({correct_for_k}/{len(indices)})"
            )

    # Сохраняем текст
    report_text = "\n".join(report_lines)
    (out_path / "report.txt").write_text(
        report_text, encoding="utf-8"
    )

    # График 1: scatter (example_number, k)
    plt.figure(figsize=(8, 5))
    plt.scatter(range(n_samples), k_data, s=1)
    plt.ylim(0, 25)
    plt.xlabel("ex_num")
    plt.ylabel("k")
    plt.title("k per example")
    plt.tight_layout()
    plt.savefig(out_path / "k_per_example.png", dpi=150)
    plt.close()

    # График 2: bar (unique_k, freq)
    plt.figure(figsize=(8, 5))
    plt.bar(unique_ks, freqs, width=0.8, edgecolor="black")
    plt.xlabel("unique_k")
    plt.ylabel("freq")
    plt.title("Distribution of k")
    plt.tight_layout()
    plt.savefig(out_path / "k_distribution.png", dpi=150)
    plt.close()

    # График 3: correct vs incorrect
    plt.figure(figsize=(6, 5))
    labels = [
        "Incorrect" if k == 0 else "Correct"
        for k in sorted(correct_counts.keys())
    ]
    values = [
        correct_counts[k]
        for k in sorted(correct_counts.keys())
    ]

    plt.bar(labels, values, edgecolor="black")
    plt.ylabel("count")
    plt.title("Correct vs Incorrect")
    plt.tight_layout()
    plt.savefig(out_path / "correct_incorrect.png", dpi=150)
    plt.close()

    # График 4: k distribution for correct answers
    plt.figure(figsize=(8, 5))
    k_correct = [
        k for k, c in zip(k_data, correct_data) if c != 0
    ]

    if k_correct:
        unique_ks_c = sorted(set(k_correct))
        freqs_c = [k_correct.count(k) for k in unique_ks_c]
        plt.bar(
            unique_ks_c, freqs_c,
            width=0.8, edgecolor="black", color="green"
        )

    plt.xlabel("unique_k")
    plt.ylabel("freq")
    plt.title("k distribution (correct)")
    plt.tight_layout()
    plt.savefig(out_path / "k_distribution_correct.png", dpi=150)
    plt.close()

    # График 5: k distribution for incorrect answers
    plt.figure(figsize=(8, 5))
    k_incorrect = [
        k for k, c in zip(k_data, correct_data) if c == 0
    ]

    if k_incorrect:
        unique_ks_i = sorted(set(k_incorrect))
        freqs_i = [k_incorrect.count(k) for k in unique_ks_i]
        plt.bar(
            unique_ks_i, freqs_i,
            width=0.8, edgecolor="black", color="red"
        )

    plt.xlabel("unique_k")
    plt.ylabel("freq")
    plt.title("k distribution (incorrect)")
    plt.tight_layout()
    plt.savefig(out_path / "k_distribution_incorrect.png", dpi=150)
    plt.close()

    # График 6: accuracy by k
    plt.figure(figsize=(8, 5))

    if k_accuracy:
        plt.bar(
            list(k_accuracy.keys()),
            list(k_accuracy.values()),
            width=0.8,
            edgecolor="black"
        )

    plt.xlabel("unique_k")
    plt.ylabel("accuracy (%)")
    plt.title("Accuracy by k")
    plt.tight_layout()
    plt.savefig(out_path / "accuracy_by_k.png", dpi=150)
    plt.close()

    print(f"Отчёт и графики сохранены в {out_path}")


if __name__ == "__main__":
    analyze_k_stability(
        Path("src/datasets_out/ag_news/raw_stability.parquet")
    )
