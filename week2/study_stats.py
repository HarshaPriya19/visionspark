"""Study-hour statistics and a two-rate gradient-descent comparison."""

import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "output.txt"
CHART_PATH = ROOT / "loss_curve.png"

# Example pairs from the Week 2 brief. The independent run changes the last hour.
SUPPLIED_HOURS = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
QUIZ_MARKS = [42.0, 48.0, 55.0, 62.0, 68.0, 74.0, 81.0, 88.0]
OUTLIER_HOURS = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 25.0]
CONSTANT_HOURS = [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0]
LEARNING_RATES = (0.01, 0.1)
STEPS = 100


def show(values) -> str:
    return "[" + ", ".join(f"{float(v):g}" for v in values) + "]"


def vector_stats(values):
    x = np.asarray(values, dtype=float)
    n = int(x.size)
    total = float(np.sum(x))
    mean = total / n
    ordered = np.sort(x)
    deviations = x - mean
    ss = float(np.dot(deviations, deviations))
    pop_var = ss / n
    sample_var = ss / (n - 1)
    return {
        "n": n,
        "values": x,
        "ordered": ordered,
        "sum": total,
        "mean": mean,
        "median": float(np.median(x)),
        "ss": ss,
        "pop_var": pop_var,
        "sample_var": sample_var,
        "pop_std": float(np.sqrt(pop_var)),
        "sample_std": float(np.sqrt(sample_var)),
    }


def print_vector_stats(title, values):
    stats = vector_stats(values)
    print(title)
    print(f"  values: {show(stats['values'])}")
    print(f"  n = {stats['n']}")
    print(f"  sum = {stats['sum']:.4f}")
    print(f"  mean = sum / n = {stats['mean']:.4f}")
    print(f"  ordered: {show(stats['ordered'])}")
    print(f"  median = {stats['median']:.4f}")
    print(f"  sum of squared deviations = {stats['ss']:.4f}")
    print(f"  population variance (divide by n) = {stats['pop_var']:.4f}")
    print(f"  sample variance (divide by n-1) = {stats['sample_var']:.4f}")
    print(f"  population standard deviation = {stats['pop_std']:.4f}")
    print(f"  sample standard deviation = {stats['sample_std']:.4f}")
    return stats


def print_paired(hours, marks):
    x = np.asarray(hours, dtype=float)
    y = np.asarray(marks, dtype=float)
    n = int(x.size)
    products = x * y
    dot = float(np.sum(products))
    cov = float(np.sum((x - np.mean(x)) * (y - np.mean(y))) / (n - 1))
    sx = float(np.std(x, ddof=1))
    sy = float(np.std(y, ddof=1))
    print("  products: " + ", ".join(f"{p:.1f}" for p in products))
    print(f"  dot product = sum(hours * marks) = {dot:.4f}")
    print(f"  sample covariance (divide by n-1) = {cov:.4f}")
    if sx == 0.0 or sy == 0.0:
        print("  correlation is undefined because a sample standard deviation is 0")
        print("  no division was performed")
        return
    corr = cov / (sx * sy)
    print(f"  sample standard deviations: hours {sx:.4f}, marks {sy:.4f}")
    print(f"  correlation = covariance / (s_hours * s_marks) = {corr:.6f}")
    print("  correlation here is linear association in this sample, not a causal effect")


def gradient_descent(hours, marks, learning_rate, steps=STEPS, max_loss=1e12):
    x = np.asarray(hours, dtype=float)
    y = np.asarray(marks, dtype=float)
    n = int(x.size)
    weight = 0.0
    bias = 0.0
    losses = []
    stopped = None
    for i in range(steps + 1):
        error = (weight * x + bias) - y
        loss = float(np.mean(error ** 2))
        losses.append(loss)
        if not np.isfinite(loss) or loss > max_loss:
            stopped = i
            break
        if i == steps:
            break
        weight -= learning_rate * (2.0 / n) * float(np.dot(error, x))
        bias -= learning_rate * (2.0 / n) * float(np.sum(error))
    return weight, bias, np.asarray(losses, dtype=float), stopped


def print_descent(title, hours, marks):
    print(title)
    print("  model: predicted marks = weight * hours + bias")
    print("  loss: mean squared error, start weight = 0, bias = 0")
    print("  gradients use the 2/n factor from mean squared error")
    runs = []
    for rate in LEARNING_RATES:
        weight, bias, losses, stopped = gradient_descent(hours, marks, rate)
        runs.append((rate, weight, bias, losses, stopped))
        if stopped is None:
            print(
                f"  learning rate {rate:g}: loss {losses[0]:.4f} -> {losses[-1]:.4f} "
                f"after {STEPS} iterations (weight {weight:.4f}, bias {bias:.4f})"
            )
        else:
            print(
                f"  learning rate {rate:g}: stopped at iteration {stopped} "
                f"when loss reached {losses[-1]:.4e}"
            )
            print("  the step size is too large for these unscaled inputs")
    return runs


def save_loss_plot(runs, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, (rate, _weight, _bias, losses, _stopped) in zip(axes, runs):
        ax.plot(np.arange(losses.size), losses, color="#4C78A8")
        ax.set_title(f"Learning rate {rate:g}")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Mean squared error")
    fig.suptitle("Loss against iteration")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_walkthrough():
    print("Walkthrough (supplied inputs)")
    print("Variance convention: population divides by n, sample divides by n-1.")
    print_vector_stats("Study hours", SUPPLIED_HOURS)
    print_vector_stats("Quiz marks", QUIZ_MARKS)
    print("Paired study hours and quiz marks")
    print_paired(SUPPLIED_HOURS, QUIZ_MARKS)
    return print_descent("Gradient descent on supplied inputs", SUPPLIED_HOURS, QUIZ_MARKS)


def run_independent():
    print("Independent task (last study hour changed from 5 to 25)")
    supplied = vector_stats(SUPPLIED_HOURS)
    outlier = print_vector_stats("Study hours with outlier", OUTLIER_HOURS)
    print("Comparison of the study-hour summaries")
    print(f"  mean   supplied {supplied['mean']:.4f}   outlier {outlier['mean']:.4f}")
    print(f"  median supplied {supplied['median']:.4f}   outlier {outlier['median']:.4f}")
    print(
        f"  population variance supplied {supplied['pop_var']:.4f}   "
        f"outlier {outlier['pop_var']:.4f}"
    )
    print(
        f"  sample variance supplied {supplied['sample_var']:.4f}   "
        f"outlier {outlier['sample_var']:.4f}"
    )
    print("Paired outlier hours and the same quiz marks")
    print_paired(OUTLIER_HOURS, QUIZ_MARKS)
    print_descent("Gradient descent on the outlier hours", OUTLIER_HOURS, QUIZ_MARKS)

    print("Constant vector")
    print_vector_stats("Constant study hours", CONSTANT_HOURS)
    print("Paired constant hours and quiz marks")
    print_paired(CONSTANT_HOURS, QUIZ_MARKS)


def run_all():
    supplied_runs = run_walkthrough()
    print()
    run_independent()
    save_loss_plot(supplied_runs, CHART_PATH)
    print()
    print(f"Wrote {CHART_PATH.name}")


def main():
    buffer = io.StringIO()

    class Tee:
        def write(self, text):
            sys.__stdout__.write(text)
            buffer.write(text)

        def flush(self):
            sys.__stdout__.flush()

    previous = sys.stdout
    sys.stdout = Tee()
    try:
        run_all()
    finally:
        sys.stdout = previous
    OUTPUT_PATH.write_text(buffer.getvalue(), encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH.name}")


if __name__ == "__main__":
    main()
