"""Optional benchmark plots.

Matplotlib is imported lazily; if it is not installed the functions degrade
gracefully (returning an empty list) so the rest of the pipeline and the test
suite run fine offline without the dependency.
"""

from pathlib import Path

from app.evaluation.metrics import CLASSES
from app.evaluation.schemas import BenchmarkReport


def _matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")  # headless backend
        import matplotlib.pyplot as plt

        return plt
    except Exception:  # noqa: BLE001 - any import/backend failure disables plots
        return None


def generate_plots(reports: list[BenchmarkReport], output_dir: Path) -> list[Path]:
    """Generate confusion-matrix, accuracy, and latency plots.

    Args:
        reports: One or more benchmark reports (comparison plots use all of
            them; the confusion matrix uses the first).
        output_dir: Directory to write PNG files into.

    Returns:
        Paths of the generated plots (empty if matplotlib is unavailable or
        there are no results to plot).
    """
    plt = _matplotlib()
    if plt is None or not reports:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    created.append(_plot_confusion(plt, reports[0], output_dir))
    created.append(_plot_accuracy(plt, reports, output_dir))
    created.append(_plot_latency(plt, reports, output_dir))
    return created


def _plot_confusion(plt, report: BenchmarkReport, output_dir: Path) -> Path:
    labels = [*CLASSES, "none"]
    matrix = [
        [report.metrics.confusion_matrix.get(row, {}).get(col, 0) for col in labels]
        for row in CLASSES
    ]

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("expected")
    ax.set_title(f"Confusion matrix ({report.config.strategy})")
    for i in range(len(CLASSES)):
        for j in range(len(labels)):
            ax.text(j, i, str(matrix[i][j]), ha="center", va="center")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    path = output_dir / "confusion_matrix.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _plot_accuracy(plt, reports: list[BenchmarkReport], output_dir: Path) -> Path:
    names = [r.config.strategy for r in reports]
    accuracy = [r.metrics.accuracy for r in reports]
    macro_f1 = [r.metrics.macro_f1 for r in reports]

    x = range(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([i - width / 2 for i in x], accuracy, width, label="accuracy")
    ax.bar([i + width / 2 for i in x], macro_f1, width, label="macro F1")
    ax.set_xticks(list(x), names)
    ax.set_ylim(0, 1)
    ax.set_title("Accuracy / macro F1 by strategy")
    ax.legend()
    fig.tight_layout()
    path = output_dir / "accuracy_comparison.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _plot_latency(plt, reports: list[BenchmarkReport], output_dir: Path) -> Path:
    names = [r.config.strategy for r in reports]
    mean = [r.metrics.latency_ms_mean for r in reports]
    p95 = [r.metrics.latency_ms_p95 for r in reports]

    x = range(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([i - width / 2 for i in x], mean, width, label="mean")
    ax.bar([i + width / 2 for i in x], p95, width, label="p95")
    ax.set_xticks(list(x), names)
    ax.set_ylabel("latency (ms)")
    ax.set_title("Routing latency by strategy")
    ax.legend()
    fig.tight_layout()
    path = output_dir / "latency_comparison.png"
    fig.savefig(path)
    plt.close(fig)
    return path
