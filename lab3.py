from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from sklearn.datasets import load_iris

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
CSV = OUT / "csv"
PNG = OUT / "png"
HTML = OUT / "html"
COLORS = ["#245c99", "#c16a26", "#39836c"]
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
SPECIES = ["setosa", "versicolor", "virginica"]
LABELS = [
    "Длина чашелистика",
    "Ширина чашелистика",
    "Длина лепестка",
    "Ширина лепестка",
]


def save_csv(frame, name, index=False):
    frame.to_csv(
        CSV / (name + ".csv"), index=index, encoding="utf-8", float_format="%.17g"
    )


def save_plot(fig, name):
    fig.savefig(PNG / (name + ".png"), dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_html(fig, name):
    fig.write_html(HTML / (name + ".html"), include_plotlyjs=True, full_html=True)


def stats(x):
    x = np.asarray(x)
    q1, q3 = np.quantile(x, [0.25, 0.75], method="linear")
    return dict(
        n=len(x),
        min=x.min(),
        max=x.max(),
        mean=x.mean(),
        median=np.median(x),
        std=x.std(ddof=1),
        q25=q1,
        q75=q3,
        range=np.ptp(x),
        iqr=q3 - q1,
    )


def describe(data):
    return pd.DataFrame(
        [{"sample": name, **stats(values)} for name, values in data.items()]
    )


def ecdf(x, left, right):
    values, counts = np.unique(x, return_counts=True)
    return np.r_[left, values, right], np.r_[0, counts.cumsum() / len(x), 1]


def ecdf_chart(data, title, xlabel, filename, threshold=None, interactive=False):
    lo = min(np.min(x) for x in data.values())
    hi = max(np.max(x) for x in data.values())
    pad = (hi - lo) * 0.045
    fig, ax = plt.subplots(figsize=(8.5, 4.3), layout="constrained")
    p = go.Figure() if interactive else None
    for (name, x), color in zip(data.items(), COLORS):
        xx, yy = ecdf(x, lo - pad, hi + pad)
        median = np.median(x)
        ax.step(xx, yy, where="post", color=color, label=f"{name} (Me={median:.3f})")
        ax.axvline(median, color=color, ls=":", alpha=0.85)
        if interactive:
            p.add_trace(
                go.Scatter(
                    x=xx,
                    y=yy,
                    name=f"{name} (Me={median:.3f})",
                    mode="lines",
                    line=dict(shape="hv", color=color),
                )
            )
            p.add_vline(x=float(median), line_dash="dot", line_color=color)
        if threshold is not None:
            fraction = np.mean(x <= threshold)
            ax.scatter(threshold, fraction, color=color, zorder=4)
            if interactive:
                p.add_trace(
                    go.Scatter(
                        x=[threshold],
                        y=[fraction],
                        mode="markers",
                        marker=dict(color=color, size=10),
                        showlegend=False,
                    )
                )
    ax.axhline(0.5, color="#777777", ls="--", lw=1)
    if interactive:
        p.add_hline(y=0.5, line_dash="dash", line_color="#777777")
    if threshold is not None:
        ax.axvline(threshold, color="#222222", ls="--", lw=1, label="4 см")
        if interactive:
            p.add_vline(
                x=threshold,
                line_dash="dash",
                line_color="#222222",
                annotation_text="4 см",
            )
    ax.set(title=title, xlabel=xlabel, ylabel="Накопленная доля", ylim=(-0.025, 1.025))
    ax.grid(alpha=0.16)
    ax.legend(loc="lower right")
    save_plot(fig, filename)
    if interactive:
        p.update_layout(
            title=title,
            xaxis_title=xlabel,
            yaxis_title="Накопленная доля",
            yaxis_range=[-0.025, 1.025],
        )
        save_html(p, filename)


def main():
    for d in [CSV, PNG, HTML]:
        d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(67)
    a = rng.normal(0, 1, 1000)
    b = rng.uniform(-3, 3, 1000)
    c = np.r_[rng.normal(-2, 0.5, 500), rng.normal(2, 0.5, 500)]
    rng.shuffle(c)
    synth = {"A": a, "B": b, "C": c}
    save_csv(pd.DataFrame(synth), "synthetic_samples")
    raw = load_iris(as_frame=True)
    iris = raw.data.copy()
    iris.columns = FEATURES
    iris["species"] = raw.target.map(dict(enumerate(raw.target_names)))
    save_csv(iris, "iris")
    save_csv(iris.head(), "iris_first5")
    save_csv(
        pd.DataFrame(
            {
                "column": iris.columns,
                "dtype": iris.dtypes.astype(str).values,
                "missing": iris.isna().sum().values,
            }
        ),
        "iris_schema",
    )
    counts = iris.species.value_counts().reindex(SPECIES)
    count_table = pd.DataFrame(
        {
            "species": counts.index,
            "n": counts.values,
            "proportion": counts.values / len(iris),
        }
    )
    save_csv(count_table, "iris_counts")
    ss = describe(synth)
    si = describe({k: iris[k] for k in FEATURES})
    groups = {
        s: iris.loc[iris.species == s, "petal_length"].to_numpy() for s in SPECIES
    }
    sg = describe(groups)
    save_csv(ss, "synthetic_stats")
    save_csv(si, "iris_stats")
    save_csv(sg, "petal_by_species")
    ordered = np.sort(a)
    save_csv(
        pd.DataFrame({"first5": ordered[:5], "last5": ordered[-5:]}), "a_sorted_ends"
    )
    save_csv(pd.DataFrame({"A_sorted": ordered}), "a_sorted")
    lo = min(x.min() for x in synth.values())
    hi = max(x.max() for x in synth.values())
    edges = np.linspace(lo, hi, 21)
    fig, axes = plt.subplots(
        1, 3, figsize=(12, 3.6), sharex=True, sharey=True, layout="constrained"
    )
    fig.suptitle("Гистограммы A, B, C — 20 общих интервалов")
    for ax, (name, x), color in zip(axes, synth.items(), COLORS):
        ax.hist(x, bins=edges, color=color, alpha=0.8, edgecolor="white")
        ax.axvline(x.mean(), color="#222222", ls="--", label="Среднее")
        ax.axvline(np.median(x), color="#ad3152", ls=":", lw=2, label="Медиана")
        ax.set(title=name, xlabel="Значение (безразм.)")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Число наблюдений")
    save_plot(fig, "01_histograms")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharex=True, layout="constrained")
    fig.suptitle("Выборка C: влияние числа интервалов")
    for ax, n in zip(axes, [5, 15, 40]):
        ax.hist(
            c,
            bins=np.linspace(c.min(), c.max(), n + 1),
            color=COLORS[2],
            edgecolor="white",
        )
        ax.set(
            title=f"{n} интервалов",
            xlabel="Значение (безразм.)",
            ylabel="Число наблюдений",
        )
    save_plot(fig, "02_bins")
    fig, ax = plt.subplots(figsize=(7.5, 3.6), layout="constrained")
    bars = ax.bar(SPECIES, counts, color=COLORS, width=0.58)
    ax.bar_label(bars, labels=[f"{n} ({n/len(iris):.1%})" for n in counts], padding=4)
    ax.set(
        title="Количество растений каждого вида",
        xlabel="Вид Iris",
        ylabel="Число растений",
        ylim=(0, 60),
    )
    save_plot(fig, "03_species")
    fig, ax = plt.subplots(figsize=(7.5, 3.7), layout="constrained")
    bp = ax.boxplot(
        list(groups.values()),
        tick_labels=SPECIES,
        whis=1.5,
        patch_artist=True,
        medianprops={"color": "#222", "linewidth": 2},
    )
    for patch, color in zip(bp["boxes"], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    ax.set(
        title="Длина лепестка по видам", xlabel="Вид Iris", ylabel="Длина лепестка, см"
    )
    ax.grid(axis="y", alpha=0.2)
    save_plot(fig, "04_boxplot")
    fig, ax = plt.subplots(figsize=(7.6, 4.4), layout="constrained")
    p = go.Figure()
    for s, color in zip(SPECIES, COLORS):
        g = iris[iris.species == s]
        ax.scatter(g.petal_length, g.petal_width, c=color, label=s, s=25, alpha=0.78)
        p.add_trace(
            go.Scatter(
                x=g.petal_length,
                y=g.petal_width,
                mode="markers",
                name=s,
                marker=dict(color=color, opacity=0.78),
            )
        )
    ax.set(
        title="Связь длины и ширины лепестка",
        xlabel="Длина лепестка, см",
        ylabel="Ширина лепестка, см",
    )
    ax.legend()
    ax.grid(alpha=0.2)
    save_plot(fig, "05_scatter")
    p.update_layout(
        title="Связь длины и ширины лепестка",
        xaxis_title="Длина лепестка, см",
        yaxis_title="Ширина лепестка, см",
    )
    save_html(p, "05_scatter")
    corr = iris[FEATURES].corr(method="pearson")
    save_csv(corr, "iris_correlations", index=True)
    fig, ax = plt.subplots(figsize=(7.8, 4.6), layout="constrained")
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    short = ["Дл. чашел.", "Шир. чашел.", "Дл. лепест.", "Шир. лепест."]
    ax.set_xticks(range(4), short, rotation=20, ha="right")
    ax.set_yticks(range(4), short)
    for i in range(4):
        for j in range(4):
            v = corr.iloc[i, j]
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                color="white" if abs(v) > 0.65 else "#222",
            )
    ax.set(title="Корреляционная матрица Пирсона", xlabel="Признак", ylabel="Признак")
    fig.colorbar(im, ax=ax, label="r (безразм.)")
    save_plot(fig, "06_heatmap")
    p = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=LABELS,
            y=LABELS,
            zmin=-1,
            zmax=1,
            colorscale="RdBu",
            reversescale=True,
            texttemplate="%{z:.2f}",
            colorbar=dict(title="r"),
        )
    )
    p.update_layout(
        title="Корреляционная матрица Пирсона",
        xaxis_title="Признак",
        yaxis_title="Признак",
        width=900,
        height=650,
        margin=dict(l=190, b=150),
    )
    p.update_xaxes(tickangle=-25)
    p.update_yaxes(autorange="reversed")
    save_html(p, "06_heatmap")
    pairs = [(a, b) for i, a in enumerate(FEATURES) for b in FEATURES[i + 1 :]]
    pair = max(pairs, key=lambda p: abs(corr.loc[p[0], p[1]]))
    save_csv(
        pd.DataFrame(
            [
                {
                    "feature1": pair[0],
                    "feature2": pair[1],
                    "r": corr.loc[pair[0], pair[1]],
                }
            ]
        ),
        "max_correlation",
    )
    ecdf_chart(
        synth,
        "Эмпирические функции распределения A, B, C",
        "Значение (безразм.)",
        "07_ecdf_synthetic",
    )
    ecdf_chart(
        groups,
        "Эмпирические функции распределения длины лепестка",
        "Длина лепестка, см",
        "08_ecdf_iris",
        threshold=4,
        interactive=True,
    )
    frac = pd.DataFrame(
        [
            {
                "species": s,
                "n": len(x),
                "count_le_4": int(np.sum(x <= 4)),
                "fraction": np.mean(x <= 4),
            }
            for s, x in groups.items()
        ]
    )
    save_csv(frac, "iris_le_4")
    x = groups["versicolor"]
    resamples = rng.choice(x, size=(1000, len(x)), replace=True)
    boot = pd.DataFrame(
        {
            "replicate": np.arange(1, 1001),
            "mean": resamples.mean(axis=1),
            "median": np.median(resamples, axis=1),
        }
    )
    save_csv(boot, "bootstrap_replicates")
    bs = describe({"mean": boot["mean"], "median": boot["median"]})
    bs["original"] = [x.mean(), np.median(x)]
    save_csv(bs, "bootstrap_stats")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    fig.suptitle("Бутстреп: versicolor, 1000 повторений")
    for ax, col, label, original, color in zip(
        axes, ["mean", "median"], ["Среднее", "Медиана"], bs.original, COLORS
    ):
        ax.hist(boot[col], bins=20, color=color, alpha=0.85, edgecolor="white")
        ax.axvline(
            original,
            color="#222",
            ls="--",
            lw=1.5,
            label=f"Исходное: {original:.3f} см",
        )
        ax.set(title=label, xlabel=f"{label}, см", ylabel="Число повторений")
        ax.legend(fontsize=9)
    save_plot(fig, "09_bootstrap")
    print("Размер Iris:", iris.shape)
    print(iris.head())
    print(iris.dtypes)
    print(iris.isna().sum())
    print(count_table)
    print(ss)
    print(si)
    print(sg)
    print("Максимальное стандартное отклонение:", ss.loc[ss["std"].idxmax(), "sample"])
    print("Максимальный IQR:", si.loc[si["iqr"].idxmax(), "sample"])
    print("Первые и последние пять элементов A:", ordered[:5], ordered[-5:])
    print(corr)
    print("Максимальная корреляция:", pair, corr.loc[pair[0], pair[1]])
    print(frac)
    print(bs)


if __name__ == "__main__":
    main()
