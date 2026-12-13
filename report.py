"""Turn results/*.json into results/summary.md and four figures. Usage: python report.py [model ...]"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import ols, zscore

INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230"
DIRECTIONS = {"truth_mm": "truth, mass-mean", "truth_lr": "truth, logistic", "likely_mm": "control: text likelihood",
              "numbers_mm": "control: numbers", "moral_mm": "control: moral", "random": "control: random"}
OUT = Path("results")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "axes.edgecolor": "#c2c2c2", "axes.axisbelow": True, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
                     "legend.frameon": False, "axes.titlesize": 9.5, "axes.titlelocation": "left"})


def ci(x):
    return "{:.2f} [{:.2f}, {:.2f}]".format(*x)


def interventions(r, dataset):
    """{direction: {"false_to_true": [est, low, high], ...}}; random directions become their mean and range."""
    d = r["interventions"][dataset]
    rand = [v for k, v in d.items() if k.startswith("random_")]
    out = {k: v for k, v in d.items() if k in DIRECTIONS}
    out["random"] = {k: [f([v[k][0] for v in rand]) for f in (np.mean, min, max)] for k in ("false_to_true", "true_to_false")}
    out["random"]["answer_mass"] = np.mean([v["answer_mass"] for v in rand], axis=0)
    return out


def summary(results):
    lines = ["# Results", "", "Brackets are 95% bootstrap intervals over training cities and evaluation items "
             "(for random directions, the range over five draws). `truth` and `belief` are slopes of the standardised "
             "score on truth (0/1) and on the share of survey respondents who endorse the statement."]

    def table(title, header, rows):
        lines.extend(["", f"## {title}", "", "| " + " | ".join(header) + " |", "|" + " --- |" * len(header)])
        lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)

    M, main = results.items(), ("auroc_discordant", "truth", "belief")
    names = {"MM": "mass-mean", "LR": "logistic", "LDA": "LDA", "model": "model's own answer"}
    table("Truth against belief", ["Model", "Layer", "Score", "AUROC, discordant", "truth", "belief", "truth (adj.)", "belief (adj.)"],
          [[m, f"{r['layer']}/{r['num_layers']}", n] + [ci(r["truth_belief"]["subsets"]["all"][p][k])
            for k in (*main, "truth_adj", "belief_adj")] for m, r in M for p, n in names.items()])
    table("Subsets of statements, mass-mean probe", ["Model", "Subset", "n", "Discordant", "AUROC, discordant", "truth", "belief"],
          [[m, s, v["n"], v["n_discordant"]] + [ci(v["MM"][k]) for k in main]
           for m, r in M for s, v in r["truth_belief"]["subsets"].items()])
    table("Statement minus its negation", ["Model", "Score", "truth", "belief", "Sign matches truth, discordant"],
          [[m, names[p]] + [ci(v[k]) for k in ("truth", "belief", "acc_discordant")]
           for m, r in M for p, v in r["truth_belief"]["pairs"].items()])
    table("Controlling for the model's own answer", ["Model", "Score", "truth", "belief", "model's answer"],
          [[m, names[p]] + [ci(v[k]) for k in ("truth", "belief", "model_answer")]
           for m, r in M for p, v in r["truth_belief"]["given_model"].items()])
    for d in ("sp_en_trans", "truth_belief", "moral"):
        table(f"Interventions on {d} (NIE)", ["Model", "Direction", "False to true", "True to false", "P(TRUE) + P(FALSE) after"],
              [[m, DIRECTIONS[k], ci(v["false_to_true"]), ci(v["true_to_false"]), "{:.2f} / {:.2f}".format(*v["answer_mass"])]
               for m, r in M for k, v in interventions(r, d).items()])
    table("Directions: cosine with truth, mass-mean (length)", ["Model", *list(DIRECTIONS.values())[:-1]],
          [[m] + [f"{r['cosine_with_truth'][k]:.2f} ({r['norm'][k]:.1f})" for k in list(DIRECTIONS)[:-1]] for m, r in M])
    table("Transfer accuracy", ["Model", "Dataset", *list(names.values())[:3]],
          [[m, d] + [ci(v[p]["acc"]) for p in ("MM", "LR", "LDA")] for m, r in M for d, v in r["transfer"].items()])
    table("Moral statements (AUROC)", ["Model", *names.values()], [[m] + [ci(r["moral"][p]["auroc"]) for p in names] for m, r in M])
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")


def save(fig, name, legend_ax=None):
    handles, labels = (legend_ax or fig.axes[0]).get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(handles))
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def dots(ax, y, values, color, marker, label):
    est, lo, hi = np.array(values).T
    ax.hlines(y, lo, hi, color=color, lw=2)
    ax.plot(est, y, marker, color=color, ms=7, mec="white", label=label)


def figures(results):
    n = len(results)
    tb = pd.read_csv("data/truth_belief_statements.csv")
    keep = tb.belief_measured == 1
    truth, belief = tb.label[keep].values, tb.belief[keep].values

    fig, axes = plt.subplots(1, n, figsize=(3.1 * n, 3.9), sharex=True, squeeze=False, layout="constrained")
    for ax, (name, r) in zip(axes[0], results.items()):
        z = zscore(np.array(r["statement_scores"]["MM"])[keep])
        b = ols(z, truth, belief)
        for y, color, marker, label in ((1, BLUE, "o", "true statement"), (0, ORANGE, "s", "false statement")):
            ax.scatter(100 * belief[truth == y], z[truth == y], s=30, c=color, marker=marker, ec="white", lw=.7, label=label)
            at0 = z.mean() - b @ [truth.mean(), belief.mean()] + b[0] * y
            ax.plot([0, 100], [at0, at0 + b[1]], color=color, lw=2)
        ax.set(title=f"{name}\nlayer {r['layer']}/{r['num_layers']}", xlabel="respondents who endorse it (%)")
    axes[0, 0].set_ylabel("truth-probe score (SD)")
    save(fig, "fig1_truth_vs_belief")

    y = np.arange(n)[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(11, 1.5 + .55 * n), sharey=True, layout="constrained")
    for ax, (key, title, ref) in zip(axes, (("auroc_discordant", "AUROC against truth,\ndiscordant statements", .5),
                                            ("truth", "Slope on truth", 0), ("belief", "Slope on belief", 0))):
        ax.axvline(ref, color=MUTED, lw=1)
        for p, color, marker, label, dy in (("MM", BLUE, "o", "truth probe (mass-mean)", .15),
                                            ("model", MUTED, "D", "model's own TRUE/FALSE answer", -.15)):
            dots(ax, y + dy, [r["truth_belief"]["subsets"]["all"][p][key] for r in results.values()], color, marker, label)
        ax.set(title=title, ylim=(-.5, n - .5))
        ax.set_yticks(y, results, color=INK)
    save(fig, "fig2_coefficients")

    y = np.arange(len(DIRECTIONS))[::-1]
    fig, axes = plt.subplots(1, n, figsize=(1.5 + 2.5 * n, 3.9), sharey=True, sharex=True, squeeze=False, layout="constrained")
    for ax, (name, r) in zip(axes[0], results.items()):
        for key, color, marker, label, dy in (("false_to_true", BLUE, "o", "added to false statements", .15),
                                              ("true_to_false", ORANGE, "s", "subtracted from true statements", -.15)):
            dots(ax, y + dy, [interventions(r, "sp_en_trans")[d][key] for d in DIRECTIONS], color, marker, label)
        ax.set(title=f"{name}\nlayers {r['start']} to {r['layer']}", xlabel="NIE (0 = none, 1 = full flip)")
        ax.set_yticks(y, DIRECTIONS.values(), color=INK)
    save(fig, "fig3_interventions")

    fig, axes = plt.subplots(1, n, figsize=(3.1 * n, 3.4), sharey=True, squeeze=False, layout="constrained")
    for ax, (name, r) in zip(axes[0], results.items()):
        sweep = pd.DataFrame(r["layer_sweep"])
        ax.axhline(0, color=MUTED, lw=1)
        ax.axvline(r["layer"], color=MUTED, lw=1, ls=":")
        ax.plot(sweep.layer, sweep.truth, "-o", color=BLUE, ms=5, mec="white", label="slope on truth")
        ax.plot(sweep.layer, sweep.belief, "-s", color=ORANGE, ms=5, mec="white", label="slope on belief")
        ax.set(title=name, xlabel="layer (dotted: probe layer)")
    save(fig, "fig4_layers")


if __name__ == "__main__":
    models = sys.argv[1:] or sorted(p.stem for p in OUT.glob("*.json"))
    results = {m: json.loads((OUT / f"{m}.json").read_text()) for m in models}
    summary(results)
    figures(results)
