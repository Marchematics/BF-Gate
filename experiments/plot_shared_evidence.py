"""Plot the six largest training budgets in the matched Markov comparison."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("curves", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = pd.concat([pd.read_csv(path) for path in args.curves])
    data = data[data.training_examples >= 16384]
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "font.size": 9, "pdf.fonttype": 42, "axes.linewidth": .55})
    fig, axes = plt.subplots(1, 4, sharey=True, figsize=(7, 2.03))
    fig.subplots_adjust(left=.087, bottom=.262, top=.743, right=.985, wspace=.18)
    styles = [("passive", "Query", "#319C80", "v", "-"),
              ("natural_id", "Natural relation", "#E57650", "^", "--"),
              ("balanced", "Balanced relation", "#657FBE", "s", "-.")]
    if "crossed" in data.channel.values:
        styles.insert(1, ("crossed", "Crossed", "#8E5486", "D", ":"))
    for k, (ax, m) in enumerate(zip(axes, [8, 32, 64, 128])):
        for key, label, color, marker, ls in styles:
            group = data[(data.M == m) & (data.channel == key)].groupby("training_examples").action_r2
            mean, se = group.mean(), group.sem()
            assert (group.count() == 12).all() and len(mean) == 6
            x = mean.index.to_numpy()/1024
            y, err = mean.to_numpy(), se.to_numpy()
            ax.fill_between(x, y-err, y+err, color=color, alpha=.18, lw=0)
            ax.plot(x, y, color=color, marker=marker, ms=3.5, lw=1.05, ls=ls, label=label)
        ax.set_xscale("log", base=2)
        ax.set_xlim(12,660)
        ax.set_ylim(-.34,1.04)
        ax.set_xticks([16,64,256,512], ["16","64","256","512"])
        ax.set_yticks([0,.5,1],["0","0.5","1"])
        ax.set_title(f"({chr(97+k)}) $M={m}$", pad=3, fontsize=9)
        ax.grid(axis="x",color="#bbbbbb",ls=":",lw=.5)
        ax.tick_params(direction="in", length=2.4, pad=3)
        ax.axhline(.5, color=".42", ls=":", lw=.7, zorder=0)
        ax.axhline(0, color=".6", lw=.5, zorder=0)
    axes[0].set_ylabel("Action recovery", labelpad=2)
    fig.text(.53,.032,"Training pairs (units of 1,024)",ha="center")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=len(styles),
               frameon=False, borderaxespad=0, handlelength=1.8, columnspacing=1.25)
    fig.savefig(args.output)


if __name__ == "__main__":
    main()
