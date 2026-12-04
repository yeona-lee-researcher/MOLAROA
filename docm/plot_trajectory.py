"""Plot original cardiometabolic model estimates, with the survey year as x-axis."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd


def plot(population, destination):
    palette = {"all":"#173c3b", "NHW":"#53817c", "NHB":"#ad5a35", "Hisp":"#64719b"}
    labels = {"all":"All", "NHW":"Non-Hispanic White", "NHB":"Non-Hispanic Black", "Hisp":"Hispanic"}
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8), layout="constrained")
    for axis, (outcome, title) in zip(axes, [("CVD_history", "Ever had cardiovascular disease"),
                                          ("All_Deaths", "Cumulative mortality")]):
        data = population[population.Outcome == outcome]
        for group, color in palette.items():
            frame = data[data.RE == group].sort_values("Year")
            axis.plot(frame.Year, frame["mean"], color=color, label=labels[group], marker="o", ms=3.5)
        axis.set_title(title, loc="left", fontsize=11)
        axis.set_xlabel("Simulation year")
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Survey-weighted proportion")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False, fontsize=8.8)
    fig.savefig(destination, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[1] / "results" / "docm"
    plot(pd.read_csv(folder / "population.csv"), folder / "trajectory.png")
