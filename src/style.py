"""One look for every chart: the same colours and text sizes in the notebook, the repository and the report."""
import matplotlib.pyplot as plt

NORMAL, FAULTY, NEUTRAL, SECOND = "#2E75B6", "#D1495B", "#44546A", "#8FA9C4"
COLOURS = {0: NORMAL, 1: FAULTY}
LABELS = {0: "Normal", 1: "Faulty"}
NAMES = {"Engine_RPM": "Engine speed (rpm)", "Lub_Oil_Pressure": "Oil pressure", "Fuel_Pressure": "Fuel pressure",
         "Coolant_Pressure": "Coolant pressure", "Lub_Oil_Temperature": "Oil temperature (°C)",
         "Coolant_Temperature": "Coolant temperature (°C)"}
WIDTH = 6.7      # inches: the text width of an A4 page, so nothing is shrunk when it is printed


def use_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 220, "savefig.bbox": "tight", "font.size": 9.5, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 9, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": "#E4E7EB", "grid.linewidth": 0.8})
