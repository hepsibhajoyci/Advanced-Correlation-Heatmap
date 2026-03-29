import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
import warnings
warnings.filterwarnings('ignore')

# -----------------------------
# 1. DATASET
# -----------------------------
np.random.seed(42)
n = 300

study_hours   = np.random.normal(6, 2, n).clip(1, 12)
sleep_hours   = np.random.normal(7, 1.2, n).clip(4, 10)
math_score    = (study_hours * 5 + np.random.normal(50, 8, n)).clip(0, 100)
science_score = (math_score * 0.7 + study_hours * 3 + np.random.normal(20, 8, n)).clip(0, 100)
english_score = (sleep_hours * 3 + study_hours * 2 + np.random.normal(40, 10, n)).clip(0, 100)
history_score = (english_score * 0.6 + np.random.normal(30, 12, n)).clip(0, 100)
attendance    = (study_hours * 4 + np.random.normal(60, 8, n)).clip(50, 100)
stress_level  = (10 - sleep_hours * 0.6 + np.random.normal(5, 1.5, n)).clip(1, 10)
extracurricular = np.random.poisson(2, n).clip(0, 6).astype(float)
gpa           = ((math_score + science_score + english_score + history_score) / 4 / 25).clip(1, 4)

df = pd.DataFrame({
    "Study Hrs":    study_hours,
    "Sleep Hrs":    sleep_hours,
    "Math":         math_score,
    "Science":      science_score,
    "English":      english_score,
    "History":      history_score,
    "Attendance %": attendance,
    "Stress Lvl":   stress_level,
    "Extra-curr":   extracurricular,
    "GPA":          gpa,
})

corr = df.corr()

# -----------------------------
# 2. STYLE
# -----------------------------
BG      = "#0d0f1a"
PANEL   = "#141728"
CARD    = "#1c2038"
ACCENT  = "#7c6df5"
GOLD    = "#f5c542"
TEAL    = "#3ecfb0"
RED     = "#ff5e7d"
TEXT    = "#e8eaf6"
SUBTEXT = "#7b82b4"

cmap_colors = [RED, "#b03060", BG, "#5050c8", ACCENT]
cmap = LinearSegmentedColormap.from_list("custom_div", cmap_colors, N=256)

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "text.color": TEXT,
    "xtick.color": SUBTEXT,
    "ytick.color": SUBTEXT,
})

# -----------------------------
# 3. LAYOUT
# -----------------------------
fig = plt.figure(figsize=(18, 14))
gs = GridSpec(3, 3, figure=fig)

ax_heat  = fig.add_subplot(gs[0:2, 0:2])
ax_top   = fig.add_subplot(gs[0, 2])
ax_dist  = fig.add_subplot(gs[1, 2])
ax_scat1 = fig.add_subplot(gs[2, 0])
ax_scat2 = fig.add_subplot(gs[2, 1])
ax_scat3 = fig.add_subplot(gs[2, 2])

# -----------------------------
# 4. HEATMAP
# -----------------------------
mask = np.triu(np.ones_like(corr, dtype=bool))

sns.heatmap(
    corr,
    mask=mask,
    cmap=cmap,
    annot=True,
    fmt=".2f",
    ax=ax_heat
)

ax_heat.set_title("Correlation Matrix")

# -----------------------------
# 5. TOP CORRELATIONS
# -----------------------------
corr_pairs = corr.unstack().reset_index()
corr_pairs.columns = ["Var1", "Var2", "r"]
corr_pairs = corr_pairs[corr_pairs["Var1"] != corr_pairs["Var2"]]
corr_pairs["abs_r"] = corr_pairs["r"].abs()
corr_pairs = corr_pairs.sort_values("abs_r").tail(5)

ax_top.barh(corr_pairs["Var1"] + "-" + corr_pairs["Var2"], corr_pairs["r"])
ax_top.set_title("Top Correlations")

# -----------------------------
# 6. GPA DISTRIBUTION
# -----------------------------
ax_dist.hist(df["GPA"], bins=20)
ax_dist.set_title("GPA Distribution")

# -----------------------------
# 7. SCATTER
# -----------------------------
ax_scat1.scatter(df["Study Hrs"], df["Math"])
ax_scat1.set_title("Study vs Math")

ax_scat2.scatter(df["Sleep Hrs"], df["Stress Lvl"])
ax_scat2.set_title("Sleep vs Stress")

ax_scat3.scatter(df["Attendance %"], df["GPA"])
ax_scat3.set_title("Attendance vs GPA")

# -----------------------------
# 8. SAVE (FIXED PATH)
# -----------------------------
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=180)

plt.show()

print("✅ Saved successfully as correlation_heatmap.png")