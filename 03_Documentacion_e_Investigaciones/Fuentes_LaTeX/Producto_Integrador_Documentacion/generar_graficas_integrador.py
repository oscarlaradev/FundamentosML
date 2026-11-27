import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

BASE = "/Users/oscaralfredoperezlara/Developer/01_Desarrollo_y_Software/Proyectos PyCharm (Python)/FUNDAMENTOSML"
PI_DIR = os.path.join(BASE, "ProductoIntegrador")
IMG_DIR = os.path.join(BASE, "03_Documentacion_e_Investigaciones", "Fuentes_LaTeX", "Producto_Integrador_Documentacion", "Images")
os.makedirs(IMG_DIR, exist_ok=True)

# Paleta institucional ICDIA-UAT
DARK = "#003366"
ACCENT = "#2E86C1"
TEAL = "#0E6655"
ORANGE = "#BA4A00"
RED = "#922B21"
GRAY = "#566573"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#B2BEC3",
    "axes.linewidth": 0.9,
})

# 1. Comparativa de clases: Original vs Adaptada
df_orig = pd.read_csv(os.path.join(BASE, "02_Datasets", "datos_negocios_globales_20260819.csv"))
df_adap = pd.read_csv(os.path.join(PI_DIR, "datos_negocios_globales_adaptado.csv"))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
orig_counts = df_orig["region"].value_counts()
colors_orig = [RED if v < 5 else ACCENT for v in orig_counts.values]
axes[0].barh(orig_counts.index[::-1], orig_counts.values[::-1], color=colors_orig[::-1], edgecolor=DARK, linewidth=0.6)
axes[0].axvline(5, color=RED, linestyle="--", linewidth=1.2, label="Mínimo para split 80/20 estratificado (n=5)")
axes[0].set_title("Instancia Original (10 subregiones, n=111)", fontsize=11, fontweight="bold", color=DARK)
axes[0].set_xlabel("Cantidad de empresas", fontsize=9.5)
for idx, val in enumerate(orig_counts.values[::-1]):
    axes[0].text(val + 0.5, idx, str(val), va="center", fontsize=8.5, fontweight="bold", color=DARK)
axes[0].legend(fontsize=8, loc="lower right")
axes[0].grid(axis="x", alpha=0.25)

adap_counts = df_adap["region"].value_counts()
axes[1].bar(adap_counts.index, adap_counts.values, color=[DARK, ACCENT, TEAL], edgecolor=DARK, linewidth=0.8, width=0.52)
axes[1].set_title("Instancia Adaptada (3 macro-regiones, n=100)", fontsize=11, fontweight="bold", color=DARK)
axes[1].set_ylabel("Cantidad de empresas", fontsize=9.5)
axes[1].set_ylim(0, 54)
for idx, (lbl, val) in enumerate(adap_counts.items()):
    pct = val / len(df_adap) * 100
    axes[1].text(idx, val + 1.2, f"{val} ({pct:.0f}%)", ha="center", fontsize=9.5, fontweight="bold", color=DARK)
axes[1].grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "fig_clases_instancia.png"), dpi=300)
plt.close()

# 2. Exactitud por ejecución
res = pd.read_csv(os.path.join(PI_DIR, "resultados_algoritmos.csv"), index_col="Ejecucion")
fig, ax = plt.subplots(figsize=(11, 4.4))
ax.plot(res.index, res["RNA"], marker="o", linewidth=2, markersize=5.5, color=DARK, label="RNA (MLP)")
ax.plot(res.index, res["RL"], marker="s", linewidth=2, markersize=5.0, color=TEAL, label="Regresión Logística (RL)")
ax.plot(res.index, res["KNN"], marker="^", linewidth=1.8, linestyle="--", markersize=5.5, color=ORANGE, label="KNN (k=5)")
ax.set_title("Exactitud (Accuracy) por Ejecución — 30 Particiones Estratificadas", fontsize=11.5, fontweight="bold", color=DARK)
ax.set_xlabel("Número de ejecución (semilla = 1..30)", fontsize=10)
ax.set_ylabel("Exactitud (Accuracy)", fontsize=10)
ax.set_xticks(range(1, 31))
ax.set_ylim(0.28, 0.98)
ax.grid(alpha=0.28)
ax.legend(frameon=True, facecolor="white", edgecolor="#B2BEC3", fontsize=9.5)
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "fig_exactitud_ejecuciones.png"), dpi=300)
plt.close()

# 3. Diagrama de cajas (Boxplot)
fig, ax = plt.subplots(figsize=(8.2, 4.6))
bp = ax.boxplot([res["RNA"], res["RL"], res["KNN"]],
                labels=["RNA (MLP)", "Regresión Logística (RL)", "KNN (k=5)"],
                patch_artist=True,
                medianprops=dict(color=RED, linewidth=2.2),
                whiskerprops=dict(color=DARK, linewidth=1.3),
                capprops=dict(color=DARK, linewidth=1.3))
for patch, col in zip(bp["boxes"], ["#D6EAF8", "#D1F2EB", "#FDEBD0"]):
    patch.set_facecolor(col)
    patch.set_edgecolor(DARK)
    patch.set_linewidth(1.3)
means = [res[c].mean() for c in ["RNA", "RL", "KNN"]]
ax.scatter([1, 2, 3], means, color=DARK, marker="D", s=48, zorder=5, label="Media muestral")
for i, m in enumerate(means, 1):
    ax.text(i + 0.14, m, f"μ={m:.4f}", va="center", fontsize=8.8, fontweight="bold", color=DARK)
ax.set_title("Distribución de la Exactitud por Algoritmo (30 Ejecuciones)", fontsize=11.5, fontweight="bold", color=DARK)
ax.set_ylabel("Exactitud (Accuracy)", fontsize=10)
ax.set_ylim(0.28, 0.98)
ax.grid(axis="y", alpha=0.28)
ax.legend(loc="lower left", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "fig_boxplot_exactitud.png"), dpi=300)
plt.close()

# 4. Rangos promedio de Friedman
rangos = pd.read_csv(os.path.join(PI_DIR, "rangos_algoritmos.csv"), index_col="Ejecucion")
rp = rangos.mean().sort_values()
fig, ax = plt.subplots(figsize=(8.0, 4.3))
bars = ax.bar(rp.index, rp.values, color=[DARK, TEAL, ORANGE], edgecolor=DARK, linewidth=0.9, width=0.48)
ax.set_title("Rangos Promedio de Friedman (Menor Rango = Mejor Desempeño)", fontsize=11.5, fontweight="bold", color=DARK)
ax.set_xlabel("Algoritmo de Clasificación", fontsize=10)
ax.set_ylabel("Rango Promedio", fontsize=10)
ax.set_ylim(0, 3.3)
for bar, val in zip(bars, rp.values):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.08, f"{val:.4f}", ha="center", fontsize=10, fontweight="bold", color=DARK)
ax.grid(axis="y", alpha=0.28)
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "fig_rangos_friedman.png"), dpi=300)
plt.close()

# 5. Heatmap Post-Hoc de Nemenyi
posthoc = pd.read_csv(os.path.join(PI_DIR, "resultados_posthoc.csv"), index_col=0)
fig, ax = plt.subplots(figsize=(6.6, 4.8))
sns.heatmap(posthoc, annot=True, fmt=".6f", cmap="Blues_r", vmin=0, vmax=1,
            linewidths=1.2, linecolor="white", cbar_kws={"label": "p-valor (Nemenyi)"}, ax=ax)
ax.set_title("Matriz de P-valores Post-Hoc de Nemenyi (α = 0.05)", fontsize=11, fontweight="bold", color=DARK)
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "fig_nemenyi_heatmap.png"), dpi=300)
plt.close()

# Imprimir resumen de los 18 atributos numéricos
print("=== RESUMEN DE LOS 18 ATRIBUTOS ADAPTADOS ===")
for col in df_adap.columns[:-1]:
    s = df_adap[col]
    print(f"{col:26s} | mean={s.mean():14.4g} | std={s.std():14.4g} | min={s.min():14.4g} | max={s.max():14.4g}")
print("FIGURAS GENERADAS CORRECTAMENTE EN:", IMG_DIR)
