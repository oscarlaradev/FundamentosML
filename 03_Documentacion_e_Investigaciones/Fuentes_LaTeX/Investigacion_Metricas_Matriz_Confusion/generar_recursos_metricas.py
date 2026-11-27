import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score,
    f1_score, roc_curve, auc, precision_recall_curve, average_precision_score,
    matthews_corrcoef, cohen_kappa_score, balanced_accuracy_score
)
import os

# Configuración visual
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.dpi'] = 300

# Paleta institucional ICDIA
C_AZUL = '#003366'
C_AZUL_MEDIO = '#1A5276'
C_ACENTO = '#2E86C1'
C_TEAL = '#0E6655'
C_NARANJA = '#BA4A00'
C_ROJO = '#922B21'
C_GRIS_FONDO = '#FAFBFD'
C_GRIS_BORDE = '#BDC3C7'

os.makedirs('Images', exist_ok=True)

# =========================================================================
# 1. FIGURA: ANATOMÍA DE LA MATRIZ DE CONFUSIÓN (2x2)
# =========================================================================
fig, ax = plt.subplots(figsize=(8.5, 6.2))
fig.patch.set_facecolor('white')
ax.set_facecolor(C_GRIS_FONDO)

# Dibujar matriz y márgenes
ax.set_xlim(-0.5, 3.2)
ax.set_ylim(-0.5, 3.2)
ax.axis('off')

# Celdas centrales
celdas = [
    # (x, y, w, h, color, texto_ppal, desc, formula)
    (0, 1.2, 1.1, 1.1, '#D4EFDF', 'Verdadero Positivo (TP)', 'Enfermo / Exitoso\nPredicho como Positivo', 'TPR = TP / (TP + FN)'),
    (1.2, 1.2, 1.1, 1.1, '#FADBD8', 'Falso Positivo (FP)', 'Sano / Fracaso\nPredicho erróneamente', 'FPR = FP / (TN + FP)\n(Error Tipo I)'),
    (0, 0, 1.1, 1.1, '#FADBD8', 'Falso Negativo (FN)', 'Enfermo / Exitoso\nOmitido erróneamente', 'FNR = FN / (TP + FN)\n(Error Tipo II)'),
    (1.2, 0, 1.1, 1.1, '#D4EFDF', 'Verdadero Negativo (TN)', 'Sano / Fracaso\nPredicho como Negativo', 'TNR = TN / (TN + FP)\n(Especificidad)')
]

for x, y, w, h, col, tit, desc, form in celdas:
    rect = plt.Rectangle((x, y), w, h, facecolor=col, edgecolor=C_AZUL, linewidth=1.8, zorder=2)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h*0.75, tit, ha='center', va='center', fontsize=9.5, fontweight='bold', color=C_AZUL)
    ax.text(x + w/2, y + h*0.48, desc, ha='center', va='center', fontsize=8, color='#2C3E50')
    ax.text(x + w/2, y + h*0.18, form, ha='center', va='center', fontsize=7.5, fontweight='bold', color=C_TEAL if 'TN' in form or 'TP' in form else C_ROJO)

# Márgenes de Totales
# Columna derecha (Predicciones)
rect_p_pred = plt.Rectangle((2.4, 1.2), 0.75, 1.1, facecolor='#EBF5FB', edgecolor=C_ACENTO, linewidth=1.5)
ax.add_patch(rect_p_pred)
ax.text(2.775, 1.75, 'Predichos Positivos\n(TP + FP)\n\nPrecision (PPV) =\nTP / (TP + FP)', ha='center', va='center', fontsize=7.5, fontweight='bold', color=C_AZUL)

rect_n_pred = plt.Rectangle((2.4, 0), 0.75, 1.1, facecolor='#EBF5FB', edgecolor=C_ACENTO, linewidth=1.5)
ax.add_patch(rect_n_pred)
ax.text(2.775, 0.55, 'Predichos Negativos\n(FN + TN)\n\nNPV =\nTN / (FN + TN)', ha='center', va='center', fontsize=7.5, fontweight='bold', color=C_AZUL)

# Fila superior (Reales / Condición)
rect_p_real = plt.Rectangle((0, 2.4), 1.1, 0.55, facecolor='#FEF9E7', edgecolor=C_NARANJA, linewidth=1.5)
ax.add_patch(rect_p_real)
ax.text(0.55, 2.675, 'Condición Positiva Real (P = TP + FN)\nSensibilidad / Recall = TP / P', ha='center', va='center', fontsize=7.5, fontweight='bold', color=C_NARANJA)

rect_n_real = plt.Rectangle((1.2, 2.4), 1.1, 0.55, facecolor='#FEF9E7', edgecolor=C_NARANJA, linewidth=1.5)
ax.add_patch(rect_n_real)
ax.text(1.75, 2.675, 'Condición Negativa Real (N = FP + TN)\nEspecificidad (TNR) = TN / N', ha='center', va='center', fontsize=7.5, fontweight='bold', color=C_NARANJA)

# Esquina superior derecha (Población total)
rect_tot = plt.Rectangle((2.4, 2.4), 0.75, 0.55, facecolor='#D5D8DC', edgecolor='#566573', linewidth=1.5)
ax.add_patch(rect_tot)
ax.text(2.775, 2.675, 'Población Total (N)\nAccuracy =\n(TP+TN) / N', ha='center', va='center', fontsize=7.5, fontweight='bold', color='#1B2631')

# Títulos de ejes
ax.text(1.15, 3.08, 'CONDICIÓN REAL (GROUND TRUTH)', ha='center', va='center', fontsize=11, fontweight='bold', color=C_AZUL)
ax.text(-0.35, 1.15, 'CLASE PREDICHA POR EL MODELO', ha='center', va='center', fontsize=11, fontweight='bold', color=C_AZUL, rotation=90)

ax.text(-0.15, 1.75, 'Positivo (1)', ha='center', va='center', fontsize=9.5, fontweight='bold', color=C_AZUL_MEDIO, rotation=90)
ax.text(-0.15, 0.55, 'Negativo (0)', ha='center', va='center', fontsize=9.5, fontweight='bold', color=C_AZUL_MEDIO, rotation=90)

ax.text(0.55, 2.25, 'Positivo (1)', ha='center', va='center', fontsize=9.5, fontweight='bold', color=C_AZUL_MEDIO)
ax.text(1.75, 2.25, 'Negativo (0)', ha='center', va='center', fontsize=9.5, fontweight='bold', color=C_AZUL_MEDIO)

plt.title('Estructura Anatómica y Márgenes Operacionales de la Matriz de Confusión Binaria',
          fontsize=12, fontweight='bold', color=C_AZUL, pad=16)
plt.tight_layout()
plt.savefig('Images/fig_anatomia_matriz_confusion.png', dpi=300)
plt.close()

# =========================================================================
# 2. GENERACIÓN DE DATOS SIMULADOS PARA CURVAS Y EXPERIMENTACIÓN
# =========================================================================
np.random.seed(42)
n_muestras = 500
# Probabilidades de modelo logístico calibrado con solapamiento controlado
y_scores_pos = np.random.beta(a=5, b=2, size=250)
y_scores_neg = np.random.beta(a=2, b=5, size=250)

y_true = np.array([1]*250 + [0]*250)
y_scores = np.concatenate([y_scores_pos, y_scores_neg])

# Curva ROC
fpr, tpr, thresholds_roc = roc_curve(y_true, y_scores)
roc_auc_val = auc(fpr, tpr)
# Punto óptimo de Youden: max(TPR - FPR)
youden_idx = np.argmax(tpr - fpr)
opt_fpr = fpr[youden_idx]
opt_tpr = tpr[youden_idx]
opt_thresh = thresholds_roc[youden_idx]

# FIGURA: CURVA ROC
fig, ax = plt.subplots(figsize=(6.8, 5.2))
fig.patch.set_facecolor('white')
ax.set_facecolor(C_GRIS_FONDO)

ax.plot(fpr, tpr, color=C_AZUL, lw=2.4, label=f'Curva ROC (AUC = {roc_auc_val:.3f})')
ax.fill_between(fpr, tpr, alpha=0.15, color=C_ACENTO)
ax.plot([0, 1], [0, 1], color=C_ROJO, lw=1.5, linestyle='--', label='Clasificador Aleatorio (AUC = 0.500)')
ax.scatter([opt_fpr], [opt_tpr], color=C_NARANJA, s=90, zorder=5,
           label=f'Índice de Youden J óptimo (τ={opt_thresh:.2f})\n[FPR={opt_fpr:.2f}, TPR={opt_tpr:.2f}]')

ax.set_xlim([-0.02, 1.02])
ax.set_ylim([-0.02, 1.04])
ax.set_xlabel('Tasa de Falsos Positivos (FPR = 1 - Especificidad)', fontsize=10, fontweight='bold', color=C_AZUL)
ax.set_ylabel('Tasa de Verdaderos Positivos (TPR = Sensibilidad / Recall)', fontsize=10, fontweight='bold', color=C_AZUL)
ax.set_title('Curva de Característica Operativa del Receptor (ROC) y Área Bajo la Curva', fontsize=11, fontweight='bold', color=C_AZUL, pad=12)
ax.grid(True, linestyle=':', alpha=0.6)
ax.legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.92, edgecolor=C_AZUL, fontsize=8.5)

plt.tight_layout()
plt.savefig('Images/fig_curva_roc_auc.png', dpi=300)
plt.close()

# =========================================================================
# 3. FIGURA: CURVA PRECISION-RECALL (PRC)
# =========================================================================
precision_vals, recall_vals, thresholds_prc = precision_recall_curve(y_true, y_scores)
ap_val = average_precision_score(y_true, y_scores)

# Encontrar punto con máximo F1
f1_scores = 2 * (precision_vals * recall_vals) / (precision_vals + recall_vals + 1e-10)
max_f1_idx = np.argmax(f1_scores)

fig, ax = plt.subplots(figsize=(6.8, 5.2))
fig.patch.set_facecolor('white')
ax.set_facecolor(C_GRIS_FONDO)

ax.plot(recall_vals, precision_vals, color=C_TEAL, lw=2.4, label=f'Curva Precision-Recall (AP = {ap_val:.3f})')
ax.fill_between(recall_vals, precision_vals, alpha=0.15, color=C_TEAL)
ax.axhline(y=0.5, color=C_ROJO, linestyle='--', lw=1.5, label='Línea de Prevalencia Basal (P=0.50)')
ax.scatter([recall_vals[max_f1_idx]], [precision_vals[max_f1_idx]], color=C_NARANJA, s=90, zorder=5,
           label=f'F1 Máximo = {f1_scores[max_f1_idx]:.3f}\n(Prec={precision_vals[max_f1_idx]:.2f}, Rec={recall_vals[max_f1_idx]:.2f})')

ax.set_xlim([-0.02, 1.02])
ax.set_ylim([-0.02, 1.04])
ax.set_xlabel('Sensibilidad / Exhaustividad (Recall)', fontsize=10, fontweight='bold', color=C_AZUL)
ax.set_ylabel('Precisión / Valor Predictivo Positivo (PPV)', fontsize=10, fontweight='bold', color=C_AZUL)
ax.set_title('Curva Precisión-Exhaustividad (Precision-Recall) y Average Precision', fontsize=11, fontweight='bold', color=C_AZUL, pad=12)
ax.grid(True, linestyle=':', alpha=0.6)
ax.legend(loc='lower left', frameon=True, facecolor='white', framealpha=0.92, edgecolor=C_AZUL, fontsize=8.5)

plt.tight_layout()
plt.savefig('Images/fig_curva_prc_auc.png', dpi=300)
plt.close()

# =========================================================================
# 4. FIGURA: TRADE-OFF DE UMBRALES (THRESHOLD TUNING)
# =========================================================================
umbrales = np.linspace(0.01, 0.99, 100)
acc_list, prec_list, rec_list, spec_list, f1_list = [], [], [], [], []

for u in umbrales:
    y_pred_u = (y_scores >= u).astype(int)
    cm = confusion_matrix(y_true, y_pred_u, labels=[1, 0])
    tp_u, fp_u, fn_u, tn_u = cm[0,0], cm[1,0], cm[0,1], cm[1,1]
    
    acc_list.append((tp_u + tn_u) / len(y_true))
    prec_list.append(tp_u / (tp_u + fp_u) if (tp_u + fp_u) > 0 else 1.0)
    rec_list.append(tp_u / (tp_u + fn_u) if (tp_u + fn_u) > 0 else 0.0)
    spec_list.append(tn_u / (tn_u + fp_u) if (tn_u + fp_u) > 0 else 0.0)
    p = prec_list[-1]
    r = rec_list[-1]
    f1_list.append(2*p*r/(p+r) if (p+r) > 0 else 0.0)

fig, ax = plt.subplots(figsize=(7.5, 4.8))
fig.patch.set_facecolor('white')
ax.set_facecolor(C_GRIS_FONDO)

ax.plot(umbrales, acc_list, label='Exactitud (Accuracy)', color=C_AZUL, lw=2)
ax.plot(umbrales, prec_list, label='Precisión (PPV)', color=C_TEAL, lw=2, linestyle='-')
ax.plot(umbrales, rec_list, label='Sensibilidad (Recall)', color=C_ROJO, lw=2, linestyle='-')
ax.plot(umbrales, spec_list, label='Especificidad (TNR)', color='#7D3C98', lw=1.8, linestyle=':')
ax.plot(umbrales, f1_list, label='$F_1$-Score', color=C_NARANJA, lw=2.3, linestyle='--')

ax.axvline(x=0.5, color='gray', linestyle='-.', lw=1.2, label='Umbral Estándar (τ = 0.50)')

ax.set_xlabel('Umbral de Decisión Probabilístico (τ)', fontsize=10, fontweight='bold', color=C_AZUL)
ax.set_ylabel('Magnitud de la Métrica [0, 1]', fontsize=10, fontweight='bold', color=C_AZUL)
ax.set_title('Sensibilidad Paramétrica y Compromiso Operativo ante Variación del Umbral τ', fontsize=11, fontweight='bold', color=C_AZUL, pad=12)
ax.grid(True, linestyle=':', alpha=0.6)
ax.legend(loc='lower center', ncol=3, frameon=True, facecolor='white', framealpha=0.92, edgecolor=C_AZUL, fontsize=8)

plt.tight_layout()
plt.savefig('Images/fig_tradeoff_umbrales.png', dpi=300)
plt.close()

# =========================================================================
# 5. FIGURA: MATRIZ DE CONFUSIÓN MULTICLASE (3x3)
# =========================================================================
clases_multi = ['Estable', 'Crecimiento', 'Quiebra']
cm_multi = np.array([
    [70, 8, 2],    # Estable
    [10, 65, 5],   # Crecimiento
    [3, 4, 73]     # Quiebra
])

fig, ax = plt.subplots(figsize=(6.2, 5.0))
fig.patch.set_facecolor('white')

im = ax.imshow(cm_multi, interpolation='nearest', cmap=plt.cm.Blues)
ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

ax.set(xticks=np.arange(len(clases_multi)),
       yticks=np.arange(len(clases_multi)),
       xticklabels=clases_multi, yticklabels=clases_multi,
       title='Matriz de Confusión Multiclase ($3 \\times 3$) con Descomposición OvR',
       ylabel='Clase Real (Ground Truth)',
       xlabel='Clase Predicha por el Modelo')

ax.title.set_fontsize(10.5)
ax.title.set_fontweight('bold')
ax.title.set_color(C_AZUL)
ax.xaxis.label.set_color(C_AZUL)
ax.yaxis.label.set_color(C_AZUL)

thresh = cm_multi.max() / 2.
for i in range(cm_multi.shape[0]):
    for j in range(cm_multi.shape[1]):
        val = cm_multi[i, j]
        desc = "Acierto" if i==j else "Error"
        txt = f"{val}\n({desc})"
        ax.text(j, i, txt, ha="center", va="center",
                color="white" if val > thresh else "black",
                fontsize=9.5, fontweight='bold')

plt.tight_layout()
plt.savefig('Images/fig_matriz_multiclase.png', dpi=300)
plt.close()

# =========================================================================
# 6. SCRIPT DE EVALUACIÓN Y CÁLCULO FORMAL DE TODAS LAS MÉTRICAS
# =========================================================================
# Fijamos un caso de estudio concreto binario con N=200 para mostrar la corrida
y_true_demo = np.array([1]*100 + [0]*100)
# Predicción con TP=85, FN=15, FP=10, TN=90
y_pred_demo = np.array([1]*85 + [0]*15 + [1]*10 + [0]*90)

cm_demo = confusion_matrix(y_true_demo, y_pred_demo, labels=[1, 0])
TP, FN = cm_demo[0, 0], cm_demo[0, 1]
FP, TN = cm_demo[1, 0], cm_demo[1, 1]
P = TP + FN
N = FP + TN
Total = P + N

acc = (TP + TN) / Total
err = (FP + FN) / Total
tpr = TP / P
tnr = TN / N
fpr = FP / N
fnr = FN / P
ppv = TP / (TP + FP)
npv = TN / (TN + FN)
fdr = FP / (TP + FP)
for_rate = FN / (TN + FN)
f1 = 2 * (ppv * tpr) / (ppv + tpr)
f2 = (1 + 2**2) * (ppv * tpr) / ((2**2 * ppv) + tpr)
f05 = (1 + 0.5**2) * (ppv * tpr) / ((0.5**2 * ppv) + tpr)
mcc = (TP * TN - FP * FN) / np.sqrt(float((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN)))
kappa = cohen_kappa_score(y_true_demo, y_pred_demo)
balanced_acc = (tpr + tnr) / 2.0
youden_j = tpr + tnr - 1.0
markedness = ppv + npv - 1.0
lr_pos = tpr / fpr if fpr > 0 else np.nan
lr_neg = fnr / tnr if tnr > 0 else np.nan
dor = lr_pos / lr_neg if lr_neg > 0 else np.nan

print("==================================================================")
print("AUDITORÍA DE MÉTRICAS DERIVADAS DE LA MATRIZ DE CONFUSIÓN")
print("==================================================================")
print(f"Población Total (N): {Total}")
print(f"Matriz de Confusión: TP={TP}, FP={FP}, FN={FN}, TN={TN}\n")
print(f"1. Exactitud (Accuracy):           {acc*100:.2f}%")
print(f"2. Tasa de Error (Error Rate):      {err*100:.2f}%")
print(f"3. Sensibilidad / Recall (TPR):     {tpr*100:.2f}%")
print(f"4. Especificidad (TNR):             {tnr*100:.2f}%")
print(f"5. Tasa de Falsos Positivos (FPR):  {fpr*100:.2f}%")
print(f"6. Tasa de Falsos Negativos (FNR):  {fnr*100:.2f}%")
print(f"7. Precisión (PPV):                 {ppv*100:.2f}%")
print(f"8. Valor Predictivo Negativo (NPV): {npv*100:.2f}%")
print(f"9. Tasa de Falsos Descubrimientos:  {fdr*100:.2f}%")
print(f"10. F1-Score (Media Armónica):      {f1:.4f}")
print(f"11. F2-Score (Énfasis en Recall):   {f2:.4f}")
print(f"12. F0.5-Score (Énfasis Precisión): {f05:.4f}")
print(f"13. Coeficiente de Matthews (MCC):  {mcc:.4f}")
print(f"14. Kappa de Cohen (κ):             {kappa:.4f}")
print(f"15. Exactitud Balanceada:           {balanced_acc*100:.2f}%")
print(f"16. Estadístico J de Youden:        {youden_j:.4f}")
print(f"17. Marcabilidad (Markedness):      {markedness:.4f}")
print(f"18. Razón Verosimilitud Positiva:   {lr_pos:.4f}")
print(f"19. Razón Verosimilitud Negativa:   {lr_neg:.4f}")
print(f"20. Diagnostic Odds Ratio (DOR):    {dor:.4f}")
print("==================================================================")
print("Todas las gráficas institucionales fueron generadas exitosamente en Images/.")
