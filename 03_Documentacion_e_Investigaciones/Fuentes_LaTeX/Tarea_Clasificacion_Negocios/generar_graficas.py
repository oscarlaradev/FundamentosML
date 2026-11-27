import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
import os

# Configuración visual general
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.dpi'] = 300

# Paleta de colores ICDIA
C_AZUL = '#003366'
C_TEAL = '#0E6655'
C_NARANJA = '#BA4A00'
C_ROJO = '#922B21'
C_AZUL_CLARO = '#2E86C1'
C_GRIS_FONDO = '#F8F9FA'
C_GRIS_BORDE = '#BDC3C7'

os.makedirs('Images', exist_ok=True)

# Cargar datasets
df_completo = pd.read_csv('Dataset_Completo.csv')
df_train = pd.read_csv('Dataset_Entrenamiento_80.csv')
df_test = pd.read_csv('Dataset_Prueba_20.csv')

X_train = df_train.drop('Clase', axis=1)
y_train = df_train['Clase']
X_test = df_test.drop('Clase', axis=1)
y_test = df_test['Clase']

# Ajustar modelos
knn = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
lr = LogisticRegression().fit(X_train, y_train)

pred_knn = knn.predict(X_test)
pred_lr = lr.predict(X_test)

# =========================================================================
# FIGURA 1: Dispersión del Dataset Completo (Inversión vs Deuda con Marketing)
# =========================================================================
fig, ax = plt.subplots(figsize=(7.5, 5))
fig.patch.set_facecolor('white')
ax.set_facecolor('#FAFBFD')

exitosos = df_completo[df_completo['Clase'] == 'Exitoso']
fracasos = df_completo[df_completo['Clase'] == 'Fracaso']

sc_exit = ax.scatter(exitosos['Inversion_Inicial_kUSD'], exitosos['Nivel_Deuda_kUSD'],
                     s=exitosos['Gasto_Marketing_kUSD']*8, c=C_TEAL, alpha=0.8,
                     edgecolors='black', linewidth=0.8, label='Clase: Exitoso (n=50)')

sc_frac = ax.scatter(fracasos['Inversion_Inicial_kUSD'], fracasos['Nivel_Deuda_kUSD'],
                     s=fracasos['Gasto_Marketing_kUSD']*8, c=C_ROJO, alpha=0.8,
                     edgecolors='black', linewidth=0.8, label='Clase: Fracaso (n=50)')

ax.set_title('Instancia de Datos de Negocios: Inversión vs Deuda\n(Tamaño proporcional al Gasto de Marketing)',
             fontsize=12, fontweight='bold', color=C_AZUL, pad=12)
ax.set_xlabel('Inversión Inicial ($k USD$)', fontsize=10, fontweight='bold', color=C_AZUL)
ax.set_ylabel('Nivel de Deuda ($k USD$)', fontsize=10, fontweight='bold', color=C_AZUL)
ax.grid(True, linestyle='--', alpha=0.5, color=C_GRIS_BORDE)
ax.legend(frameon=True, facecolor='white', framealpha=0.9, edgecolor=C_AZUL, loc='upper left')

plt.tight_layout()
plt.savefig('Images/fig_dispersion_dataset.png', dpi=300)
plt.close()

# =========================================================================
# FIGURA 2: Distribución de los 4 Atributos por Clase (Boxplots comparativos)
# =========================================================================
fig, axes = plt.subplots(2, 2, figsize=(8.5, 6))
fig.patch.set_facecolor('white')

atributos = [
    ('Inversion_Inicial_kUSD', 'Inversión Inicial (k USD)'),
    ('Gasto_Marketing_kUSD', 'Gasto en Marketing (k USD)'),
    ('Num_Empleados', 'Número de Empleados'),
    ('Nivel_Deuda_kUSD', 'Nivel de Deuda (k USD)')
]

for idx, (col, nombre) in enumerate(atributos):
    ax = axes[idx // 2, idx % 2]
    ax.set_facecolor('#FAFBFD')
    
    data_exit = df_completo[df_completo['Clase'] == 'Exitoso'][col]
    data_frac = df_completo[df_completo['Clase'] == 'Fracaso'][col]
    
    bp = ax.boxplot([data_exit, data_frac], patch_artist=True, widths=0.5,
                     tick_labels=['Exitoso', 'Fracaso'])
    
    colors = [C_TEAL, C_ROJO]
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    for median in bp['medians']:
        median.set(color='black', linewidth=1.5)
        
    ax.set_title(nombre, fontsize=10, fontweight='bold', color=C_AZUL)
    ax.grid(True, linestyle=':', alpha=0.6)

plt.suptitle('Distribución de Atributos Predictivos por Clase Objetivo',
             fontsize=13, fontweight='bold', color=C_AZUL, y=1.02)
plt.tight_layout()
plt.savefig('Images/fig_distribucion_atributos.png', dpi=300, bbox_inches='tight')
plt.close()

# =========================================================================
# FIGURAS 3 y 4: Matrices de Confusión (KNN y Regresión Logística)
# =========================================================================
labels = ['Exitoso', 'Fracaso']
cm_knn = confusion_matrix(y_test, pred_knn, labels=labels)
cm_lr = confusion_matrix(y_test, pred_lr, labels=labels)

def graficar_matriz(cm, titulo, filename, color_diag):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    fig.patch.set_facecolor('white')
    
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=labels, yticklabels=labels,
           title=titulo,
           ylabel='Clase Real (Ground Truth)',
           xlabel='Predicción del Modelo')
    
    ax.title.set_fontsize(11)
    ax.title.set_fontweight('bold')
    ax.title.set_color(C_AZUL)
    ax.xaxis.label.set_color(C_AZUL)
    ax.yaxis.label.set_color(C_AZUL)
    
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            desc = "TP" if (i==0 and j==0) else ("FN" if (i==0 and j==1) else ("FP" if (i==1 and j==0) else "TN"))
            txt = f"{val}\n({desc})"
            ax.text(j, i, txt,
                    ha="center", va="center",
                    color="white" if val > thresh else "black",
                    fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

graficar_matriz(cm_knn, 'Matriz de Confusión: Modelo KNN (k=5)\nConjunto de Prueba (N=20)',
                'Images/fig_matriz_confusion_knn.png', C_TEAL)
graficar_matriz(cm_lr, 'Matriz de Confusión: Regresión Logística\nConjunto de Prueba (N=20)',
                'Images/fig_matriz_confusion_logistica.png', C_AZUL)

# =========================================================================
# FIGURA 5: Fronteras de Decisión Comparativas en 2D (Inversión vs Deuda)
# =========================================================================
X2_train = df_train[['Inversion_Inicial_kUSD', 'Nivel_Deuda_kUSD']].values
y2_train_num = (df_train['Clase'] == 'Exitoso').astype(int).values

X2_test = df_test[['Inversion_Inicial_kUSD', 'Nivel_Deuda_kUSD']].values
y2_test_num = (df_test['Clase'] == 'Exitoso').astype(int).values

knn_2d = KNeighborsClassifier(n_neighbors=5).fit(X2_train, y2_train_num)
lr_2d = LogisticRegression().fit(X2_train, y2_train_num)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
fig.patch.set_facecolor('white')

x_min, x_max = X2_train[:, 0].min() - 10, X2_train[:, 0].max() + 10
y_min, y_max = X2_train[:, 1].min() - 10, X2_train[:, 1].max() + 10
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                     np.linspace(y_min, y_max, 200))

modelos_2d = [
    (knn_2d, 'Frontera No Lineal: KNN (k=5)', axes[0]),
    (lr_2d, 'Frontera Lineal: Regresión Logística', axes[1])
]

for mod, tit, ax in modelos_2d:
    Z = mod.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    ax.contourf(xx, yy, Z, alpha=0.25, cmap=plt.cm.coolwarm)
    ax.contour(xx, yy, Z, colors='black', linewidths=1.2, linestyles='--')
    
    # Puntos de entrenamiento
    ax.scatter(X2_train[y2_train_num==1, 0], X2_train[y2_train_num==1, 1],
               c=C_TEAL, s=30, alpha=0.7, edgecolors='none', label='Train Exitoso')
    ax.scatter(X2_train[y2_train_num==0, 0], X2_train[y2_train_num==0, 1],
               c=C_ROJO, s=30, alpha=0.7, edgecolors='none', label='Train Fracaso')
    
    # Puntos de prueba
    ax.scatter(X2_test[y2_test_num==1, 0], X2_test[y2_test_num==1, 1],
               c='yellow', s=55, edgecolors='black', linewidth=1.2, marker='^', label='Test Exitoso')
    ax.scatter(X2_test[y2_test_num==0, 0], X2_test[y2_test_num==0, 1],
               c='magenta', s=55, edgecolors='black', linewidth=1.2, marker='s', label='Test Fracaso')
    
    ax.set_title(tit, fontsize=11, fontweight='bold', color=C_AZUL)
    ax.set_xlabel('Inversión Inicial ($k USD$)', fontsize=9, fontweight='bold')
    ax.set_ylabel('Nivel de Deuda ($k USD$)', fontsize=9, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.6)

axes[0].legend(fontsize=7.5, loc='upper left', framealpha=0.85)
plt.tight_layout()
plt.savefig('Images/fig_fronteras_decision.png', dpi=300)
plt.close()

# =========================================================================
# FIGURA 6: Comparativa de Métricas de Evaluación
# =========================================================================
metricas = ['Exactitud (Acc.)', 'Precisión (Exit.)', 'Sensibilidad (Rec.)', 'F1-Score (Exit.)']
valores_knn = [95.0, 100.0, 88.9, 94.1]
valores_lr = [95.0, 90.0, 100.0, 94.7]

x = np.arange(len(metricas))
width = 0.35

fig, ax = plt.subplots(figsize=(7.5, 4.5))
fig.patch.set_facecolor('white')
ax.set_facecolor('#FAFBFD')

rects1 = ax.bar(x - width/2, valores_knn, width, label='KNN (k=5)', color=C_TEAL, edgecolor=C_AZUL, alpha=0.85)
rects2 = ax.bar(x + width/2, valores_lr, width, label='Regresión Logística', color=C_AZUL_CLARO, edgecolor=C_AZUL, alpha=0.85)

ax.set_ylabel('Porcentaje (%)', fontsize=10, fontweight='bold', color=C_AZUL)
ax.set_title('Comparativa de Rendimiento Estadístico entre Algoritmos', fontsize=12, fontweight='bold', color=C_AZUL, pad=12)
ax.set_xticks(x)
ax.set_xticklabels(metricas, fontsize=9.5, fontweight='bold')
ax.set_ylim(0, 115)
ax.grid(axis='y', linestyle='--', alpha=0.5)
ax.legend(frameon=True, facecolor='white', framealpha=0.9, edgecolor=C_AZUL)

# Etiquetas numéricas en barras
for rect in rects1:
    h = rect.get_height()
    ax.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width()/2, h),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom',
                fontsize=8.5, fontweight='bold')

for rect in rects2:
    h = rect.get_height()
    ax.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width()/2, h),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom',
                fontsize=8.5, fontweight='bold')

plt.tight_layout()
plt.savefig('Images/fig_comparativa_metricas.png', dpi=300)
plt.close()

print("Todas las gráficas fueron generadas con éxito en la carpeta Images/.")
