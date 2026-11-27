import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

DATASETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "02_Datasets")

np.random.seed(42)

# Crear datos de prueba (100 empresas)
total_empresas = 100

inversion = np.random.normal(loc=100, scale=30, size=total_empresas)
marketing = np.random.normal(loc=20, scale=10, size=total_empresas)
empleados = np.random.randint(low=5, high=50, size=total_empresas)
deuda = np.random.normal(loc=50, scale=20, size=total_empresas)

# Lógica para definir si la empresa es exitosa
puntaje_exito = (inversion * 0.4) + (marketing * 0.6) - (deuda * 0.5)
promedio = np.median(puntaje_exito)

lista_clases = []
for puntaje in puntaje_exito:
    if puntaje > promedio:
        lista_clases.append('Exitoso')
    else:
        lista_clases.append('Fracaso')

tabla_completa = pd.DataFrame({
    'Inversion_Inicial_kUSD': np.round(inversion, 2),
    'Gasto_Marketing_kUSD': np.round(marketing, 2),
    'Num_Empleados': empleados,
    'Nivel_Deuda_kUSD': np.round(deuda, 2),
    'Clase': lista_clases
})

tabla_completa.to_csv(os.path.join(DATASETS_DIR, 'Dataset_Completo.csv'), index=False)

# Dividir en entrenamiento (80) y prueba (20)
X = tabla_completa.drop('Clase', axis=1)
y = tabla_completa['Clase']

X_entrenamiento, X_prueba, y_entrenamiento, y_prueba = train_test_split(X, y, test_size=0.20, random_state=42)

tabla_entrenamiento = pd.concat([X_entrenamiento, y_entrenamiento], axis=1)
tabla_prueba = pd.concat([X_prueba, y_prueba], axis=1)

tabla_entrenamiento.to_csv(os.path.join(DATASETS_DIR, 'Dataset_Entrenamiento_80.csv'), index=False)
tabla_prueba.to_csv(os.path.join(DATASETS_DIR, 'Dataset_Prueba_20.csv'), index=False)


# Entrenar y evaluar modelos
total_registros_prueba = len(y_prueba)

# KNN
modelo_knn = KNeighborsClassifier(n_neighbors=5)
modelo_knn.fit(X_entrenamiento, y_entrenamiento)
predicciones_knn = modelo_knn.predict(X_prueba)

aciertos_knn = sum(predicciones_knn == y_prueba)
eficiencia_knn = aciertos_knn / total_registros_prueba

print(f" RESULTADOS DEL MODELO KNN ")
print(f"Aciertos: {aciertos_knn} de {total_registros_prueba}")
print(f"Eficiencia (Accuracy): {eficiencia_knn * 100}%\n")


# Regresión Logística
modelo_logistico = LogisticRegression()
modelo_logistico.fit(X_entrenamiento, y_entrenamiento)
predicciones_logistico = modelo_logistico.predict(X_prueba)

aciertos_logistico = sum(predicciones_logistico == y_prueba)
eficiencia_logistico = aciertos_logistico / total_registros_prueba

print(f"RESULTADOS DEL MODELO REGRESIÓN LOGÍSTICA ")
print(f"Aciertos: {aciertos_logistico} de {total_registros_prueba}")
print(f"Eficiencia (Accuracy): {eficiencia_logistico * 100}%")
