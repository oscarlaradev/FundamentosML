# ==============================================================================
# UNIVERSIDAD AUTÓNOMA DE TAMAULIPAS - FACULTAD DE INGENIERÍA TAMPICO
# INGENIERÍA EN CIENCIA DE DATOS E INTELIGENCIA ARTIFICIAL (ICDIA)
# Asignatura: Fundamentos de Machine Learning
# Catedrático: Dr. Alejandro Humberto García Ruiz
# Estudiantes:
# - Adrián Razhiel Ibáñez Delgado
# - Oscar Alfredo Pérez Lara
# - Luis Fernando Del Ángel García
# ==============================================================================
# Algoritmo de Clasificación: Regresión Logística Binaria con Scikit-Learn
# ==============================================================================

from sklearn.linear_model import LogisticRegression

# 1. Conjunto de entrenamiento (Matriz de características y vector objetivo)
X = [[1], [2], [3], [4], [5], [6], [7], [8]]
Y = [0, 0, 0, 0, 1, 1, 1, 1]

# 2. Instanciación y ajuste del modelo
modelo = LogisticRegression()
modelo.fit(X, Y)

# 3. Inspección de parámetros entrenados (pesos sinápticos y sesgo)
print("Coeficientes:", modelo.coef_)
print("Intercepto:", modelo.intercept_)

# 4. Inferencia puntual y probabilidades para nuevos puntos de prueba
nuevo = [[4.5]]
prediccion = modelo.predict(nuevo)
probabilidad = modelo.predict_proba(nuevo)
print("prediccion 4.5", prediccion)
print("probabilidad 4.5", probabilidad)

nuevo = [[5]]
prediccion = modelo.predict(nuevo)
probabilidad = modelo.predict_proba(nuevo)
print("prediccion 5", prediccion)
print("probabilidad 5", probabilidad)

nuevo = [[6]]
prediccion = modelo.predict(nuevo)
probabilidad = modelo.predict_proba(nuevo)
print("prediccion 6", prediccion)
print("probabilidad 6", probabilidad)

nuevo = [[7]]
prediccion = modelo.predict(nuevo)
probabilidad = modelo.predict_proba(nuevo)
print("prediccion 7", prediccion)
print("probabilidad 7", probabilidad)
