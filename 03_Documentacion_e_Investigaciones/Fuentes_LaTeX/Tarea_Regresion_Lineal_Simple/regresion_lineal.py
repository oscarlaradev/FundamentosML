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
# Algoritmo de Regresión Lineal Simple por Mínimos Cuadrados Ordinarios (MCO)
# Implementación fundamental en Python puro (Standard Library)
# ==============================================================================

datosX = [1, 2, 3, 4, 5, 6]
datosY = [52, 56, 59, 64, 67, 72]

totalDatos = len(datosX)

# 1. Medidas de tendencia central
promX = sum(datosX) / totalDatos
promY = sum(datosY) / totalDatos

difX = []
difY = []
multiplicados = []
xCuadrado = []

# 2. Se crean las columnas que ocupamos para las betas (desviaciones y productos)
for i in range(totalDatos):
    restaX = datosX[i] - promX
    difX.append(restaX)

    restaY = datosY[i] - promY
    difY.append(restaY)

    multiplicados.append(restaX * restaY)

    xCuadrado.append(restaX ** 2)

sumaMulti = sum(multiplicados)
sumaXCuad = sum(xCuadrado)

# 3. Estimación analítica de coeficientes MCO
bUno = sumaMulti / sumaXCuad
bCero = promY - (bUno * promX)

yCalculada = []
losErrores = []
erroresCuad = []

# 4. Inferencia puntual y evaluación de residuales
for i in range(totalDatos):
    yEst = bCero + (bUno * datosX[i])
    yCalculada.append(yEst)

    falla = datosY[i] - yEst
    losErrores.append(falla)

    erroresCuad.append(falla ** 2)

# 5. Métricas globales de rendimiento predictivo
sumaFallas = sum(erroresCuad)
elMse = sumaFallas / totalDatos
elRmse = elMse ** 0.5

# 6. Salida de resultados por consola
print("B1 =", bUno)
print("B0 =", bCero)
print("MSE =", elMse)
print("RMSE =", elRmse)
