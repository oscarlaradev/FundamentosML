datosX = [1, 2, 3, 4, 5, 6]
datosY = [52, 56, 59, 64, 67, 72]

totalDatos = len(datosX)

promX = sum(datosX) / totalDatos
promY = sum(datosY) / totalDatos

difX = []
difY = []
multiplicados = []
xCuadrado = []

# se crean las columnas que ocupamos para las betas
for i in range(totalDatos):
    restaX = datosX[i] - promX
    difX.append(restaX)

    restaY = datosY[i] - promY
    difY.append(restaY)

    multiplicados.append(restaX * restaY)

    xCuadrado.append(restaX ** 2)

sumaMulti = sum(multiplicados)
sumaXCuad = sum(xCuadrado)

bUno = sumaMulti / sumaXCuad
bCero = promY - (bUno * promX)

yCalculada = []
losErrores = []
erroresCuad = []

# se sacan estimaciones y viendo que tanto fallo
for i in range(totalDatos):
    yEst = bCero + (bUno * datosX[i])
    yCalculada.append(yEst)

    falla = datosY[i] - yEst
    losErrores.append(falla)

    erroresCuad.append(falla ** 2)

sumaFallas = sum(erroresCuad)
elMse = sumaFallas / totalDatos

elRmse = elMse ** 0.5

print("B1 =", bUno)
print("B0 =", bCero)
print("MSE =", elMse)
print("RMSE =", elRmse)