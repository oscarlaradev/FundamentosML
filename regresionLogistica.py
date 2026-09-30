from sklearn.linear_model import LogisticRegression

X = [[1], [2], [3],[4], [5], [6],[7], [8]]

Y = [0, 0,0,0, 1, 1,1,1]

modelo = LogisticRegression()
modelo.fit(X, Y)


print("Coeficientes:", modelo.coef_)
print("Intercepto:", modelo.intercept_)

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