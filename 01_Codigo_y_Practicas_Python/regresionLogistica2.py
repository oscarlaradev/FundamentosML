from sklearn.linear_model import LogisticRegression
#import numpy as np

X = [
    [1,50],
    [2,55],
    [3,60],
    [4,65],
    [4,80],
    [5,75],
    [6,85],
    [7,90],
    [8,95],
]

Y = [0,0,0,0,1,1,1,1,1]

modelo = LogisticRegression()
modelo.fit(X, Y)


print("Coeficientes:", modelo.coef_)
print("Intercepto:", modelo.intercept_)

estudiantes = [
    [3,90],
    [7,60],
    [5,80]
]

print(modelo.predict(estudiantes))

#np.set_printoptions(suppress=True, precision=4)
print(modelo.predict_proba(estudiantes))