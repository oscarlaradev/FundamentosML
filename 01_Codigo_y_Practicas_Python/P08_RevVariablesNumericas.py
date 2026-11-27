import os
import matplotlib.pyplot as plt
import pandas as pandita
import numpy as np

DATASETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "02_Datasets")
archivo = pandita.read_csv(os.path.join(DATASETS_DIR, "BookInstancia_Alumnos.csv"))
print(archivo)

genero_label = ["f", "m"]

mujeres = archivo[archivo["Genero"] == "f"]
hombres = archivo[archivo["Genero"] == "m"]
datos = [mujeres, hombres]

colums = ["Edad", "Peso", "Altura"]

for index, genero in enumerate(datos):
    print("Genero: " + genero_label[index])
    print("metrica estadísticas: ")
    for col in colums:
        print("columna analizada: " + col)
        min = genero[col].min()
        max = genero[col].max()
        promedio = np.mean(genero[col])
        desvstd = np.std(genero[col])

        print("Min: " + str(min))
        print("Max: " + str(max))
        print("Promedio: " + str(promedio))
        print("Desvstd: " + str(desvstd))
        print()

        genero.boxplot(column=col)
        plt.show()