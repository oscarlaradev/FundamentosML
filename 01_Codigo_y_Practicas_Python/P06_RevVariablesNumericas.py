import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

DATASETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "02_Datasets")
archivo = pd.read_csv(os.path.join(DATASETS_DIR, "BookInstancia_Alumnos.csv"))
print(archivo)

#devuelve el nombre de las columnas del dataframe
#columns = archivo.columns
#print(columns)

colums = ["Edad", "Peso", "Altura"]


print("metricas estadísticas: ")
for col in colums:
    print("Columna analizada: " + col)
    min = archivo[col].min()
    max = archivo[col].max()
    promedio = np.mean(archivo[col])
    desvstd = np.std(archivo[col])


    print("Min: " + str(min))
    print("Max: " + str(max))
    print("Promedio: " + str(promedio))
    print("Desvstd: " + str(desvstd))
    print()

    archivo.boxplot(column=col)
    plt.show()


#df[df["Ciudad"] == "Tampico"]