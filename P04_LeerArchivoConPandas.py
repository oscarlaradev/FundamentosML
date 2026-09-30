import pandas as pd
import numpy as np

archivo = pd.read_csv("BookInstancia_Alumnos.csv")
print(archivo)

columnas = archivo.columns
print(columnas)

print("datos de la columna edad")
df_edad = archivo["Edad"]
print(df_edad)

print("edad que tiene el alumno con menor edad")
print(min(df_edad))

print("edad que tiene el alumno con mayor de edad")
print(max(df_edad))

print("promedio de edad del grupo")
print(np.mean(df_edad))

print("desviacion estandard del grupo")
print(np.std(df_edad))

#analisis descriptivo de cada uno de las columnas que tenga su data frame : y describir que esta haciendo cada cosa, escoger solo los que me dn valores numericos y hacer solo unos 3 o 4