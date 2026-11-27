import os
import numpy as np
import pandas as pd

DATASETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "02_Datasets")
# Cargar el archivo CSV
archivo = pd.read_csv(os.path.join(DATASETS_DIR, "datos_negocios_globales_20260819.csv"))
print(archivo)

# Mostrar las columnas del DataFrame
columnas = archivo.columns
print(columnas)

# 1. ANÁLISIS DE LA COLUMNA: precio_actual (Precio por acción en USD)
print("datos de la columna precio actual")
df_precio = archivo["precio_actual"]
print(df_precio)

print("empresa con el menor precio actual")
print(min(df_precio))

print("empresa con el mayor precio actual")
print(max(df_precio))

print("promedio del precio actual de las empresas")
print(np.mean(df_precio))

print("desviacion estandard del precio actual")
print(np.std(df_precio))


# 2. ANÁLISIS DE LA COLUMNA: margen_bruto (Margen Bruto de Ganancia)
print("datos de la columna margen bruto")
df_margen_bruto = archivo["margen_bruto"]
print(df_margen_bruto)

print("menor margen bruto de las empresas")
print(min(df_margen_bruto))

print("mayor margen bruto de las empresas")
print(max(df_margen_bruto))

print("promedio de margen bruto")
print(np.mean(df_margen_bruto))

print("desviacion estandard de margen bruto")
print(np.std(df_margen_bruto))


# 3. ANÁLISIS DE LA COLUMNA: crecimiento_ingresos (Crecimiento de Ventas)
print("datos de la columna crecimiento de ingresos")
df_crecimiento = archivo["crecimiento_ingresos"]
print(df_crecimiento)

print("menor crecimiento de ingresos")
print(min(df_crecimiento))

print("mayor crecimiento de ingresos")
print(max(df_crecimiento))

print("promedio de crecimiento de ingresos")
print(np.mean(df_crecimiento))

print("desviacion estandard de crecimiento de ingresos")
print(np.std(df_crecimiento))


# 4. ANÁLISIS DE LA COLUMNA: margen_utilidad_neto (Margen Neto Final)
print("datos de la columna margen de utilidad neto")
df_margen_neto = archivo["margen_utilidad_neto"]
print(df_margen_neto)

print("menor margen de utilidad neto")
print(min(df_margen_neto))

print("mayor margen de utilidad neto")
print(max(df_margen_neto))

print("promedio de margen de utilidad neto")
print(np.mean(df_margen_neto))

print("desviacion estandard de margen de utilidad neto")
print(np.std(df_margen_neto))