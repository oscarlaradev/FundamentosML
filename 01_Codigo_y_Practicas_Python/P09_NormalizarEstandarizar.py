import os
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

DATASETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "02_Datasets")

# 1. Cargar el archivo original (pandas detecta los encabezados automáticamente)
df = pd.read_csv(os.path.join(DATASETS_DIR, 'datos_negocios_globales_20260819.csv'))

# 2. Seleccionar las 3 columnas y eliminar filas con celdas vacías (dropna)
columnas = ['precio_actual', 'volumen_promedio', 'margen_bruto']
df_limpio = df[columnas].dropna()

# 3. Cargar las herramientas matemáticas
normalizador = MinMaxScaler()
estandarizador = StandardScaler()

# 4. Aplicar las fórmulas a toda la tabla con un solo comando (fit_transform)
arreglo_norm = normalizador.fit_transform(df_limpio)
arreglo_est = estandarizador.fit_transform(df_limpio)

# 5. Convertir los resultados de vuelta a formato de tabla (DataFrame)
df_normalizado = pd.DataFrame(arreglo_norm, columns=columnas)
df_estandarizado = pd.DataFrame(arreglo_est, columns=columnas)

# 6. Guardar los nuevos archivos CSV sin la columna de índices
df_normalizado.to_csv(os.path.join(DATASETS_DIR, 'negocios_normalizados.csv'), index=False)
df_estandarizado.to_csv(os.path.join(DATASETS_DIR, 'negocios_estandarizados.csv'), index=False)

print("¡Archivos generados y transformados exitosamente!")