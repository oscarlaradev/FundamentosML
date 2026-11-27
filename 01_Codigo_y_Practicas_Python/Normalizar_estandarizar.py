import csv
import os
import statistics

DATASETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "02_Datasets")

# 1. Preparar listas vacías para guardar los datos
dataset = []
columna_precio = []
columna_volumen = []
columna_margen = []

# 2. Abrir la instancia de datos
archivo = open(os.path.join(DATASETS_DIR, 'datos_negocios_globales_20260819.csv'), 'r', encoding='utf-8')
lector = csv.reader(archivo)

# Leer y saltar la primera fila (los encabezados)
encabezados = next(lector)

# Encontrar automáticamente en qué posición están las 3 columnas
indice_precio = encabezados.index('precio_actual')
indice_volumen = encabezados.index('volumen_promedio')
indice_margen = encabezados.index('margen_bruto')

# 3. Extraer los datos fila por fila
for fila in lector:
    try:
        # Convertir a decimal (float) para poder hacer matemáticas
        precio = float(fila[indice_precio])
        volumen = float(fila[indice_volumen])
        margen = float(fila[indice_margen])

        # Guardar juntos para escribir los nuevos archivos después
        dataset.append([precio, volumen, margen])

        # Guardar por separado para sacar Mínimos, Máximos, Medias, etc.
        columna_precio.append(precio)
        columna_volumen.append(volumen)
        columna_margen.append(margen)
    except:
        # Si una celda está vacía o tiene letras, nos saltamos esa fila
        pass

archivo.close()

# 4. Calcular parámetros para NORMALIZAR (Min y Max)
min_precio = min(columna_precio)
max_precio = max(columna_precio)

min_vol = min(columna_volumen)
max_vol = max(columna_volumen)

min_mar = min(columna_margen)
max_mar = max(columna_margen)

# 5. Calcular parámetros para ESTANDARIZAR (Media y Desviación)
media_precio = statistics.mean(columna_precio)
desv_precio = statistics.stdev(columna_precio)

media_vol = statistics.mean(columna_volumen)
desv_vol = statistics.stdev(columna_volumen)

media_mar = statistics.mean(columna_margen)
desv_mar = statistics.stdev(columna_margen)

# 6. Preparar los archivos de salida
archivo_norm = open(os.path.join(DATASETS_DIR, 'negocios_normalizados.csv'), 'w', newline='', encoding='utf-8')
escritor_norm = csv.writer(archivo_norm)
escritor_norm.writerow(['precio_norm', 'volumen_norm', 'margen_norm'])

archivo_est = open(os.path.join(DATASETS_DIR, 'negocios_estandarizados.csv'), 'w', newline='', encoding='utf-8')
escritor_est = csv.writer(archivo_est)
escritor_est.writerow(['precio_est', 'volumen_est', 'margen_est'])

# 7. Aplicar las fórmulas matemáticas a cada registro guardado
for fila in dataset:
    precio = fila[0]
    volumen = fila[1]
    margen = fila[2]

    # NORMALIZACIÓN: (Valor - Min) / (Max - Min)
    p_norm = (precio - min_precio) / (max_precio - min_precio)
    v_norm = (volumen - min_vol) / (max_vol - min_vol)
    m_norm = (margen - min_mar) / (max_mar - min_mar)

    escritor_norm.writerow([p_norm, v_norm, m_norm])

    # ESTANDARIZACIÓN: (Valor - Media) / Desviación
    p_est = (precio - media_precio) / desv_precio
    v_est = (volumen - media_vol) / desv_vol
    m_est = (margen - media_mar) / desv_mar

    escritor_est.writerow([p_est, v_est, m_est])

archivo_norm.close()
archivo_est.close()

print("¡Archivos generados perfectamente!")