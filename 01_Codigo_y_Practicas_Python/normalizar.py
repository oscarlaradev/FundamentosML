import csv
import os

DATASETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "02_Datasets")

dataset = []
ventas_lista = []
ganancias_lista = []

# Leer el archivo de la forma tradicional
archivo = open(os.path.join(DATASETS_DIR, 'datos_ventas.csv'), 'r')
lector = csv.reader(archivo)

for fila in lector:
    v = float(fila[0])
    g = float(fila[1])
    c = int(fila[2])

    dataset.append([v, g, c])
    ventas_lista.append(v)
    ganancias_lista.append(g)

archivo.close()

# Sacar los mínimos y máximos
min_v = min(ventas_lista)
max_v = max(ventas_lista)
min_g = min(ganancias_lista)
max_g = max(ganancias_lista)

# Imprimir separando con comas, sin formatos avanzados
print("Copia estas variables al inicio de tu otro archivo:")
print("MIN_VENTAS =", min_v)
print("MAX_VENTAS =", max_v)
print("MIN_GANANCIAS =", min_g)
print("MAX_GANANCIAS =", max_g)

# Guardar el nuevo archivo
archivo_nuevo = open(os.path.join(DATASETS_DIR, 'ventas_normalizadas.csv'), 'w', newline='')
escritor = csv.writer(archivo_nuevo)

for fila in dataset:
    v_norm = (fila[0] - min_v) / (max_v - min_v)
    g_norm = (fila[1] - min_g) / (max_g - min_g)
    clase = fila[2]

    escritor.writerow([v_norm, g_norm, clase])

archivo_nuevo.close()