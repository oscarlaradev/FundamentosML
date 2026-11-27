import csv
import os
import statistics

DATASETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "02_Datasets")

# 1. Preparar una lista vacía para guardar los datos
dataset = []

# 2. Abrir el archivo y leerlo línea por línea
archivo = open(os.path.join(DATASETS_DIR, 'datos_ventas.csv'), 'r')
lector = csv.reader(archivo)

for fila in lector:
    # Separar cada columna y convertirla a número
    ventas = float(fila[0])
    ganancias = float(fila[1])
    clase = int(fila[2])

    # Guardar estos tres datos juntos
    dataset.append([ventas, ganancias, clase])

archivo.close()

# 3. Datos del nuevo caso que queremos clasificar
ventas_nuevas = -4
ganancias_nuevas = 10
k = 10  # Número de vecinos a revisar

# Lista para ir guardando las distancias calculadas
distancias = []

# 4. Calcular la distancia contra todos los registros guardados
for fila in dataset:
    ventas_viejas = fila[0]
    ganancias_viejas = fila[1]
    clase_vieja = fila[2]

    # Matemática paso a paso (Restar, luego elevar al cuadrado y sumar) formula euclidiana
    resta_ventas = ventas_nuevas - ventas_viejas
    resta_ganancias = ganancias_nuevas - ganancias_viejas

    distancia = (resta_ventas ** 2 + resta_ganancias ** 2) ** 0.5

    # Guardamos el resultado de la distancia junto con su clase original
    distancias.append((distancia, clase_vieja))

# 5. Ordenar las distancias de menor a mayor (los más cercanos quedan arriba)
distancias.sort()

# 6. Tomar solamente los primeros K vecinos (los 10 más cercanos)
vecinos_cercanos = distancias[0:k]

# 7. Separar solo las clases de esos 10 vecinos para poder contarlas
clases_ganadoras = []
for vecino in vecinos_cercanos:
    clase_del_vecino = vecino[1]
    clases_ganadoras.append(clase_del_vecino)

# 8. Obtener la moda (la clase que más se repite)
prediccion = statistics.mode(clases_ganadoras)

print("Las clases de los 10 más cercanos son:", clases_ganadoras)
print("La predicción para el nuevo caso es la clase:", prediccion)