# Fundamentos de Machine Learning

Repositorio de prácticas, investigaciones, análisis de datos y proyecto integrador de la materia **Fundamentos de Machine Learning**.

- **Universidad:** Universidad Autónoma de Tamaulipas (UAT) — Facultad de Ingeniería Tampico
- **Carrera:** Ingeniería en Ciencia de Datos e Inteligencia Artificial (ICDIA)
- **Catedrático:** Dr. Alejandro Humberto García Ruiz
- **Integrantes:**
  - Oscar Alfredo Pérez Lara
  - Adrián Razhiel Ibáñez Delgado
  - Luis Fernando Del Ángel García

---

## Estructura del Repositorio

- **`01_Codigo_y_Practicas_Python/`**: Scripts en Python desarrollados en clase y tareas (`P01` a `P10`, `KNN.py`, normalización/estandarización, regresión logística y evaluación).
- **`02_Datasets/`**: Instancia original de negocios globales (`datos_negocios_globales_20260819.csv`) y conjuntos CSV generados en las prácticas.
- **`03_Documentacion_e_Investigaciones/`**:
  - `PDFs_Entregables/`: Documentos finales compilados en PDF (investigaciones teóricas, análisis descriptivo, prácticas documentadas y proyecto integrador).
  - `Fuentes_LaTeX/`: Código fuente `.tex`, bibliografías `.bib` y scripts auxiliares de gráficas.
- **`04_Hojas_de_Calculo_Excel/`**: Prácticas en Excel de cálculo de métricas de error, regresión logística y matrices de confusión.
- **`05_Multimedia_y_Control/`**: Enlace en la nube del podcast de la materia (`enlace_podcast.txt`).
- **`ProductoIntegrador/`**: Script principal (`Main.py`), instancia adaptada (`datos_negocios_globales_adaptado.csv`), tablas CSV de salida y documentación completa (`documentacion_producto_integrador.pdf`).

---

## Ejecución del Producto Integrador

```bash
cd ProductoIntegrador
python Main.py
```

El script ejecuta 30 particiones estratificadas ($80\%$ entrenamiento / $20\%$ prueba) con estandarización $Z$ ajustada únicamente sobre entrenamiento, evalúa Red Neuronal Artificial (`MLPClassifier`), Regresión Logística y KNN ($k=5$), y aplica la prueba de Friedman, análisis *post-hoc* de Nemenyi y coeficiente $W$ de Kendall.
