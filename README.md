# Solemne III - Predicción de Morosidad en Tarjetas de Crédito (Grupo 1)

Proyecto de Ciencia de Datos bajo metodología **CRISP-DM** y dashboard interactivo desarrollado en Python con **Streamlit** y **Plotly** para la asignatura *Introducción a la Ciencia de Datos* (Universidad San Sebastián).

## Estructura del repositorio
- `notebooks/01_comprension_preparacion.ipynb`: Comprensión del problema, análisis exploratorio, muestreo estratificado (80%, semilla = 1), limpieza, PCA e ingeniería de variables con IA.
- `notebooks/02_modelado_evaluacion.ipynb`: Entrenamiento de línea base y modelo alternativo (Random Forest), validación cruzada, evaluación técnica y exportación de artefactos.
- `models/`: Modelo serializado (`modelo_final.joblib`), conjunto de prueba con predicciones (`datos_dashboard.csv`) y métricas (`artefactos_dashboard.json`).
- `app.py`: Aplicación web interactiva en Streamlit.
- `requirements.txt`: Dependencias de Python necesarias para ejecutar el proyecto.

## Instrucciones de ejecución local
1. Clonar el repositorio:
   ```bash
   git clone [https://github.com/TU_USUARIO/TU_REPO.git](https://github.com/TU_USUARIO/TU_REPO.git)
   cd TU_REPO
