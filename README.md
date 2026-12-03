# Solemne III - Predicción de Morosidad en Tarjetas de Crédito (Grupo 01)

Proyecto de Ciencia de Datos desarrollado bajo la metodología **CRISP-DM** y dashboard interactivo en Python (**Streamlit** y **Plotly**) para la asignatura *Introducción a la Ciencia de Datos* (Universidad San Sebastián).

* **Dashboard en vivo (URL pública):** [PEGA_AQUÍ_TU_URL_DE_STREAMLIT_CLOUD]
* **Conjunto de datos:** *Default of Credit Card Clients* (Repositorio UCI ID: 350)
* **Semilla aleatoria (`random_state`):** `1`

## Estructura del repositorio
- `notebooks/01_comprension_preparacion.ipynb`: Comprensión del problema, análisis exploratorio, muestreo estratificado (80%, semilla = 1), limpieza, análisis PCA e ingeniería de características con IA.
- `notebooks/02_modelado_evaluacion.ipynb`: Entrenamiento de modelo línea base y modelo alternativo (Random Forest Optimizado), validación cruzada estratificada, evaluación técnica en prueba y exportación de artefactos.
- `models/`: Artefactos serializados del modelo (`modelo_final.joblib`), conjunto de prueba con predicciones (`datos_dashboard.csv`) y métricas (`artefactos_dashboard.json`).
- `app.py`: Aplicación web interactiva desarrollada en Streamlit y Plotly.
- `requirements.txt`: Dependencias de Python necesarias para ejecutar el proyecto.

## Instrucciones de ejecución local
1. Clonar el repositorio:
   ```bash
   git clone [https://github.com/bgonzalezc/solemne3-icd-grupo01.git](https://github.com/bgonzalezc/solemne3-icd-grupo01.git)
   cd solemne3-icd-grupo01
