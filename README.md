# Solemne III · Riesgo de morosidad en tarjetas de crédito

Proyecto grupal de Introducción a la Ciencia de Datos (Grupo 1), desarrollado con la metodología **CRISP-DM**. Analiza el conjunto real **Default of Credit Card Clients** (UCI Machine Learning Repository, ID 350), con 30.000 registros de un banco de Taiwán de 2005.

## Objetivo y resultado

El proyecto busca apoyar al Jefe de Riesgo Crediticio para priorizar clientes en una campaña preventiva de renegociación antes del próximo ciclo de facturación. El modelo estima riesgo para apoyar la revisión humana; no automatiza decisiones crediticias.

- **Pregunta:** ¿qué clientes tienen mayor probabilidad de caer en default el próximo mes?
- **Modelo seleccionado:** Random Forest; umbral operativo 0,4401.
- **Criterio definido:** Recall de la clase default ≥ 0,65 en la prueba reservada.
- **Resultado en prueba (7.183 clientes):** Recall 0,691; precisión 0,428; F1 0,528; ROC-AUC 0,784.
- **Aplicación:** dashboard interactivo en Streamlit y Plotly, con controles de exploración, evaluación individual y carga de CSV.
- **Datos y reproducibilidad:** datos reales, semilla aleatoria 1. Los datos son históricos y de una sola institución; se requieren datos actuales, validación temporal y evaluación de equidad antes de cualquier uso real.

## Entregables

- **Repositorio:** [bgonzalezc/solemne3-icd-grupo01](https://github.com/bgonzalezc/solemne3-icd-grupo01)
- **Aplicación web:** [Abrir dashboard en Streamlit](https://grupo01.streamlit.app/)
- **Video de presentación:** [Ver en Google Drive](https://drive.google.com/file/d/1LHQuJBNyX5-9SMa12WR4y2ZXZtuCHweV/view?usp=drivesdk)
- **Informe:** [PDF](informe.pdf) · [fuente HTML](informe.html)
- **Notebook CRISP-DM:** [01_comprension_preparacion.ipynb](notebooks/01_comprension_preparacion.ipynb)
- **Material del curso:** [rúbrica](Rúbrica_S17_IntroduccionCienciaDatos.pdf) · [taller](Taller_S17_IntroduccionCienciaDatos.pdf)

> El informe contiene cinco páginas evaluables, más portada y anexos A–C. Comprueba que el dashboard esté accesible sin credenciales al momento de la revisión.

## Estructura del repositorio

| Ruta | Contenido |
|---|---|
| `notebooks/01_comprension_preparacion.ipynb` | Análisis y flujo CRISP-DM; genera variables y artefactos del modelo. |
| `app.py` | Dashboard Streamlit: métricas, gráficos, controles, formulario y carga CSV. |
| `features.py` | Función compartida `crear_variables` para las variables derivadas. |
| `artefactos/` | Modelo serializado, métricas y predicciones de prueba. |
| `informe.html` / `informe.pdf` | Fuente imprimible e informe final. |
| `requirements.txt` | Dependencias para ejecutar la aplicación. |
| `requirements-notebook.txt` | Dependencias adicionales para ejecutar el notebook. |

## Ejecutar el dashboard localmente

Requiere Python y conexión a internet para instalar dependencias.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

**macOS / Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

La aplicación estará disponible en <http://localhost:8501>.

Para ejecutar el notebook, instala en el mismo entorno sus dependencias adicionales:

```powershell
python -m pip install -r requirements-notebook.txt
```

Abre `notebooks/01_comprension_preparacion.ipynb` en Jupyter y ejecuta las celdas en orden. El notebook descarga los datos desde UCI y necesita conexión a internet.

## Artefactos y versión del modelo

El modelo guardado en `artefactos/modelo.joblib` fue serializado con **scikit-learn 1.9.1**. Esa versión está fijada en `requirements.txt`; consérvala al cargar el modelo. Si regeneras los artefactos, ejecuta el notebook completo y comprueba `artefactos/metricas.json`.

## Publicación del dashboard

El dashboard está publicado en [grupo01.streamlit.app](https://grupo01.streamlit.app/). Verifica que la URL funcione sin credenciales durante la revisión. Si se reemplaza el despliegue, actualiza este README y la portada del informe con la nueva URL.

## Formato de CSV para clientes nuevos

Una fila por cliente con las columnas:

```text
LIMIT_BAL, AGE, EDUCATION, MARRIAGE, PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6,
BILL_AMT1..BILL_AMT6, PAY_AMT1..PAY_AMT6
```

La aplicación permite descargar una plantilla y valida columnas, valores numéricos y rangos categóricos antes de predecir.
