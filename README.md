# Solemne III · Riesgo de morosidad en tarjetas de crédito (Grupo 1)

## Descripción del proyecto

Este proyecto desarrolla una solución completa de ciencia de datos para anticipar el riesgo de morosidad de clientes de tarjetas de crédito. Usa el método **CRISP-DM**, el dataset real **Default of Credit Card Clients** de UCI (ID 350) y datos de un banco de Taiwán correspondientes a 2005.

La meta es apoyar al Jefe de Riesgo Crediticio en la decisión de qué clientes incorporar a una campaña preventiva de renegociación antes del siguiente ciclo de facturación. El proyecto compara una línea base con modelos alternativos, conserva una prueba reservada y selecciona **Random Forest** como modelo final.

- **Usuario:** Jefe de Riesgo Crediticio.
- **Decisión:** priorizar clientes para una campaña preventiva, sin automatizar la aprobación o rechazo de crédito.
- **Pregunta de negocio:** ¿qué clientes tienen mayor probabilidad de caer en default el próximo mes?
- **Criterio de éxito:** Recall de la clase default ≥ 0,65 en el conjunto de prueba reservado.
- **Modelo elegido:** Random Forest con umbral operativo 0,4401.
- **Resultado:** Recall 0,691; precisión 0,428; F1 0,528; ROC-AUC 0,784 sobre 7.183 clientes de prueba.
- **Datos:** reales, no sintéticos, con 30.000 registros y semilla aleatoria 1.
- **Aplicación:** dashboard interactivo construido con Streamlit y Plotly.

## Entregables y enlaces

- **Repositorio en GitHub:** [bgonzalezc/solemne3-icd-grupo01](https://github.com/bgonzalezc/solemne3-icd-grupo01)
- **Video de presentación:** [Ver presentación en Google Drive](https://drive.google.com/file/d/1LHQuJBNyX5-9SMa12WR4y2ZXZtuCHweV/view?usp=drivesdk)
- **Informe imprimible:** [`informe.html`](informe.html)
- **Informe PDF:** [`informe.pdf`](informe.pdf)
- **Cuaderno principal:** [`notebooks/01_comprension_preparacion.ipynb`](notebooks/01_comprension_preparacion.ipynb)
- **Rúbrica:** [`Rúbrica_S17_IntroduccionCienciaDatos.pdf`](Rúbrica_S17_IntroduccionCienciaDatos.pdf)
- **Taller:** [`Taller_S17_IntroduccionCienciaDatos.pdf`](Taller_S17_IntroduccionCienciaDatos.pdf)

## Contenido
| Archivo | Descripción |
|---|---|
| `notebooks/01_comprension_preparacion.ipynb` | Cuaderno CRISP-DM completo (secciones 1 a 9); genera `features.py` y `artefactos/` |
| `app.py` | Dashboard (3 controles de exploración, resultados en prueba, formulario y carga de CSV) |
| `features.py` | Función `crear_variables` (3 variables derivadas), usada por el cuaderno y por la app |
| `artefactos/` | `modelo.joblib`, `metricas.json`, `test_predicciones.csv` |
| `informe.pdf` | Informe ejecutivo (5 páginas evaluables, más portada y anexo) |
| `informe.html` | Fuente imprimible del informe |
| `requirements.txt` | Dependencias de la aplicación |
| `requirements-notebook.txt` | Dependencias del cuaderno (incluye las de la aplicación) |

## Publicación
El repositorio del proyecto es [solemne3-icd-grupo01](https://github.com/bgonzalezc/solemne3-icd-grupo01). Para publicar cambios desde un clon actualizado:

```powershell
git add -A
git commit -m "Describe los cambios"
git push origin main
```

La presentación debe durar como máximo 10 minutos y mostrar pregunta, método, hallazgo, utilidad, límites y dashboard; la rúbrica exige al menos un minuto de contenido sustantivo por integrante.

Para desplegar el dashboard, inicia sesión en [Streamlit Community Cloud](https://share.streamlit.io), crea una app desde el repositorio, selecciona `main` y `app.py`, y pulsa **Deploy**. Abre la URL resultante en una ventana privada para comprobar que no pida credenciales, y compártela con el grupo. Antes de entregar, incorporen esa URL al informe y generen de nuevo el PDF.

## Ejecutar localmente
```bash
python -m venv .venv
```

En Windows (PowerShell):
```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

En macOS/Linux:
```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Se abre en http://localhost:8501.

Para ejecutar el cuaderno, instala en el mismo entorno las dependencias adicionales:

```powershell
python -m pip install -r requirements-notebook.txt
```

> `modelo.joblib` fue guardado con scikit-learn **1.9.1** (`sklearn_version` en
> `artefactos/metricas.json`). Instala las dependencias de este archivo para evitar incompatibilidades
> al cargarlo. No cambies esa versión sin regenerar y verificar los artefactos.

## Regenerar los artefactos
1. Instalar `requirements-notebook.txt` en un entorno limpio.
2. Abrir `notebooks/01_comprension_preparacion.ipynb` (Jupyter o Colab) y ejecutar todas las celdas de principio a fin. El cuaderno descarga el dataset desde UCI y necesita conexión a internet.
3. Comprobar `artefactos/metricas.json` y usar la misma versión de scikit-learn indicada allí para ejecutar la app.

La carpeta actual no incluye una URL pública del dashboard desplegado. El video de la presentación sí está disponible en Google Drive y la fecha, integrantes y alcance están documentados en el informe. Antes de aplicar el modelo se requiere un piloto controlado, datos recientes, auditoría de equidad y aprobación humana.

## Alcance del cuaderno
`requirements-notebook.txt` añade Jupyter y las dependencias de análisis y gráficos (`ucimlrepo`, `matplotlib` y `seaborn`) a las necesarias para la app.

## Formato del CSV para nuevos clientes
Una fila por cliente con las columnas: `LIMIT_BAL, AGE, EDUCATION, MARRIAGE, PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6,
BILL_AMT1..BILL_AMT6, PAY_AMT1..PAY_AMT6`. La app permite descargar una plantilla y muestra mensajes claros si faltan
columnas o hay valores inválidos.
