"""Dashboard Solemne III - Predicción de morosidad en tarjetas de crédito (Grupo 1).
Ejecutar: streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

from features import crear_variables

ART = Path(__file__).parent / "artefactos"
st.set_page_config(page_title="Riesgo de morosidad en tarjetas de crédito", layout="wide")


@st.cache_resource
def cargar_modelo():
    return joblib.load(ART / "modelo.joblib")


@st.cache_data
def cargar_datos():
    with open(ART / "metricas.json", encoding="utf-8") as f:
        metricas = json.load(f)
    return metricas, pd.read_csv(ART / "test_predicciones.csv")


try:
    modelo = cargar_modelo()
    metricas, df_test = cargar_datos()
except FileNotFoundError:
    st.error("No se encontró la carpeta `artefactos/`. Ejecuta el cuaderno `notebooks/01_comprension_preparacion.ipynb` "
             "hasta la sección 9 para generar `modelo.joblib`, `metricas.json` y `test_predicciones.csv`.")
    st.stop()

COLS = metricas["columnas_modelo"]
UMBRAL_OPERATIVO = float(metricas["umbral"])

# ───────────────────────── Encabezado y contexto ─────────────────────────
st.title("Riesgo de morosidad en tarjetas de crédito")
st.caption("Solemne III · Introducción a la Ciencia de Datos · Universidad San Sebastián · Grupo 1")

with st.expander("Contexto, fuente de datos y cómo leer este dashboard", expanded=True):
    st.markdown(
        f"""
**Usuario:** Jefe de Riesgo Crediticio. **Decisión:** qué clientes entran a una campaña preventiva de renegociación
antes del cierre del próximo ciclo de facturación.

**Fuente:** *Default of Credit Card Clients* (UCI Machine Learning Repository, ID 350; Yeh & Lien, 2009).
30.000 clientes de un banco de Taiwán, abril-septiembre de 2005. Son **datos reales (no sintéticos)** y antiguos.

**Modelo:** {metricas['modelo']} (clasificación binaria). Las cifras de abajo se calculan sobre el
**conjunto de prueba reservado** ({metricas['n_test']:,} clientes, {metricas['tasa_default_test']*100:.1f} % en default),
que no se usó para entrenar ni para ajustar el modelo. **Criterio de éxito:** Recall de la clase default ≥ {metricas['criterio_recall']:.2f}.
"""
    )

# ───────────────────────── Controles de exploración ─────────────────────────
st.sidebar.header("Controles de exploración")
umbral = st.sidebar.slider("1) Umbral de decisión (probabilidad mínima para marcar a un cliente)",
                           0.05, 0.95, round(UMBRAL_OPERATIVO, 2), 0.01,
                           help="Más bajo = se detectan más morosos pero se contacta a más clientes que sí pagarían.")
valores_pay0 = sorted(df_test["PAY_0"].unique())
sel_pay0 = st.sidebar.multiselect("2) Estado de pago más reciente (PAY_0)", valores_pay0, default=valores_pay0,
                                  help="-2 sin consumo · -1 al día · 0 crédito rotativo · 1..8 meses de atraso")
lim_min, lim_max = int(df_test["LIMIT_BAL"].min()), int(df_test["LIMIT_BAL"].max())
rango_lim = st.sidebar.slider("3) Cupo de crédito (NT$)", lim_min, lim_max, (lim_min, lim_max), step=10000)

df = df_test[df_test["PAY_0"].isin(sel_pay0) & df_test["LIMIT_BAL"].between(*rango_lim)].copy()

# ───────────────────────── Resultados del modelo ─────────────────────────
st.header("Resultados del modelo en el conjunto de prueba")
if len(df) == 0:
    st.warning("Los filtros no dejan ningún cliente. Amplía la selección de PAY_0 o el rango de cupo.")
    st.stop()

y = df["y_real"].to_numpy()
pred = (df["proba_default"].to_numpy() >= umbral).astype(int)
hay_dos_clases = len(np.unique(y)) == 2
n_marcados = int(pred.sum())
n_falsos_positivos = int(((pred == 1) & (y == 0)).sum())

recall = recall_score(y, pred, zero_division=0)
prec = precision_score(y, pred, zero_division=0)
f1 = f1_score(y, pred, zero_division=0)
auc = roc_auc_score(y, df["proba_default"]) if hay_dos_clases else float("nan")
tasa_default_seleccion = float(y.mean())

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Clientes en la selección", f"{len(df):,}")
c2.metric("Recall (default)", f"{recall:.3f}", f"{recall - metricas['criterio_recall']:+.3f} vs criterio 0,65")
c3.metric("Precision (default)", f"{prec:.3f}")
c4.metric("F1 (default)", f"{f1:.3f}")
c5.metric("ROC-AUC", "n/d" if np.isnan(auc) else f"{auc:.3f}")

if not hay_dos_clases:
    st.info("En esta selección todos los clientes pertenecen a una sola clase: ROC-AUC no se puede calcular y el Recall puede no ser informativo.")

col_a, col_b = st.columns(2)
with col_a:
    cm = confusion_matrix(y, pred, labels=[0, 1])
    fig_cm = px.imshow(cm, text_auto=",d", color_continuous_scale="Blues",
                       x=["Pred: cumple", "Pred: default"], y=["Real: cumple", "Real: default"],
                       title=f"Matriz de confusión (umbral {umbral:.2f})")
    fig_cm.update_layout(coloraxis_showscale=False, xaxis_title="Predicción del modelo", yaxis_title="Realidad (cantidad de clientes)")
    st.plotly_chart(fig_cm, width="stretch")
    st.caption("Diagonal = aciertos. Abajo-izquierda: morosos que el modelo no detectó (pérdida de capital). "
               "Arriba-derecha: clientes contactados que sí habrían pagado (costo operativo).")

with col_b:
    umbrales = np.round(np.arange(0.05, 0.96, 0.01), 2)
    rec_curva = [recall_score(y, (df["proba_default"] >= t).astype(int), zero_division=0) for t in umbrales]
    pre_curva = [precision_score(y, (df["proba_default"] >= t).astype(int), zero_division=0) for t in umbrales]
    fig_t = go.Figure()
    fig_t.add_trace(go.Scatter(x=umbrales, y=rec_curva, name="Recall (default)"))
    fig_t.add_trace(go.Scatter(x=umbrales, y=pre_curva, name="Precision (default)"))
    fig_t.add_hline(y=metricas["criterio_recall"], line_dash="dash", line_color="red", annotation_text="Criterio Recall 0,65")
    fig_t.add_vline(x=umbral, line_dash="dot", line_color="gray")
    fig_t.update_layout(title="Recall y Precision según el umbral", xaxis_title="Umbral de decisión (probabilidad)",
                        yaxis_title="Valor de la métrica (0 a 1)", yaxis_range=[0, 1])
    st.plotly_chart(fig_t, width="stretch")
    st.caption("Al subir el umbral baja el Recall y sube la Precision. La línea roja es el criterio de éxito definido antes de modelar.")

st.subheader("Default real vs. probabilidad predicha según el estado de pago (PAY_0)")
tabla_pay = df.groupby("PAY_0").agg(clientes=("y_real", "size"), default_real=("y_real", "mean"),
                                    prob_media=("proba_default", "mean")).reset_index()
fig_p = go.Figure()
fig_p.add_trace(go.Bar(x=tabla_pay["PAY_0"].astype(str), y=tabla_pay["default_real"] * 100, name="Default real (%)"))
fig_p.add_trace(go.Scatter(x=tabla_pay["PAY_0"].astype(str), y=tabla_pay["prob_media"] * 100, name="Probabilidad media predicha (%)", mode="lines+markers"))
fig_p.update_layout(xaxis_title="PAY_0 (-2 sin consumo, -1 al día, 1..8 meses de atraso)", yaxis_title="Porcentaje de clientes (%)")
st.plotly_chart(fig_p, width="stretch")
st.caption("Categorías con pocos clientes (PAY_0 ≥ 5) son inestables: léelas con cautela.")

st.info(
    "**Hallazgo e implicación (selección actual):** el atraso de pago reciente es la señal más fuerte del default. "
    f"Con el umbral {umbral:.2f}, se detecta {recall*100:.1f} % de los defaults de esta selección; "
    f"{prec*100:.1f} % de los clientes marcados cae realmente en default, frente a una tasa base de "
    f"{tasa_default_seleccion*100:.1f} % en la selección. Esto permite al Jefe de Riesgo priorizar la campaña "
    "preventiva; antes de aplicarla conviene un piloto con grupo de control."
)
falsos_positivos_texto = (
    f"{n_falsos_positivos} de {n_marcados} alertas ({n_falsos_positivos / n_marcados * 100:.1f} %) "
    "no corresponden a clientes que caen en default."
    if n_marcados
    else "No hay clientes marcados en esta selección y umbral."
)
st.warning(
    "**Límites:** datos de 2005 de un solo banco de Taiwán (requiere recalibración y validación con datos recientes); "
    f"{falsos_positivos_texto} No hay validación temporal ni auditoría de equidad."
)

# ───────────────────────── Nuevos registros ─────────────────────────
st.header("Evaluar clientes nuevos")
st.caption(f"Se usa el umbral seleccionado en el panel izquierdo ({umbral:.2f}). El modelo no usa el género del cliente.")

PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAGO_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
REQUERIDAS = ["LIMIT_BAL", "AGE", "EDUCATION", "MARRIAGE"] + PAY_COLS + BILL_COLS + PAGO_COLS


def validar(df_in):
    """Devuelve lista de mensajes de error (vacía si los datos son válidos)."""
    errores = []
    faltan = [c for c in REQUERIDAS if c not in df_in.columns]
    if faltan:
        return [f"Faltan columnas: {', '.join(faltan)}. Revisa que el CSV tenga exactamente estos nombres."]
    num = df_in[REQUERIDAS].apply(pd.to_numeric, errors="coerce")
    if num.isnull().any().any():
        malas = num.columns[num.isnull().any()].tolist()
        errores.append(f"Hay valores vacíos o no numéricos en: {', '.join(malas)}. Completa o corrige esas celdas.")
        return errores
    if (num["LIMIT_BAL"] <= 0).any():
        errores.append("LIMIT_BAL (cupo) debe ser mayor que 0.")
    if (~num["AGE"].between(18, 100)).any():
        errores.append("AGE debe estar entre 18 y 100 años.")
    if (~num["EDUCATION"].isin([1, 2, 3, 4])).any():
        errores.append("EDUCATION debe ser 1 (posgrado), 2 (universidad), 3 (secundaria) o 4 (otros).")
    if (~num["MARRIAGE"].isin([1, 2, 3])).any():
        errores.append("MARRIAGE debe ser 1 (casado), 2 (soltero) o 3 (otros).")
    for c in PAY_COLS:
        if (~num[c].isin(range(-2, 10))).any():
            errores.append(f"{c} debe ser un entero entre -2 y 9 (-2 sin consumo, -1 al día, 1..9 meses de atraso).")
    for c in PAGO_COLS:
        if (num[c] < 0).any():
            errores.append(f"{c} (monto pagado) no puede ser negativo.")
    return errores


def predecir(df_in):
    datos = crear_variables(df_in[REQUERIDAS].apply(pd.to_numeric))
    proba = modelo.predict_proba(datos[COLS])[:, 1]
    out = df_in.copy()
    out["Probabilidad de default"] = proba.round(3)
    out["Resultado"] = np.where(proba >= umbral, "Marcar para campaña preventiva", "Sin alerta")
    return out


tab1, tab2 = st.tabs(["Formulario (un cliente)", "Cargar CSV (varios clientes)"])

with tab1:
    with st.form("form_cliente"):
        f1_, f2_, f3_, f4_ = st.columns(4)
        limit = f1_.number_input("Cupo LIMIT_BAL (NT$)", value=100000.0, step=10000.0)
        edad = f2_.number_input("Edad", value=35, step=1)
        edu = f3_.selectbox("Educación", [1, 2, 3, 4], index=1, format_func=lambda v: {1: "1 · Posgrado", 2: "2 · Universidad", 3: "3 · Secundaria", 4: "4 · Otros"}[v])
        civil = f4_.selectbox("Estado civil", [1, 2, 3], index=1, format_func=lambda v: {1: "1 · Casado", 2: "2 · Soltero", 3: "3 · Otros"}[v])
        st.markdown("**Estado de pago por mes** (-2 sin consumo, -1 al día, 0 rotativo, 1..9 meses de atraso)")
        cols_p = st.columns(6)
        pays = [cols_p[i].number_input(n, value=0, step=1) for i, n in enumerate(PAY_COLS)]
        st.markdown("**Monto facturado por mes (NT$)** (BILL_AMT1 = septiembre ... BILL_AMT6 = abril)")
        cols_b = st.columns(6)
        bills = [cols_b[i].number_input(n, value=0.0, step=1000.0) for i, n in enumerate(BILL_COLS)]
        st.markdown("**Monto pagado por mes (NT$)** (PAY_AMT1 = septiembre ... PAY_AMT6 = abril)")
        cols_m = st.columns(6)
        pagos = [cols_m[i].number_input(n, value=0.0, step=1000.0) for i, n in enumerate(PAGO_COLS)]
        enviar = st.form_submit_button("Evaluar cliente")
    if enviar:
        fila = pd.DataFrame([dict(zip(REQUERIDAS, [limit, edad, edu, civil] + pays + bills + pagos))])
        errs = validar(fila)
        if errs:
            for e in errs:
                st.error(e)
        else:
            res = predecir(fila).iloc[0]
            st.metric("Probabilidad estimada de default el próximo mes", f"{res['Probabilidad de default']*100:.1f} %")
            (st.warning if res["Resultado"] != "Sin alerta" else st.success)(res["Resultado"])

with tab2:
    st.markdown("Sube un CSV con una fila por cliente y las columnas: `" + "`, `".join(REQUERIDAS) + "`.")
    plantilla = pd.DataFrame([dict(zip(REQUERIDAS, [100000, 35, 2, 2] + [0] * 6 + [0] * 6 + [0] * 6))])
    st.download_button("Descargar plantilla CSV", plantilla.to_csv(index=False).encode("utf-8"), "plantilla_clientes.csv", "text/csv")
    archivo = st.file_uploader("Archivo CSV", type="csv")
    if archivo is not None:
        try:
            df_csv = pd.read_csv(archivo)
        except Exception:
            st.error("No se pudo leer el archivo. Verifica que sea un CSV separado por comas con encabezado.")
        else:
            errs = validar(df_csv)
            if errs:
                for e in errs:
                    st.error(e)
            else:
                res = predecir(df_csv)
                st.dataframe(res[["Probabilidad de default", "Resultado"] + REQUERIDAS[:4]], width="stretch")
                st.caption(f"{(res['Resultado'] != 'Sin alerta').sum()} de {len(res)} clientes marcados para campaña preventiva.")
