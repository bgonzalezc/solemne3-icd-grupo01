import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

st.set_page_config(
    page_title="Riesgo Crediticio - Dashboard Solemne III",
    page_icon="💳",
    layout="wide"
)

# --- CARGA DE ARTEFACTOS DEL MODELO ---
@st.cache_resource
def cargar_modelo():
    return joblib.load("models/modelo_final.joblib")

@st.cache_data
def cargar_datos():
    df = pd.read_csv("models/datos_dashboard.csv")
    with open("models/artefactos_dashboard.json", "r", encoding="utf-8") as f:
        artefactos = json.load(f)
    return df, artefactos

try:
    modelo = cargar_modelo()
    df_test, artefactos = cargar_datos()
except Exception as e:
    st.error(f"Error al cargar los archivos del modelo desde la carpeta 'models/': {e}")
    st.stop()

COLUMNAS_BASE = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
]

COLUMNAS_MODELO = COLUMNAS_BASE + ["UTILIZACION_CREDITO_1", "RATIO_PAGO_1", "MAX_ATRASO"]

def preparar_registro(df_in: pd.DataFrame) -> pd.DataFrame:
    df_proc = df_in.copy()
    df_proc["EDUCATION"] = df_proc["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df_proc["MARRIAGE"] = df_proc["MARRIAGE"].replace({0: 3})
    cols_pay = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    df_proc["UTILIZACION_CREDITO_1"] = df_proc["BILL_AMT1"] / df_proc["LIMIT_BAL"]
    df_proc["RATIO_PAGO_1"] = df_proc["PAY_AMT1"] / (df_proc["BILL_AMT2"].clip(lower=0) + 1)
    df_proc["MAX_ATRASO"] = df_proc[cols_pay].max(axis=1)
    return df_proc[COLUMNAS_MODELO]

# --- ENCABEZADO Y CONTEXTO (REQUISITO 9.6) ---
st.title("💳 Sistema de Alerta Temprana de Morosidad en Tarjetas de Crédito")
st.markdown(
    "**Contexto:** Herramienta de apoyo para el **Jefe de Riesgo Crediticio** destinada a identificar clientes "
    "con alta probabilidad de incumplimiento (`Default = 1`) en el próximo ciclo de facturación.  \n"
    "**Fuente de datos:** *Default of Credit Card Clients* (Repositorio UCI ID 350, muestra estratificada 80%, semilla = 1) | "
    "**Modelo elegido:** Random Forest Optimizado (`max_depth=9`, `n_estimators=150`)."
)

# --- CONTROLES DE EXPLORACIÓN EN BARRA LATERAL (REQUISITO 9.6) ---
st.sidebar.header("🎛️ Controles de Exploración")

umbral = st.sidebar.slider(
    "1. Umbral de probabilidad para alertar Default:",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.02,
    help="Corte estándar = 0.50. Bajarlo a ~0.44 permite superar el criterio de Recall >= 0.65."
)

opciones_mora = sorted(df_test["PAY_0"].unique().tolist())
filtro_pay0 = st.sidebar.multiselect(
    "2. Filtrar cartera por estado de pago reciente (PAY_0):",
    options=opciones_mora,
    default=opciones_mora,
    help="-2: Sin consumo | -1: Pago al día | 0: Crédito rotativo | >=1: Meses de atraso"
)

if not filtro_pay0:
    st.warning("⚠️ Selecciona al menos una categoría en el filtro de estado de pago (`PAY_0`) para visualizar los datos.")
    st.stop()

df_filtrado = df_test[df_test["PAY_0"].isin(filtro_pay0)].copy()
y_real_filt = df_filtrado["Y_real"]
y_pred_umbral = (df_filtrado["Prob_Default"] >= umbral).astype(int)

# --- PESTAÑAS PRINCIPALES ---
tab1, tab2, tab3 = st.tabs([
    "📊 Resultados del Modelo y Exploración",
    "🔍 Evaluar Nuevo Cliente (Formulario / CSV)",
    "📌 Hallazgos, Decisión y Limitaciones"
])

# ==============================================================================
# TAB 1: RESULTADOS DE PRUEBA Y EXPLORACIÓN INTERACTIVA (9.2 y 9.6)
# ==============================================================================
with tab1:
    st.subheader("1. Métricas Oficiales del Conjunto de Prueba Reservado (Corte estándar 0.50)")
    df_comp = pd.DataFrame(artefactos["metricas_comparativas"])
    st.dataframe(df_comp, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader(f"2. Simulación Dinámica sobre Cartera Filtrada (n = {len(df_filtrado):,} clientes | Umbral = {umbral:.2f})")

    rec_actual = recall_score(y_real_filt, y_pred_umbral, zero_division=0)
    prec_actual = precision_score(y_real_filt, y_pred_umbral, zero_division=0)
    f1_actual = f1_score(y_real_filt, y_pred_umbral, zero_division=0)
    acc_actual = accuracy_score(y_real_filt, y_pred_umbral)
    alertados = int(y_pred_umbral.sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Recall (Clase Default=1)", f"{rec_actual:.2%}", delta=f"{(rec_actual - 0.65)*100:+.1f} pp vs meta 65%")
    c2.metric("Precision (Default=1)", f"{prec_actual:.2%}")
    c3.metric("F1-Score (Default=1)", f"{f1_actual:.4f}")
    c4.metric("Accuracy Global", f"{acc_actual:.2%}")
    c5.metric("Clientes Alertados", f"{alertados:,}", f"{alertados/len(df_filtrado)*100:.1f}% de selección")

    col_g1, col_g2 = st.columns(2)

    with col_g1:
        cm = confusion_matrix(y_real_filt, y_pred_umbral, labels=[0, 1])
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            color_continuous_scale="Blues",
            labels=dict(x="Predicción del Modelo", y="Condición Real", color="Clientes"),
            x=["Cumple pago (0)", "Default (1)"],
            y=["Cumple pago (0)", "Default (1)"],
            title=f"Matriz de Confusión (Umbral = {umbral:.2f})"
        )
        fig_cm.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_cm, use_container_width=True)
        st.caption(
            "**Interpretación:** Muestra los aciertos y errores en la cartera filtrada. Reducir el umbral aumenta "
            "los verdaderos positivos (morosos detectados), aunque incrementa las falsas alarmas."
        )

    with col_g2:
        imp_dict = artefactos["top_importancias"]
        df_imp = pd.DataFrame({
            "Variable": list(imp_dict.keys()),
            "Importancia": list(imp_dict.values())
        }).sort_values("Importancia", ascending=True)

        fig_imp = px.bar(
            df_imp,
            x="Importancia",
            y="Variable",
            orientation="h",
            title="Top 10 Variables Más Influyentes del Modelo (Importancia Gini)",
            labels={"Importancia": "Importancia Relativa", "Variable": "Atributo"},
            color_discrete_sequence=["#2b5c8f"]
        )
        st.plotly_chart(fig_imp, use_container_width=True)
        st.caption(
            "**Interpretación:** El atraso reciente (`PAY_0`) y el peor atraso en 6 meses (`MAX_ATRASO`, creada con IA) "
            "concentran el 37% del peso predictivo del modelo."
        )

    st.subheader("3. Distribución de Probabilidad de Default en el Segmento Seleccionado")
    df_filtrado["Condición Real"] = df_filtrado["Y_real"].map({0: "Cumple pago (0)", 1: "Default (1)"})
    fig_hist = px.histogram(
        df_filtrado,
        x="Prob_Default",
        color="Condición Real",
        nbins=30,
        barmode="overlay",
        opacity=0.7,
        color_discrete_map={"Cumple pago (0)": "#2b5c8f", "Default (1)": "#d9534f"},
        labels={"Prob_Default": "Probabilidad Estimada de Default", "count": "Cantidad de Clientes"},
        title="Separación de Probabilidades Estimadas según Comportamiento Real"
    )
    fig_hist.add_vline(x=umbral, line_dash="dash", line_color="black", annotation_text=f"Umbral {umbral:.2f}")
    st.plotly_chart(fig_hist, use_container_width=True)

# ==============================================================================
# TAB 2: INGRESO DE NUEVOS REGISTROS Y MANEJO DE ERRORES (9.3 y 9.4)
# ==============================================================================
with tab2:
    st.subheader("Evaluación Individual de Cliente")
    st.write("Ingresa los datos del titular para estimar su probabilidad de incumplimiento el próximo mes.")

    with st.form("form_cliente"):
        col1, col2, col3 = st.columns(3)
        with col1:
            limit_bal = st.number_input("Cupo de crédito (LIMIT_BAL en NT$)", min_value=-100000.0, value=120000.0, step=10000.0)
            age = st.number_input("Edad (AGE en años)", min_value=0, max_value=120, value=34, step=1)
            sex = st.selectbox("Sexo (SEX)", options=[1, 2], format_func=lambda x: "1 - Masculino" if x == 1 else "2 - Femenino")
            education = st.selectbox(
                "Nivel educacional (EDUCATION)",
                options=[1, 2, 3, 4],
                index=1,
                format_func=lambda x: {1: "1 - Posgrado", 2: "2 - Universidad", 3: "3 - Secundaria", 4: "4 - Otros"}[x]
            )
            marriage = st.selectbox(
                "Estado civil (MARRIAGE)",
                options=[1, 2, 3],
                index=1,
                format_func=lambda x: {1: "1 - Casado/a", 2: "2 - Soltero/a", 3: "3 - Otros"}[x]
            )

        with col2:
            st.markdown("**Estado de pago últimos 6 meses** (`-1`: al día, `0`: rotativo, `1..8`: meses atraso)")
            pay_0 = st.number_input("Septiembre (PAY_0)", min_value=-2, max_value=9, value=0)
            pay_2 = st.number_input("Agosto (PAY_2)", min_value=-2, max_value=9, value=0)
            pay_3 = st.number_input("Julio (PAY_3)", min_value=-2, max_value=9, value=0)
            pay_4 = st.number_input("Junio (PAY_4)", min_value=-2, max_value=9, value=0)
            pay_5 = st.number_input("Mayo (PAY_5)", min_value=-2, max_value=9, value=0)
            pay_6 = st.number_input("Abril (PAY_6)", min_value=-2, max_value=9, value=0)

        with col3:
            st.markdown("**Facturación (BILL_AMT) y Abonos (PAY_AMT) en NT$**")
            bill_1 = st.number_input("Facturación Septiembre (BILL_AMT1)", value=45000.0, step=1000.0)
            bill_2 = st.number_input("Facturación Agosto (BILL_AMT2)", value=42000.0, step=1000.0)
            bill_3 = st.number_input("Facturación Julio (BILL_AMT3)", value=40000.0, step=1000.0)
            bill_4 = st.number_input("Facturación Junio (BILL_AMT4)", value=38000.0, step=1000.0)
            bill_5 = st.number_input("Facturación Mayo (BILL_AMT5)", value=35000.0, step=1000.0)
            bill_6 = st.number_input("Facturación Abril (BILL_AMT6)", value=32000.0, step=1000.0)

        c_p1, c_p2, c_p3, c_p4, c_p5, c_p6 = st.columns(6)
        pay_amt1 = c_p1.number_input("Pago Sept (PAY_AMT1)", value=2000.0, step=500.0)
        pay_amt2 = c_p2.number_input("Pago Ago (PAY_AMT2)", value=2000.0, step=500.0)
        pay_amt3 = c_p3.number_input("Pago Jul (PAY_AMT3)", value=1500.0, step=500.0)
        pay_amt4 = c_p4.number_input("Pago Jun (PAY_AMT4)", value=1500.0, step=500.0)
        pay_amt5 = c_p5.number_input("Pago May (PAY_AMT5)", value=1500.0, step=500.0)
        pay_amt6 = c_p6.number_input("Pago Abr (PAY_AMT6)", value=1500.0, step=500.0)

        submitted = st.form_submit_button("Predecir Riesgo de Default")

    if submitted:
        errores = []
        if limit_bal <= 0:
            errores.append("El cupo de crédito (`LIMIT_BAL`) debe ser estrictamente mayor a 0 NT$.")
        if age < 18 or age > 100:
            errores.append("La edad (`AGE`) debe estar entre 18 y 100 años para titulares de tarjeta de crédito.")
        if any(p < 0 for p in [pay_amt1, pay_amt2, pay_amt3, pay_amt4, pay_amt5, pay_amt6]):
            errores.append("Los montos abonados (`PAY_AMT1..6`) no pueden ser valores negativos.")

        if errores:
            for err in errores:
                st.error(f"❌ Dato inválido: {err}")
        else:
            registro = pd.DataFrame([{
                "LIMIT_BAL": limit_bal, "SEX": sex, "EDUCATION": education, "MARRIAGE": marriage, "AGE": age,
                "PAY_0": pay_0, "PAY_2": pay_2, "PAY_3": pay_3, "PAY_4": pay_4, "PAY_5": pay_5, "PAY_6": pay_6,
                "BILL_AMT1": bill_1, "BILL_AMT2": bill_2, "BILL_AMT3": bill_3,
                "BILL_AMT4": bill_4, "BILL_AMT5": bill_5, "BILL_AMT6": bill_6,
                "PAY_AMT1": pay_amt1, "PAY_AMT2": pay_amt2, "PAY_AMT3": pay_amt3,
                "PAY_AMT4": pay_amt4, "PAY_AMT5": pay_amt5, "PAY_AMT6": pay_amt6
            }])
            X_nuevo = preparar_registro(registro)
            prob = float(modelo.predict_proba(X_nuevo)[:, 1][0])
            clase_pred = int(prob >= umbral)

            st.success("✅ Evaluación completada correctamente.")
            r1, r2, r3 = st.columns(3)
            r1.metric("Probabilidad de Default", f"{prob:.2%}")
            r2.metric("Clasificación (Umbral activo)", "⚠️ RIESGO DE DEFAULT (1)" if clase_pred == 1 else "✅ CUMPLE PAGO (0)")
            r3.metric("Utilización de Cupo Actual", f"{X_nuevo['UTILIZACION_CREDITO_1'].iloc[0]:.1%}")

    st.divider()
    st.subheader("Evaluación por Lote (Carga de Archivo CSV)")
    st.write("Sube un archivo `.csv` con las 23 columnas originales del cliente para obtener predicciones masivas.")

    plantilla_csv = df_test[COLUMNAS_BASE].head(5).to_csv(index=False).encode("utf-8")
    st.download_button(
        "📥 Descargar plantilla CSV de ejemplo (5 registros)",
        data=plantilla_csv,
        file_name="plantilla_clientes_uci.csv",
        mime="text/csv"
    )

    archivo_csv = st.file_uploader("Selecciona un archivo CSV", type=["csv"])
    if archivo_csv is not None:
        try:
            df_subido = pd.read_csv(archivo_csv)
            faltantes = [c for c in COLUMNAS_BASE if c not in df_subido.columns]
            if faltantes:
                st.error(f"❌ El archivo CSV está incompleto. Faltan las siguientes columnas obligatorias: {faltantes}")
            elif df_subido[COLUMNAS_BASE].isnull().any().any():
                st.error("❌ El archivo contiene valores vacíos o nulos (NaN). Completa todas las celdas antes de subirlo.")
            elif (df_subido["LIMIT_BAL"] <= 0).any() or (df_subido["AGE"] < 18).any():
                st.error("❌ El archivo contiene registros inválidos (`LIMIT_BAL <= 0` o `AGE < 18`). Revisa los datos e intenta nuevamente.")
            else:
                X_lote = preparar_registro(df_subido)
                probs_lote = modelo.predict_proba(X_lote)[:, 1]
                df_resultado = df_subido.copy()
                df_resultado["Prob_Default"] = np.round(probs_lote, 4)
                df_resultado["Prediccion_Clase"] = (probs_lote >= umbral).astype(int)
                st.success(f"✅ Se procesaron {len(df_resultado)} registros sin errores.")
                st.dataframe(df_resultado[["LIMIT_BAL", "AGE", "PAY_0", "Prob_Default", "Prediccion_Clase"]], use_container_width=True)
        except Exception as e:
            st.error(f"❌ No se pudo procesar el archivo CSV. Verifica que tenga formato válido separado por comas. Detalle: {e}")

# ==============================================================================
# TAB 3: HALLAZGOS, IMPLICACIÓN PARA LA DECISIÓN Y LIMITACIONES (9.2 y 9.6)
# ==============================================================================
with tab3:
    st.subheader("Hallazgo Principal e Implicación para la Decisión")
    st.info(
        "**Hallazgo clave:** El historial de atraso más reciente (`PAY_0`), el máximo retraso acumulado en 6 meses "
        "(`MAX_ATRASO`) y el porcentaje de utilización de cupo (`UTILIZACION_CREDITO_1`) explican más del **41%** "
        "de la capacidad predictiva del modelo. Cuando un cliente alcanza 2 o más meses de atraso, su tasa de "
        "incumplimiento supera el **60%**.\n\n"
        "**Implicación para el Jefe de Riesgo Crediticio:** Permite focalizar campañas preventivas de bajo costo "
        "(recordatorios tempranos, congelamiento preventivo de aumentos de cupo y ofertas de repactación) en el subconjunto "
        "de clientes alertados antes del cierre de facturación, reduciendo pérdidas por incobrabilidad sin saturar al equipo de cobranza."
    )

    st.subheader("Limitaciones Técnicas y del Conjunto de Datos")
    st.markdown(
        "- **Sensibilidad bajo corte estándar (`0.50`):** Con el umbral por defecto, el modelo obtiene un `Recall = 59,90%` "
        "(bajo la meta ideal de `65%`). Calibrar el umbral a `0.44` en la barra lateral permite superar dicha meta antes de un piloto operativo.\n"
        "- **Tasa moderada de falsas alarmas (`Precision = 46,83%`):** Aproximadamente la mitad de los clientes alertados finalmente cumple su pago, "
        "por lo que las acciones sugeridas deben ser preventivas y no punitivas.\n"
        "- **Contexto histórico:** Los datos provienen de Taiwán (año 2005) y no incluyen ingresos declarados ni deudas en otras entidades financieras, "
        "requiriendo validación con datos recientes de la institución antes de su despliegue en producción."
    )
