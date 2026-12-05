import os
import streamlit as st, pandas as pd, numpy as np, joblib, plotly.express as px
BASE = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="AndesRetail – Segmentación", layout="wide")

@st.cache_data
def cargar():
    return pd.read_csv(os.path.join(BASE, "clientes_segmentados.csv"))

@st.cache_resource
def modelos():
    return joblib.load(os.path.join(BASE, "scaler.joblib")), joblib.load(os.path.join(BASE, "kmeans.joblib")), joblib.load(os.path.join(BASE, "meta.joblib"))

df = cargar()
scaler, km, meta = modelos()
INFO, FEATS, LOG, ORDER, NAMES = meta["info"], meta["feats"], meta["log"], meta["order"], meta["names"]

# ---------- Sidebar ----------
st.sidebar.header("Filtros globales")
seg = st.sidebar.multiselect("Segmento", ORDER, default=ORDER)
pais = st.sidebar.multiselect("País", sorted(df.Pais.unique()), default=sorted(df.Pais.unique()))
cat = st.sidebar.multiselect("Categoría favorita", sorted(df.Categoria_Favorita.unique()), default=sorted(df.Categoria_Favorita.unique()))
canal = st.sidebar.multiselect("Canal principal", sorted(df.Canal_Principal.unique()), default=sorted(df.Canal_Principal.unique()))
g_min, g_max = float(df.Gasto_Total_USD.min()), float(df.Gasto_Total_USD.max())
gasto = st.sidebar.slider("Gasto total (USD)", g_min, g_max, (g_min, g_max))
r_min, r_max = int(df.Recencia_Dias.min()), int(df.Recencia_Dias.max())
rec = st.sidebar.slider("Recencia (días)", r_min, r_max, (r_min, r_max))

f = df[df.Segmento.isin(seg) & df.Pais.isin(pais) & df.Categoria_Favorita.isin(cat) & df.Canal_Principal.isin(canal)
       & df.Gasto_Total_USD.between(*gasto) & df.Recencia_Dias.between(*rec)]
st.sidebar.download_button("Descargar CSV filtrado", f.to_csv(index=False).encode("utf-8"),
                           "clientes_filtrados.csv", "text/csv")
st.sidebar.caption(f"{len(f):,} de {len(df):,} clientes")

st.title("AndesRetail – Segmentación de clientes")
t1, t2, t3 = st.tabs(["Resumen ejecutivo", "Exploración de clústeres", "Clasificar nuevo cliente"])

# ---------- Tab 1 ----------
with t1:
    if f.empty:
        st.warning("Los filtros no devuelven clientes.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Clientes seleccionados", f"{len(f):,}")
        c2.metric("Gasto promedio (USD)", f"{f.Gasto_Total_USD.mean():,.0f}")
        c3.metric("Recencia media (días)", f"{f.Recencia_Dias.mean():.0f}")
        c4.metric("Satisfacción promedio", f"{f.Puntaje_Satisfaccion.mean():.2f}")

        res = (f.groupby("Segmento").agg(Clientes=("CustomerID", "count"), Gasto_prom=("Gasto_Total_USD", "mean"),
               Recencia=("Recencia_Dias", "mean"), Frecuencia=("Frecuencia_Compras", "mean"),
               Descuento=("Descuento_Promedio_Pct", "mean"), Satisfaccion=("Puntaje_Satisfaccion", "mean"))
               .round(1).reset_index())
        res["Descripción"] = res.Segmento.map(lambda s: INFO[s][0])
        res["Oferta comercial"] = res.Segmento.map(lambda s: INFO[s][1])
        res["o"] = res.Segmento.map(ORDER.index); res = res.sort_values("o").drop(columns="o")
        st.subheader("Resumen comparativo por clúster")
        st.dataframe(res, width='stretch', hide_index=True)

        st.subheader("Composición")
        dim = st.radio("Ver por", ["Pais", "Categoria_Favorita", "Canal_Principal"], horizontal=True)
        comp = f.groupby([dim, "Segmento"]).size().reset_index(name="Clientes")
        st.plotly_chart(px.bar(comp, x=dim, y="Clientes", color="Segmento", barmode="stack",
                               category_orders={"Segmento": ORDER}), width='stretch')

# ---------- Tab 2 ----------
with t2:
    num = ["Recencia_Dias", "Frecuencia_Compras", "Gasto_Total_USD", "Articulos_Por_Orden",
           "Descuento_Promedio_Pct", "Puntaje_Satisfaccion", "Antiguedad_Meses"]
    a, b, c, d = st.columns(4)
    x = a.selectbox("Eje X", num, 0); y = b.selectbox("Eje Y", num, 2)
    z = c.selectbox("Eje Z (3D)", ["(ninguno)"] + num, 0); logs = d.checkbox("Escala log en ejes", value=False)
    if f.empty:
        st.warning("Sin datos con los filtros actuales.")
    else:
        kw = dict(color="Segmento", category_orders={"Segmento": ORDER}, hover_data=["CustomerID", "Pais"], opacity=0.75)
        if z == "(ninguno)":
            fig = px.scatter(f, x=x, y=y, log_x=logs, log_y=logs, **kw)
        else:
            fig = px.scatter_3d(f, x=x, y=y, z=z, **kw)
        fig.update_layout(height=620)
        st.plotly_chart(fig, width='stretch')

# ---------- Tab 3 ----------
with t3:
    st.write("Ingresa los datos del cliente. Se aplican las mismas transformaciones (log + scaler) del entrenamiento.")
    with st.form("nuevo"):
        c1, c2, c3 = st.columns(3)
        rec_n = c1.number_input("Recencia (días)", 0, 1000, 30)
        fre_n = c1.number_input("Frecuencia (pedidos)", 1, 100, 5)
        gas_n = c2.number_input("Gasto total (USD)", 1.0, 100000.0, 500.0)
        art_n = c2.number_input("Artículos por orden", 1.0, 20.0, 2.5, step=0.1)
        des_n = c3.number_input("Descuento promedio (%)", 0.0, 100.0, 12.0, step=0.5)
        sat_n = c3.slider("Satisfacción (1-5)", 1.0, 5.0, 4.0, 0.1)
        ok = st.form_submit_button("Clasificar")
    if ok:
        row = pd.DataFrame([[rec_n, fre_n, gas_n, art_n, des_n, sat_n]], columns=FEATS)
        for col in LOG: row[col] = np.log1p(row[col])
        s = NAMES[int(km.predict(scaler.transform(row))[0])]
        st.success(f"Segmento asignado: **{s}**")
        st.markdown(f"**Perfil:** {INFO[s][0]}")
        st.markdown(f"**Oferta recomendada:** {INFO[s][1]}")
