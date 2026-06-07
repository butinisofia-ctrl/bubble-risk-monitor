import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

# ─── CONFIG ──────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bubble Risk Monitor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
    [data-testid="stAppViewContainer"] { background: #0d0f14; }
    [data-testid="stHeader"] { background: transparent; }
    section[data-testid="stSidebar"] { background: #13151c; }
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    .rec-card {
        background: #13151c;
        border-radius: 10px;
        padding: 14px 18px;
        margin: 6px 0;
        color: #d0d0d0;
        font-size: 14px;
    }
    .section-label {
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        color: #666;
        margin-bottom: 4px;
    }
    hr { border-color: #1e2030; }
</style>
""", unsafe_allow_html=True)

# ─── CONSTANTES ───────────────────────────────────────────────────────────────
AI_BASKET = ["NVDA", "MSFT", "GOOGL", "META", "AMZN", "AAPL", "AMD", "AVGO", "TSLA", "SMCI"]
CAPE_BASELINE = 28.6   # media baseline 2015-2019 del TFG
VIX_CALM     = 15
VIX_STRESS   = 25

# ─── DATA ────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def fetch_vix():
    hist = yf.Ticker("^VIX").history(period="2y")["Close"]
    return float(hist.iloc[-1]), hist

@st.cache_data(ttl=3600)
def fetch_cape():
    try:
        tables = pd.read_html("https://www.multpl.com/shiller-pe/table/by-month", flavor="lxml")
        df = tables[0]
        df.columns = ["Date", "Value"]
        val = df["Value"].iloc[0]
        return float(str(val).replace(",", ".").strip())
    except Exception:
        return None

@st.cache_data(ttl=3600)
def fetch_volume_z():
    hist = yf.Ticker("QQQ").history(period="3y")["Volume"]
    baseline = hist.iloc[: int(len(hist) * 0.6)]
    mu, sigma = baseline.mean(), baseline.std()
    recent = hist.iloc[-21:].mean()
    z = (recent - mu) / sigma
    return float(z), hist

@st.cache_data(ttl=3600)
def fetch_csad():
    end   = datetime.now()
    start = end - timedelta(days=550)
    raw   = yf.download(AI_BASKET, start=start, end=end, progress=False, auto_adjust=True)
    closes = raw["Close"] if "Close" in raw.columns else raw.xs("Close", axis=1, level=0)
    closes.dropna(how="all", inplace=True)
    rets  = closes.pct_change().dropna()
    rm    = rets.mean(axis=1)
    csad  = rets.sub(rm, axis=0).abs().mean(axis=1) * 100   # en %
    baseline = csad.iloc[: int(len(csad) * 0.55)]
    mu, sigma = baseline.mean(), baseline.std()
    recent = csad.iloc[-20:].mean()
    z = (recent - mu) / sigma
    return float(z), csad, float(mu)

# ─── SEÑALES ─────────────────────────────────────────────────────────────────
def clamp(v, lo=0, hi=100):
    return max(lo, min(hi, v))

def compute_signals():
    with st.spinner("Cargando datos de mercado…"):
        vix_now, vix_hist     = fetch_vix()
        cape                  = fetch_cape()
        vol_z, vol_hist       = fetch_volume_z()
        csad_z, csad_s, csad_mu = fetch_csad()

    # Sobreconfianza: VIX bajo + volumen anómalo
    vix_contrib = clamp((VIX_STRESS - vix_now) / VIX_STRESS * 80)
    vol_contrib = clamp(vol_z / 3 * 100)
    overconf = clamp(vix_contrib * 0.45 + vol_contrib * 0.55)

    # Herding: CSAD bajo vs baseline → los activos se mueven juntos
    herding = clamp((2.0 - csad_z) / 4.0 * 100)

    # Aversión / Sobrevaluación: CAPE muy por encima del baseline
    if cape:
        ovh = (cape - CAPE_BASELINE) / CAPE_BASELINE * 100
        aversion = clamp(ovh * 1.8)
    else:
        ovh = None
        aversion = 50.0

    composite = overconf * 0.35 + herding * 0.30 + aversion * 0.35

    return dict(
        vix=vix_now, cape=cape, ovh=ovh,
        vol_z=vol_z, csad_z=csad_z, csad_mu=csad_mu,
        overconf=overconf, herding=herding,
        aversion=aversion, composite=composite,
        vix_hist=vix_hist, csad_s=csad_s,
    )

# ─── GAUGE ───────────────────────────────────────────────────────────────────
def gauge(value, title):
    color = "#e74c3c" if value > 65 else "#f39c12" if value > 35 else "#2ecc71"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"font": {"size": 30, "color": "#e8e8e8"}, "suffix": ""},
        title={"text": title, "font": {"size": 13, "color": "#aaa"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#333",
                     "tickfont": {"color": "#444"}, "dtick": 25},
            "bar": {"color": color, "thickness": 0.6},
            "bgcolor": "#13151c",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 35],  "color": "#0d1a0d"},
                {"range": [35, 65], "color": "#1a1700"},
                {"range": [65, 100],"color": "#1a0d0d"},
            ],
            "threshold": {"line": {"color": "#e74c3c", "width": 2},
                          "thickness": 0.8, "value": 65},
        },
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=16, r=16, t=48, b=8),
        height=210,
    )
    return fig

# ─── RECOMENDACIONES ─────────────────────────────────────────────────────────
def recommendations(score, overconf, herding, aversion):
    if score > 65:
        level  = "🔴  Riesgo elevado de burbuja conductual"
        color  = "#e74c3c"
        recs   = []
        if overconf > 60:
            recs.append("El volumen de negociación está muy por encima de la media histórica y el VIX está bajo: señal de sobreconfianza colectiva. Antes de comprar, pregúntate si lo harías igualmente si el mercado llevara 3 meses bajando.")
        if herding > 60:
            recs.append("Los activos del sector IA se mueven de forma inusualmente correlacionada: posible efecto rebaño activo. Evita entrar en posiciones solo porque «todo el mundo lo hace».")
        if aversion > 60:
            recs.append(f"El CAPE está muy por encima de su media histórica (+{aversion:.0f} puntos de riesgo): las ganancias latentes acumuladas son altas. Si tienes plusvalías importantes, evalúa si tu exposición actual refleja tu tolerancia real al riesgo.")
        recs.append("No es necesariamente el momento de vender todo, pero sí de revisar stops, no añadir con apalancamiento y aumentar diversificación fuera del sector tech/IA.")
    elif score > 35:
        level  = "🟡  Señales mixtas — actuar con precaución"
        color  = "#f39c12"
        recs   = [
            "Las métricas no muestran una burbuja activa, pero sí condiciones que históricamente la han precedido.",
            "Mantén tus posiciones actuales pero evita aumentar concentración en activos de alta beta (IA, cripto, tech de alto crecimiento).",
            "Monitoriza el VIX: si supera 25, podría indicar inicio de fase de corrección.",
            "Si tu cartera está concentrada en el sector IA, considera rebalancear hacia activos defensivos.",
        ]
    else:
        level  = "🟢  Condiciones de mercado dentro de lo normal"
        color  = "#2ecc71"
        recs   = [
            "Las tres métricas conductuales están dentro de rangos históricos normales.",
            "No hay señales de sobreconfianza, herding ni sobrevaluación extrema en este momento.",
            "Es un entorno apropiado para seguir con tu estrategia de inversión habitual.",
            "Si utilizas dollar-cost averaging (DCA), puedes continuar con normalidad.",
        ]
    return level, color, recs

# ─── MINI CHART ──────────────────────────────────────────────────────────────
def line_chart(series, title, color, hlines=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=series.index[-252:], y=series.values[-252:],
        line=dict(color=color, width=1.8), name=title,
    ))
    if hlines:
        for y_val, label, lcolor in hlines:
            fig.add_hline(y=y_val, line_dash="dot", line_color=lcolor,
                          annotation_text=label, annotation_font_color=lcolor,
                          annotation_font_size=10)
    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color="#aaa")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#666",
        margin=dict(l=0, r=0, t=36, b=0),
        height=230,
        showlegend=False,
        xaxis=dict(showgrid=False, zeroline=False),
        yaxis=dict(showgrid=True, gridcolor="#1a1c24", zeroline=False),
    )
    return fig

# ─── MAIN ────────────────────────────────────────────────────────────────────
def main():
    # Header
    col_h, col_btn = st.columns([5, 1])
    with col_h:
        st.markdown("""
        <h1 style='color:#e8e8e8; margin-bottom:2px; font-size:28px'>
            📊 Bubble Risk Monitor
        </h1>
        <p style='color:#666; font-size:13px; margin-top:0'>
            Detección de sesgos conductuales en mercados financieros ·
            Basado en Chang et al. (2000) · Statman et al. (2006) · Grinblatt & Han (2005)
        </p>
        """, unsafe_allow_html=True)
    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔄 Actualizar", type="primary", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    st.markdown(f"<p style='color:#444; font-size:11px'>Datos actualizados: {datetime.now().strftime('%d %b %Y · %H:%M')}</p>", unsafe_allow_html=True)
    st.divider()

    s = compute_signals()

    # ── Métricas de mercado
    st.markdown("<p class='section-label'>Indicadores de mercado</p>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)

    cape_str  = f"{s['cape']:.1f}" if s['cape'] else "N/D"
    cape_dlt  = f"{s['ovh']:+.1f}% vs baseline" if s['ovh'] else ""
    vix_lbl   = "😌 Complacencia" if s['vix'] < VIX_CALM else "⚠ Tensión" if s['vix'] > VIX_STRESS else "Normal"
    vol_lbl   = "Anómalo ⚠" if abs(s['vol_z']) > 2 else "Normal"
    csad_lbl  = "Herding ↓" if s['csad_z'] < -1 else "Anti-herding ↑" if s['csad_z'] > 2 else "Normal"

    c1.metric("CAPE Shiller", cape_str, cape_dlt)
    c2.metric("VIX", f"{s['vix']:.1f}", vix_lbl)
    c3.metric("Volumen Z-Score (QQQ)", f"{s['vol_z']:+.2f}σ", vol_lbl)
    c4.metric("CSAD Z-Score (IA)", f"{s['csad_z']:+.2f}σ", csad_lbl)

    st.divider()

    # ── Gauges
    st.markdown("<p class='section-label'>Sesgos conductuales detectados</p>", unsafe_allow_html=True)
    g1, g2, g3, g4 = st.columns(4)

    with g1:
        st.plotly_chart(gauge(s['overconf'], "Sobreconfianza"), use_container_width=True)
        st.caption("VIX inverso + volumen anómalo vs baseline · Statman et al. (2006)")
    with g2:
        st.plotly_chart(gauge(s['herding'], "Efecto Rebaño"), use_container_width=True)
        st.caption("CSAD basket IA — co-movimiento vs baseline · Chang et al. (2000)")
    with g3:
        st.plotly_chart(gauge(s['aversion'], "Sobrevaluación / Aversión"), use_container_width=True)
        st.caption(f"CAPE {s['cape']:.1f} · OVH% vs baseline 28.6 · Grinblatt & Han (2005)" if s['cape'] else "CAPE no disponible")
    with g4:
        st.plotly_chart(gauge(s['composite'], "⚠  Score Riesgo Burbuja"), use_container_width=True)
        st.caption("Score compuesto ponderado de los tres sesgos")

    st.divider()

    # ── Recomendaciones
    level, color, recs = recommendations(s['composite'], s['overconf'], s['herding'], s['aversion'])
    st.markdown("<p class='section-label'>Recomendaciones para el inversor</p>", unsafe_allow_html=True)
    st.markdown(f"<h3 style='color:{color}; margin-bottom:12px'>{level}</h3>", unsafe_allow_html=True)
    for r in recs:
        st.markdown(f"""<div class='rec-card' style='border-left:3px solid {color}'>{r}</div>""",
                    unsafe_allow_html=True)

    st.divider()

    # ── Gráficos históricos
    st.markdown("<p class='section-label'>Contexto histórico — últimos 12 meses</p>", unsafe_allow_html=True)
    ch1, ch2 = st.columns(2)
    with ch1:
        st.plotly_chart(line_chart(
            s['vix_hist'], "VIX — índice de miedo del mercado", "#e74c3c",
            hlines=[(VIX_CALM, "Complacencia (15)", "#2ecc71"),
                    (VIX_STRESS, "Tensión (25)", "#f39c12")]
        ), use_container_width=True)
    with ch2:
        st.plotly_chart(line_chart(
            s['csad_s'], "CSAD basket IA (%) — dispersión de retornos", "#3498db",
            hlines=[(s['csad_mu'], f"Media baseline ({s['csad_mu']:.2f}%)", "#f39c12")]
        ), use_container_width=True)

    # ── Footer
    st.divider()
    st.caption(
        "**Metodología**: Sobreconfianza → Z-score volumen QQQ + VIX inverso (Statman et al., 2006) · "
        "Herding → CSAD 10 empresas IA: NVDA, MSFT, GOOGL, META, AMZN, AAPL, AMD, AVGO, TSLA, SMCI (Chang et al., 2000) · "
        "Aversión → Capital Gains Overhang via CAPE Shiller (Grinblatt & Han, 2005) · "
        "**Esta herramienta es orientativa y no constituye asesoramiento financiero.** "
        "Datos: Yahoo Finance · multpl.com"
    )


if __name__ == "__main__":
    main()
