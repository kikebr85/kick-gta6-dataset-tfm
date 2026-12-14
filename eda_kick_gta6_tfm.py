#!/usr/bin/env python3
"""
EDA del TFM: genera las figuras y las estadísticas de la memoria a partir del CSV acumulado.

Uso:
    python eda_tfm.py ruta/al/kick_streams_acumulado.csv [carpeta_salida]

Salida (por defecto en ./salida_eda):
    figuras/fig_*.png        figuras usadas en la memoria (se pueden regenerar con el dataset completo)
    estadisticas.json        todas las cifras citadas en la sección de resultados
Dependencias: pip install pandas numpy matplotlib
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

AZUL, NARANJA, GRIS = "#1f4e79", "#d9822b", "#7f7f7f"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 100})

csv = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("salida_eda")
(figdir := out / "figuras").mkdir(parents=True, exist_ok=True)


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(figdir / f"{nombre}.png", dpi=200)
    plt.close(fig)


df = pd.read_csv(csv)
N_COLUMNAS = df.shape[1]
print(f"CSV leído: {csv.resolve()}")
print(f"  {len(df)} filas | {df['snapshot_utc'].nunique()} snapshots | "
      f"{df['snapshot_utc'].min()} → {df['snapshot_utc'].max()}")
print(f"  Las figuras se guardarán en: {figdir.resolve()}\n")
df["t"] = pd.to_datetime(df["snapshot_utc"], utc=True)
df["inicio"] = pd.to_datetime(df["stream_started_at"], utc=True)
df["uptime_h"] = (df["t"] - df["inicio"]).dt.total_seconds() / 3600
snaps = sorted(df["t"].unique())
S = {"generado": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC"), "csv": str(csv.name)}

# ------------------------------------------------------------------ cobertura y calidad
ts = pd.Series(pd.to_datetime(snaps, utc=True))
dif = ts.diff().dropna().dt.total_seconds() / 60
S["filas"] = len(df)
S["columnas"] = N_COLUMNAS
S["snapshots"] = len(snaps)
S["primero"], S["ultimo"] = df["snapshot_utc"].min(), df["snapshot_utc"].max()
S["horas_cubiertas"] = round((ts.max() - ts.min()).total_seconds() / 3600, 1)
S["intervalos_min"] = {str(int(k)): int(v) for k, v in dif.round().value_counts().sort_index().items()}
S["canales"] = int(df["broadcaster_user_id"].nunique())
S["directos"] = int(df["livestream_id"].nunique())
S["idiomas"] = int(df["language_code"].nunique())
S["duplicados"] = int(df.duplicated(["snapshot_utc", "livestream_id"]).sum())
S["nulos"] = {k: int(v) for k, v in df.isna().sum().items() if v}
S["is_mature_pct"] = round(df["is_mature"].mean() * 100, 1)
S["categorias_distintas"] = int(df["category_id"].nunique())

# ------------------------------------------------------------------ resumen por snapshot
g = df.groupby("t")
snap = pd.DataFrame({
    "directos": g.size(), "espectadores": g["viewers"].sum(), "max_canal": g["viewers"].max(),
    "mediana": g["viewers"].median(),
    "top10": g.apply(lambda x: x.nlargest(10, "viewers")["viewers"].sum() / x["viewers"].sum()),
    "top50": g.apply(lambda x: x.nlargest(50, "viewers")["viewers"].sum() / x["viewers"].sum()),
    "ge10": g.apply(lambda x: int((x["viewers"] >= 10).sum())),
})
S["directos_por_snapshot"] = {"min": int(snap.directos.min()), "max": int(snap.directos.max()),
                              "media": round(snap.directos.mean())}
S["directos_min_en"] = snap.directos.idxmin().strftime("%Y-%m-%d %H:%M")
S["directos_max_en"] = snap.directos.idxmax().strftime("%Y-%m-%d %H:%M")
S["espectadores_snapshot"] = {"min": int(snap.espectadores.min()), "max": int(snap.espectadores.max())}
S["espectadores_min_en"] = snap.espectadores.idxmin().strftime("%Y-%m-%d %H:%M")
S["espectadores_max_en"] = snap.espectadores.idxmax().strftime("%Y-%m-%d %H:%M")
S["max_canal_snapshot"] = {"min": int(snap.max_canal.min()), "max": int(snap.max_canal.max())}
S["top10_pct"] = [round(snap.top10.min() * 100), round(snap.top10.max() * 100)]
S["top50_pct"] = [round(snap.top50.min() * 100), round(snap.top50.max() * 100)]
S["ge10_snapshot"] = {"min": int(snap.ge10.min()), "max": int(snap.ge10.max())}
S["filas_por_snapshot_media"] = round(len(df) / len(snaps))
fmt = lambda ts: ts.strftime("%Y-%m-%d %H:%M")
ia = snap.espectadores.idxmax(); ic = snap.max_canal.idxmax()
S["pico_audiencia"] = {"snapshot": fmt(ia), "espectadores": int(snap.loc[ia, "espectadores"]),
                       "directos": int(snap.loc[ia, "directos"]), "max_canal": int(snap.loc[ia, "max_canal"])}
S["pico_canal"] = {"snapshot": fmt(ic), "max_canal": int(snap.loc[ic, "max_canal"]),
                   "espectadores": int(snap.loc[ic, "espectadores"]), "directos": int(snap.loc[ic, "directos"])}
S["dias_completos"] = []
for fecha, sub in snap.groupby(snap.index.date):
    if len(sub) >= 23:     # días UTC con cobertura (casi) completa
        S["dias_completos"].append({
            "fecha": str(fecha), "snapshots": int(len(sub)),
            "directos_min": {"hora": sub.directos.idxmin().strftime("%H:%M"), "valor": int(sub.directos.min())},
            "directos_max": {"hora": sub.directos.idxmax().strftime("%H:%M"), "valor": int(sub.directos.max())},
            "espectadores_min": {"hora": sub.espectadores.idxmin().strftime("%H:%M"), "valor": int(sub.espectadores.min())},
            "espectadores_max": {"hora": sub.espectadores.idxmax().strftime("%H:%M"), "valor": int(sub.espectadores.max())}})

# línea base de persistencia sobre las series agregadas (referencia preliminar)
for col in ["espectadores", "directos"]:
    y = snap[col].astype(float)
    e = (y - y.shift(1)).dropna()
    S[f"persistencia_{col}"] = {"MAE": round(float(e.abs().mean()), 1),
                                "RMSE": round(float(np.sqrt((e ** 2).mean())), 1),
                                "MAPE_pct": round(float((e.abs() / y.iloc[1:]).mean() * 100), 1)}

# ------------------------------------------------------------------ distribución de espectadores
q = df["viewers"].quantile([.5, .75, .9, .95, .99]).round(0)
S["viewers_cuantiles"] = {str(k): int(v) for k, v in q.items()}
S["viewers_media"] = round(df["viewers"].mean(), 1)
S["viewers_max"] = int(df["viewers"].max())
S["viewers_le5_pct"] = round((df["viewers"] <= 5).mean() * 100, 1)
S["viewers_ge10_pct"] = round((df["viewers"] >= 10).mean() * 100, 1)
S["viewers_ge100_pct"] = round((df["viewers"] >= 100).mean() * 100, 1)

# ------------------------------------------------------------------ idiomas
lang = df.groupby("language_code").agg(filas=("viewers", "size"), directos=("livestream_id", "nunique"),
                                       espectadores=("viewers", "sum"), nombre=("language", "first"))
lang["pct_filas"] = lang.filas / lang.filas.sum() * 100
lang["pct_audiencia"] = lang.espectadores / lang.espectadores.sum() * 100
lang = lang.sort_values("filas", ascending=False)
S["idiomas_top"] = [{"codigo": c, "nombre": r.nombre, "pct_filas": round(r.pct_filas, 1),
                     "pct_audiencia": round(r.pct_audiencia, 1), "directos": int(r.directos)}
                    for c, r in lang.head(8).iterrows()]
S["idiomas_top3_filas_pct"] = round(lang.head(3).pct_filas.sum(), 1)

# ------------------------------------------------------------------ tiempo en directo
u = df["uptime_h"]
S["uptime"] = {"mediana": round(u.median(), 1), "p90": round(u.quantile(.9), 1),
               "p99": round(u.quantile(.99), 1), "max": round(u.max(), 1),
               "mayor24_pct_filas": round((u > 24).mean() * 100, 1),
               "directos_mayor24": int(df[u > 24]["livestream_id"].nunique())}

# ------------------------------------------------------------------ persistencia de directos
idx = {s: i for i, s in enumerate(snaps)}
df["i"] = df["t"].map(idx)
n_obs = df.groupby("livestream_id")["i"].nunique()
S["snaps_por_directo"] = {"media": round(n_obs.mean(), 2), "mediana": float(n_obs.median()),
                          "uno_pct": round((n_obs == 1).mean() * 100, 1),
                          "cinco_o_mas_pct": round((n_obs >= 5).mean() * 100, 1),
                          "todos_pct": round((n_obs == len(snaps)).mean() * 100, 2),
                          "todos_n": int((n_obs == len(snaps)).sum())}
d = df.sort_values(["livestream_id", "i"]).copy()
d["i_sig"] = d.groupby("livestream_id")["i"].shift(-1)
d["v_sig"] = d.groupby("livestream_id")["viewers"].shift(-1)
d = d[d["i"] < len(snaps) - 1].copy()
d["sigue"] = d["i_sig"] == d["i"] + 1
d["tramo"] = pd.cut(d["viewers"], [0, 2, 9, 49, 199, 10 ** 7], labels=["1-2", "3-9", "10-49", "50-199", "≥200"])
cont = d.groupby("tramo", observed=True).agg(n=("sigue", "size"), sigue=("sigue", "mean"))
S["continuidad_por_tramo"] = {k: {"n": int(r.n), "pct": round(r.sigue * 100, 1)} for k, r in cont.iterrows()}
S["continuidad_global_pct"] = round(d["sigue"].mean() * 100, 1)
par = d[d["sigue"] & (d["viewers"] >= 10)].copy()
ratio = par["v_sig"] / par["viewers"]
S["ratio_ge10"] = {"pares": int(len(par)), "mediana": round(ratio.median(), 2),
                   "p10": round(ratio.quantile(.1), 2), "p90": round(ratio.quantile(.9), 2)}

# ------------------------------------------------------------------ palabras clave en títulos (exploratorio)
patron = re.compile(r"drop|24/7|24h|farm|marathon|maratón|badge|chest", re.I)
df["kw"] = df["stream_title"].fillna("").str.contains(patron)
dd = df.groupby("livestream_id").agg(kw=("kw", "max"), snaps=("i", "nunique"), viewers=("viewers", "median"),
                                      uptime=("uptime_h", "max"))
a, b = dd[dd.kw], dd[~dd.kw]
S["palabras_clave"] = {
    "patron": patron.pattern, "directos_con_pct": round(len(a) / len(dd) * 100, 1),
    "con": {"mediana_viewers": float(a.viewers.median()), "mediana_snapshots": float(a.snaps.median()),
            "mediana_uptime_h": round(a.uptime.median(), 1)},
    "sin": {"mediana_viewers": float(b.viewers.median()), "mediana_snapshots": float(b.snaps.median()),
            "mediana_uptime_h": round(b.uptime.median(), 1)},
}
S["palabras_clave"]["en_top50_pct_filas"] = round(
    df[df["rank_in_snapshot"] <= 50]["kw"].mean() * 100, 1)
S["palabras_clave"]["filas_pct"] = round(df["kw"].mean() * 100, 1)
S["palabras_clave"]["audiencia_pct"] = round(df.loc[df["kw"], "viewers"].sum() / df["viewers"].sum() * 100, 1)

# ================================================================== FIGURAS
# Fig 1: arquitectura de recogida
fig, ax = plt.subplots(figsize=(6.4, 2.6)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4)
cajas = [(0.1, 2.6, "cron-job.org\n(cada hora)"), (2.6, 2.6, "GitHub Actions\n(workflow_dispatch)"),
         (5.3, 2.6, "Script Python\n(kick_api_recogida.py)"), (8.0, 2.6, "API pública\nde Kick (v2)"),
         (5.3, 0.4, "Repositorio GitHub\nCSV diarios"), (2.6, 0.4, "Google Colab\nEDA y modelado")]
for x, y, txt in cajas:
    ax.add_patch(plt.Rectangle((x, y), 1.9, 1.1, fc="#e8eef5", ec=AZUL, lw=1.2))
    ax.text(x + 0.95, y + 0.55, txt, ha="center", va="center", fontsize=8)
def flecha(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color=GRIS, lw=1.3))
flecha(2.0, 3.15, 2.6, 3.15); flecha(4.5, 3.15, 5.3, 3.15); flecha(7.2, 3.15, 8.0, 3.15)
flecha(6.25, 2.6, 6.25, 1.5); flecha(5.3, 0.95, 4.5, 0.95)
guardar(fig, "fig_01_arquitectura")

# Fig 2: serie temporal agregada
fig, ax = plt.subplots(figsize=(6.4, 3.0))
ax.plot(snap.index, snap.espectadores / 1000, color=AZUL, marker="o", ms=3, label="Espectadores totales (miles)")
ax.set_ylabel("Espectadores totales (miles)", color=AZUL)
ax2 = ax.twinx(); ax2.grid(False); ax2.spines["right"].set_visible(True)
ax2.plot(snap.index, snap.directos, color=NARANJA, marker="s", ms=3, label="Directos simultáneos")
ax2.set_ylabel("Directos simultáneos", color=NARANJA)
ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=10)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m\n%H:%M")); ax.set_xlabel("Snapshot (UTC)")
guardar(fig, "fig_02_serie_agregada")

# Fig 3: distribución de espectadores
fig, ax = plt.subplots(figsize=(6.4, 2.8))
bins = np.logspace(0, np.log10(max(df.viewers.max(), 10)), 40)
ax.hist(df["viewers"].clip(lower=1), bins=bins, color=AZUL, alpha=.85)
ax.set_xscale("log"); ax.set_yscale("log")
for p, c in zip([.5, .9, .99], [NARANJA, GRIS, "#c0392b"]):
    v = df.viewers.quantile(p); ax.axvline(v, color=c, ls="--", lw=1.2, label=f"P{int(p*100)} = {v:,.0f}".replace(",", "."))
ax.set_xlabel("Espectadores por directo y snapshot (escala logarítmica)"); ax.set_ylabel("Observaciones (log)")
ax.legend(frameon=False)
guardar(fig, "fig_03_distribucion_espectadores")

# Fig 4: concentración
fig, ax = plt.subplots(figsize=(6.4, 2.8))
ax.plot(snap.index, snap.top10 * 100, color=AZUL, marker="o", ms=3, label="10 canales con más audiencia")
ax.plot(snap.index, snap.top50 * 100, color=NARANJA, marker="s", ms=3, label="50 canales con más audiencia")
ax.set_ylim(0, 100); ax.set_ylabel("% de la audiencia total")
ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=10)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m\n%H:%M")); ax.set_xlabel("Snapshot (UTC)")
ax.legend(frameon=False, loc="lower right")
guardar(fig, "fig_04_concentracion")

# Fig 5: idiomas
top = lang.head(8)
fig, ax = plt.subplots(figsize=(6.4, 2.8)); x = np.arange(len(top)); w = .38
ax.bar(x - w / 2, top.pct_filas, w, color=AZUL, label="% de observaciones (directos)")
ax.bar(x + w / 2, top.pct_audiencia, w, color=NARANJA, label="% de la audiencia")
ax.set_xticks(x); ax.set_xticklabels([f"{r.nombre}\n({c})" for c, r in top.iterrows()], fontsize=7)
ax.set_ylabel("%"); ax.legend(frameon=False)
guardar(fig, "fig_05_idiomas")

# Fig 6: tiempo en directo
fig, ax = plt.subplots(figsize=(6.4, 2.8))
ax.hist(df["uptime_h"].clip(lower=0.01), bins=np.logspace(-2, np.log10(max(u.max(), 1)), 40), color=AZUL, alpha=.85)
ax.set_xscale("log"); ax.axvline(24, color="#c0392b", ls="--", lw=1.2, label="24 horas")
ax.set_xlabel("Tiempo en directo en el momento del snapshot (horas, escala logarítmica)"); ax.set_ylabel("Observaciones")
ax.legend(frameon=False)
guardar(fig, "fig_06_tiempo_en_directo")

# Fig 7: persistencia
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.8))
cuenta = n_obs.value_counts().sort_index()
axs[0].bar(cuenta.index, cuenta.values, color=AZUL); axs[0].set_yscale("log")
axs[0].set_xlabel("Snapshots en los que aparece el directo"); axs[0].set_ylabel("Directos (log)")
axs[1].bar(cont.index.astype(str), cont.sigue * 100, color=NARANJA)
axs[1].set_ylim(0, 100); axs[1].set_xlabel("Espectadores en el snapshot"); axs[1].set_ylabel("% que sigue en el siguiente")
guardar(fig, "fig_07_persistencia")

# Fig 8: variación entre snapshots consecutivos (canales con ≥10 espectadores)
fig, ax = plt.subplots(figsize=(6.4, 2.6))
ax.hist(ratio.clip(upper=3), bins=np.linspace(0, 3, 61), color=AZUL, alpha=.85)
ax.axvline(1, color="#c0392b", ls="--", lw=1.2, label="Sin cambio (persistencia)")
ax.set_xlabel("Audiencia en el siguiente snapshot / audiencia actual (recortado en 3)"); ax.set_ylabel("Pares de observaciones")
ax.legend(frameon=False)
guardar(fig, "fig_08_variacion")

# tablas auxiliares
snap.assign(snapshot=snap.index.strftime("%Y-%m-%d %H:%M")).to_csv(out / "resumen_por_snapshot.csv", index=False)
(out / "estadisticas.json").write_text(json.dumps(S, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(S, ensure_ascii=False, indent=2))
