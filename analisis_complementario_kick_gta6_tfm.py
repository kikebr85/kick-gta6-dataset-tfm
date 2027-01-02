#!/usr/bin/env python3
"""
TFM Kick GTA VI: análisis complementarios de los resultados de los modelos.

Usa solo los ficheros que dejan los scripts anteriores en la carpeta de salida
(serie_horaria.csv, predicciones.csv, estadisticas_modelos.json y estadisticas_preproc.json).

Uso:
    python analisis_complementario_kick_gta6_tfm.py [carpeta]        (por defecto ./salida_eda)

Salida:
    estadisticas_complementarias.json
    figuras/fig_17_error_por_dia.png, figuras/fig_18_incremento.png
Contenido: perfil horario medio, error por día (efecto festivo), combinación de modelos y capacidad
de anticipar el incremento de la audiencia (correlación y acierto de dirección).
Dependencias: pip install numpy pandas matplotlib
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AZUL, NARANJA, VERDE, GRIS = "#1f4e79", "#d9822b", "#2e8b57", "#7f7f7f"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("salida_eda")
(figdir := out / "figuras").mkdir(parents=True, exist_ok=True)
serie = pd.read_csv(out / "serie_horaria.csv", index_col=0, parse_dates=True)
pred = pd.read_csv(out / "predicciones.csv", index_col=0, parse_dates=True)
with open(out / "estadisticas_modelos.json", encoding="utf-8") as f_:
    M = json.load(f_)
ARBOL = (M.get("interpretabilidad") or {}).get("modelo") or "XGBoost"
MODELOS = [c for c in pred.columns if c not in ("real", "conjunto")]
ML6 = [c for c in ("SARIMA", "Random Forest", "XGBoost", "LightGBM", "LSTM", "GRU") if c in pred.columns]
TRES = [c for c in ("Random Forest", "XGBoost", "LightGBM") if c in pred.columns]
real = pred["real"]
S = {"generado": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC"), "mejor_arbol": ARBOL}

# 1) perfil horario medio (UTC) de la serie horaria, sin horas interpoladas
sv = serie[~serie["hueco"].astype(bool)]
g = sv.groupby(sv.index.hour)
S["perfil_horario"] = [{"hora": int(h), "audiencia_media": round(float(sv_["viewers_total"].mean())), "audiencia_mediana": round(float(sv_["viewers_total"].median())),
                        "directos_medio": round(float(sv_["n_streams"].mean()))} for h, sv_ in g]

def mae(a, b): return float(np.mean(np.abs(np.asarray(a, float) - np.asarray(b, float))))
# 2) error absoluto medio por día
dias = {}
for d, sub in pred.groupby(pred.index.date):
    if len(sub) >= 12:
        dias[str(d)] = {"observaciones": int(len(sub)), "MAE": {m: round(mae(sub["real"], sub[m])) for m in MODELOS}}
S["error_por_dia"] = dias

# 3) combinaciones de modelos (media simple)
comb = {}
BASE_T = mae(real[pred["conjunto"] == "test"], pred.loc[pred["conjunto"] == "test", "Persistencia"])
def resumen(pr):
    r = {c: mae(real[pred["conjunto"] == c], pr[pred["conjunto"] == c]) for c in ("val", "test")}
    return {"val": round(r["val"]), "test": round(r["test"]), "mejora_prueba_pct": round(abs((1 - r["test"] / BASE_T) * 100) * (1 if r["test"] <= BASE_T else -1), 1)}
for m in ["Persistencia"] + ML6: comb[m] = resumen(pred[m])
if len(TRES) == 3: comb["Media de los tres modelos de árboles"] = resumen(pred[TRES].mean(axis=1))
if len(ML6) == 6: comb["Media de los seis modelos"] = resumen(pred[ML6].mean(axis=1))
if ARBOL in pred.columns: comb[f"50 % persistencia + 50 % {ARBOL}"] = resumen(pred[["Persistencia", ARBOL]].mean(axis=1))
S["combinaciones"] = comb

# 4) capacidad de anticipar el incremento de la audiencia (escala logarítmica)
ly = np.log1p(serie["viewers_total"]); y_prev = serie["viewers_total"].shift(1)
dif_real = np.log1p(real) - np.log1p(y_prev.loc[pred.index])
dire = {}
for m in ML6:
    dp = np.log1p(pred[m]) - np.log1p(y_prev.loc[pred.index])
    ok = dif_real.notna() & dp.notna()
    dire[m] = {"n": int(ok.sum()), "pearson": round(float(np.corrcoef(dif_real[ok], dp[ok])[0, 1]), 2),
               "spearman": round(float(dif_real[ok].rank().corr(dp[ok].rank())), 2),
               "acierto_direccion_pct": round(float((np.sign(dp[ok]) == np.sign(dif_real[ok])).mean() * 100), 1)}
S["incremento"] = dire

# figuras
mejores = ["Persistencia", ARBOL] + [m for m in ("SARIMA", "GRU") if m in pred.columns]
fechas = list(dias)
fig, ax = plt.subplots(figsize=(6.4, 2.9)); x = np.arange(len(fechas)); w = 0.8 / len(mejores)
for i, (m, c) in enumerate(zip(mejores, (GRIS, AZUL, NARANJA, VERDE))):
    ax.bar(x + (i - (len(mejores) - 1) / 2) * w, [dias[f]["MAE"][m] / 1000 for f in fechas], w, color=c, label=m)
ax.set_xticks(x); ax.set_xticklabels([f"{f[8:]}/{f[5:7]}" for f in fechas]); ax.set_ylabel("MAE (miles de espectadores)"); ax.set_xlabel("Día (UTC)")
ax.legend(frameon=False, fontsize=7, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(); fig.savefig(figdir / "fig_17_error_por_dia.png", dpi=200); plt.close(fig)

dp = np.log1p(pred[ARBOL]) - np.log1p(y_prev.loc[pred.index]); ok = dif_real.notna() & dp.notna()
fig, ax = plt.subplots(figsize=(6.4, 3.0))
col = np.where(pred["conjunto"][ok] == "test", NARANJA, AZUL)
ax.scatter(dif_real[ok], dp[ok], c=col, s=14, alpha=0.8)
lim = float(max(abs(dif_real[ok]).max(), abs(dp[ok]).max())) * 1.05
ax.plot([-lim, lim], [-lim, lim], color=GRIS, ls="--", lw=1, label="Predicción perfecta"); ax.axhline(0, color=GRIS, lw=0.6); ax.axvline(0, color=GRIS, lw=0.6)
ax.set_xlabel("Incremento logarítmico real"); ax.set_ylabel(f"Incremento previsto ({ARBOL})")
ax.text(0.03, 0.95, f"r = {dire[ARBOL]['pearson']:.2f} | acierto de dirección = {dire[ARBOL]['acierto_direccion_pct']:.0f} %", transform=ax.transAxes, fontsize=8, va="top")
ax.scatter([], [], c=AZUL, s=14, label="Validación"); ax.scatter([], [], c=NARANJA, s=14, label="Prueba"); ax.legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(figdir / "fig_18_incremento.png", dpi=200); plt.close(fig)

(out / "estadisticas_complementarias.json").write_text(json.dumps(S, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: S[k] for k in ("combinaciones", "incremento")}, ensure_ascii=False, indent=1))
print(json.dumps({k: {"obs": v["observaciones"], **{m: v["MAE"][m] for m in ("Persistencia", ARBOL, "GRU")}} for k, v in S["error_por_dia"].items()}, indent=1))
