#!/usr/bin/env python3
"""
TFM Kick GTA VI: preprocesado, ingeniería de características, selección de variables,
partición cronológica y líneas base (persistencia y estacional ingenuo).

Uso:
    python preprocesado_kick_gta6_tfm.py ruta/al/kick_streams_acumulado.csv [carpeta_salida]

Salida (por defecto en ./salida_eda, la misma carpeta que usa el script del EDA):
    figuras/fig_09_importancia_variables.png, fig_10_particion.png, fig_11_baselines_test.png
    estadisticas_preproc.json     cifras citadas en la memoria (apartados 4.4 a 4.7.1)
    serie_horaria.csv             serie agregada por hora (rejilla regular)
    features.csv                  matriz de variables y objetivo, con la columna 'conjunto'
    datos_limpios.csv.gz          dataset sin variables inútiles y con canales pseudonimizados

Variable de entorno opcional: PSEUDO_SALT (sal de la pseudonimización; cámbiala y no la publiques).
Dependencias: pip install pandas numpy matplotlib scikit-learn
"""
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit

AZUL, NARANJA, VERDE, GRIS = "#1f4e79", "#d9822b", "#2e8b57", "#7f7f7f"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25})
SEED = 42
SALT = os.environ.get("PSEUDO_SALT", "tfm-kick-gta6")
LAGS = [1, 2, 3, 6, 12, 24]
P_TRAIN, P_VAL = 0.70, 0.15                      # el resto es prueba
UMBRAL_COLINEAL = 0.95

csv = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("salida_eda")
(figdir := out / "figuras").mkdir(parents=True, exist_ok=True)
S = {"generado": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC"), "csv": csv.name}


def guardar(fig, nombre):
    fig.tight_layout(); fig.savefig(figdir / f"{nombre}.png", dpi=200); plt.close(fig)


# ============================================================ 1. carga y limpieza
df = pd.read_csv(csv)
print(f"CSV leído: {csv.resolve()}\n  {len(df)} filas | {df['snapshot_utc'].nunique()} snapshots | "
      f"{df['snapshot_utc'].min()} → {df['snapshot_utc'].max()}")
S["filas"], S["columnas_origen"] = len(df), df.shape[1]
df["t"] = pd.to_datetime(df["snapshot_utc"], utc=True)
df["inicio"] = pd.to_datetime(df["stream_started_at"], utc=True)
df["uptime_h"] = (df["t"] - df["inicio"]).dt.total_seconds() / 3600
S["is_mature_pct"] = round(df["is_mature"].mean() * 100, 1)

# 1.1 variables sin información útil
ELIMINAR = ["tags", "category_id", "category_name", "channel_url", "is_mature"]
S["columnas_eliminadas"] = ELIMINAR

# 1.2 idioma base a partir de language_code (en-IN -> en)
S["codigos_idioma"] = int(df["language_code"].nunique())
df["idioma_base"] = df["language_code"].fillna("").str.split("-").str[0].str.lower()
S["idiomas_base"] = int(df["idioma_base"].nunique())
S["variantes_regionales"] = sorted(set(df.loc[df["language_code"].str.contains("-", na=False), "language_code"]))

# 1.3 palabras clave en el título (heurística exploratoria)
patron = re.compile(r"drop|24/7|24h|farm|marathon|maratón|badge|chest", re.I)
df["kw"] = df["stream_title"].fillna("").str.contains(patron)

# 1.4 pseudonimización de canales
df["canal_anon"] = df["broadcaster_user_id"].astype(str).map(
    lambda x: hashlib.sha256(f"{SALT}{x}".encode()).hexdigest()[:10])
S["canales_pseudonimizados"] = int(df["canal_anon"].nunique())
limpio = df.drop(columns=ELIMINAR + ["username", "channel_slug", "broadcaster_user_id", "stream_title", "t", "inicio"])
limpio.to_csv(out / "datos_limpios.csv.gz", index=False, compression="gzip")

# ============================================================ 2. rejilla horaria regular
snaps = pd.Series(sorted(df["t"].unique()))
t0 = snaps.iloc[0]
slot_de = {t: int(round((t - t0).total_seconds() / 3600)) for t in snaps}
assert len(set(slot_de.values())) == len(slot_de), "Dos snapshots caen en la misma hora de la rejilla"
df["slot"] = df["t"].map(slot_de)
desv = [abs((t - (t0 + pd.Timedelta(hours=s))).total_seconds() / 60) for t, s in slot_de.items()]
n_slots = max(slot_de.values()) + 1
S["rejilla"] = {"horas_rejilla": n_slots, "snapshots": len(snaps), "huecos": n_slots - len(snaps),
                "desviacion_max_min": round(max(desv), 1)}

# ============================================================ 3. serie horaria agregada
g = df.groupby("slot")
tot = g["viewers"].sum()
top_idiomas = df.groupby("idioma_base")["viewers"].sum().sort_values(ascending=False).head(4).index.tolist()
S["idiomas_composicion"] = top_idiomas
serie = pd.DataFrame({
    "viewers_total": tot,
    "n_streams": g.size(),
    "max_canal": g["viewers"].max(),
    "mediana": g["viewers"].median(),
    "top10_share": g["viewers"].apply(lambda v: v.nlargest(10).sum() / v.sum()),
    "n_ge10": g["viewers"].apply(lambda v: int((v >= 10).sum())),
    "kw_share": df[df["kw"]].groupby("slot")["viewers"].sum().reindex(tot.index).fillna(0) / tot,
    "nuevos_pct": (df["uptime_h"] < 1).groupby(df["slot"]).mean() * 100,
})
for c in top_idiomas:
    serie[f"share_{c}"] = df[df["idioma_base"] == c].groupby("slot")["viewers"].sum().reindex(tot.index).fillna(0) / tot
serie = serie.reindex(range(n_slots))
serie["hueco"] = serie["viewers_total"].isna()
serie = serie.interpolate(limit=2, limit_direction="both")        # huecos aislados, si los hay
serie.index = pd.DatetimeIndex([t0 + pd.Timedelta(hours=int(i)) for i in serie.index], name="ts_utc")
S["rejilla"]["horas_hueco"] = [t.strftime("%Y-%m-%d %H:%M") for t in serie.index[serie["hueco"]]]
serie.to_csv(out / "serie_horaria.csv")
S["serie_columnas"] = [c for c in serie.columns]

# ============================================================ 4. ingeniería de características
ly = np.log1p(serie["viewers_total"])
F = pd.DataFrame(index=serie.index)
for k in LAGS: F[f"lv_lag{k}"] = ly.shift(k)
sh = ly.shift(1)
for w in (3, 6, 12): F[f"lv_media{w}"] = sh.rolling(w).mean()
F["lv_std6"] = sh.rolling(6).std()
F["dif_1"] = ly.shift(1) - ly.shift(2)
F["dif_24"] = ly.shift(1) - ly.shift(24)
F["log_n_streams_lag1"] = np.log1p(serie["n_streams"]).shift(1)
F["log_max_canal_lag1"] = np.log1p(serie["max_canal"]).shift(1)
for c in ["mediana", "top10_share", "n_ge10", "kw_share", "nuevos_pct"] + [f"share_{c}" for c in top_idiomas]:
    F[f"{c}_lag1"] = serie[c].shift(1)
h = serie.index.hour
F["hora_sin"] = np.sin(2 * np.pi * h / 24); F["hora_cos"] = np.cos(2 * np.pi * h / 24)
F["fin_de_semana"] = (serie.index.dayofweek >= 5).astype(int)
y = ly.rename("objetivo_log")                       # log(1 + audiencia total) en la hora t
y_dif = (ly - ly.shift(1)).rename("objetivo_dif")   # incremento logarítmico respecto a la hora anterior
datos = pd.concat([F, y, y_dif], axis=1).dropna()
FEATS = list(F.columns)
S["features_totales"] = len(FEATS); S["features_lista"] = FEATS
# Horas sin snapshot (interpoladas): se conservan como entrada de retardos, pero no como objetivo
datos["hueco_objetivo"] = serie["hueco"].reindex(datos.index).astype(bool)
S["filas_utiles"] = len(datos); S["filas_perdidas_por_retardos"] = len(serie) - len(datos)
S["objetivos_interpolados"] = int(datos["hueco_objetivo"].sum())

# ============================================================ 5. partición cronológica
n = len(datos); n_tr = int(P_TRAIN * n); n_va = int(P_VAL * n); n_te = n - n_tr - n_va
conj = np.array(["train"] * n_tr + ["val"] * n_va + ["test"] * n_te)
datos["conjunto"] = conj
f = lambda ts: ts.strftime("%Y-%m-%d %H:%M")
S["particion"] = {k: {"n": int((conj == k).sum()), "n_eval": int(((conj == k) & ~datos["hueco_objetivo"].values).sum()),
                      "inicio": f(datos.index[conj == k][0]), "fin": f(datos.index[conj == k][-1])}
                  for k in ("train", "val", "test")}
ok = ~datos["hueco_objetivo"]
tr = datos[(datos["conjunto"] == "train") & ok]; va = datos[(datos["conjunto"] == "val") & ok]; te = datos[(datos["conjunto"] == "test") & ok]
S["particion_max"] = {k: int(serie.loc[datos.index[conj == k], "viewers_total"].max()) for k in ("train", "val", "test")}
S["serie_max"] = int(serie["viewers_total"].max())
tscv = TimeSeriesSplit(n_splits=5)
S["validacion_cruzada"] = [{"pliegue": i + 1, "entrenamiento": int(len(a)), "validacion": int(len(b))}
                           for i, (a, b) in enumerate(tscv.split(tr))]

# ============================================================ 6. selección de variables (solo con entrenamiento)
constantes = [c for c in FEATS if tr[c].nunique() <= 1]        # sin variación en entrenamiento: no informan
FEATS_OK = [c for c in FEATS if c not in constantes]
S["constantes_en_train"] = constantes
rho_y = tr[FEATS_OK].apply(lambda c: c.corr(tr["objetivo_dif"], method="spearman"))
orden = rho_y.abs().sort_values(ascending=False).index.tolist()
corr = tr[FEATS_OK].corr(method="spearman").abs()
mantener, quitadas = [], []
for c in orden:
    pareja = next((m for m in mantener if corr.loc[c, m] > UMBRAL_COLINEAL), None)
    (quitadas.append({"variable": c, "redundante_con": pareja, "rho": round(float(corr.loc[c, pareja]), 3)})
     if pareja else mantener.append(c))
S["seleccion"] = {"umbral_colinealidad": UMBRAL_COLINEAL, "tras_filtro": len(mantener), "quitadas": quitadas, "constantes": constantes}
rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=1)
rf.fit(tr[mantener], tr["objetivo_dif"])
pi = permutation_importance(rf, va[mantener], va["objetivo_dif"], n_repeats=30, random_state=SEED,
                            scoring="neg_mean_absolute_error", n_jobs=1)
imp = pd.DataFrame({"variable": mantener, "perm_media": pi.importances_mean, "perm_std": pi.importances_std,
                    "impureza": rf.feature_importances_, "rho_spearman": rho_y[mantener].values}).sort_values("perm_media", ascending=False)
imp["estable"] = (imp["perm_media"] > 0) & (imp["perm_media"] > imp["perm_std"])
S["importancias_top"] = [{k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}
                         for r in imp.head(12).to_dict("records")]
SEL = imp.loc[imp["estable"], "variable"].tolist()
S["seleccion"]["finales"] = SEL; S["seleccion"]["n_finales"] = len(SEL)
datos.to_csv(out / "features.csv")

# ============================================================ 7. líneas base (escala original)
y_real = serie["viewers_total"]
def metricas(real, pred):
    e = real - pred
    return {"MAE": round(float(e.abs().mean())), "RMSE": round(float(np.sqrt((e ** 2).mean()))),
            "MAPE_pct": round(float((e.abs() / real).mean() * 100), 1)}
S["baselines"] = {}
for nom, d in (("val", va), ("test", te)):
    idx = d.index
    pers = y_real.shift(1).loc[idx]; est = y_real.shift(24).loc[idx]; real = y_real.loc[idx]
    S["baselines"][nom] = {"n": int(len(idx)), "persistencia": metricas(real, pers), "estacional24": metricas(real, est)}

# ============================================================ 8. figuras
# fig 9: importancia de variables
top = imp.head(10).iloc[::-1]
fig, ax = plt.subplots(1, 2, figsize=(6.4, 3.3), sharey=True)
ax[0].barh(top["variable"], top["rho_spearman"].abs(), color=AZUL); ax[0].set_xlabel("|ρ de Spearman| con el incremento\nlogarítmico (train)")
ax[1].barh(top["variable"], top["perm_media"], xerr=top["perm_std"], color=NARANJA, ecolor=GRIS)
ax[1].set_xlabel("Importancia por permutación (val)\n(aumento del MAE del incremento)")
for a in ax: a.tick_params(axis="y", labelsize=7)
guardar(fig, "fig_09_importancia_variables")

# fig 10: partición
fig, ax = plt.subplots(figsize=(6.4, 2.9))
ax.plot(serie.index, serie["viewers_total"] / 1000, color=GRIS, lw=1)
for nom, color, etiq in (("train", AZUL, "Entrenamiento"), ("val", NARANJA, "Validación"), ("test", VERDE, "Prueba")):
    ix = datos.index[datos["conjunto"] == nom]
    ax.plot(ix, y_real.loc[ix] / 1000, color=color, lw=1.8, label=etiq)
    ax.axvspan(ix[0], ix[-1], color=color, alpha=0.08)
ax.axvspan(serie.index[0], datos.index[0], color=GRIS, alpha=0.12, label="Solo retardos")
if serie["hueco"].any():
    ih = serie.index[serie["hueco"]]
    ax.scatter(ih, y_real.loc[ih] / 1000, marker="x", color="#c0392b", zorder=5, label="Hora interpolada")
ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=9)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m\n%H:%M"))
ax.set_ylabel("Espectadores totales (miles)"); ax.set_xlabel("Snapshot (UTC)"); ax.legend(frameon=False, ncol=4, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0))
guardar(fig, "fig_10_particion")

# fig 11: líneas base sobre val+test
vt = pd.concat([va, te]).index
fig, ax = plt.subplots(figsize=(6.4, 2.9))
ax.plot(vt, y_real.loc[vt] / 1000, color="black", lw=1.6, label="Real")
ax.plot(vt, y_real.shift(1).loc[vt] / 1000, color=AZUL, lw=1.2, ls="--", label="Persistencia")
ax.plot(vt, y_real.shift(24).loc[vt] / 1000, color=NARANJA, lw=1.2, ls="--", label="Estacional ingenuo (24 h)")
ax.axvline(te.index[0], color=GRIS, ls=":"); ax.text(te.index[0], ax.get_ylim()[1] * 0.97, " prueba", fontsize=7, va="top")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m\n%H:%M")); ax.set_ylabel("Espectadores totales (miles)"); ax.set_xlabel("Snapshot (UTC)")
ax.legend(frameon=False, fontsize=7)
guardar(fig, "fig_11_baselines_test")

(out / "estadisticas_preproc.json").write_text(json.dumps(S, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(S, ensure_ascii=False, indent=2))
