#!/usr/bin/env python3
"""
TFM Kick GTA VI: modelos de predicción de la audiencia horaria (SARIMA, Random Forest, XGBoost,
LightGBM, LSTM y GRU), comparados con las líneas base de persistencia y estacional ingenuo.

Entrada: la carpeta que dejan los scripts anteriores (serie_horaria.csv, features.csv y
estadisticas_preproc.json), por defecto ./salida_eda.

Uso:
    python modelos_kick_gta6_tfm.py [carpeta] [--modelos sarima,rf,xgb,lgbm,lstm,gru] [--rapido] [--semilla 42]

Protocolo (el mismo para todos los modelos):
  * Los hiperparámetros se eligen con Optuna (TPE) minimizando el error medio de una validación cruzada
    cronológica (TimeSeriesSplit, 5 pliegues, ventana expansiva) sobre el conjunto de ENTRENAMIENTO.
    En SARIMA y en las redes recurrentes se elige con el error en VALIDACIÓN.
  * Predicciones de validación: modelo entrenado solo con entrenamiento.
  * Predicciones de prueba: modelo reentrenado con entrenamiento + validación y los hiperparámetros elegidos.
  * Todos los modelos predicen una hora vista, con información anterior a la hora que se predice.
    Los modelos de aprendizaje automático estiman el incremento logarítmico respecto a la hora anterior,
    Δ = log(1+y_t) − log(1+y_{t−1}), y la predicción se reconstruye sumándolo a la audiencia de t−1.
  * Las horas interpoladas (sin snapshot) no se usan para ajustar ni para evaluar.
  * SARIMA solo se elige entre ajustes que han convergido, y se informa de cuántos no lo hicieron.
  * Se calcula un intervalo bootstrap (por bloques) de la mejora del MAE de prueba respecto a la persistencia.
  * Métricas (MAE, RMSE, MAPE) en la escala original de espectadores.

Salida (en la carpeta indicada): estadisticas_modelos.json, predicciones.csv y figuras/fig_12 a fig_16.
Dependencias: pip install numpy pandas matplotlib scikit-learn statsmodels xgboost lightgbm optuna shap tensorflow
Cada modelo se ejecuta de forma independiente: si falta una librería o un modelo falla, se informa y se continúa.
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")      # oculta los mensajes informativos de TensorFlow
import argparse
import json
import random
import sys
import time
import traceback
import warnings
from importlib import metadata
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

warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("carpeta", nargs="?", default="salida_eda")
ap.add_argument("--modelos", default="sarima,rf,xgb,lgbm,lstm,gru")
ap.add_argument("--rapido", action="store_true", help="menos pruebas de hiperparámetros (para comprobar que todo funciona)")
ap.add_argument("--semilla", type=int, default=42)
args = ap.parse_args()
SEMILLA = args.semilla
QUIERO = [m.strip() for m in args.modelos.split(",") if m.strip()]
N_TRIALS = {"rf": 6 if args.rapido else 30, "xgb": 6 if args.rapido else 40, "lgbm": 6 if args.rapido else 40,
            "lstm": 3 if args.rapido else 12, "gru": 3 if args.rapido else 12}
VENTANA = 24
AZUL, NARANJA, VERDE, GRIS, ROJO = "#1f4e79", "#d9822b", "#2e8b57", "#7f7f7f", "#c0392b"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
random.seed(SEMILLA); np.random.seed(SEMILLA)

# ------------------------------------------------------------------ librerías opcionales
def importar(nombre):
    try:
        return __import__(nombre)
    except Exception as exc:
        print(f"  [aviso] no se pudo importar {nombre}: {exc}")
        return None

sm = importar("statsmodels"); xgb = importar("xgboost"); lgb = importar("lightgbm")
optuna = importar("optuna"); shap = importar("shap"); tf = importar("tensorflow")
if optuna is not None:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
DISPONIBLE = {"sarima": sm is not None, "rf": True, "xgb": xgb is not None, "lgbm": lgb is not None,
              "lstm": tf is not None, "gru": tf is not None}
def version(p):
    try: return metadata.version(p)
    except Exception: return None
import platform
ENTORNO = {"python": platform.python_version(), **{p: version(p) for p in ("numpy", "pandas", "matplotlib", "scikit-learn", "statsmodels", "xgboost", "lightgbm", "optuna", "shap", "tensorflow")}}

# ------------------------------------------------------------------ datos
out = Path(args.carpeta); figdir = out / "figuras"; figdir.mkdir(parents=True, exist_ok=True)
P = json.load(open(out / "estadisticas_preproc.json", encoding="utf-8"))
serie = pd.read_csv(out / "serie_horaria.csv", index_col=0, parse_dates=True)
datos = pd.read_csv(out / "features.csv", index_col=0, parse_dates=True)
serie.index = pd.DatetimeIndex(serie.index, freq="h")
print(f"Carpeta: {out.resolve()}\n  serie horaria: {len(serie)} horas | filas útiles: {len(datos)} | "
      f"{serie.index[0]:%Y-%m-%d %H:%M} → {serie.index[-1]:%Y-%m-%d %H:%M}")
excl = set(P["seleccion"]["constantes"]) | {q["variable"] for q in P["seleccion"]["quitadas"]}
FEAT = [c for c in P["features_lista"] if c not in excl]
ok = ~datos["hueco_objetivo"].astype(bool)
IDX = {k: datos.index[(datos["conjunto"] == k) & ok] for k in ("train", "val", "test")}
IDX_TV = IDX["train"].append(IDX["val"])
IDX_ALL = {k: datos.index[datos["conjunto"] == k] for k in ("train", "val", "test")}
y_real = serie["viewers_total"]; ly = np.log1p(y_real); ly_prev = ly.shift(1)
POS = pd.Series(np.arange(len(serie)), index=serie.index)
print(f"  variables ({len(FEAT)}): {', '.join(FEAT)}")
print(f"  observaciones evaluables: " + ", ".join(f"{k}={len(v)}" for k, v in IDX.items()) + "\n")

def metricas(real, pred):
    e = np.asarray(real, float) - np.asarray(pred, float)
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "MAPE_pct": float(np.mean(np.abs(e) / np.asarray(real, float)) * 100)}

def reconstruir(indice, dif_pred):
    """Predicción de audiencia (escala original) a partir del incremento logarítmico previsto."""
    return pd.Series(np.expm1(ly_prev.loc[indice].values + np.asarray(dif_pred)), index=indice)

RES, PRED = {}, {}
def registrar(nombre, pred_val, pred_test, extra=None, t0=None):
    pred_val, pred_test = pred_val.dropna(), pred_test.dropna()      # por seguridad: sin predicciones ausentes
    r = {"estado": "ok", "val": metricas(y_real.loc[pred_val.index], pred_val),
         "test": metricas(y_real.loc[pred_test.index], pred_test)}
    r.update(extra or {})
    if t0: r["tiempo_s"] = round(time.time() - t0, 1)
    RES[nombre] = r; PRED[nombre] = pd.concat([pred_val, pred_test])
    print(f"  {nombre}: MAE val {r['val']['MAE']:,.0f} | test {r['test']['MAE']:,.0f}  (MAPE test {r['test']['MAPE_pct']:.1f} %)")

# ------------------------------------------------------------------ líneas base
for nombre, serie_pred in (("Persistencia", y_real.shift(1)), ("Estacional ingenuo (24 h)", y_real.shift(24))):
    registrar(nombre, serie_pred.loc[IDX["val"]], serie_pred.loc[IDX["test"]])

# ------------------------------------------------------------------ ajuste de hiperparámetros (Optuna o búsqueda aleatoria)
class EnsayoAleatorio:
    """Sustituto mínimo de optuna.Trial cuando Optuna no está instalado."""
    def __init__(self, rng): self.rng, self.params = rng, {}
    def suggest_int(self, n, lo, hi): v = int(self.rng.integers(lo, hi + 1)); self.params[n] = v; return v
    def suggest_float(self, n, lo, hi, log=False):
        v = float(np.exp(self.rng.uniform(np.log(lo), np.log(hi)))) if log else float(self.rng.uniform(lo, hi)); self.params[n] = v; return v
    def suggest_categorical(self, n, ch): v = ch[int(self.rng.integers(len(ch)))]; self.params[n] = v; return v

def ajustar(objetivo, n_trials):
    if optuna is not None:
        estudio = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEMILLA))
        estudio.optimize(objetivo, n_trials=n_trials)
        return dict(estudio.best_params), float(estudio.best_value), "optuna"
    rng = np.random.default_rng(SEMILLA); mejor = None
    for _ in range(n_trials):
        t = EnsayoAleatorio(rng); v = objetivo(t)
        if mejor is None or v < mejor[1]: mejor = (dict(t.params), v)
    return mejor[0], float(mejor[1]), "busqueda_aleatoria"

# ------------------------------------------------------------------ modelos de árboles
Y_DIF = datos["objetivo_dif"]
def cv_mae(fabrica, X, y):
    errs = []
    for a, b in TimeSeriesSplit(n_splits=5).split(X):
        m = fabrica(); m.fit(X.iloc[a], y.iloc[a]); errs.append(float(np.mean(np.abs(m.predict(X.iloc[b]) - y.iloc[b]))))
    return float(np.mean(errs))

def esp_rf(t):
    return dict(n_estimators=t.suggest_int("n_estimators", 100, 400), max_depth=t.suggest_int("max_depth", 2, 10),
                min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 10), max_features=t.suggest_float("max_features", 0.3, 1.0))
def mk_rf(p): return RandomForestRegressor(**p, random_state=SEMILLA, n_jobs=-1)
def esp_xgb(t):
    return dict(n_estimators=t.suggest_int("n_estimators", 100, 500), learning_rate=t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                max_depth=t.suggest_int("max_depth", 2, 6), subsample=t.suggest_float("subsample", 0.6, 1.0),
                colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0), min_child_weight=t.suggest_int("min_child_weight", 1, 8),
                reg_lambda=t.suggest_float("reg_lambda", 0.01, 10.0, log=True))
def mk_xgb(p): return xgb.XGBRegressor(**p, random_state=SEMILLA, n_jobs=-1, tree_method="hist", objective="reg:squarederror")
def esp_lgbm(t):
    return dict(n_estimators=t.suggest_int("n_estimators", 100, 500), learning_rate=t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                num_leaves=t.suggest_int("num_leaves", 4, 31), min_child_samples=t.suggest_int("min_child_samples", 3, 20),
                subsample=t.suggest_float("subsample", 0.6, 1.0), colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
                reg_lambda=t.suggest_float("reg_lambda", 0.01, 10.0, log=True))
def mk_lgbm(p): return lgb.LGBMRegressor(**p, subsample_freq=1, random_state=SEMILLA, n_jobs=-1, verbosity=-1)

ARBOLES = {"rf": ("Random Forest", esp_rf, mk_rf), "xgb": ("XGBoost", esp_xgb, mk_xgb), "lgbm": ("LightGBM", esp_lgbm, mk_lgbm)}
MODELOS_ARBOL = {}                    # nombre -> (modelo reentrenado con train+val)

def correr_arbol(clave):
    nombre, espacio, fabrica = ARBOLES[clave]; t0 = time.time()
    Xtr, ytr = datos.loc[IDX["train"], FEAT], Y_DIF.loc[IDX["train"]]
    params, cv, motor = ajustar(lambda t: cv_mae(lambda: fabrica(espacio(t)), Xtr, ytr), N_TRIALS[clave])
    m = fabrica(params).fit(Xtr, ytr)
    pv = reconstruir(IDX["val"], m.predict(datos.loc[IDX["val"], FEAT]))
    m2 = fabrica(params).fit(datos.loc[IDX_TV, FEAT], Y_DIF.loc[IDX_TV])
    pt = reconstruir(IDX["test"], m2.predict(datos.loc[IDX["test"], FEAT]))
    MODELOS_ARBOL[nombre] = m2
    registrar(nombre, pv, pt, {"parametros": params, "cv_mae_incremento": round(cv, 5), "ajuste": motor, "ensayos": N_TRIALS[clave]}, t0)

# ------------------------------------------------------------------ SARIMA
def correr_sarima():
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.graphics.tsaplots import plot_acf
    t0 = time.time()
    endog = ly.copy(); endog[serie["hueco"].astype(bool)] = np.nan
    fin_tr = int(POS[IDX_ALL["train"][-1]]); ini_va, fin_va = int(POS[IDX_ALL["val"][0]]), int(POS[IDX_ALL["val"][-1]])
    ini_te, fin_te = int(POS[IDX_ALL["test"][0]]), int(POS[IDX_ALL["test"][-1]])
    ordenes = [(1, 0, 0), (2, 0, 0), (1, 0, 1), (2, 0, 1), (0, 1, 1), (1, 1, 1), (2, 1, 1)]
    estac = [(0, 0, 0, 24), (1, 0, 0, 24), (0, 1, 1, 24), (1, 1, 0, 24), (1, 0, 1, 24)]
    if args.rapido:
        ordenes, estac = [(1, 0, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)], [(0, 0, 0, 24), (0, 1, 1, 24)]

    def ajustar_pred(fin_ajuste, ini_pred, fin_pred, orden, est):
        tendencia = "c" if (orden[1] == 0 and est[1] == 0) else None
        mod = SARIMAX(endog.iloc[:fin_ajuste + 1], order=orden, seasonal_order=est, trend=tendencia,
                      enforce_stationarity=False, enforce_invertibility=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = mod.fit(disp=False, maxiter=100)
            conv = bool((getattr(res, "mle_retvals", None) or {}).get("converged", True))
            if not conv:        # segundo intento: parte de los parámetros hallados y con más iteraciones
                res = mod.fit(start_params=res.params, disp=False, maxiter=300)
                conv = bool((getattr(res, "mle_retvals", None) or {}).get("converged", True))
            if not conv:        # tercer intento con otro optimizador (Powell), más lento pero más robusto
                res = mod.fit(start_params=res.params, method="powell", disp=False, maxiter=500)
                conv = bool((getattr(res, "mle_retvals", None) or {}).get("converged", True))
        ext = res.append(endog.iloc[fin_ajuste + 1:fin_pred + 1], refit=False)
        pm = ext.get_prediction(start=ini_pred, end=fin_pred).predicted_mean
        return res, pm, conv

    candidatos = []
    for o in ordenes:
        for e in estac:
            try:
                _, pm, conv = ajustar_pred(fin_tr, ini_va, fin_va, o, e)
                pred = pd.Series(np.expm1(pm.values), index=serie.index[ini_va:fin_va + 1]).loc[IDX["val"]]
                mae = float(np.mean(np.abs(y_real.loc[pred.index] - pred)))
                if np.isfinite(mae): candidatos.append((mae, o, e, conv))
            except Exception as exc:
                print(f"    SARIMA{o}x{e}: fallo ({str(exc)[:60]})")
    if not candidatos: raise RuntimeError("Ningún SARIMA candidato pudo ajustarse")
    no_conv = sum(1 for c in candidatos if not c[3])
    reserva = [c for c in candidatos if c[3]]                  # solo se eligen ajustes que han convergido
    grupo = reserva if reserva else candidatos
    grupo.sort(key=lambda c: c[0]); mae_v, orden, est, _ = grupo[0]
    _, pmv, conv_v = ajustar_pred(fin_tr, ini_va, fin_va, orden, est)
    pv = pd.Series(np.expm1(pmv.values), index=serie.index[ini_va:fin_va + 1]).loc[IDX["val"]]
    res2, pmt, conv_t = ajustar_pred(fin_va, ini_te, fin_te, orden, est)
    pt = pd.Series(np.expm1(pmt.values), index=serie.index[ini_te:fin_te + 1]).loc[IDX["test"]]
    resid = pd.Series(res2.resid, index=serie.index[:fin_va + 1]).iloc[VENTANA:].dropna()
    lb = acorr_ljungbox(resid, lags=[24], return_df=True)
    extra = {"parametros": {"orden": list(orden), "estacional": list(est)}, "ljung_box_p_lag24": round(float(lb["lb_pvalue"].iloc[0]), 4),
             "candidatos_evaluados": len(candidatos), "criterio": "MAE en validación (predicción a una hora)",
             "convergencia": {"candidatos_sin_convergencia": no_conv, "elegido_val_converge": conv_v, "elegido_final_converge": conv_t,
                              "seleccion_solo_entre_convergidos": bool(reserva)}}
    registrar("SARIMA", pv, pt, extra, t0)
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.8))
    plot_acf(resid, lags=48, ax=ax[0], color=AZUL, title="Autocorrelación de los residuos")
    ax[1].plot(resid.index, resid.values, color=AZUL, lw=0.9); ax[1].axhline(0, color=ROJO, ls="--", lw=1)
    ax[1].set_title("Residuos en el tiempo"); ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax[0].set_xlabel("Retardo (horas)"); ax[1].set_xlabel("Hora (UTC)")
    fig.tight_layout(); fig.savefig(figdir / "fig_12_residuos_sarima.png", dpi=200); plt.close(fig)

# ------------------------------------------------------------------ redes recurrentes (Keras)
HIST_RNN = {}
def preparar_secuencias():
    Z = pd.DataFrame(index=serie.index)
    Z["ly"] = ly; Z["ln_streams"] = np.log1p(serie["n_streams"]); Z["ln_max"] = np.log1p(serie["max_canal"]); Z["ln_ge10"] = np.log1p(serie["n_ge10"])
    for c in ["top10_share", "kw_share", "nuevos_pct"] + [f"share_{i}" for i in P["idiomas_composicion"]]: Z[c] = serie[c]
    h = serie.index.hour
    Z["hora_sin"], Z["hora_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    Z["fin_de_semana"] = (serie.index.dayofweek >= 5).astype(float)
    ref = Z.loc[:IDX_ALL["train"][-1]]
    mu, sd = ref.mean(), ref.std().replace(0, 1.0)
    Zs = ((Z - mu) / sd).astype("float32")
    def ventanas(indice): return np.stack([Zs.iloc[POS[t] - VENTANA:POS[t]].values for t in indice]).astype("float32")
    return ventanas

def correr_rnn(clave):
    from tensorflow import keras
    t0 = time.time(); tipo = clave.upper()
    ventanas = preparar_secuencias()
    Xtr, Xva, Xte = ventanas(IDX["train"]), ventanas(IDX["val"]), ventanas(IDX["test"]); Xtv = ventanas(IDX_TV)
    sd_y = float(Y_DIF.loc[IDX["train"]].std()) or 1.0
    ytr, yva, ytv = (Y_DIF.loc[i].values.astype("float32") / sd_y for i in (IDX["train"], IDX["val"], IDX_TV))
    capa = keras.layers.LSTM if clave == "lstm" else keras.layers.GRU

    def construir(unidades, dropout, lr):
        keras.utils.set_random_seed(SEMILLA)
        ent = keras.Input((VENTANA, Xtr.shape[2]))
        x = capa(unidades, dropout=dropout)(ent)
        x = keras.layers.Dense(16, activation="relu")(x)
        m = keras.Model(ent, keras.layers.Dense(1)(x))
        m.compile(optimizer=keras.optimizers.Adam(lr), loss="mae"); return m

    def entrenar(p, X, y, val=None, epocas=300):
        m = construir(p["unidades"], p["dropout"], p["lr"])
        cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True)] if val else []
        h = m.fit(X, y, validation_data=val, epochs=epocas, batch_size=16, callbacks=cb, verbose=0, shuffle=True)
        return m, h.history

    def objetivo(t):
        p = {"unidades": t.suggest_categorical("unidades", [16, 32, 64]), "dropout": t.suggest_float("dropout", 0.0, 0.4),
             "lr": t.suggest_float("lr", 1e-3, 1e-2, log=True)}
        _, h = entrenar(p, Xtr, ytr, (Xva, yva)); return float(min(h["val_loss"]))

    params, val_loss, motor = ajustar(objetivo, N_TRIALS[clave])
    m, h = entrenar(params, Xtr, ytr, (Xva, yva))
    mejor_epoca = int(np.argmin(h["val_loss"]) + 1)
    pv = reconstruir(IDX["val"], m.predict(Xva, verbose=0).ravel() * sd_y)
    m2, _ = entrenar(params, Xtv, ytv, None, epocas=max(mejor_epoca, 10))
    pt = reconstruir(IDX["test"], m2.predict(Xte, verbose=0).ravel() * sd_y)
    HIST_RNN[tipo] = h
    registrar(tipo, pv, pt, {"parametros": params, "val_loss_mae_escalado": round(val_loss, 4), "epocas_finales": max(mejor_epoca, 10),
                             "ajuste": motor, "ensayos": N_TRIALS[clave], "ventana_horas": VENTANA}, t0)

# ------------------------------------------------------------------ ejecución
print("Modelos:")
for clave in QUIERO:
    nombre = {"sarima": "SARIMA", "rf": "Random Forest", "xgb": "XGBoost", "lgbm": "LightGBM", "lstm": "LSTM", "gru": "GRU"}.get(clave, clave)
    if clave not in DISPONIBLE:
        print(f"  [aviso] modelo desconocido: {clave}"); continue
    if not DISPONIBLE[clave]:
        RES[nombre] = {"estado": "no ejecutado: falta una librería"}; print(f"  {nombre}: no ejecutado (falta una librería)"); continue
    try:
        if clave == "sarima": correr_sarima()
        elif clave in ARBOLES: correr_arbol(clave)
        else: correr_rnn(clave)
    except Exception as exc:
        RES[nombre] = {"estado": f"error: {str(exc)[:200]}"}
        print(f"  {nombre}: ERROR -> {exc}"); traceback.print_exc()

EJEC = [n for n, r in RES.items() if r.get("estado") == "ok"]
MODELOS_ML = [n for n in EJEC if n not in ("Persistencia", "Estacional ingenuo (24 h)")]
if not MODELOS_ML:
    print("\nNingún modelo se ha ejecutado; se guardan solo las líneas base.")

def ic_mejora(pred, n_boot=5000, bloque=4):
    """Bootstrap por bloques de la diferencia de error absoluto (persistencia − modelo) en prueba: >0 = mejora."""
    idx = pred.index
    d = (y_real.loc[idx] - y_real.shift(1).loc[idx]).abs().values - (y_real.loc[idx] - pred.values).abs().values
    n = len(d); rng = np.random.default_rng(SEMILLA); nb = int(np.ceil(n / bloque)); medias = np.empty(n_boot)
    for b in range(n_boot):
        ini = rng.integers(0, n - bloque + 1, nb)
        medias[b] = np.concatenate([d[i:i + bloque] for i in ini])[:n].mean()
    lo, hi = np.percentile(medias, [2.5, 97.5])
    return {"dif_media": round(float(d.mean())), "ic95": [round(float(lo)), round(float(hi))], "prob_mejora": round(float((medias > 0).mean()), 3)}
for n in MODELOS_ML:
    try: RES[n]["mejora_mae_prueba_vs_persistencia"] = ic_mejora(PRED[n].loc[IDX["test"]])
    except Exception as exc: print(f"  [aviso] no se pudo calcular el intervalo para {n}: {exc}")

# mejora respecto a la persistencia y mejor modelo por validación
mae_p = {c: RES["Persistencia"][c]["MAE"] for c in ("val", "test")}
for n in EJEC:
    RES[n]["mejora_vs_persistencia_pct"] = {c: round((1 - RES[n][c]["MAE"] / mae_p[c]) * 100, 1) for c in ("val", "test")}
mejor = min(MODELOS_ML, key=lambda n: RES[n]["val"]["MAE"]) if MODELOS_ML else None
mejor_prueba = min(MODELOS_ML, key=lambda n: RES[n]["test"]["MAE"]) if MODELOS_ML else None
# En SARIMA y en las redes recurrentes la validación se usa para elegir hiperparámetros o parar el entrenamiento:
# su MAE de validación es optimista frente al de los árboles (cuyos hiperparámetros se eligen con validación cruzada en entrenamiento).
VAL_OPTIMISTA = [n for n in ("SARIMA", "LSTM", "GRU") if n in MODELOS_ML]

# errores por franja horaria (UTC) en validación + prueba
FRANJAS = {"00-06": (0, 6), "06-12": (6, 12), "12-18": (12, 18), "18-24": (18, 24)}
franjas = {}
for n in EJEC:
    p = PRED[n]; e = (y_real.loc[p.index] - p).abs(); h = p.index.hour
    franjas[n] = {f: round(float(e[(h >= a) & (h < b)].mean())) for f, (a, b) in FRANJAS.items()}

# ------------------------------------------------------------------ interpretabilidad (mejor modelo de árboles)
shap_top = None; mejor_arbol = None
arboles_ok = [n for n in MODELOS_ARBOL if n in RES and RES[n].get("estado") == "ok"]
if arboles_ok:
    mejor_arbol = min(arboles_ok, key=lambda n: RES[n]["val"]["MAE"]); modelo = MODELOS_ARBOL[mejor_arbol]
    Xte = datos.loc[IDX["test"], FEAT]
    try:
        if shap is None: raise RuntimeError("shap no instalado")
        sv = shap.TreeExplainer(modelo).shap_values(Xte)
        imp = pd.Series(np.abs(sv).mean(0), index=FEAT).sort_values(ascending=False)
        plt.figure(figsize=(6.4, 3.6)); shap.summary_plot(sv, Xte, show=False, max_display=12)
        plt.title(f"Valores SHAP en prueba ({mejor_arbol})", fontsize=9); plt.tight_layout()
        plt.savefig(figdir / "fig_16_shap.png", dpi=200); plt.close(); metodo = "SHAP"
    except Exception as exc:
        print(f"  [aviso] SHAP no disponible ({str(exc)[:60]}); se usa la importancia por permutación en prueba")
        pi = permutation_importance(modelo, Xte, Y_DIF.loc[IDX["test"]], n_repeats=30, random_state=SEMILLA, scoring="neg_mean_absolute_error")
        imp = pd.Series(pi.importances_mean, index=FEAT).sort_values(ascending=False); metodo = "permutación"
        top = imp.head(12).iloc[::-1]
        fig, ax = plt.subplots(figsize=(6.4, 3.4)); ax.barh(top.index, top.values, color=NARANJA)
        ax.set_xlabel("Importancia por permutación en prueba (aumento del MAE del incremento)"); ax.tick_params(axis="y", labelsize=7)
        fig.tight_layout(); fig.savefig(figdir / "fig_16_shap.png", dpi=200); plt.close(fig)
    shap_top = {"modelo": mejor_arbol, "metodo": metodo, "top": [{"variable": v, "importancia": round(float(x), 5)} for v, x in imp.head(10).items()]}

# ------------------------------------------------------------------ figuras
if HIST_RNN:
    fig, axs = plt.subplots(1, len(HIST_RNN), figsize=(6.4, 2.7), squeeze=False)
    for a, (n, h) in zip(axs[0], HIST_RNN.items()):
        a.plot(h["loss"], color=AZUL, label="Entrenamiento"); a.plot(h["val_loss"], color=NARANJA, label="Validación")
        a.set_title(n); a.set_xlabel("Época"); a.set_ylabel("MAE (escalado)"); a.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(figdir / "fig_13_curvas_rnn.png", dpi=200); plt.close(fig)

vt = IDX["val"].append(IDX["test"])
fig, ax = plt.subplots(figsize=(6.4, 3.1))
ax.plot(vt, y_real.loc[vt] / 1000, color="black", lw=1.6, label="Real")
ax.plot(vt, y_real.shift(1).loc[vt] / 1000, color=GRIS, lw=1.1, ls="--", label="Persistencia")
mejores = {}
for familia, nombres in (("Estadístico", ["SARIMA"]), ("Árboles", ["Random Forest", "XGBoost", "LightGBM"]), ("Recurrente", ["LSTM", "GRU"])):
    cand = [n for n in nombres if n in MODELOS_ML]
    if cand: mejores[familia] = min(cand, key=lambda n: RES[n]["val"]["MAE"])
for (familia, n), color in zip(mejores.items(), (AZUL, NARANJA, VERDE)):
    ax.plot(PRED[n].index, PRED[n] / 1000, color=color, lw=1.2, label=n)
ax.axvline(IDX["test"][0], color=GRIS, ls=":"); ax.text(IDX["test"][0], ax.get_ylim()[1] * 0.97, " prueba", fontsize=7, va="top")
ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m\n%H:%M"))
ax.set_ylabel("Espectadores totales (miles)"); ax.set_xlabel("Hora (UTC)"); ax.legend(frameon=False, fontsize=7, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(); fig.savefig(figdir / "fig_14_predicciones.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 2.9)); orden = sorted(EJEC, key=lambda n: RES[n]["test"]["MAE"]); x = np.arange(len(orden)); w = 0.38
ax.bar(x - w / 2, [RES[n]["val"]["MAE"] / 1000 for n in orden], w, color=NARANJA, label="Validación")
ax.bar(x + w / 2, [RES[n]["test"]["MAE"] / 1000 for n in orden], w, color=AZUL, label="Prueba")
ax.set_xticks(x); ax.set_xticklabels([n.replace(" (24 h)", "\n(24 h)").replace(" ", "\n", 1) for n in orden], fontsize=7)
ax.set_ylabel("MAE (miles de espectadores)"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(figdir / "fig_15_errores_modelos.png", dpi=200); plt.close(fig)

# ------------------------------------------------------------------ salidas
def conv(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    return str(o)
for n in RES:
    for c in ("val", "test"):
        if isinstance(RES[n].get(c), dict): RES[n][c] = {k: (round(v) if k != "MAPE_pct" else round(v, 1)) for k, v in RES[n][c].items()}
S = {"generado": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC"), "semilla": SEMILLA, "rapido": args.rapido, "entorno": ENTORNO,
     "variables_usadas": FEAT, "ventana_horas": VENTANA, "objetivo_ml": "incremento logarítmico respecto a la hora anterior",
     "observaciones_evaluables": {k: int(len(v)) for k, v in IDX.items()},
     "modelos": RES, "mejor_por_validacion": mejor, "mejor_por_prueba": mejor_prueba, "validacion_optimista_en": VAL_OPTIMISTA, "mejor_por_familia": mejores, "franjas_mae_val_test": franjas, "interpretabilidad": shap_top}
(out / "estadisticas_modelos.json").write_text(json.dumps(S, ensure_ascii=False, indent=2, default=conv), encoding="utf-8")
pd.DataFrame({"real": y_real.loc[vt], "conjunto": ["val"] * len(IDX["val"]) + ["test"] * len(IDX["test"]),
              **{n: PRED[n].reindex(vt) for n in EJEC}}).to_csv(out / "predicciones.csv")
print(f"\nGuardado: {out / 'estadisticas_modelos.json'} | mejor por validación: {mejor} | mejor por prueba: {mejor_prueba}")
if VAL_OPTIMISTA: print(f"Nota: el MAE de validación de {', '.join(VAL_OPTIMISTA)} es optimista (se usa para ajustar el modelo); compara los modelos con el MAE de prueba.")
