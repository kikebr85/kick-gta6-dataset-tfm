#!/usr/bin/env python3
"""
Recogida horaria de streams en directo de Kick con la API oficial (api.kick.com).

Cada ejecución genera UN snapshot: pide todos los directos de las categorías indicadas
(por defecto, GTA VI), calcula el ranking por espectadores y lo añade al CSV del día:

    data/snapshots/AAAA-MM-DD.csv

Un fichero por día evita ficheros gigantes en Git (el límite de GitHub es 100 MB por fichero).
Es idempotente: si el snapshot ya está en el CSV, no lo duplica.

Variables de entorno:
    KICK_CLIENT_ID, KICK_CLIENT_SECRET   credenciales de tu app en Kick (pestaña Developer)
    KICK_CATEGORY_IDS                    ids de categoría separados por comas (p. ej. "123")
    KICK_DATA_DIR                        carpeta de salida (por defecto "data")

Uso:
    python kick_api_recogida.py --find-category "grand theft auto"   # buscar el category_id
    python kick_api_recogida.py                                      # recoger un snapshot
    python kick_api_recogida.py --category-id 123 --category-id 456  # varias categorías
    python kick_api_recogida.py --merge                              # unir todos los días en un CSV

Dependencias: pip install requests pandas
"""

import argparse
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

API = "https://api.kick.com/public/v2"
TOKEN_URL = "https://id.kick.com/oauth/token"

DATA_DIR = Path(os.environ.get("KICK_DATA_DIR", "data"))
SNAP_DIR = DATA_DIR / "snapshots"
MERGED_CSV = DATA_DIR / "kick_streams_acumulado.csv"

# La API devuelve códigos de idioma (es); el dataset de Kaggle usa nombres (Spanish).
LANG_NAMES = {
    "en": "English", "es": "Spanish", "pt": "Portuguese", "fr": "French", "de": "German",
    "it": "Italian", "tr": "Turkish", "ar": "Arabic", "ru": "Russian", "ja": "Japanese",
    "ko": "Korean", "zh": "Chinese", "pl": "Polish", "nl": "Dutch", "sv": "Swedish",
    "no": "Norwegian", "da": "Danish", "fi": "Finnish", "cs": "Czech", "ro": "Romanian",
    "hu": "Hungarian", "el": "Greek", "he": "Hebrew", "hi": "Hindi", "id": "Indonesian",
    "th": "Thai", "vi": "Vietnamese", "uk": "Ukrainian",
}

COLUMNS = [
    "snapshot_utc", "rank_in_snapshot", "username", "channel_slug", "channel_url",
    "viewers", "stream_title", "language", "is_mature", "stream_started_at",
    "livestream_id",
    # extras que Kaggle no trae
    "language_code", "broadcaster_user_id", "category_id", "category_name", "tags",
]


# ----------------------------------------------------------------------------- HTTP
def _request(method, url, retries=5, **kwargs):
    """Petición con reintentos ante errores de red, 429 y 5xx."""
    last = None
    for attempt in range(retries):
        try:
            r = requests.request(method, url, timeout=30, **kwargs)
        except requests.RequestException as exc:
            last = exc
        else:
            if r.status_code == 429 or r.status_code >= 500:
                last = RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            else:
                r.raise_for_status()
                return r
        wait = min(60, 5 * 2 ** attempt)
        print(f"  reintento {attempt + 1}/{retries} en {wait}s ({last})", file=sys.stderr)
        time.sleep(wait)
    raise RuntimeError(f"Fallo tras {retries} intentos: {last}")


def get_token(client_id, client_secret):
    """Token de aplicación (client credentials). Se pide uno nuevo en cada ejecución."""
    r = _request("POST", TOKEN_URL, data={
        "grant_type": "client_credentials",
        "client_id": client_id,
        "client_secret": client_secret,
    })
    return r.json()["access_token"]


# ----------------------------------------------------------------------------- API
def fetch_livestreams(token, category_ids, limit=1000, max_pages=50):
    """Descarga todos los directos de las categorías, siguiendo la paginación por cursor."""
    headers = {"Authorization": f"Bearer {token}"}
    base = [("limit", limit)] + [("category_id", c) for c in category_ids]
    streams, seen_ids, seen_cursors, cursor = [], set(), set(), None

    for _ in range(max_pages):
        params = base + ([("cursor", cursor)] if cursor else [])
        body = _request("GET", f"{API}/livestreams", headers=headers, params=params).json()
        for s in body.get("data") or []:
            if s.get("id") not in seen_ids:  # evita duplicados entre páginas
                seen_ids.add(s.get("id"))
                streams.append(s)
        cursor = (body.get("pagination") or {}).get("next_cursor")
        if not cursor or cursor in seen_cursors:
            break
        seen_cursors.add(cursor)
    else:
        print(f"Aviso: se alcanzó el máximo de {max_pages} páginas.", file=sys.stderr)
    return streams


def find_category(token, text, max_pages=30):
    """Lista las categorías cuyo nombre contiene `text` (filtrado en local)."""
    headers = {"Authorization": f"Bearer {token}"}
    text, cursor, found = text.lower(), None, []
    for _ in range(max_pages):
        params = [("limit", 1000)] + ([("cursor", cursor)] if cursor else [])
        body = _request("GET", f"{API}/categories", headers=headers, params=params).json()
        found += [c for c in body.get("data") or [] if text in (c.get("name") or "").lower()]
        cursor = (body.get("pagination") or {}).get("next_cursor")
        if not cursor:
            break
    return found


# ----------------------------------------------------------------------------- datos
def _fmt_started(value):
    """2026-12-07T16:00:31Z -> 2026-12-07 16:00:31 (formato del dataset de Kaggle)."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return value


def normalise(streams, snapshot_label):
    """Convierte la respuesta de la API a las columnas del dataset de Kaggle (+ extras)."""
    rows = []
    for s in streams:
        user = s.get("broadcaster_user") or {}
        channel = s.get("channel") or {}
        cat = s.get("category") or {}
        slug = channel.get("slug")
        code = s.get("language_code")
        rows.append({
            "snapshot_utc": snapshot_label,
            "username": user.get("username"),
            "channel_slug": slug,
            "channel_url": f"https://kick.com/{slug}" if slug else None,
            "viewers": s.get("viewer_count"),
            "stream_title": s.get("title"),
            "language": LANG_NAMES.get(code, code),
            "is_mature": s.get("has_mature_content"),
            "stream_started_at": _fmt_started(s.get("started_at")),
            "livestream_id": s.get("id"),
            "language_code": code,
            "broadcaster_user_id": user.get("id"),
            "category_id": cat.get("id"),
            "category_name": cat.get("name"),
            "tags": "|".join(s.get("tags") or []),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Ranking dentro del snapshot: 1 = canal con más espectadores
    df = df.sort_values("viewers", ascending=False, kind="stable").reset_index(drop=True)
    df.insert(1, "rank_in_snapshot", df.index + 1)
    return df[COLUMNS]


def append_snapshot(df, snapshot_label):
    """Añade el snapshot al CSV del día. Devuelve False si ya estaba."""
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    path = SNAP_DIR / f"{snapshot_label[:10]}.csv"
    if path.exists():
        done = set(pd.read_csv(path, usecols=["snapshot_utc"])["snapshot_utc"])
        if snapshot_label in done:
            print(f"El snapshot {snapshot_label} ya estaba en {path}; no se duplica.")
            return False
        df.to_csv(path, mode="a", header=False, index=False, encoding="utf-8")
    else:
        df.to_csv(path, index=False, encoding="utf-8")
    return True


def merge_all():
    files = sorted(SNAP_DIR.glob("*.csv"))
    if not files:
        sys.exit(f"No hay ficheros en {SNAP_DIR}")
    total = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    total.to_csv(MERGED_CSV, index=False, encoding="utf-8")
    print(f"{MERGED_CSV}: {len(total)} filas, {total['snapshot_utc'].nunique()} snapshots")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Recogida horaria de Kick (API oficial)")
    ap.add_argument("--find-category", metavar="TEXTO", help="buscar el id de una categoría")
    ap.add_argument("--category-id", type=int, action="append", help="id de categoría (repetible)")
    ap.add_argument("--merge", action="store_true", help="unir los CSV diarios en uno solo")
    args = ap.parse_args()

    if args.merge:
        merge_all()
        return

    client_id = os.environ.get("KICK_CLIENT_ID")
    client_secret = os.environ.get("KICK_CLIENT_SECRET")
    if not client_id or not client_secret:
        sys.exit("Faltan KICK_CLIENT_ID y/o KICK_CLIENT_SECRET (pestaña Developer de tu cuenta de Kick).")

    snapshot_label = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    token = get_token(client_id, client_secret)

    if args.find_category:
        cats = find_category(token, args.find_category)
        if not cats:
            sys.exit("Sin resultados.")
        for c in cats:
            print(f"{c.get('id'):>8}  {c.get('name')}")
        return

    ids = args.category_id or [int(x) for x in os.environ.get("KICK_CATEGORY_IDS", "").split(",") if x.strip()]
    if not ids:
        sys.exit("Indica la categoría con --category-id o KICK_CATEGORY_IDS (usa --find-category para buscarla).")

    streams = fetch_livestreams(token, ids)
    df = normalise(streams, snapshot_label)
    if df.empty:
        print(f"{snapshot_label}: no hay directos en las categorías {ids}; no se guarda nada.")
        return
    if append_snapshot(df, snapshot_label):
        print(f"{snapshot_label}: {len(df)} directos, {int(df['viewers'].sum())} espectadores en total. "
              f"Top: {df.iloc[0]['username']} ({df.iloc[0]['viewers']})")


if __name__ == "__main__":
    main()
