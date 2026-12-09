import io
import json
import logging
import math
import re
import ssl
import subprocess
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import urllib3
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("opm_etl")

VERSION = "OPM v6.5 · Multi-Capa + Tasa Real Fisher + Balance Reservas FMI (BCRA v4.0 + INDEC + ArgentinaDatos)"
FECHA_INICIO = "2021-01-01"
OUTPUT_JSON = Path("opm_tablero.json")

MESES_ES = {
    "enero": 1,
    "ene": 1,
    "febrero": 2,
    "feb": 2,
    "marzo": 3,
    "mar": 3,
    "abril": 4,
    "abr": 4,
    "mayo": 5,
    "may": 5,
    "junio": 6,
    "jun": 6,
    "julio": 7,
    "jul": 7,
    "agosto": 8,
    "ago": 8,
    "septiembre": 9,
    "setiembre": 9,
    "sep": 9,
    "set": 9,
    "octubre": 10,
    "oct": 10,
    "noviembre": 11,
    "nov": 11,
    "diciembre": 12,
    "dic": 12,
}


# ==============================================================================
# 1. CAPA DE TRANSPORTE HTTP AISLADA
# ==============================================================================

class LegacyTLSAdapter(HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        try:
            ctx.set_ciphers("DEFAULT@SECLEVEL=1")
        except Exception:
            pass
        kwargs["ssl_context"] = ctx
        return super().init_poolmanager(*args, **kwargs)


def _build_retry() -> Retry:
    return Retry(
        total=3,
        connect=3,
        read=3,
        status=3,
        backoff_factor=1.0,
        status_forcelist=[408, 429, 500, 502, 503, 504],
        allowed_methods=frozenset(["GET"]),
        raise_on_status=False,
    )


def crear_sesion_bcra() -> requests.Session:
    s = requests.Session()
    s.headers.update(
        {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
            "Accept": "application/json, text/plain, application/vnd.ms-excel, */*",
            "Accept-Language": "es-AR,es;q=0.9",
        }
    )
    adapter = LegacyTLSAdapter(max_retries=_build_retry())
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def crear_sesion_web() -> requests.Session:
    s = requests.Session()
    s.headers.update(
        {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
            "Accept": "application/json, text/csv, application/vnd.ms-excel, text/plain, */*",
            "Accept-Language": "es-AR,es;q=0.9",
        }
    )
    adapter = HTTPAdapter(max_retries=_build_retry())
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


SESSION_BCRA = crear_sesion_bcra()
SESSION_WEB = crear_sesion_web()


# ==============================================================================
# 2. UTILIDADES DE NORMALIZACIÓN Y VALIDACIÓN
# ==============================================================================

def _norm(txt: str) -> str:
    txt = unicodedata.normalize("NFKD", str(txt or "")).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", txt.lower()).strip()


def _sanitizar(obj):
    if isinstance(obj, dict):
        return {k: _sanitizar(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitizar(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        if math.isnan(float(obj)) or math.isinf(float(obj)):
            return None
        return round(float(obj), 4)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def _validar_serie(s: pd.Series, min_val: float | None = None, max_val: float | None = None) -> pd.Series:
    if s is None or s.empty:
        return pd.Series(dtype=float)
    s_clean = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if s_clean.empty:
        return pd.Series(dtype=float)
    s_clean = s_clean[~s_clean.index.duplicated(keep="last")].sort_index()
    ult = float(s_clean.iloc[-1])
    if min_val is not None and ult < min_val:
        return pd.Series(dtype=float)
    if max_val is not None and ult > max_val:
        return pd.Series(dtype=float)
    return s_clean


def combinar_por_frescura(candidatos: list[tuple[pd.Series, str, str]]) -> tuple[pd.Series, str, str]:
    validos = [(s.dropna(), sid, org) for s, sid, org in candidatos if s is not None and not s.dropna().empty]
    if not validos:
        return pd.Series(dtype=float), "N/D", "BCRA"
    validos.sort(key=lambda item: item[0].index.max(), reverse=True)
    s_top, id_top, org_top = validos[0]
    s_merged = s_top.copy()
    for s_extra, _, _ in validos[1:]:
        s_merged = s_merged.combine_first(s_extra)
    return s_merged.sort_index(), id_top, org_top


def _ultimo_par(s: pd.Series) -> tuple[str | None, float | None]:
    s_clean = s.dropna()
    if s_clean.empty:
        return None, None
    return s_clean.index.max().strftime("%Y-%m-%d"), float(s_clean.iloc[-1])


def _leer_excel_bytes(raw_bytes: bytes) -> dict[str, pd.DataFrame]:
    is_xlsx = raw_bytes[:2] == b"PK"
    if not is_xlsx:
        try:
            import xlrd  # noqa: F401
        except ImportError:
            log.info("[Excel] Instalando xlrd para lectura de cuadros oficiales .xls...")
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "xlrd"], check=False)

    engine = "openpyxl" if is_xlsx else "xlrd"
    try:
        return pd.read_excel(io.BytesIO(raw_bytes), sheet_name=None, header=None, engine=engine)
    except Exception:
        return pd.read_excel(io.BytesIO(raw_bytes), sheet_name=None, header=None)


# ==============================================================================
# 3. CONECTORES OFICIALES (BCRA v4.0, INDEC DIRECTO, DATOS GOB, ARGENTINADATOS)
# ==============================================================================

def cargar_catalogo_bcra() -> list[dict]:
    catalogo: list[dict] = []
    limit = 1000
    offset = 0

    for _ in range(5):
        url = f"https://api.bcra.gob.ar/estadisticas/v4.0/Monetarias?Limit={limit}&Offset={offset}"
        try:
            r = SESSION_BCRA.get(url, timeout=15, verify=False)
            if r.status_code != 200:
                log.warning(f"[BCRA v4] Catálogo HTTP {r.status_code} en offset={offset}")
                break
            batch = r.json().get("results", [])
            if not isinstance(batch, list) or not batch:
                break
            catalogo.extend(batch)
            if len(batch) < limit:
                break
            offset += limit
        except Exception as e:
            log.warning(f"[BCRA v4] Error catálogo offset={offset}: {e}")
            break

    if catalogo:
        log.info(f"[BCRA v4] Catálogo completo indexado: {len(catalogo)} variables")
    return catalogo


def resolver_bcra(
    catalogo: list[dict],
    patrones: list[str],
    fallback_ids: list[int],
    excluir_patron: str | None = None,
) -> tuple[list[int], dict[int, dict]]:
    ids: list[int] = []
    spots_map: dict[int, dict] = {}
    rx_excl = re.compile(excluir_patron, re.IGNORECASE) if excluir_patron else None

    for item in catalogo:
        vid = item.get("idVariable") or item.get("id")
        if vid is not None:
            spots_map[int(vid)] = item

    for pat in patrones:
        rx = re.compile(pat, re.IGNORECASE)
        matches = []
        for item in catalogo:
            desc = _norm(item.get("descripcion") or item.get("description") or "")
            vid = item.get("idVariable") or item.get("id")
            if vid is None or not rx.search(desc):
                continue
            if rx_excl and rx_excl.search(desc):
                continue
            ult_f = str(item.get("ultFechaInformado") or item.get("fecha") or "")
            matches.append((ult_f, int(vid)))
        matches.sort(key=lambda t: t[0], reverse=True)
        for _, vid_int in matches:
            if vid_int not in ids:
                ids.append(vid_int)

    for fid in fallback_ids:
        if fid not in ids:
            ids.append(fid)

    return ids, spots_map


def fetch_bcra_serie(var_id: int, spot_item: dict | None = None, desde: str = FECHA_INICIO) -> pd.Series:
    hasta = datetime.now().strftime("%Y-%m-%d")
    fechas: list[pd.Timestamp] = []
    valores: list[float] = []
    offset = 0
    limit = 3000

    for _ in range(3):
        url = (
            f"https://api.bcra.gob.ar/estadisticas/v4.0/Monetarias/{var_id}"
            f"?Desde={desde}&Hasta={hasta}&Limit={limit}&Offset={offset}"
        )
        try:
            r = SESSION_BCRA.get(url, timeout=15, verify=False)
            if r.status_code != 200:
                break
            results = r.json().get("results", [])
            if not results:
                break

            if isinstance(results[0], dict) and isinstance(results[0].get("detalle"), list):
                detalle = results[0]["detalle"]
                for item in detalle:
                    f_str = item.get("fecha") or item.get("date")
                    v_num = item.get("valor") if "valor" in item else item.get("value")
                    if f_str is not None and v_num is not None:
                        fechas.append(pd.to_datetime(f_str))
                        valores.append(float(v_num))
                if len(detalle) < limit:
                    break
            else:
                for item in results:
                    f_str = item.get("fecha") or item.get("date")
                    v_num = item.get("valor") if "valor" in item else item.get("value")
                    if f_str is not None and v_num is not None:
                        fechas.append(pd.to_datetime(f_str))
                        valores.append(float(v_num))
                if len(results) < limit:
                    break
            offset += limit
        except Exception as e:
            log.debug(f"[BCRA v4] Fallo serie id={var_id}: {e}")
            break

    if spot_item:
        f_spot = spot_item.get("ultFechaInformado") or spot_item.get("fecha") or spot_item.get("date")
        v_spot = (
            spot_item.get("ultValorInformado")
            if "ultValorInformado" in spot_item
            else (spot_item.get("valor") if "valor" in spot_item else spot_item.get("value"))
        )
        if f_spot and v_spot is not None:
            fechas.append(pd.to_datetime(f_spot))
            valores.append(float(v_spot))

    if not fechas:
        return pd.Series(dtype=float)

    s = pd.Series(valores, index=pd.DatetimeIndex(fechas)).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s[s.index >= pd.to_datetime(desde)]


def fetch_datos_gob_id(sid: str, desde: str = FECHA_INICIO) -> pd.Series:
    for fmt in ("json", "csv"):
        url = f"https://apis.datos.gob.ar/series/api/series/?ids={sid}&start_date={desde}&limit=5000&format={fmt}"
        try:
            r = SESSION_WEB.get(url, timeout=10)
            if r.status_code != 200:
                continue
            if fmt == "json":
                data = r.json().get("data", [])
                fechas = [pd.to_datetime(row[0]) for row in data if len(row) >= 2 and row[1] is not None]
                valores = [float(row[1]) for row in data if len(row) >= 2 and row[1] is not None]
                if fechas:
                    s = pd.Series(valores, index=pd.DatetimeIndex(fechas)).sort_index()
                    return s[~s.index.duplicated(keep="last")]
            else:
                if "indice_tiempo" in r.text[:120]:
                    df_csv = pd.read_csv(io.StringIO(r.text))
                    if df_csv.shape[1] >= 2:
                        s = pd.Series(
                            pd.to_numeric(df_csv.iloc[:, 1], errors="coerce").values,
                            index=pd.to_datetime(df_csv.iloc[:, 0]),
                        ).dropna().sort_index()
                        if not s.empty:
                            return s[~s.index.duplicated(keep="last")]
        except Exception:
            continue
    return pd.Series(dtype=float)


def fetch_indec_emae_oficial(desde: str = FECHA_INICIO) -> tuple[pd.Series, pd.Series, str]:
    urls_indec = [
        "https://www.indec.gob.ar/ftp/cuadros/economia/sh_emae_mensual_base2004.xls",
        "http://www.indec.gob.ar/ftp/cuadros/economia/sh_emae_mensual_base2004.xls",
        "https://www.indec.gob.ar/ftp/cuadros/economia/sh_emae_mensual_base2004.xlsx",
    ]

    for url in urls_indec:
        try:
            r = SESSION_WEB.get(url, timeout=25, verify=False)
            if r.status_code != 200 or len(r.content) < 4096:
                continue

            sheets = _leer_excel_bytes(r.content)
            for sheet_name, df_raw in sheets.items():
                if df_raw is None or df_raw.empty or df_raw.shape[1] < 3:
                    continue

                current_year: int | None = None
                month_col_idx: int | None = None
                registros: list[tuple[pd.Timestamp, int, dict[int, float]]] = []

                for r_idx in range(len(df_raw)):
                    row_vals = df_raw.iloc[r_idx].tolist()
                    found_month: int | None = None
                    found_mcol: int | None = None

                    for c_idx in range(min(4, len(row_vals))):
                        cell = row_vals[c_idx]
                        if cell is None or (isinstance(cell, float) and np.isnan(cell)):
                            continue
                        txt = _norm(str(cell)).replace("*", "").strip()
                        if txt in MESES_ES:
                            found_month = MESES_ES[txt]
                            found_mcol = c_idx
                            break

                    if found_month is None or found_mcol is None:
                        continue

                    if month_col_idx is None:
                        month_col_idx = found_mcol

                    for y_col in range(0, found_mcol + 1):
                        y_cell = row_vals[y_col]
                        if y_cell is None or (isinstance(y_cell, float) and np.isnan(y_cell)):
                            continue
                        m_year = re.search(r"\b(199\d|20[0-3]\d)\b", str(y_cell))
                        if m_year:
                            current_year = int(m_year.group(1))
                            break

                    if current_year is None:
                        continue

                    dt = pd.Timestamp(year=current_year, month=found_month, day=1)
                    num_map: dict[int, float] = {}
                    for c_idx in range(found_mcol + 1, len(row_vals)):
                        val = pd.to_numeric(row_vals[c_idx], errors="coerce")
                        if pd.notna(val) and np.isfinite(val):
                            num_map[c_idx] = float(val)

                    if num_map:
                        registros.append((dt, r_idx, num_map))

                if len(registros) < 24 or month_col_idx is None:
                    continue

                first_data_row = registros[0][1]
                all_cols = sorted({c for _, _, nm in registros for c in nm})
                index_cols: list[tuple[int, str]] = []

                for c_idx in all_cols:
                    vals = [nm[c_idx] for _, _, nm in registros if c_idx in nm]
                    if len(vals) < 24:
                        continue
                    if 70.0 <= vals[-1] <= 250.0 and 70.0 <= float(np.median(vals)) <= 250.0:
                        hdr_parts = []
                        for hr in range(max(0, first_data_row - 6), first_data_row):
                            for hc in (c_idx, max(month_col_idx + 1, c_idx - 1)):
                                if hc < df_raw.shape[1]:
                                    v_h = df_raw.iat[hr, hc]
                                    if pd.notna(v_h):
                                        hdr_parts.append(_norm(str(v_h)))
                        hdr_txt = " ".join(hdr_parts)
                        if "tendencia" in hdr_txt:
                            continue
                        index_cols.append((c_idx, hdr_txt))

                if not index_cols:
                    continue

                col_orig = next((c for c, h in index_cols if "original" in h), index_cols[0][0])
                col_des = next(
                    (c for c, h in index_cols if c != col_orig and "desestacionaliz" in h),
                    next((c for c, _ in index_cols if c != col_orig), None),
                )

                s_orig = pd.Series(
                    {dt: nm[col_orig] for dt, _, nm in registros if col_orig in nm}
                ).sort_index()
                s_orig = s_orig[~s_orig.index.duplicated(keep="last")]
                s_orig = s_orig[s_orig.index >= pd.to_datetime(desde)]

                s_des = pd.Series(dtype=float)
                if col_des is not None:
                    s_des = pd.Series(
                        {dt: nm[col_des] for dt, _, nm in registros if col_des in nm}
                    ).sort_index()
                    s_des = s_des[~s_des.index.duplicated(keep="last")]
                    s_des = s_des[s_des.index >= pd.to_datetime(desde)]

                if not s_orig.empty:
                    log.info(
                        f"[INDEC EMAE] Serie oficial extraída de '{sheet_name}' ({len(s_orig)} obs., últ={s_orig.index.max().strftime('%Y-%m')}: {s_orig.iloc[-1]:.2f})"
                    )
                    return s_orig, s_des, "INDEC sh_emae_mensual_base2004.xls"

        except Exception as e:
            log.warning(f"[INDEC EMAE] Error procesando {url}: {e}")

    return pd.Series(dtype=float), pd.Series(dtype=float), "N/D"


def fetch_argentinadatos(path: str, keys: list[str], desde: str = FECHA_INICIO) -> pd.Series:
    try:
        r = SESSION_WEB.get(f"https://api.argentinadatos.com/v1/{path}", timeout=18)
        if r.status_code != 200:
            log.warning(f"[ArgentinaDatos] {path} HTTP {r.status_code}")
            return pd.Series(dtype=float)
        payload = r.json()
        if not isinstance(payload, list):
            return pd.Series(dtype=float)
        fechas, valores = [], []
        for item in payload:
            f_str = item.get("fecha")
            val = next((item.get(k) for k in keys if item.get(k) is not None), None)
            if f_str and val is not None and str(f_str) >= desde:
                fechas.append(pd.to_datetime(f_str))
                valores.append(float(val))
        if not fechas:
            return pd.Series(dtype=float)
        s = pd.Series(valores, index=pd.DatetimeIndex(fechas)).sort_index()
        return s[~s.index.duplicated(keep="last")]
    except Exception as e:
        log.warning(f"[ArgentinaDatos] Error en {path}: {e}")
        return pd.Series(dtype=float)


# ==============================================================================
# 4. CONECTOR ESPECIALIZADO PARA REM (BCRA v4.0 ID=29 + ARGENTINADATOS /finanzas/rem)
# ==============================================================================

def _normalizar_escala_rem(s: pd.Series, es_12m: bool) -> pd.Series:
    if s.dropna().empty:
        return s
    ult = float(s.dropna().iloc[-1])
    if es_12m and 0 < ult < 1.5:
        return s * 100.0
    if not es_12m and 0 < ult < 0.25:
        return s * 100.0
    return s


def fetch_rem_argentinadatos(desde: str = FECHA_INICIO) -> tuple[pd.Series, pd.Series]:
    try:
        r = SESSION_WEB.get("https://api.argentinadatos.com/v1/finanzas/rem", timeout=20)
        if r.status_code != 200:
            return pd.Series(dtype=float), pd.Series(dtype=float)
        data = r.json()
        if not isinstance(data, list) or not data:
            return pd.Series(dtype=float), pd.Series(dtype=float)

        f_1m, v_1m = [], []
        f_12m, v_12m = [], []

        for rep in data:
            if not isinstance(rep, dict):
                continue
            f_rep = rep.get("fecha") or rep.get("periodo")
            if not f_rep or str(f_rep) < desde:
                continue
            dt_rep = pd.to_datetime(str(f_rep)[:10])

            for k_m in ("mensual", "inflacionMensual", "ipcMensual"):
                arr_m = rep.get(k_m)
                if isinstance(arr_m, list) and arr_m:
                    first = arr_m[0]
                    if isinstance(first, dict):
                        val = first.get("mediana") if first.get("mediana") is not None else first.get("valor")
                        if val is not None:
                            f_1m.append(dt_rep)
                            v_1m.append(float(val))
                            break
                elif isinstance(arr_m, (int, float)):
                    f_1m.append(dt_rep)
                    v_1m.append(float(arr_m))
                    break

            for k_12 in ("proximos12Meses", "interanual", "inflacionInteranual", "ipcInteranual"):
                arr_12 = rep.get(k_12)
                if isinstance(arr_12, list) and arr_12:
                    target = next(
                        (x for x in arr_12 if isinstance(x, dict) and str(x.get("horizonte", "")).startswith("12")),
                        arr_12[-1],
                    )
                    if isinstance(target, dict):
                        val = target.get("mediana") if target.get("mediana") is not None else target.get("valor")
                        if val is not None:
                            f_12m.append(dt_rep)
                            v_12m.append(float(val))
                            break
                elif isinstance(arr_12, (int, float)):
                    f_12m.append(dt_rep)
                    v_12m.append(float(arr_12))
                    break

        s1 = pd.Series(v_1m, index=pd.DatetimeIndex(f_1m)).sort_index() if f_1m else pd.Series(dtype=float)
        s12 = pd.Series(v_12m, index=pd.DatetimeIndex(f_12m)).sort_index() if f_12m else pd.Series(dtype=float)
        if not s1.empty:
            s1 = _normalizar_escala_rem(s1[~s1.index.duplicated(keep="last")], False)
        if not s12.empty:
            s12 = _normalizar_escala_rem(s12[~s12.index.duplicated(keep="last")], True)
        return s12, s1
    except Exception as e:
        log.warning(f"[REM ArgentinaDatos] Excepción: {e}")
        return pd.Series(dtype=float), pd.Series(dtype=float)


def obtener_series_rem(catalogo_bcra: list[dict], desde: str = FECHA_INICIO) -> tuple[pd.Series, str, pd.Series, str]:
    cand_12: list[tuple[pd.Series, str, str]] = []
    cand_1: list[tuple[pd.Series, str, str]] = []

    ids_r12, spots_r12 = resolver_bcra(
        catalogo_bcra,
        [r"rem.*12\s*meses", r"rem.*interanual", r"expectativas.*inflacion.*12"],
        [29],
        excluir_patron=r"(nucleo|tipo de cambio|tasa|badlar|tamar|pib|pbi)",
    )
    for bid in ids_r12[:3]:
        s_try = fetch_bcra_serie(bid, spot_item=spots_r12.get(bid), desde=desde)
        s_val = _validar_serie(_normalizar_escala_rem(s_try, True), min_val=5.0, max_val=250.0)
        if not s_val.empty:
            cand_12.append((s_val, f"BCRA v4 id={bid}", "BCRA"))
            break

    ids_r1, spots_r1 = resolver_bcra(
        catalogo_bcra,
        [r"rem.*(prox|proximo\s*mes|mensual|1\s*mes)", r"expectativas.*inflacion.*mensual"],
        [],
        excluir_patron=r"(12\s*meses|interanual|nucleo|tipo de cambio|tasa|badlar|tamar|pib|pbi)",
    )
    for bid in ids_r1[:3]:
        s_try = fetch_bcra_serie(bid, spot_item=spots_r1.get(bid), desde=desde)
        s_val = _validar_serie(_normalizar_escala_rem(s_try, False), min_val=0.3, max_val=30.0)
        if not s_val.empty:
            cand_1.append((s_val, f"BCRA v4 id={bid}", "BCRA"))
            break

    ad_12, ad_1 = fetch_rem_argentinadatos(desde=desde)
    ad_12_val = _validar_serie(ad_12, min_val=5.0, max_val=250.0)
    ad_1_val = _validar_serie(ad_1, min_val=0.3, max_val=30.0)
    if not ad_12_val.empty:
        cand_12.append((ad_12_val, "ArgentinaDatos REM 12m", "REM BCRA"))
    if not ad_1_val.empty:
        cand_1.append((ad_1_val, "ArgentinaDatos REM 1m", "REM BCRA"))

    s12, id12, _ = combinar_por_frescura(cand_12)
    s1, id1, _ = combinar_por_frescura(cand_1)
    return s12, id12, s1, id1


# ==============================================================================
# 5. MÓDULO CONTABLE DE RESERVAS INTERNACIONALES (CRITERIO FMI + COMPOSICIÓN)
# ==============================================================================

def _parse_balance_bcra_excel() -> dict:
    """
    Descarga el Balance histórico/mensual oficial del BCRA (balbcrhis.xls / balser.xls),
    recorre tanto el bloque de Activo como el bloque de Pasivo ('conclusión'),
    y extrae las partidas del último cierre disponible en miles de pesos.
    """
    urls_bal = [
        "https://www.bcra.gob.ar/archivos/Pdfs/PublicacionesEstadisticas/balbcrhis.xls",
        "https://www.bcra.gob.ar/archivos/Pdfs/estadisticas/balser.xls",
        "http://www.bcra.gob.ar/archivos/Pdfs/PublicacionesEstadisticas/balbcrhis.xls",
    ]

    for url in urls_bal:
        try:
            r = SESSION_BCRA.get(url, timeout=25, verify=False)
            if r.status_code != 200 or len(r.content) < 4096:
                continue

            sheets = _leer_excel_bytes(r.content)
            for sheet_name, df_raw in sheets.items():
                if df_raw is None or df_raw.empty or df_raw.shape[1] < 5:
                    continue

                # Detectar bloques horizontales dentro de la hoja (Activo vs. Pasivo conclusión)
                block_starts = [0]
                for r_idx in range(1, len(df_raw)):
                    row_txt = _norm(" ".join(str(x) for x in df_raw.iloc[r_idx, :4].tolist() if pd.notna(x)))
                    if "balance del banco central" in row_txt or "conclusion" in row_txt:
                        block_starts.append(r_idx)
                block_starts.append(len(df_raw))

                registros_por_periodo: dict[pd.Timestamp, dict[str, float]] = {}

                for b_i in range(len(block_starts) - 1):
                    r_ini = block_starts[b_i]
                    r_fin = block_starts[b_i + 1]
                    df_blk = df_raw.iloc[r_ini:r_fin].reset_index(drop=True)

                    cur_year: int | None = None
                    data_rows: list[tuple[pd.Timestamp, int, dict[int, float]]] = []

                    for r_idx in range(len(df_blk)):
                        row_vals = df_blk.iloc[r_idx].tolist()
                        found_month: int | None = None
                        found_mcol: int | None = None

                        for c_idx in range(min(4, len(row_vals))):
                            cell = row_vals[c_idx]
                            if cell is None or (isinstance(cell, float) and np.isnan(cell)):
                                continue
                            if isinstance(cell, (pd.Timestamp, datetime)):
                                dt_cell = pd.to_datetime(cell)
                                found_month = dt_cell.month
                                cur_year = dt_cell.year
                                found_mcol = c_idx
                                break
                            txt = _norm(str(cell)).replace("*", "").strip()
                            if txt in MESES_ES:
                                found_month = MESES_ES[txt]
                                found_mcol = c_idx
                                break

                        if found_month is None or found_mcol is None:
                            continue

                        for y_col in range(0, found_mcol + 1):
                            y_cell = row_vals[y_col]
                            if y_cell is None or (isinstance(y_cell, float) and np.isnan(y_cell)):
                                continue
                            m_year = re.search(r"\b(199\d|20[0-3]\d)\b", str(y_cell))
                            if m_year:
                                cur_year = int(m_year.group(1))
                                break

                        if cur_year is None or cur_year < 2015:
                            continue

                        dt_per = pd.Timestamp(year=cur_year, month=found_month, day=1)
                        num_map: dict[int, float] = {}
                        for c_idx in range(found_mcol + 1, len(row_vals)):
                            val = pd.to_numeric(row_vals[c_idx], errors="coerce")
                            if pd.notna(val) and np.isfinite(val):
                                num_map[c_idx] = float(val)

                        if num_map:
                            data_rows.append((dt_per, r_idx, num_map))

                    if len(data_rows) < 6:
                        continue

                    first_dr = data_rows[0][1]
                    last_dt, _, last_nums = data_rows[-1]

                    # Reconstruir encabezados de cada columna numérica
                    col_headers: dict[int, str] = {}
                    for c_idx in last_nums:
                        parts = []
                        for hr in range(max(0, first_dr - 8), first_dr):
                            for hc in range(max(0, c_idx - 1), min(df_blk.shape[1], c_idx + 2)):
                                vh = df_blk.iat[hr, hc]
                                if pd.notna(vh):
                                    parts.append(_norm(str(vh)))
                        col_headers[c_idx] = " ".join(parts)

                    bucket = registros_por_periodo.setdefault(last_dt, {})

                    for c_idx, val in last_nums.items():
                        hdr = col_headers.get(c_idx, "")
                        if "reservas internacionales" in hdr and "total" in hdr and "brutas" not in bucket:
                            bucket["brutas"] = val
                        elif re.search(r"\boro\b", hdr) and "oro" not in bucket:
                            bucket["oro"] = val
                        elif "divisas" in hdr and "colocaciones" not in hdr and "divisas" not in bucket:
                            bucket["divisas"] = val
                        elif "colocaciones" in hdr and "divisas" in hdr and "colocaciones" not in bucket:
                            bucket["colocaciones"] = val
                        elif ("aladi" in hdr or "convenios" in hdr) and "aladi" not in bucket:
                            bucket["aladi"] = val
                        elif ("cuentas corrientes" in hdr or "efectivo minimo" in hdr) and "extranjera" in hdr and "encajes" not in bucket:
                            bucket["encajes"] = val
                        elif ("otras entidades" in hdr or "swap" in hdr) and "oblig_otras_ent" not in bucket:
                            bucket["oblig_otras_ent"] = val
                        elif ("asignaciones" in hdr and "deg" in hdr) and "deg" not in bucket:
                            bucket["deg"] = val
                        elif ("organismos internacionales" in hdr) and "organismos" not in bucket:
                            bucket["organismos"] = val
                        elif ("otros pasivos" in hdr) and "otros_pasivos" not in bucket:
                            bucket["otros_pasivos"] = val

                if registros_por_periodo:
                    ultimo_per = max(registros_por_periodo.keys())
                    datos_ult = registros_por_periodo[ultimo_per]
                    if datos_ult:
                        log.info(
                            f"[Balance BCRA] Cierre contable extraído ({ultimo_per.strftime('%Y-%m')}) desde {url}: {list(datos_ult.keys())}"
                        )
                        return {
                            "periodo": ultimo_per.strftime("%Y-%m"),
                            "fuente": Path(url).name,
                            "partidas_ars": datos_ult,
                        }
        except Exception as e:
            log.warning(f"[Balance BCRA] Error leyendo {url}: {e}")

    return {}


def construir_panel_reservas(df_d: pd.DataFrame, catalogo_bcra: list[dict]) -> dict:
    """
    Construye el módulo completo de Reservas Internacionales:
      1. Seguimiento diario: Brutas vs. Netas de Encajes (BCRA v4.0)
      2. Puente contable hasta el Criterio FMI (Balance BCRA + BCRA v4.0)
      3. Composición del Activo de Reservas (Oro, Divisas, Colocaciones, ALADI/Otros)
    """
    f_brutas, v_brutas = _ultimo_par(df_d["reservas_brutas"]) if (not df_d.empty and "reservas_brutas" in df_d.columns) else (None, None)
    f_enc, v_enc = _ultimo_par(df_d["encajes_usd"]) if (not df_d.empty and "encajes_usd" in df_d.columns) else (None, None)
    _, v_tc = _ultimo_par(df_d["tc_mayorista"]) if (not df_d.empty and "tc_mayorista" in df_d.columns) else (None, None)

    v_enc_abs = abs(v_enc) if v_enc is not None else None
    v_neta_enc = (v_brutas - v_enc_abs) if (v_brutas is not None and v_enc_abs is not None) else None

    # Intentar también extraer partidas de composición directamente desde catálogo BCRA v4.0 si existen
    comp_v4: dict[str, float] = {}
    if catalogo_bcra:
        specs_comp = [
            ("oro", [r"reservas.*oro", r"^oro.*millones"]),
            ("divisas", [r"reservas.*divisas", r"^divisas.*millones"]),
            ("colocaciones", [r"colocaciones realizables en divisas"]),
        ]
        for k_comp, pats in specs_comp:
            ids_c, spots_c = resolver_bcra(catalogo_bcra, pats, [], excluir_patron=r"variacion")
            for bid in ids_c[:2]:
                s_c = fetch_bcra_serie(bid, spot_item=spots_c.get(bid))
                if not s_c.empty and float(s_c.iloc[-1]) > 0:
                    comp_v4[k_comp] = float(s_c.iloc[-1])
                    break

    bal_info = _parse_balance_bcra_excel()
    partidas_ars = bal_info.get("partidas_ars", {})
    periodo_bal = bal_info.get("periodo")
    fuente_bal = bal_info.get("fuente", "Balance Semanal BCRA")

    # Determinar factor de conversión de miles de pesos a millones de USD
    tc_cierre = v_tc
    if periodo_bal and not df_d.empty and "tc_mayorista" in df_d.columns:
        tc_mes = df_d.loc[df_d.index.strftime("%Y-%m") == periodo_bal, "tc_mayorista"].dropna()
        if not tc_mes.empty:
            tc_cierre = float(tc_mes.iloc[-1])

    brutas_ref_bal = v_brutas
    if periodo_bal and not df_d.empty and "reservas_brutas" in df_d.columns:
        br_mes = df_d.loc[df_d.index.strftime("%Y-%m") == periodo_bal, "reservas_brutas"].dropna()
        if not br_mes.empty:
            brutas_ref_bal = float(br_mes.iloc[-1])

    # Calibración automática de escala (miles de $ vs millones de $)
    divisor_usd = (1000.0 * tc_cierre) if tc_cierre else None
    if divisor_usd and "brutas" in partidas_ars and brutas_ref_bal and brutas_ref_bal > 0:
        ratio_est = partidas_ars["brutas"] / brutas_ref_bal
        # Si el balance vino en millones de pesos en lugar de miles, ratio_est ~ tc_cierre
        if abs(ratio_est - tc_cierre) < abs(ratio_est - 1000.0 * tc_cierre):
            divisor_usd = tc_cierre

    def _to_musd(key: str) -> float | None:
        if key not in partidas_ars or not divisor_usd or divisor_usd <= 0:
            return None
        return abs(float(partidas_ars[key])) / divisor_usd

    # 1. Composición del Activo de Reservas (en millones de USD y %)
    oro_usd = comp_v4.get("oro") or _to_musd("oro")
    divisas_usd = comp_v4.get("divisas") or _to_musd("divisas")
    colocaciones_usd = comp_v4.get("colocaciones") or _to_musd("colocaciones")
    aladi_usd = _to_musd("aladi")

    brutas_base_comp = brutas_ref_bal or _to_musd("brutas") or v_brutas
    composicion_activo = []
    suma_identificada = 0.0

    for label_c, val_c, desc_c in [
        ("Oro", oro_usd, "Tenencias físicas en bóvedas y colocaciones en el exterior valuadas a mercado"),
        ("Divisas", divisas_usd, "Billetes y saldos líquidos a la vista en cuentas corresponsales del exterior"),
        ("Colocaciones realizables en divisas", colocaciones_usd, "Depósitos a plazo e instrumentos líquidos de alta calificación (incluye tramo activado del swap)"),
        ("Convenios ALADI y otros", aladi_usd, "Saldos netos de compensación regional y otros activos externos computables"),
    ]:
        if val_c is not None and val_c > 0:
            suma_identificada += val_c
            pct = (val_c / brutas_base_comp * 100.0) if (brutas_base_comp and brutas_base_comp > 0) else None
            composicion_activo.append(
                {
                    "rubro": label_c,
                    "valor_musd": val_c,
                    "participacion_pct": pct,
                    "detalle": desc_c,
                }
            )

    if composicion_activo and brutas_base_comp and (brutas_base_comp - suma_identificada) > 150.0 and aladi_usd is None:
        resto_usd = brutas_base_comp - suma_identificada
        composicion_activo.append(
            {
                "rubro": "Otros activos externos / ALADI",
                "valor_musd": resto_usd,
                "participacion_pct": (resto_usd / brutas_base_comp * 100.0),
                "detalle": "Convenios bilaterales de crédito y partidas residuales del activo externo",
            }
        )

    # 2. Puente Contable de Reservas Netas (Criterio FMI)
    # Partimos del corte contable (o diario vigente si el balance aún no cerró el mes corriente)
    brutas_puente = brutas_base_comp
    encajes_puente = _to_musd("encajes") or v_enc_abs
    swap_otras_ent = _to_musd("oblig_otras_ent")
    otros_pasivos_fx = _to_musd("otros_pasivos")
    deg_y_org = sum(x for x in [_to_musd("deg"), _to_musd("organismos")] if x is not None) if (
        _to_musd("deg") is not None or _to_musd("organismos") is not None
    ) else None

    # Consolidar líneas bilaterales / swap PBOC
    swap_total_puente = None
    if swap_otras_ent is not None or otros_pasivos_fx is not None:
        swap_total_puente = (swap_otras_ent or 0.0) + (otros_pasivos_fx or 0.0)

    reservas_netas_fmi = None
    if brutas_puente is not None and encajes_puente is not None:
        reservas_netas_fmi = brutas_puente - encajes_puente - (swap_total_puente or 0.0) - (deg_y_org or 0.0)

    puente_fmi = [
        {
            "concepto": "(+) Reservas Internacionales Brutas",
            "signo": "+",
            "valor_musd": brutas_puente,
            "nota": "Stock total de activos externos registrados en el balance del BCRA",
        },
        {
            "concepto": "(-) Encajes en moneda extranjera",
            "signo": "-",
            "valor_musd": -encajes_puente if encajes_puente is not None else None,
            "nota": "Cuentas corrientes y efectivo mínimo de entidades financieras en USD",
        },
        {
            "concepto": "(-) Swap PBOC y otras líneas bilaterales / repos",
            "signo": "-",
            "valor_musd": -swap_total_puente if swap_total_puente is not None else None,
            "nota": "Obligaciones con otras entidades y pasivos bilaterales en moneda extranjera",
        },
        {
            "concepto": "(-) Asignaciones de DEG y obligaciones con organismos",
            "signo": "-",
            "valor_musd": -deg_y_org if deg_y_org is not None else None,
            "nota": "Pasivos de corto plazo con organismos internacionales y asignaciones DEG (FMI)",
        },
        {
            "concepto": "(=) Reservas Netas (Criterio FMI)",
            "signo": "=",
            "valor_musd": reservas_netas_fmi,
            "nota": "Activos externos propios de libre disponibilidad netos de pasivos exigibles",
        },
    ]

    return {
        "corte_diario": f_brutas,
        "corte_contable": periodo_bal or (f_brutas[:7] if f_brutas else None),
        "fuente_contable": fuente_bal,
        "resumen": {
            "reservas_brutas_musd": v_brutas,
            "encajes_usd_musd": v_enc_abs,
            "reservas_netas_encajes_musd": v_neta_enc,
            "reservas_netas_fmi_musd": reservas_netas_fmi,
        },
        "puente_fmi": puente_fmi,
        "composicion_activo": composicion_activo,
        "metodologia": (
            "Las reservas brutas y los encajes en moneda extranjera se actualizan diariamente vía BCRA v4.0. "
            "La composición del activo y los pasivos descontados bajo el criterio FMI (swap de monedas con el PBOC, "
            "líneas bilaterales, asignaciones de DEG y obligaciones con organismos) se extraen del último cierre "
            "del Balance del BCRA valuados al Tipo de Cambio Mayorista (Com. A 3500)."
        ),
    }


# ==============================================================================
# 6. PIPELINE PRINCIPAL DE LOS INDICADORES CANÓNICOS
# ==============================================================================

def build_observatorio():
    catalogo = cargar_catalogo_bcra()
    fuentes_detalle: dict[str, dict] = {}
    series_diarias: dict[str, pd.Series] = {}

    # --- A. SERIES DIARIAS (BCRA v4.0 + MERCADO) ---
    specs_bcra = [
        (
            "tasa_pol_monetaria",
            [r"tasa de politica monetaria.*% n\.a", r"tasa de politica monetaria"],
            [26, 6],
            r"variacion",
            "Tasa de Política Monetaria (BCRA)",
            "% TNA",
        ),
        (
            "tasa_tamar",
            [r"tamar.*bancos privados.*% n\.a", r"tamar.*bancos privados"],
            [44, 45, 43],
            r"variacion",
            "Tasa TAMAR Bancos Privados",
            "% TNA",
        ),
        (
            "tasa_badlar",
            [r"badlar.*bancos privados.*% n\.a", r"badlar.*bancos privados"],
            [7],
            r"variacion",
            "Tasa BADLAR Bancos Privados",
            "% TNA",
        ),
        (
            "tasa_adelantos",
            [r"adelantos en cuenta corriente.*% n\.a", r"prestamos personales.*% n\.a"],
            [13, 14, 12],
            r"(saldo|monto|variacion)",
            "Tasa Préstamos / Adelantos Cta. Cte.",
            "% TNA",
        ),
        (
            "base_monetaria",
            [r"^base monetaria.*total", r"base monetaria.*millones"],
            [15],
            r"(variacion|factor|porcent|pib|pbi|usd|dolar)",
            "Base Monetaria Total",
            "Millones de $",
        ),
        (
            "m2_privado",
            [r"m2 privado.*pesos", r"^m2 privado"],
            [1233, 28],
            r"(variacion|porcent|pib|pbi|real)",
            "M2 Privado Transaccional",
            "Millones de $",
        ),
        (
            "tc_mayorista",
            [r"tipo de cambio mayorista", r"comunicacion.*3500"],
            [5],
            r"(variacion|real|multilateral)",
            "Tipo de Cambio Mayorista (Com. A 3500)",
            "$ / USD",
        ),
        (
            "prestamos_pesos",
            [r"prestamos.*sector privado.*pesos"],
            [24, 19],
            r"(variacion|tasa|porcent|dolares|moneda extranjera|usd)",
            "Préstamos al Sector Privado en Pesos",
            "Millones de $",
        ),
        (
            "prestamos_usd",
            [r"prestamos.*sector privado.*moneda extranjera", r"prestamos.*sector privado.*dolares"],
            [25, 26],
            r"(variacion|tasa|porcent)",
            "Préstamos al Sector Privado en USD",
            "Millones de USD",
        ),
        (
            "reservas_brutas",
            [r"reservas internacionales.*bcra", r"^reservas internacionales"],
            [1],
            r"(variacion|oro|divisas|netas)",
            "Reservas Internacionales Brutas",
            "Millones de USD",
        ),
        (
            "encajes_usd",
            [r"(cuentas corrientes|efectivo minimo).*moneda extranjera", r"encajes.*moneda extranjera"],
            [18, 108],
            r"(variacion|tasa|pesos)",
            "Encajes / Ctas. Ctes. USD en BCRA",
            "Millones de USD",
        ),
    ]

    for clave, patrones, fbacks, excl_bcra, nombre, unidad in specs_bcra:
        candidatos: list[tuple[pd.Series, str, str]] = []
        ids_cand, spots_map = resolver_bcra(catalogo, patrones, fbacks, excluir_patron=excl_bcra)

        for bid in ids_cand[:3]:
            s_try = fetch_bcra_serie(bid, spot_item=spots_map.get(bid))
            if not s_try.empty:
                candidatos.append((s_try, f"BCRA v4 id={bid}", "BCRA"))
                break

        if clave == "tc_mayorista":
            s_may_ad = fetch_argentinadatos("cotizaciones/dolares/mayorista", ["venta", "compra"])
            if not s_may_ad.empty:
                candidatos.append((s_may_ad, "ArgentinaDatos mayorista", "Mercado / BCRA"))

        if clave == "tasa_badlar":
            s_bad_ad = fetch_argentinadatos("finanzas/tasas/depositos30Dias", ["valor"])
            if not s_bad_ad.empty:
                if float(s_bad_ad.dropna().iloc[-1]) < 3.0:
                    s_bad_ad = s_bad_ad * 100.0
                candidatos.append((s_bad_ad, "ArgentinaDatos depositos30Dias", "Mercado / BCRA"))

        s_ok, id_usado, org_usado = combinar_por_frescura(candidatos)
        if not s_ok.empty:
            series_diarias[clave] = s_ok
        f_ult, v_ult = _ultimo_par(s_ok)
        fuentes_detalle[clave] = {
            "nombre": nombre,
            "organismo": org_usado,
            "frecuencia": "Diaria",
            "id": id_usado,
            "unidad": unidad,
            "ultima_fecha": f_ult,
            "ultimo_valor": v_ult,
            "estado": "ok" if not s_ok.empty else "pendiente",
        }

    s_ccl = fetch_argentinadatos("cotizaciones/dolares/contadoconliqui", ["venta", "compra"])
    if not s_ccl.empty:
        series_diarias["dolar_ccl"] = s_ccl
        f_u, v_u = _ultimo_par(s_ccl)
        fuentes_detalle["dolar_ccl"] = {
            "nombre": "Dólar Contado con Liquidación (CCL)",
            "organismo": "ArgentinaDatos",
            "frecuencia": "Diaria",
            "id": "dolares/contadoconliqui",
            "unidad": "$ / USD",
            "ultima_fecha": f_u,
            "ultimo_valor": v_u,
            "estado": "ok",
        }

    df_d = pd.DataFrame(series_diarias).sort_index()
    if not df_d.empty:
        if "reservas_brutas" in df_d.columns and "encajes_usd" in df_d.columns:
            res_neta = df_d["reservas_brutas"] - df_d["encajes_usd"].abs()
            if not res_neta.dropna().empty and 5000.0 < float(res_neta.dropna().iloc[-1]) < float(df_d["reservas_brutas"].dropna().iloc[-1]):
                df_d["reservas_netas_encajes"] = res_neta
        if "dolar_ccl" in df_d.columns and "tc_mayorista" in df_d.columns:
            df_d["brecha_ccl"] = ((df_d["dolar_ccl"] / df_d["tc_mayorista"]) - 1.0) * 100.0

        cand_ref = []
        for col_r in ["tasa_pol_monetaria", "tasa_tamar", "tasa_badlar"]:
            if col_r in df_d.columns and not df_d[col_r].dropna().empty:
                cand_ref.append((df_d[col_r], col_r, "BCRA"))
        s_ref_merged, _, _ = combinar_por_frescura(cand_ref)
        df_d["tasa_referencia_activa"] = s_ref_merged.reindex(df_d.index)

        if "m2_privado" in df_d.columns:
            df_d["m2_privado_ia"] = df_d["m2_privado"].pct_change(250, fill_method=None) * 100.0
        if "prestamos_pesos" in df_d.columns:
            df_d["prestamos_pesos_ia"] = df_d["prestamos_pesos"].pct_change(250, fill_method=None) * 100.0

    # --- B. SERIES MENSUALES (INDEC DIRECTO + BCRA v4.0 + MERCADO) ---
    hoy = datetime.now().strftime("%Y-%m-%d")
    idx_m = pd.date_range(FECHA_INICIO, hoy, freq="MS")
    df_m = pd.DataFrame(index=idx_m)
    df_m.index.name = "fecha"

    # B.1 Inflación (IPC Nivel General, Núcleo y tasas redundantes)
    s_ipc_idx = _validar_serie(fetch_datos_gob_id("148.3_INIVELNAL_DICI_M_26"), min_val=300.0)
    s_ipc_nuc = _validar_serie(fetch_datos_gob_id("148.3_INUCLEONAL_DICI_M_19"), min_val=300.0)
    id_ipc_idx = "148.3_INIVELNAL_DICI_M_26"

    df_m["ipc_general"] = s_ipc_idx.resample("MS").last().reindex(df_m.index) if not s_ipc_idx.empty else np.nan
    df_m["ipc_nucleo"] = s_ipc_nuc.resample("MS").last().reindex(df_m.index) if not s_ipc_nuc.empty else np.nan

    df_m["ipc_mensual"] = df_m["ipc_general"].pct_change(1, fill_method=None) * 100.0
    df_m["ipc_interanual"] = df_m["ipc_general"].pct_change(12, fill_method=None) * 100.0
    df_m["ipc_nucleo_mensual"] = df_m["ipc_nucleo"].pct_change(1, fill_method=None) * 100.0

    fuente_ipc_id = id_ipc_idx if not df_m["ipc_mensual"].dropna().empty else "N/D"
    if catalogo:
        ids_inf_m, spots_inf_m = resolver_bcra(catalogo, [r"^variacion mensual ipc", r"^inflacion mensual"], [27], excluir_patron=r"esperada|rem")
        for bid in ids_inf_m[:2]:
            s_bm = fetch_bcra_serie(bid, spot_item=spots_inf_m.get(bid))
            if not s_bm.empty:
                df_m["ipc_mensual"] = df_m["ipc_mensual"].combine_first(s_bm.resample("MS").last().reindex(df_m.index))
                if fuente_ipc_id == "N/D":
                    fuente_ipc_id = f"BCRA v4 id={bid}"
                break

        ids_inf_ia, spots_inf_ia = resolver_bcra(catalogo, [r"^variacion interanual ipc", r"^inflacion interanual"], [28], excluir_patron=r"esperada|rem")
        for bid in ids_inf_ia[:2]:
            s_bia = fetch_bcra_serie(bid, spot_item=spots_inf_ia.get(bid))
            if not s_bia.empty:
                df_m["ipc_interanual"] = df_m["ipc_interanual"].combine_first(s_bia.resample("MS").last().reindex(df_m.index))
                break

    s_ad_inf_m = fetch_argentinadatos("finanzas/indices/inflacion", ["valor"])
    if not s_ad_inf_m.empty:
        df_m["ipc_mensual"] = df_m["ipc_mensual"].combine_first(s_ad_inf_m.resample("MS").last().reindex(df_m.index))
        if fuente_ipc_id == "N/D":
            fuente_ipc_id = "ArgentinaDatos inflacion"

    s_ad_inf_ia = fetch_argentinadatos("finanzas/indices/inflacionInteranual", ["valor"])
    if not s_ad_inf_ia.empty:
        df_m["ipc_interanual"] = df_m["ipc_interanual"].combine_first(s_ad_inf_ia.resample("MS").last().reindex(df_m.index))

    f_ipc_chk, v_ipc_chk = _ultimo_par(df_m["ipc_mensual"])
    fuentes_detalle["ipc_general"] = {
        "nombre": "IPC Nacional Nivel General",
        "organismo": "INDEC",
        "frecuencia": "Mensual",
        "id": fuente_ipc_id,
        "unidad": "% m/m",
        "ultima_fecha": f_ipc_chk[:7] if f_ipc_chk else None,
        "ultimo_valor": v_ipc_chk,
        "estado": "ok" if v_ipc_chk is not None else "pendiente",
    }

    # B.2 Actividad Económica (EMAE base 2004=100)
    s_emae, s_emae_des, fuente_emae_id = fetch_indec_emae_oficial()

    if s_emae.empty:
        s_dg_em = _validar_serie(fetch_datos_gob_id("143.3_NO_PR_2004_A_21"), min_val=60.0, max_val=300.0)
        if not s_dg_em.empty:
            s_emae = s_dg_em
            fuente_emae_id = "143.3_NO_PR_2004_A_21"
    if s_emae_des.empty:
        s_dg_des = _validar_serie(fetch_datos_gob_id("143.3_NO_PR_2004_A_31"), min_val=60.0, max_val=300.0)
        if not s_dg_des.empty:
            s_emae_des = s_dg_des

    df_m["emae"] = s_emae.resample("MS").last().reindex(df_m.index) if not s_emae.empty else np.nan
    df_m["emae_desest"] = s_emae_des.resample("MS").last().reindex(df_m.index) if not s_emae_des.empty else np.nan
    df_m["emae_interanual"] = df_m["emae"].pct_change(12, fill_method=None) * 100.0
    df_m["emae_mensual"] = df_m["emae_desest"].pct_change(1, fill_method=None) * 100.0

    if df_m["emae_interanual"].dropna().empty and catalogo:
        ids_em, spots_em = resolver_bcra(catalogo, [r"\bemae\b", r"actividad economica"], [], excluir_patron=r"rem|esperada")
        for bid in ids_em[:2]:
            s_bem = fetch_bcra_serie(bid, spot_item=spots_em.get(bid))
            if not s_bem.empty:
                s_bem_m = s_bem.resample("MS").last().reindex(df_m.index)
                if float(s_bem_m.dropna().iloc[-1]) > 60.0:
                    df_m["emae"] = s_bem_m
                    df_m["emae_interanual"] = df_m["emae"].pct_change(12, fill_method=None) * 100.0
                else:
                    df_m["emae_interanual"] = s_bem_m
                fuente_emae_id = f"BCRA v4 id={bid}"
                break

    f_em_chk, v_em_chk = _ultimo_par(df_m["emae_interanual"])
    fuentes_detalle["emae"] = {
        "nombre": "EMAE Nivel General",
        "organismo": "INDEC",
        "frecuencia": "Mensual",
        "id": fuente_emae_id,
        "unidad": "% i.a.",
        "ultima_fecha": f_em_chk[:7] if f_em_chk else None,
        "ultimo_valor": v_em_chk,
        "estado": "ok" if v_em_chk is not None else "pendiente",
    }

    # B.3 Expectativas de Inflación (REM BCRA v4.0 id=29 + ArgentinaDatos /finanzas/rem)
    s_rem12, id_rem12, s_rem1, id_rem1 = obtener_series_rem(catalogo)
    for clave_r, s_r, id_r, nom_r, unid_r in [
        ("rem_12m", s_rem12, id_rem12, "Expectativas REM · Próximos 12 Meses", "% i.a."),
        ("rem_1m", s_rem1, id_rem1, "Expectativas REM · Próximo Mes", "% m/m"),
    ]:
        if not s_r.empty:
            s_mes = s_r.resample("MS").last().reindex(df_m.index)
            df_m[clave_r] = s_mes
            f_u, v_u = _ultimo_par(s_mes)
            fuentes_detalle[clave_r] = {
                "nombre": nom_r,
                "organismo": "BCRA",
                "frecuencia": "Mensual",
                "id": id_r,
                "unidad": unid_r,
                "ultima_fecha": f_u[:7] if f_u else None,
                "ultimo_valor": v_u,
                "estado": "ok",
            }
        else:
            df_m[clave_r] = np.nan
            fuentes_detalle[clave_r] = {
                "nombre": nom_r,
                "organismo": "BCRA",
                "frecuencia": "Mensual",
                "id": id_r,
                "unidad": unid_r,
                "ultima_fecha": None,
                "ultimo_valor": None,
                "estado": "pendiente",
            }

    # B.4 Cruce Tasa de Interés vs. Inflación (Tasa Real Ex-Ante y Ex-Post - Ecuación de Fisher)
    if not df_d.empty and "tasa_referencia_activa" in df_d.columns and not df_d["tasa_referencia_activa"].dropna().empty:
        tna_mensual = df_d["tasa_referencia_activa"].resample("MS").mean().reindex(df_m.index)
        ult_tna_vigente = float(df_d["tasa_referencia_activa"].dropna().iloc[-1])
        if pd.isna(tna_mensual.iloc[-1]):
            tna_mensual.iloc[-1] = ult_tna_vigente

        df_m["tna_referencia_prom"] = tna_mensual
        tem_dec = (tna_mensual / 100.0) * (30.0 / 365.0)
        tea_dec = ((1.0 + tem_dec) ** 12) - 1.0

        df_m["tem_referencia"] = tem_dec * 100.0
        df_m["tea_referencia"] = tea_dec * 100.0

        if "rem_12m" in df_m.columns:
            rem12_dec = df_m["rem_12m"] / 100.0
            df_m["tasa_real_ex_ante_12m"] = (((1.0 + tea_dec) / (1.0 + rem12_dec)) - 1.0) * 100.0
        else:
            df_m["tasa_real_ex_ante_12m"] = np.nan

        if "rem_1m" in df_m.columns:
            rem1_dec = df_m["rem_1m"] / 100.0
            df_m["tasa_real_ex_ante_1m"] = (((1.0 + tem_dec) / (1.0 + rem1_dec)) - 1.0) * 100.0
        else:
            df_m["tasa_real_ex_ante_1m"] = np.nan

        if "ipc_mensual" in df_m.columns:
            ipc_m_dec = df_m["ipc_mensual"] / 100.0
            df_m["tasa_real_ex_post_1m"] = (((1.0 + tem_dec) / (1.0 + ipc_m_dec)) - 1.0) * 100.0
        else:
            df_m["tasa_real_ex_post_1m"] = np.nan
    else:
        for col_tr in [
            "tna_referencia_prom",
            "tem_referencia",
            "tea_referencia",
            "tasa_real_ex_ante_12m",
            "tasa_real_ex_ante_1m",
            "tasa_real_ex_post_1m",
        ]:
            df_m[col_tr] = np.nan

    f_tr_chk, v_tr_chk = _ultimo_par(df_m["tasa_real_ex_ante_12m"])
    fuentes_detalle["tasa_interes_real"] = {
        "nombre": "Tasa de Interés Real (Ex-Ante 12m Fisher)",
        "organismo": "OPM / BCRA / INDEC",
        "frecuencia": "Mensual",
        "id": "Cruce BCRA v4 + REM + IPC",
        "unidad": "% real i.a.",
        "ultima_fecha": f_tr_chk[:7] if f_tr_chk else None,
        "ultimo_valor": v_tr_chk,
        "estado": "ok" if v_tr_chk is not None else "pendiente",
    }

    # --- C. PANEL CONTABLE DE RESERVAS INTERNACIONALES (CRITERIO FMI + COMPOSICIÓN) ---
    reservas_panel = construir_panel_reservas(df_d, catalogo)
    v_res_fmi = reservas_panel["resumen"].get("reservas_netas_fmi_musd")
    fuentes_detalle["reservas_netas_fmi"] = {
        "nombre": "Reservas Internacionales Netas (Criterio FMI)",
        "organismo": "OPM / Balance BCRA",
        "frecuencia": "Mensual / Semanal",
        "id": reservas_panel.get("fuente_contable", "Balance BCRA"),
        "unidad": "mill. USD",
        "ultima_fecha": reservas_panel.get("corte_contable"),
        "ultimo_valor": v_res_fmi,
        "estado": "ok" if v_res_fmi is not None else "pendiente",
    }

    # --- D. RESUMEN EJECUTIVO DE LOS INDICADORES CANÓNICOS ---
    def _ult_d(col):
        if df_d.empty or col not in df_d.columns:
            return None, None
        return _ultimo_par(df_d[col])

    def _ult_m(col):
        if df_m.empty or col not in df_m.columns:
            return None, None
        f, v = _ultimo_par(df_m[col])
        return (f[:7] if f else None), v

    f_ipc, v_ipc = _ult_m("ipc_mensual")
    _, v_ipc_ia = _ult_m("ipc_interanual")

    f_ref, v_ref = _ult_d("tasa_referencia_activa")
    _, v_tam = _ult_d("tasa_tamar")
    _, v_bad_ref = _ult_d("tasa_badlar")

    f_m2, v_m2 = _ult_d("m2_privado")
    f_bm, v_bm = _ult_d("base_monetaria")

    f_tc, v_tc = _ult_d("tc_mayorista")
    _, v_brecha = _ult_d("brecha_ccl")

    f_cred, v_cred = _ult_d("prestamos_pesos")
    _, v_cred_usd = _ult_d("prestamos_usd")

    f_act, v_act = _ult_m("emae_interanual")
    _, v_emae_idx = _ult_m("emae")

    f_rem, v_rem12 = _ult_m("rem_12m")
    _, v_rem1 = _ult_m("rem_1m")

    f_mkt, v_bad = _ult_d("tasa_badlar")
    _, v_adel = _ult_d("tasa_adelantos")

    f_res, v_res = _ult_d("reservas_brutas")
    _, v_res_net = _ult_d("reservas_netas_encajes")

    f_tr_ante, v_tr_ante = _ult_m("tasa_real_ex_ante_12m")
    f_tr_post, v_tr_post = _ult_m("tasa_real_ex_post_1m")
    _, v_tea_ref = _ult_m("tea_referencia")

    if v_tam is not None:
        sec_ref = f"TAMAR ref.: {v_tam:.2f}% TNA"
    elif v_bad_ref is not None:
        sec_ref = f"Tasa testigo BADLAR: {v_bad_ref:.2f}% TNA"
    else:
        sec_ref = "BCRA"

    if v_tr_post is not None and v_tea_ref is not None:
        sec_tr = f"Ex-Post últ. IPC: {v_tr_post:+.2f}% m/m · TEA: {v_tea_ref:.1f}%"
    else:
        sec_tr = "Ecuación de Fisher (BCRA / INDEC)"

    if v_res_fmi is not None:
        sec_res = f"Netas FMI: US$ {v_res_fmi:,.0f} mill."
    elif v_res_net is not None:
        sec_res = f"Netas encajes: US$ {v_res_net:,.0f} mill."
    else:
        sec_res = "BCRA"

    indicadores_9 = [
        {
            "id": "inflacion",
            "sec": "sec-1",
            "nombre": "1. Inflación",
            "que_mide": "Variación del nivel general de precios",
            "uso_pm": "Objetivo central de la política monetaria; una inflación alta suele requerir tasas de interés más elevadas.",
            "frecuencia": "Mensual",
            "fecha": f_ipc,
            "valor": v_ipc,
            "unidad": "% m/m",
            "secundario": f"Interanual: {v_ipc_ia:.1f}%" if v_ipc_ia is not None else "INDEC IPC Nacional",
            "fuente_id": fuentes_detalle["ipc_general"]["id"],
        },
        {
            "id": "tasa_referencia",
            "sec": "sec-2",
            "nombre": "2. Tasa de interés de referencia",
            "que_mide": "Costo básico del dinero fijado o influido por el banco central",
            "uso_pm": "Principal instrumento de política monetaria para anclar liquidez y condiciones financieras.",
            "frecuencia": "Diaria",
            "fecha": f_ref,
            "valor": v_ref,
            "unidad": "% TNA",
            "secundario": sec_ref,
            "fuente_id": fuentes_detalle["tasa_pol_monetaria"]["id"],
        },
        {
            "id": "oferta_monetaria",
            "sec": "sec-3",
            "nombre": "3. Oferta monetaria",
            "que_mide": "Cantidad de dinero en circulación (Base Monetaria y M2 Privado)",
            "uso_pm": "Permite observar si la liquidez crece por encima o por debajo de la actividad económica.",
            "frecuencia": "Diaria",
            "fecha": f_m2 or f_bm,
            "valor": v_m2 if v_m2 is not None else v_bm,
            "unidad": "mill. $ (M2)" if v_m2 is not None else "mill. $ (BM)",
            "secundario": f"Base Monetaria: ${v_bm:,.0f} mill." if v_bm is not None else "BCRA",
            "fuente_id": fuentes_detalle["m2_privado"]["id"] if v_m2 is not None else fuentes_detalle["base_monetaria"]["id"],
        },
        {
            "id": "tipo_cambio",
            "sec": "sec-4",
            "nombre": "4. Tipo de cambio",
            "que_mide": "Precio de la moneda local frente al dólar estadounidense",
            "uso_pm": "Incide en precios transables e inflación; refleja expectativas y flujos de capital.",
            "frecuencia": "Diaria",
            "fecha": f_tc,
            "valor": v_tc,
            "unidad": "$ / USD",
            "secundario": f"Brecha CCL: {v_brecha:.1f}%" if v_brecha is not None else "Com. A 3500",
            "fuente_id": fuentes_detalle["tc_mayorista"]["id"],
        },
        {
            "id": "credito_bancario",
            "sec": "sec-5",
            "nombre": "5. Crédito bancario",
            "que_mide": "Evolución de préstamos a familias y empresas",
            "uso_pm": "Un crédito expansivo impulsa la demanda agregada; una contracción frena la actividad.",
            "frecuencia": "Diaria",
            "fecha": f_cred,
            "valor": v_cred,
            "unidad": "mill. $",
            "secundario": f"En USD: US$ {v_cred_usd:,.0f} mill." if v_cred_usd is not None else "BCRA",
            "fuente_id": fuentes_detalle["prestamos_pesos"]["id"],
        },
        {
            "id": "actividad_economica",
            "sec": "sec-6",
            "nombre": "6. Actividad económica",
            "que_mide": "Producción agregada mensual (EMAE / PIB)",
            "uso_pm": "Ayuda a identificar la brecha entre la economía real y su capacidad potencial.",
            "frecuencia": "Mensual",
            "fecha": f_act,
            "valor": v_act,
            "unidad": "% i.a.",
            "secundario": f"Índice EMAE: {v_emae_idx:.1f}" if v_emae_idx is not None else "INDEC",
            "fuente_id": fuentes_detalle["emae"]["id"],
        },
        {
            "id": "expectativas_inflacion",
            "sec": "sec-7",
            "nombre": "7. Expectativas de inflación",
            "que_mide": "Inflación que agentes y mercados anticipan (REM BCRA)",
            "uso_pm": "Si suben, pueden trasladarse a precios y salarios; permite reaccionar anticipadamente.",
            "frecuencia": "Mensual",
            "fecha": f_rem,
            "valor": v_rem12,
            "unidad": "% i.a. (12m)",
            "secundario": f"Próx. mes: {v_rem1:.1f}% m/m" if v_rem1 is not None else "REM BCRA",
            "fuente_id": fuentes_detalle["rem_12m"]["id"],
        },
        {
            "id": "tasas_mercado",
            "sec": "sec-8",
            "nombre": "8. Tasas de mercado",
            "que_mide": "Tasas pasivas de depósitos (BADLAR/TAMAR) y activas de préstamos",
            "uso_pm": "Muestran cómo se transmiten las decisiones de política monetaria al sistema financiero.",
            "frecuencia": "Diaria",
            "fecha": f_mkt,
            "valor": v_bad,
            "unidad": "% TNA (BADLAR)",
            "secundario": f"Adelantos: {v_adel:.1f}% TNA" if v_adel is not None else "BCRA / Mercado",
            "fuente_id": fuentes_detalle["tasa_badlar"]["id"],
        },
        {
            "id": "reservas_internacionales",
            "sec": "sec-9",
            "nombre": "9. Reservas internacionales",
            "que_mide": "Activos externos disponibles del Banco Central (Brutas, Netas FMI y composición)",
            "uso_pm": "Sostienen la estabilidad cambiaria y la capacidad de absorber choques externos.",
            "frecuencia": "Diaria",
            "fecha": f_res,
            "valor": v_res,
            "unidad": "mill. USD",
            "secundario": sec_res,
            "fuente_id": fuentes_detalle["reservas_brutas"]["id"],
        },
        {
            "id": "tasa_interes_real",
            "sec": "sec-10",
            "nombre": "10. Tasa de interés real",
            "que_mide": "Rendimiento efectivo de la tasa de referencia descontando inflación esperada (REM) y observada (IPC)",
            "uso_pm": "Determina si la política monetaria es contractiva (tasa real positiva) o expansiva (tasa real negativa).",
            "frecuencia": "Mensual",
            "fecha": f_tr_ante or f_tr_post,
            "valor": v_tr_ante if v_tr_ante is not None else v_tr_post,
            "unidad": "% real (Ex-Ante 12m)",
            "secundario": sec_tr,
            "fuente_id": "Cruce BCRA v4 + REM + IPC",
        },
    ]

    df_d_out = df_d.reset_index().rename(columns={"index": "fecha"}) if not df_d.empty else pd.DataFrame()
    if not df_d_out.empty:
        df_d_out["fecha"] = pd.to_datetime(df_d_out["fecha"]).dt.strftime("%Y-%m-%d")

    df_m_out = df_m.reset_index()
    df_m_out["fecha"] = df_m_out["fecha"].dt.strftime("%Y-%m-%d")

    ultimo_corte_diario = df_d_out["fecha"].max() if not df_d_out.empty else None

    payload = {
        "version": VERSION,
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "ultimo_corte_diario": ultimo_corte_diario,
        "indicadores_9": _sanitizar(indicadores_9),
        "reservas_panel": _sanitizar(reservas_panel),
        "fuentes_detalle": _sanitizar(fuentes_detalle),
        "diario": _sanitizar(df_d_out.to_dict(orient="records")) if not df_d_out.empty else [],
        "mensual": _sanitizar(df_m_out.to_dict(orient="records")),
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    log.info("=== RESUMEN DE EJECUCIÓN OPM v6.5 ===")
    for k, info in fuentes_detalle.items():
        log.info(
            f" - {k:<18} | estado={info['estado']:<9} | fecha={str(info['ultima_fecha']):<10} | valor={info['ultimo_valor']} | fuente={info['id']}"
        )


if __name__ == "__main__":
    build_observatorio()
