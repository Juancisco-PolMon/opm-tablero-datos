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

VERSION = "OPM v7.5 · Multi-Capa + Fisher + Reservas + Cobertura de Vencimientos (Billones ARS)"
FECHA_INICIO = "2021-01-01"
OUTPUT_JSON = Path("opm_tablero.json")
LICITACIONES_JSON = Path("licitaciones_tesoro.json")

# ==============================================================================
# PARÁMETROS CONTABLES DE PASIVOS Y COMPOSICIÓN EXTERNA BCRA
# ==============================================================================
PARAMETROS_PASIVOS_BCRA = {
    "fecha_nota_contable": "2026-12-05",
    "swap_china_nominal_mcny": 141390.0,
    "swap_china_fallback_musd": 19502.0,
    "organismos_int_musd": 809.0,
    "repos_1a_musd": 2522.0,
    "bopreal_1a_musd": 3205.0,
    "depositos_gn_usd_musd": 286.0,
    "encajes_usd_fallback_musd": 16550.0,
    "oro_ref_musd": 5480.0,
    "colocaciones_ref_musd": 24150.0,
    "aladi_ref_musd": 145.0,
}

MESES_ES = {
    "enero": 1, "ene": 1,
    "febrero": 2, "feb": 2,
    "marzo": 3, "mar": 3,
    "abril": 4, "abr": 4,
    "mayo": 5, "may": 5,
    "junio": 6, "jun": 6,
    "julio": 7, "jul": 7,
    "agosto": 8, "ago": 8,
    "septiembre": 9, "setiembre": 9, "sep": 9, "set": 9,
    "octubre": 10, "oct": 10,
    "noviembre": 11, "nov": 11,
    "diciembre": 12, "dic": 12,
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


def _es_metadata_en_pesos(meta: dict) -> bool:
    if not meta:
        return False
    texto = _norm(
        f"{meta.get('moneda', '')} {meta.get('unidadExpresion', '')} {meta.get('descripcion', '')}"
    )
    return bool(re.search(r"\b(ars|peso|pesos)\b", texto))


def combinar_por_frescura(candidatos: list[tuple[pd.Series, str, str]]) -> tuple[pd.Series, str, str]:
    validos = [(s.dropna(), sid, org) for s, sid, org in candidatos if s is not None and not s.dropna().empty]
    if not validos:
        return pd.Series(dtype=float), "N/D", "BCRA"
    validos.sort(key=lambda item: (item[0].index.max(), len(item[0])), reverse=True)
    s_top, id_top, org_top = validos[0]
    s_merged = s_top.copy()
    for s_extra, _, _ in validos[1:]:
        s_merged = s_merged.combine_first(s_extra)
    return s_merged.sort_index(), id_top, org_top


def _ultimo_par(s: pd.Series) -> tuple[str | None, float | None]:
    if s is None:
        return None, None
    s_clean = s.dropna()
    if s_clean.empty:
        return None, None
    return s_clean.index.max().strftime("%Y-%m-%d"), float(s_clean.iloc[-1])


def _valor_en_o_antes(s: pd.Series, fecha_limite: pd.Timestamp) -> tuple[str | None, float | None]:
    if s is None:
        return None, None
    s_clean = s.dropna()
    if s_clean.empty:
        return None, None
    s_sub = s_clean[s_clean.index <= fecha_limite]
    if s_sub.empty:
        return s_clean.index.min().strftime("%Y-%m-%d"), float(s_clean.iloc[0])
    return s_sub.index.max().strftime("%Y-%m-%d"), float(s_sub.iloc[-1])


def _leer_excel_bytes(raw_bytes: bytes) -> dict[str, pd.DataFrame]:
    is_xlsx = raw_bytes[:2] == b"PK"
    if not is_xlsx:
        try:
            import xlrd  # noqa: F401
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "xlrd"], check=False)

    engine = "openpyxl" if is_xlsx else "xlrd"
    try:
        return pd.read_excel(io.BytesIO(raw_bytes), sheet_name=None, header=None, engine=engine)
    except Exception:
        return pd.read_excel(io.BytesIO(raw_bytes), sheet_name=None, header=None)


def _parse_excel_fecha(cell, cur_year: int | None) -> tuple[pd.Timestamp | None, int | None]:
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return None, cur_year

    if isinstance(cell, (pd.Timestamp, datetime)):
        dt = pd.to_datetime(cell)
        if 2010 <= dt.year <= 2035:
            return dt.normalize(), dt.year
        return None, cur_year

    if isinstance(cell, (int, float, np.integer, np.floating)):
        val = float(cell)
        if 41000.0 <= val <= 52000.0:
            dt = pd.Timestamp("1899-12-30") + pd.to_timedelta(int(round(val)), unit="D")
            if 2012 <= dt.year <= 2035:
                return dt.normalize(), dt.year
        return None, cur_year

    s_raw = str(cell).replace("*", "").strip()
    m_dmy = re.match(r"^(\d{1,2})[/\-](\d{1,2})[/\-](20[1-3]\d)$", s_raw)
    if m_dmy:
        d_i, m_i, y_i = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
        try:
            return pd.Timestamp(year=y_i, month=m_i, day=d_i), y_i
        except Exception:
            pass

    m_ymd = re.match(r"^(20[1-3]\d)[/\-](\d{1,2})[/\-](\d{1,2})$", s_raw)
    if m_ymd:
        y_i, m_i, d_i = int(m_ymd.group(1)), int(m_ymd.group(2)), int(m_ymd.group(3))
        try:
            return pd.Timestamp(year=y_i, month=m_i, day=d_i), y_i
        except Exception:
            pass

    txt = _norm(s_raw)
    if txt in MESES_ES and cur_year is not None and 2012 <= cur_year <= 2035:
        return pd.Timestamp(year=cur_year, month=MESES_ES[txt], day=28), cur_year

    return None, cur_year


# ==============================================================================
# 3. CONECTORES OFICIALES (BCRA v4.0/v3.0, SERIES.XLSM, INDEC, DATOS GOB, AD)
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

    for fid in fallback_ids:
        if fid not in ids:
            ids.append(fid)

     for pat in patrones:
        rx = re.compile(pat, re.IGNORECASE)
        matches = []
        for item in catalogo:
            desc_full = _norm(
                f"{item.get('descripcion') or item.get('description') or ''} "
                f"{item.get('moneda') or ''} {item.get('unidadExpresion') or ''}"
            )
            vid = item.get("idVariable") or item.get("id")
            if vid is None or not rx.search(desc_full):
                continue
            if rx_excl and rx_excl.search(desc_full):
                continue
            ult_f = str(item.get("ultFechaInformado") or item.get("fecha") or "")
            matches.append((ult_f, int(vid)))
        matches.sort(key=lambda t: t[0], reverse=True)
        for _, vid_int in matches:
            if vid_int not in ids:
                ids.append(vid_int)

    return ids, spots_map


def fetch_bcra_serie(var_id: int, spot_item: dict | None = None, desde: str = FECHA_INICIO) -> pd.Series:
    hasta = datetime.now().strftime("%Y-%m-%d")
    fechas: list[pd.Timestamp] = []
    valores: list[float] = []
    offset = 0
    limit = 1000

    for _ in range(8):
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
                if not detalle:
                    break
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
        except Exception:
            break

    if not fechas:
        url_v3 = f"https://api.bcra.gob.ar/estadisticas/v3.0/Monetarias/{var_id}?desde={desde}&hasta={hasta}"
        try:
            r3 = SESSION_BCRA.get(url_v3, timeout=15, verify=False)
            if r3.status_code == 200:
                res3 = r3.json().get("results", [])
                for item in res3:
                    f_str = item.get("fecha")
                    v_num = item.get("valor")
                    if f_str and v_num is not None:
                        fechas.append(pd.to_datetime(f_str))
                        valores.append(float(v_num))
        except Exception:
            pass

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


def _descargar_sheets_series_xlsm() -> list[tuple[str, str, pd.DataFrame]]:
    urls_series = [
        "https://www.bcra.gob.ar/archivos/Pdfs/PublicacionesEstadisticas/series.xlsm",
        "https://www.bcra.gob.ar/archivos/Pdfs/PublicacionesEstadisticas/seriese.xls",
        "http://www.bcra.gob.ar/archivos/Pdfs/PublicacionesEstadisticas/series.xlsm",
    ]
    out: list[tuple[str, str, pd.DataFrame]] = []
    for url in urls_series:
        try:
            r = SESSION_BCRA.get(url, timeout=25, verify=False)
            if r.status_code != 200 or len(r.content) < 8192:
                continue
            sheets = _leer_excel_bytes(r.content)
            for sname, df in sheets.items():
                if df is not None and not df.empty and df.shape[1] >= 3:
                    out.append((Path(url).name, sname, df))
            if out:
                break
        except Exception:
            pass
    return out


def fetch_bcra_series_xlsm_reservas(
    sheets_cache: list[tuple[str, str, pd.DataFrame]],
    desde: str = FECHA_INICIO,
) -> tuple[pd.Series, str]:
    for fname, sheet_name, df_raw in sheets_cache:
        sh_norm = _norm(sheet_name)
        if not any(k in sh_norm for k in ("reserva", "serie")):
            continue

        header_row = None
        target_col = None
        date_col = 0

        for r_idx in range(min(25, len(df_raw))):
            row_txts = [_norm(str(x)) if pd.notna(x) else "" for x in df_raw.iloc[r_idx].tolist()]
            for c_idx, txt in enumerate(row_txts):
                if (
                    "reservas internacionales" in txt
                    and ("saldo" in txt or "millones" in txt or "bcra" in txt or "total" in txt or len(txt) < 45)
                    and not any(x in txt for x in ("variacion", "oro", "divisas", "compra", "venta", "netas", "pesos"))
                ):
                    header_row = r_idx
                    target_col = c_idx
                    break
            if target_col is not None:
                break

        if target_col is None or header_row is None:
            continue

        for dc in range(min(3, target_col)):
            parsed_cnt = sum(
                1
                for r_i in range(header_row + 1, min(len(df_raw), header_row + 25))
                if _parse_excel_fecha(df_raw.iat[r_i, dc], None)[0] is not None
            )
            if parsed_cnt >= 5:
                date_col = dc
                break

        fechas_list, vals_list = [], []
        for r_idx in range(header_row + 1, len(df_raw)):
            dt_val, _ = _parse_excel_fecha(df_raw.iat[r_idx, date_col], None)
            num_val = pd.to_numeric(df_raw.iat[r_idx, target_col], errors="coerce")
            if dt_val is not None and pd.notna(num_val) and np.isfinite(num_val):
                if dt_val >= pd.to_datetime(desde) and 10000.0 <= float(num_val) <= 120000.0:
                    fechas_list.append(dt_val)
                    vals_list.append(float(num_val))

        if len(fechas_list) >= 20:
            s_res = pd.Series(vals_list, index=pd.DatetimeIndex(fechas_list)).sort_index()
            s_res = s_res[~s_res.index.duplicated(keep="last")]
            s_val = _validar_serie(s_res, min_val=10000.0, max_val=120000.0)
            if not s_val.empty:
                return s_val, f"BCRA {fname} ({sheet_name})"

    return pd.Series(dtype=float), "N/D"


def fetch_bcra_series_xlsm_encajes(
    sheets_cache: list[tuple[str, str, pd.DataFrame]],
    s_tc: pd.Series | None,
    desde: str = FECHA_INICIO,
) -> tuple[pd.Series, str]:
    for fname, sheet_name, df_raw in sheets_cache:
        sh_norm = _norm(sheet_name)
        if not any(k in sh_norm for k in ("reserva", "base", "pasivo", "monet", "serie")):
            continue

        header_row = None
        target_col = None
        date_col = 0

        for r_idx in range(min(25, len(df_raw))):
            row_txts = [_norm(str(x)) if pd.notna(x) else "" for x in df_raw.iloc[r_idx].tolist()]
            for c_idx, txt in enumerate(row_txts):
                if (
                    ("cuenta corriente" in txt or "cuentas corrientes" in txt or "efectivo minimo" in txt)
                    and ("moneda extranjera" in txt or "dolares" in txt or "m.e." in txt)
                    and "variacion" not in txt
                ):
                    header_row = r_idx
                    target_col = c_idx
                    break
            if target_col is not None:
                break

        if target_col is None or header_row is None:
            continue

        for dc in range(min(3, target_col)):
            parsed_cnt = sum(
                1
                for r_i in range(header_row + 1, min(len(df_raw), header_row + 25))
                if _parse_excel_fecha(df_raw.iat[r_i, dc], None)[0] is not None
            )
            if parsed_cnt >= 5:
                date_col = dc
                break

        fechas_list, vals_list = [], []
        for r_idx in range(header_row + 1, len(df_raw)):
            dt_val, _ = _parse_excel_fecha(df_raw.iat[r_idx, date_col], None)
            num_val = pd.to_numeric(df_raw.iat[r_idx, target_col], errors="coerce")
            if dt_val is not None and pd.notna(num_val) and np.isfinite(num_val):
                if dt_val >= pd.to_datetime(desde):
                    fechas_list.append(dt_val)
                    vals_list.append(abs(float(num_val)))

        if len(fechas_list) < 20:
            continue

        s_enc = pd.Series(vals_list, index=pd.DatetimeIndex(fechas_list)).sort_index()
        s_enc = s_enc[~s_enc.index.duplicated(keep="last")]

        if float(s_enc.median()) > 80000.0 and s_tc is not None and not s_tc.dropna().empty:
            tc_aligned = s_tc.reindex(s_enc.index).ffill().bfill()
            s_enc = s_enc / tc_aligned

        s_valid = _validar_serie(s_enc, min_val=500.0, max_val=45000.0)
        if not s_valid.empty:
            return s_valid, f"BCRA {fname} ({sheet_name})"

    return pd.Series(dtype=float), "N/D"


def fetch_bcra_series_xlsm_deposito(
    sheets_cache: list[tuple[str, str, pd.DataFrame]],
    es_bcra_gn: bool,
    desde: str = FECHA_INICIO,
) -> tuple[pd.Series, str]:
    for fname, sheet_name, df_raw in sheets_cache:
        sh_norm = _norm(sheet_name)
        if not any(k in sh_norm for k in ("base", "monet", "deposito", "pasivo", "serie")):
            continue

        header_row = None
        target_col = None
        date_col = 0

        for r_idx in range(min(25, len(df_raw))):
            row_txts = [_norm(str(x)) if pd.notna(x) else "" for x in df_raw.iloc[r_idx].tolist()]
            for c_idx, txt in enumerate(row_txts):
                if any(x in txt for x in ("variacion", "tasa", "extranjera", "dolares", "usd", "privado")):
                    continue
                if es_bcra_gn:
                    cond = (
                        ("gobierno nacional" in txt or "sector publico" in txt)
                        and ("deposito" in txt or "cuenta corriente" in txt or "cuentas corrientes" in txt)
                        and ("moneda nacional" in txt or "pesos" in txt or "bcra" in txt)
                        and "entidades" not in txt
                    )
                else:
                    cond = (
                        "sector publico" in txt
                        and "deposito" in txt
                        and ("pesos" in txt or "moneda nacional" in txt)
                        and ("entidades" in txt or "bancos" in txt or "financieras" in txt)
                    )
                if cond:
                    header_row = r_idx
                    target_col = c_idx
                    break
            if target_col is not None:
                break

        if target_col is None or header_row is None:
            continue

        for dc in range(min(3, target_col)):
            parsed_cnt = sum(
                1
                for r_i in range(header_row + 1, min(len(df_raw), header_row + 25))
                if _parse_excel_fecha(df_raw.iat[r_i, dc], None)[0] is not None
            )
            if parsed_cnt >= 5:
                date_col = dc
                break

        fechas_list, vals_list = [], []
        for r_idx in range(header_row + 1, len(df_raw)):
            dt_val, _ = _parse_excel_fecha(df_raw.iat[r_idx, date_col], None)
            num_val = pd.to_numeric(df_raw.iat[r_idx, target_col], errors="coerce")
            if dt_val is not None and pd.notna(num_val) and np.isfinite(num_val):
                if dt_val >= pd.to_datetime(desde) and 1000.0 <= abs(float(num_val)) <= 60000000.0:
                    fechas_list.append(dt_val)
                    vals_list.append(abs(float(num_val)))

        if len(fechas_list) >= 20:
            s_dep = pd.Series(vals_list, index=pd.DatetimeIndex(fechas_list)).sort_index()
            s_dep = s_dep[~s_dep.index.duplicated(keep="last")]
            s_val = _validar_serie(s_dep, min_val=1000.0, max_val=60000000.0)
            if not s_val.empty:
                return s_val, f"BCRA {fname} ({sheet_name})"

    return pd.Series(dtype=float), "N/D"


def obtener_serie_encajes_usd(
    catalogo: list[dict],
    sheets_cache: list[tuple[str, str, pd.DataFrame]],
    s_tc: pd.Series | None,
    desde: str = FECHA_INICIO,
) -> tuple[pd.Series, str, str]:
    candidatos: list[tuple[pd.Series, str, str]] = []

    patrones_enc = [
        r"cuentas corrientes.*(moneda extranjera|dolares)",
        r"efectivo minimo.*(moneda extranjera|dolares)",
        r"encajes.*(moneda extranjera|dolares)",
        r"depositos.*entidades financieras.*(moneda extranjera|dolares)",
    ]
    ids_cand, spots_map = resolver_bcra(
        catalogo,
        patrones_enc,
        [1243],
        excluir_patron=r"(variacion|tasa|porcent|integracion|exigencia)",
    )

    for bid in ids_cand[:5]:
        meta = spots_map.get(bid, {})
        s_try = fetch_bcra_serie(bid, spot_item=meta, desde=desde)
        if s_try.empty:
            continue

        s_try = s_try.abs()
        if _es_metadata_en_pesos(meta) or float(s_try.median()) > 80000.0:
            if s_tc is not None and not s_tc.dropna().empty:
                tc_al = s_tc.reindex(s_try.index).ffill().bfill()
                s_try = s_try / tc_al
            else:
                continue

        s_val = _validar_serie(s_try, min_val=500.0, max_val=45000.0)
        if not s_val.empty:
            candidatos.append((s_val, f"BCRA v4 id={bid}", "BCRA"))

    s_xlsm, id_xlsm = fetch_bcra_series_xlsm_encajes(sheets_cache, s_tc, desde=desde)
    if not s_xlsm.empty:
        candidatos.append((s_xlsm, id_xlsm, "BCRA"))

    return combinar_por_frescura(candidatos)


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


def fetch_datos_gob_reservas_diarias(desde: str = FECHA_INICIO) -> tuple[pd.Series, str]:
    sids_cand = ["174.1_RR_II_0_0_24", "92.2_RID_0_0_25"]
    try:
        r_s = SESSION_WEB.get(
            "https://apis.datos.gob.ar/series/api/search/?q=reservas+internacionales+bcra&limit=10",
            timeout=10,
        )
        if r_s.status_code == 200:
            for item in r_s.json().get("data", []):
                field = item.get("field", {})
                sid_f = field.get("id")
                freq_f = _norm(field.get("frequency") or "")
                title_f = _norm(field.get("title") or "")
                units_f = _norm(field.get("units") or "")
                if (
                    sid_f
                    and "diaria" in freq_f
                    and "reserva" in title_f
                    and "variacion" not in title_f
                    and "peso" not in units_f
                ):
                    if sid_f not in sids_cand:
                        sids_cand.insert(0, sid_f)
    except Exception:
        pass

    mejor_s = pd.Series(dtype=float)
    mejor_id = "N/D"
    for sid in sids_cand[:4]:
        s_try = _validar_serie(fetch_datos_gob_id(sid, desde=desde), min_val=10000.0, max_val=120000.0)
        if not s_try.empty:
            if mejor_s.empty or s_try.index.max() > mejor_s.index.max():
                mejor_s = s_try
                mejor_id = f"datos.gob.ar {sid}"
    return mejor_s, mejor_id
def fetch_datos_gob_depositos_sp_ars(desde: str = FECHA_INICIO) -> tuple[pd.Series, str]:
    sids_cand = ["89.2_TS_INTEL_0_D_20", "89.1_TS_INTEL_0_M_22"]
    try:
        r_s = SESSION_WEB.get(
            "https://apis.datos.gob.ar/series/api/search/?q=depositos+sector+publico+pesos&limit=10",
            timeout=10,
        )
        if r_s.status_code == 200:
            for item in r_s.json().get("data", []):
                field = item.get("field", {})
                sid_f = field.get("id")
                title_f = _norm(field.get("title") or "")
                units_f = _norm(field.get("units") or "")
                if (
                    sid_f
                    and "deposito" in title_f
                    and "sector publico" in title_f
                    and not any(x in title_f for x in ("variacion", "tasa", "dolares", "moneda extranjera", "privado"))
                    and "dolar" not in units_f
                ):
                    if sid_f not in sids_cand:
                        sids_cand.insert(0, sid_f)
    except Exception:
        pass

    mejor_s = pd.Series(dtype=float)
    mejor_id = "N/D"
    for sid in sids_cand[:5]:
        s_try = _validar_serie(fetch_datos_gob_id(sid, desde=desde), min_val=100000.0, max_val=45000000.0)
        if not s_try.empty:
            if mejor_s.empty or s_try.index.max() > mejor_s.index.max():
                mejor_s = s_try
                mejor_id = f"datos.gob.ar {sid}"
    return mejor_s, mejor_id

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
                    return s_orig, s_des, "INDEC sh_emae_mensual_base2004.xls"

        except Exception as e:
            log.warning(f"[INDEC EMAE] Error procesando {url}: {e}")

    return pd.Series(dtype=float), pd.Series(dtype=float), "N/D"


def fetch_argentinadatos(path: str, keys: list[str], desde: str = FECHA_INICIO) -> pd.Series:
    try:
        r = SESSION_WEB.get(f"https://api.argentinadatos.com/v1/{path}", timeout=18)
        if r.status_code != 200:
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
    except Exception:
        return pd.Series(dtype=float)


def obtener_swap_china_usd(
    stock_nominal_mcny: float = float(PARAMETROS_PASIVOS_BCRA["swap_china_nominal_mcny"]),
    fallback_musd: float = float(PARAMETROS_PASIVOS_BCRA["swap_china_fallback_musd"]),
) -> tuple[float, str]:
    endpoints = [
        ("https://open.er-api.com/v6/latest/USD", lambda d: d["rates"]["CNY"], "open.er-api.com (USD/CNY)"),
        ("https://api.frankfurter.app/latest?from=USD&to=CNY", lambda d: d["rates"]["CNY"], "frankfurter.app (USD/CNY)"),
    ]
    for url, extractor, fuente in endpoints:
        try:
            r = SESSION_WEB.get(url, timeout=10)
            if r.status_code == 200:
                tc_usd_cny = float(extractor(r.json()))
                if 5.5 <= tc_usd_cny <= 9.5:
                    swap_musd = round(stock_nominal_mcny / tc_usd_cny, 2)
                    return swap_musd, f"{fuente} @ {tc_usd_cny:.4f}"
        except Exception:
            continue
    return fallback_musd, f"Nota contable BCRA ({PARAMETROS_PASIVOS_BCRA['fecha_nota_contable']})"


# ==============================================================================
# 4. CONECTOR ESPECIALIZADO PARA REM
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
    except Exception:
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
# 5. MÓDULO CONTABLE DE RESERVAS Y ÚLTIMO ESTADO CONTABLE DEL BCRA
# ==============================================================================

def _parse_balance_bcra_excel() -> dict:
    urls_bal = [
        "https://www.bcra.gob.ar/archivos/Pdfs/PublicacionesEstadisticas/balser.xls",
        "https://www.bcra.gob.ar/archivos/Pdfs/estadisticas/balser.xls",
        "https://www.bcra.gob.ar/archivos/Pdfs/PublicacionesEstadisticas/balbcrhis.xls",
        "http://www.bcra.gob.ar/archivos/Pdfs/PublicacionesEstadisticas/balser.xls",
        "http://www.bcra.gob.ar/archivos/Pdfs/PublicacionesEstadisticas/balbcrhis.xls",
    ]

    mejor_registro: dict | None = None

    for url in urls_bal:
        try:
            r = SESSION_BCRA.get(url, timeout=25, verify=False)
            if r.status_code != 200 or len(r.content) < 4096:
                continue

            sheets = _leer_excel_bytes(r.content)
            for _, df_raw in sheets.items():
                if df_raw is None or df_raw.empty or df_raw.shape[1] < 5:
                    continue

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

                        for y_col in range(min(3, len(row_vals))):
                            y_cell = row_vals[y_col]
                            if y_cell is None or (isinstance(y_cell, float) and np.isnan(y_cell)):
                                continue
                            if isinstance(y_cell, (int, float, np.integer, np.floating)) and 2012 <= float(y_cell) <= 2035:
                                cur_year = int(y_cell)
                            else:
                                m_year = re.search(r"\b(20[1-3]\d)\b", str(y_cell))
                                if m_year and len(str(y_cell).strip()) <= 6:
                                    cur_year = int(m_year.group(1))

                        found_dt: pd.Timestamp | None = None
                        found_col: int | None = None

                        for c_idx in range(min(4, len(row_vals))):
                            dt_parsed, yr_upd = _parse_excel_fecha(row_vals[c_idx], cur_year)
                            if yr_upd is not None:
                                cur_year = yr_upd
                            if dt_parsed is not None:
                                found_dt = dt_parsed
                                found_col = c_idx
                                break

                        if found_dt is None or found_col is None:
                            continue

                        num_map: dict[int, float] = {}
                        for c_idx in range(found_col + 1, len(row_vals)):
                            val = pd.to_numeric(row_vals[c_idx], errors="coerce")
                            if pd.notna(val) and np.isfinite(val):
                                num_map[c_idx] = float(val)

                        if len(num_map) >= 3:
                            data_rows.append((found_dt, r_idx, num_map))

                    if len(data_rows) < 4:
                        continue

                    first_dr = data_rows[0][1]
                    last_dt, _, last_nums = data_rows[-1]

                    col_headers: dict[int, str] = {}
                    for c_idx in last_nums:
                        parts = []
                        for hr in range(max(0, first_dr - 10), first_dr):
                            for hc in range(max(0, c_idx - 1), min(df_blk.shape[1], c_idx + 2)):
                                vh = df_blk.iat[hr, hc]
                                if pd.notna(vh):
                                    parts.append(_norm(str(vh)))
                        col_headers[c_idx] = " ".join(parts)

                    bucket = registros_por_periodo.setdefault(last_dt, {})

                    for c_idx, val in last_nums.items():
                        hdr = col_headers.get(c_idx, "")
                        if "reservas internacionales" in hdr and ("total" in hdr or "oro" not in hdr) and "brutas" not in bucket:
                            bucket["brutas"] = val
                        elif re.search(r"\boro\b", hdr) and "oro" not in bucket:
                            bucket["oro"] = val
                        elif "divisas" in hdr and "colocaciones" not in hdr and "divisas" not in bucket:
                            bucket["divisas"] = val
                        elif "colocaciones" in hdr and "divisas" in hdr and "colocaciones" not in bucket:
                            bucket["colocaciones"] = val
                        elif ("aladi" in hdr or "convenios" in hdr) and "aladi" not in bucket:
                            bucket["aladi"] = val
                        elif "titulos publicos" in hdr and ("total" in hdr or "cartera" in hdr or "gobierno" in hdr) and "titulos_publicos" not in bucket:
                            bucket["titulos_publicos"] = val
                        elif "adelantos transitorios" in hdr and "adelantos_transitorios" not in bucket:
                            bucket["adelantos_transitorios"] = val
                        elif "activo" in hdr and "total" in hdr and "activo_total" not in bucket:
                            bucket["activo_total"] = val
                        elif "base monetaria" in hdr and ("total" in hdr or "circulacion" in hdr) and "base_monetaria_bal" not in bucket:
                            bucket["base_monetaria_bal"] = val
                        elif ("cuentas corrientes" in hdr or "efectivo minimo" in hdr) and "extranjera" in hdr and "encajes" not in bucket:
                            bucket["encajes"] = val
                        elif (
                            "gobierno nacional" in hdr
                            and "extranjera" in hdr
                            and "moneda nacional" not in hdr
                            and "otros depositos" not in hdr
                            and "dep_gn_usd" not in bucket
                        ):
                       elif (
                         "gobierno nacional" in hdr
                         and ("moneda nacional" in hdr or "pesos" in hdr)
                         and "extranjera" not in hdr
                         and "dep_gn_ars" not in bucket
                     ):
                         bucket["dep_gn_ars"] = val
                        elif "pasivo" in hdr and "total" in hdr and "pasivo_total" not in bucket:
                            bucket["pasivo_total"] = val
                        elif "patrimonio neto" in hdr and "patrimonio_neto" not in bucket:
                            bucket["patrimonio_neto"] = val

                if registros_por_periodo:
                    ultimo_per = max(registros_por_periodo.keys())
                    datos_ult = registros_por_periodo[ultimo_per]
                    if len(datos_ult) >= 3:
                        cand = {
                            "periodo": ultimo_per.strftime("%Y-%m-%d"),
                            "periodo_fecha": ultimo_per.strftime("%Y-%m-%d"),
                            "fuente": Path(url).name,
                            "partidas_ars": datos_ult,
                        }
                        if mejor_registro is None or cand["periodo_fecha"] > mejor_registro["periodo_fecha"]:
                            mejor_registro = cand
        except Exception:
            pass

    return mejor_registro or {}


def _construir_estado_contable_bcra(
    brutas_musd: float | None,
    encajes_musd: float | None,
    depositos_gn_usd_musd: float,
    swap_val: float,
    swap_fuente: str,
    tc_ref: float | None,
    bm_ars_mill: float | None,
    bal_info: dict,
    composicion_activo: list[dict],
) -> dict:
    partidas_ars = bal_info.get("partidas_ars", {})
    periodo_bal = bal_info.get("periodo")
    fuente_bal = bal_info.get("fuente", "Estado Resumido de Activos y Pasivos BCRA")
    fecha_corte = periodo_bal or PARAMETROS_PASIVOS_BCRA["fecha_nota_contable"]

    tc_val = tc_ref or 1050.0
    brutas_val = brutas_musd or 0.0
    encajes_val = encajes_musd or float(PARAMETROS_PASIVOS_BCRA["encajes_usd_fallback_musd"])
    org_val = float(PARAMETROS_PASIVOS_BCRA["organismos_int_musd"])
    repos_val = float(PARAMETROS_PASIVOS_BCRA["repos_1a_musd"])
    bopreal_val = float(PARAMETROS_PASIVOS_BCRA["bopreal_1a_musd"])

    divisor_mill_ars = 1000.0
    if "brutas" in partidas_ars and brutas_val > 0 and tc_val > 0:
        est_mill = partidas_ars["brutas"] / 1000.0
        est_musd = est_mill / tc_val
        if abs((partidas_ars["brutas"] / tc_val) - brutas_val) < abs(est_musd - brutas_val):
            divisor_mill_ars = 1.0

    def _bal_mill_ars(key: str) -> float | None:
        if key not in partidas_ars:
            return None
        return abs(float(partidas_ars[key])) / divisor_mill_ars

    res_ars = _bal_mill_ars("brutas") or (brutas_val * tc_val)
    res_usd = res_ars / tc_val if tc_val > 0 else brutas_val

    tp_ars = _bal_mill_ars("titulos_publicos")
    tp_usd = (tp_ars / tc_val) if tp_ars is not None else 44800.0
    if tp_ars is None:
        tp_ars = tp_usd * tc_val

    adel_ars = _bal_mill_ars("adelantos_transitorios")
    adel_usd = (adel_ars / tc_val) if adel_ars is not None else 3650.0
    if adel_ars is None:
        adel_ars = adel_usd * tc_val

    otros_act_usd = 4120.0
    otros_act_ars = otros_act_usd * tc_val

    act_tot_ars = _bal_mill_ars("activo_total")
    if act_tot_ars is not None:
        act_tot_usd = act_tot_ars / tc_val
        otros_act_usd = max(0.0, act_tot_usd - res_usd - tp_usd - adel_usd)
        otros_act_ars = otros_act_usd * tc_val
    else:
        act_tot_usd = res_usd + tp_usd + adel_usd + otros_act_usd
        act_tot_ars = act_tot_usd * tc_val

    bm_ars = _bal_mill_ars("base_monetaria_bal") or bm_ars_mill or (28500.0 * tc_val)
    bm_usd = bm_ars / tc_val if tc_val > 0 else 28500.0

    enc_ars = encajes_val * tc_val
    dep_gn_usd_ars = depositos_gn_usd_musd * tc_val
    dep_gn_ars = _bal_mill_ars("dep_gn_ars") or (6400.0 * tc_val)
    dep_gn_ars_usd = dep_gn_ars / tc_val

    pas_ext_bcra_usd = swap_val + org_val + repos_val + bopreal_val
    pas_ext_bcra_ars = pas_ext_bcra_usd * tc_val

    pas_tot_ars = _bal_mill_ars("pasivo_total")
    if pas_tot_ars is not None:
        pas_tot_usd = pas_tot_ars / tc_val
        otros_pas_usd = max(0.0, pas_tot_usd - bm_usd - encajes_val - depositos_gn_usd_musd - dep_gn_ars_usd - pas_ext_bcra_usd)
        otros_pas_ars = otros_pas_usd * tc_val
    else:
        otros_pas_usd = 2950.0
        otros_pas_ars = otros_pas_usd * tc_val
        pas_tot_usd = bm_usd + encajes_val + depositos_gn_usd_musd + dep_gn_ars_usd + pas_ext_bcra_usd + otros_pas_usd
        pas_tot_ars = pas_tot_usd * tc_val

    pn_ars = _bal_mill_ars("patrimonio_neto")
    if pn_ars is not None:
        pn_usd = pn_ars / tc_val
    else:
        pn_usd = act_tot_usd - pas_tot_usd
        pn_ars = act_tot_ars - pas_tot_ars

    rubros_activo = [
        {
            "rubro": "Reservas Internacionales",
            "valor_musd": res_usd,
            "valor_mill_ars": res_ars,
            "participacion_pct": (res_usd / act_tot_usd * 100.0) if act_tot_usd > 0 else None,
            "nota": "Oro, divisas, colocaciones realizables en divisas y convenios ALADI",
        },
        {
            "rubro": "Títulos Públicos",
            "valor_musd": tp_usd,
            "valor_mill_ars": tp_ars,
            "participacion_pct": (tp_usd / act_tot_usd * 100.0) if act_tot_usd > 0 else None,
            "nota": "Letras Intransferibles y bonos del Tesoro Nacional en cartera del BCRA",
        },
        {
            "rubro": "Adelantos Transitorios al Gobierno Nacional",
            "valor_musd": adel_usd,
            "valor_mill_ars": adel_ars,
            "participacion_pct": (adel_usd / act_tot_usd * 100.0) if act_tot_usd > 0 else None,
            "nota": "Asistencia financiera directa del BCRA al Tesoro (Art. 20 Carta Orgánica)",
        },
        {
            "rubro": "Créditos al Sist. Financiero, Org. Int. y Otros Activos",
            "valor_musd": otros_act_usd,
            "valor_mill_ars": otros_act_ars,
            "participacion_pct": (otros_act_usd / act_tot_usd * 100.0) if act_tot_usd > 0 else None,
            "nota": "Aportes a organismos internacionales, redescuentos y activos diversos",
        },
    ]

    rubros_pasivo = [
        {
            "rubro": "Base Monetaria",
            "valor_musd": bm_usd,
            "valor_mill_ars": bm_ars,
            "participacion_pct": (bm_usd / pas_tot_usd * 100.0) if pas_tot_usd > 0 else None,
            "nota": "Circulación monetaria más cuentas corrientes en pesos de entidades en el BCRA",
        },
        {
            "rubro": "Cuentas Corrientes en Moneda Extranjera (Encajes)",
            "valor_musd": encajes_val,
            "valor_mill_ars": enc_ars,
            "participacion_pct": (encajes_val / pas_tot_usd * 100.0) if pas_tot_usd > 0 else None,
            "nota": "Encajes en USD de los depósitos del sistema financiero · Se deduce en Reservas Netas",
        },
        {
            "rubro": "Obligaciones Externas y Títulos BCRA (Swap, BIS, Repos, BOPREAL)",
            "valor_musd": pas_ext_bcra_usd,
            "valor_mill_ars": pas_ext_bcra_ars,
            "participacion_pct": (pas_ext_bcra_usd / pas_tot_usd * 100.0) if pas_tot_usd > 0 else None,
            "nota": f"Swap PBOC (US$ {swap_val:,.0f}M · {swap_fuente}) + BIS (US$ {org_val:,.0f}M) + Repos 1a (US$ {repos_val:,.0f}M) + BOPREAL 1a (US$ {bopreal_val:,.0f}M)",
        },
        {
            "rubro": "Depósitos del Gobierno Nacional en Moneda Extranjera",
            "valor_musd": depositos_gn_usd_musd,
            "valor_mill_ars": dep_gn_usd_ars,
            "participacion_pct": (depositos_gn_usd_musd / pas_tot_usd * 100.0) if pas_tot_usd > 0 else None,
            "nota": "Saldos líquidos del Tesoro en el BCRA · Se deduce en Reservas Súper Netas",
        },
        {
            "rubro": "Depósitos del Gobierno Nacional en Moneda Nacional",
            "valor_musd": dep_gn_ars_usd,
            "valor_mill_ars": dep_gn_ars,
            "participacion_pct": (dep_gn_ars_usd / pas_tot_usd * 100.0) if pas_tot_usd > 0 else None,
            "nota": "Cuentas corrientes y depósitos fiscales en pesos en el BCRA",
        },
        {
            "rubro": "Otros Pasivos y Provisiones",
            "valor_musd": otros_pas_usd,
            "valor_mill_ars": otros_pas_ars,
            "participacion_pct": (otros_pas_usd / pas_tot_usd * 100.0) if pas_tot_usd > 0 else None,
            "nota": "Obligaciones diversas, encajes remanentes y cuentas de orden",
        },
    ]

    return {
        "titulo": "Último Estado Contable Disponible · Balance Resumido del BCRA",
        "fecha_corte": fecha_corte,
        "fuente": fuente_bal,
        "tc_valuacion": tc_val,
        "activo_total_musd": act_tot_usd,
        "activo_total_mill_ars": act_tot_ars,
        "pasivo_total_musd": pas_tot_usd,
        "pasivo_total_mill_ars": pas_tot_ars,
        "patrimonio_neto_musd": pn_usd,
        "patrimonio_neto_mill_ars": pn_ars,
        "activo": rubros_activo,
        "pasivo": rubros_pasivo,
        "desglose_reservas_activo": composicion_activo,
        "nota_contable": (
            f"Valuación expresada en millones de USD al tipo de cambio de referencia (${tc_val:,.2f}/USD) y en millones de pesos. "
            "La deuda del programa con el FMI figura en la contabilidad del Tesoro Nacional y no como pasivo directo del BCRA."
        ),
    }


def construir_panel_reservas(
    df_d: pd.DataFrame,
    catalogo_bcra: list[dict],
    origen_encajes_serie: str = "BCRA",
    bal_cache: dict | None = None,
) -> dict:
    f_brutas, v_brutas = (
        _ultimo_par(df_d["reservas_brutas"])
        if (not df_d.empty and "reservas_brutas" in df_d.columns)
        else (None, None)
    )
    _, v_tc = (
        _ultimo_par(df_d["tc_mayorista"])
        if (not df_d.empty and "tc_mayorista" in df_d.columns)
        else (None, None)
    )
    _, v_bm_ars = (
        _ultimo_par(df_d["base_monetaria"])
        if (not df_d.empty and "base_monetaria" in df_d.columns)
        else (None, None)
    )

    f_enc_t3: str | None = None
    v_enc_t3: float | None = None
    if not df_d.empty and "encajes_usd" in df_d.columns:
        s_enc_raw = df_d["encajes_usd"].dropna()
        if not s_enc_raw.empty:
            if "encajes_usd_t3" in df_d.columns and not df_d["encajes_usd_t3"].dropna().empty:
                _, v_enc_t3 = _ultimo_par(df_d["encajes_usd_t3"])
                idx_match = s_enc_raw[np.isclose(s_enc_raw.values, v_enc_t3, rtol=1e-5)]
                f_enc_t3 = idx_match.index.max().strftime("%Y-%m-%d") if not idx_match.empty else s_enc_raw.index.max().strftime("%Y-%m-%d")
            else:
                idx_pos = max(0, len(s_enc_raw) - 4) if (f_brutas and s_enc_raw.index.max().strftime("%Y-%m-%d") == f_brutas) else (len(s_enc_raw) - 1)
                f_enc_t3 = s_enc_raw.index[idx_pos].strftime("%Y-%m-%d")
                v_enc_t3 = abs(float(s_enc_raw.iloc[idx_pos]))

    f_dep_gn: str | None = None
    v_dep_gn_api: float | None = None
    if not df_d.empty and "depositos_gn_usd" in df_d.columns and not df_d["depositos_gn_usd"].dropna().empty:
        f_dep_gn, raw_dep = _ultimo_par(df_d["depositos_gn_usd"])
        raw_dep = abs(raw_dep)
        if raw_dep > 50000.0 and v_tc and v_tc > 0:
            tc_dia = v_tc
            if "tc_mayorista" in df_d.columns and f_dep_gn in df_d.index.strftime("%Y-%m-%d"):
                tc_match = df_d.loc[df_d.index.strftime("%Y-%m-%d") == f_dep_gn, "tc_mayorista"].dropna()
                if not tc_match.empty:
                    tc_dia = float(tc_match.iloc[-1])
            v_dep_gn_api = raw_dep / tc_dia
        else:
            v_dep_gn_api = raw_dep

    comp_v4: dict[str, float] = {}
    if catalogo_bcra:
        specs_comp = [
            ("oro", [r"reservas.*oro", r"\boro\b.*(millones|dolares)"]),
            ("divisas", [r"reservas.*divisas", r"\bdivisas\b.*(millones|dolares)"]),
            ("colocaciones", [r"colocaciones realizables en divisas", r"colocaciones.*divisas"]),
        ]
        for k_comp, pats in specs_comp:
            ids_c, spots_c = resolver_bcra(catalogo_bcra, pats, [], excluir_patron=r"(variacion|tasa|pesos)")
            for bid in ids_c[:3]:
                meta_c = spots_c.get(bid, {})
                if _es_metadata_en_pesos(meta_c):
                    continue
                s_c = fetch_bcra_serie(bid, spot_item=meta_c)
                if not s_c.empty and float(s_c.iloc[-1]) > 0:
                    val_c = float(s_c.iloc[-1])
                    if 50.0 <= val_c <= 45000.0:
                        comp_v4[k_comp] = val_c
                        break

    bal_info = bal_cache if bal_cache is not None else _parse_balance_bcra_excel()
    partidas_ars = bal_info.get("partidas_ars", {})
    periodo_bal = bal_info.get("periodo")
    periodo_bal_fecha = bal_info.get("periodo_fecha", "")
    fuente_bal = bal_info.get("fuente", "Estado Resumido / Balance BCRA")

    tc_cierre = v_tc
    if periodo_bal and not df_d.empty and "tc_mayorista" in df_d.columns:
        tc_mes = df_d.loc[df_d.index.strftime("%Y-%m") == periodo_bal[:7], "tc_mayorista"].dropna()
        if not tc_mes.empty:
            tc_cierre = float(tc_mes.iloc[-1])

    brutas_ref_bal = v_brutas
    if periodo_bal and not df_d.empty and "reservas_brutas" in df_d.columns:
        br_mes = df_d.loc[df_d.index.strftime("%Y-%m") == periodo_bal[:7], "reservas_brutas"].dropna()
        if not br_mes.empty:
            brutas_ref_bal = float(br_mes.iloc[-1])

    divisor_usd = (1000.0 * tc_cierre) if tc_cierre else None
    if divisor_usd and "brutas" in partidas_ars and brutas_ref_bal and brutas_ref_bal > 0:
        ratio_est = partidas_ars["brutas"] / brutas_ref_bal
        if abs(ratio_est - tc_cierre) < abs(ratio_est - 1000.0 * tc_cierre):
            divisor_usd = tc_cierre

    def _to_musd(key: str) -> float | None:
        if key not in partidas_ars or not divisor_usd or divisor_usd <= 0:
            return None
        return abs(float(partidas_ars[key])) / divisor_usd

    brutas_base_comp = v_brutas or brutas_ref_bal or _to_musd("brutas") or 49167.0

    oro_usd = comp_v4.get("oro") or _to_musd("oro")
    divisas_usd = comp_v4.get("divisas") or _to_musd("divisas")
    colocaciones_usd = comp_v4.get("colocaciones") or _to_musd("colocaciones")
    aladi_usd = _to_musd("aladi")

    if oro_usd is None and colocaciones_usd is None and divisas_usd is None:
        oro_usd = float(PARAMETROS_PASIVOS_BCRA["oro_ref_musd"])
        colocaciones_usd = float(PARAMETROS_PASIVOS_BCRA["colocaciones_ref_musd"])
        aladi_usd = float(PARAMETROS_PASIVOS_BCRA["aladi_ref_musd"])
        divisas_usd = max(500.0, brutas_base_comp - oro_usd - colocaciones_usd - aladi_usd)

    composicion_activo = []
    suma_identificada = 0.0

    for label_c, val_c, desc_c in [
        ("Oro", oro_usd, "Tenencias físicas en bóvedas y colocaciones en el exterior valuadas a mercado"),
        ("Divisas", divisas_usd, "Billetes y saldos líquidos a la vista en cuentas corresponsales del exterior"),
        ("Colocaciones realizables en divisas", colocaciones_usd, "Depósitos a plazo e instrumentos líquidos de alta calificación (incluye contrapartida del swap)"),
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

    fecha_nota = str(PARAMETROS_PASIVOS_BCRA["fecha_nota_contable"])
    brutas_puente = v_brutas or brutas_base_comp

    encajes_bal = _to_musd("encajes")
    if v_enc_t3 is not None:
        encajes_puente = abs(v_enc_t3)
        nota_corte_enc = f"Corte t-3 ({f_enc_t3}) · {origen_encajes_serie}" if f_enc_t3 else f"Rezago t-3 · {origen_encajes_serie}"
    elif encajes_bal is not None and encajes_bal > 0:
        encajes_puente = encajes_bal
        f_enc_t3 = periodo_bal_fecha or fecha_nota
        nota_corte_enc = f"Balance BCRA ({periodo_bal})"
    else:
        encajes_puente = float(PARAMETROS_PASIVOS_BCRA["encajes_usd_fallback_musd"])
        f_enc_t3 = fecha_nota
        nota_corte_enc = f"Estado Resumido / Nota BCRA ({fecha_nota})"

    v_neta_enc = (brutas_puente - encajes_puente) if (brutas_puente is not None and encajes_puente is not None) else None

    swap_china, swap_fuente = obtener_swap_china_usd()
    org_internacionales = float(PARAMETROS_PASIVOS_BCRA["organismos_int_musd"])
    repos_1a = float(PARAMETROS_PASIVOS_BCRA["repos_1a_musd"])

    reservas_netas = None
    if brutas_puente is not None and encajes_puente is not None:
        reservas_netas = brutas_puente - encajes_puente - swap_china - org_internacionales - repos_1a

    bopreal_1a = float(PARAMETROS_PASIVOS_BCRA["bopreal_1a_musd"])
    dep_gn_ref = float(PARAMETROS_PASIVOS_BCRA["depositos_gn_usd_musd"])

    depositos_gn_usd = dep_gn_ref
    origen_dep_gn = f"Estado Resumido / Cuenta Tesoro BCRA ({fecha_nota})"

    if v_dep_gn_api is not None and f_dep_gn and f_dep_gn > fecha_nota and 0.0 <= v_dep_gn_api <= 15000.0:
        depositos_gn_usd = v_dep_gn_api
        origen_dep_gn = f"Serie BCRA v4 ({f_dep_gn})"
    else:
        dep_gn_bal = _to_musd("dep_gn_usd")
        if dep_gn_bal is not None and periodo_bal_fecha > fecha_nota and 0.0 <= dep_gn_bal <= 15000.0:
            depositos_gn_usd = dep_gn_bal
            origen_dep_gn = f"Balance BCRA ({periodo_bal})"

    reservas_super_netas = None
    if reservas_netas is not None:
        reservas_super_netas = reservas_netas - bopreal_1a - depositos_gn_usd

    nota_param = f"Balance / Nota BCRA ({fecha_nota})"

    puente_fmi = [
        {
            "concepto": "(+) Reservas Internacionales Brutas (t)",
            "signo": "+",
            "tramo": "base",
            "valor_musd": brutas_puente,
            "nota": f"Stock consolidado de activos externos al corte ({f_brutas or 'N/D'}) · Rezago oficial BCRA 2-3 días hábiles",
        },
        {
            "concepto": "(-) Encajes en moneda extranjera (t-3)",
            "signo": "-",
            "tramo": "netas",
            "valor_musd": -encajes_puente if encajes_puente is not None else None,
            "nota": f"Cuentas corrientes de bancos en USD · {nota_corte_enc}",
        },
        {
            "concepto": "(-) Swap con China (PBOC)",
            "signo": "-",
            "tramo": "netas",
            "valor_musd": -swap_china,
            "nota": f"Stock nominal 141.390 M CNY valuado por tipo de cambio cruzado · {swap_fuente}",
        },
        {
            "concepto": "(-) Organismos internacionales (BIS)",
            "signo": "-",
            "tramo": "netas",
            "valor_musd": -org_internacionales,
            "nota": f"Facilidades con el Banco de Pagos Internacionales y otros org. · {nota_param}",
        },
        {
            "concepto": "(-) Repos a 1 año (pases pasivos)",
            "signo": "-",
            "tramo": "netas",
            "valor_musd": -repos_1a,
            "nota": f"Operaciones REPO con bancos internacionales a 12m · {nota_param}",
        },
        {
            "concepto": "(=) Reservas Netas",
            "signo": "=",
            "tramo": "subtotal_netas",
            "valor_musd": reservas_netas,
            "nota": "Brutas (t) menos encajes (t-3), swap con China, organismos int. y repos a 1 año",
        },
        {
            "concepto": "(-) BOPREAL con vencimiento a 1 año",
            "signo": "-",
            "tramo": "super_netas",
            "valor_musd": -bopreal_1a,
            "nota": f"Amortizaciones e intereses de títulos BCRA exigibles en 12m · {nota_param}",
        },
        {
            "concepto": "(-) Depósitos en USD del Gobierno Nacional",
            "signo": "-",
            "tramo": "super_netas",
            "valor_musd": -depositos_gn_usd,
            "nota": f"Saldos del Tesoro Nacional en el BCRA · {origen_dep_gn}",
        },
        {
            "concepto": "(=) Reservas Súper Netas",
            "signo": "=",
            "tramo": "total_super_netas",
            "valor_musd": reservas_super_netas,
            "nota": "Liquidez externa neta de BOPREAL a 1 año y depósitos USD del Gobierno Nacional",
        },
    ]

    estado_contable = _construir_estado_contable_bcra(
        brutas_musd=brutas_puente,
        encajes_musd=encajes_puente,
        depositos_gn_usd_musd=depositos_gn_usd,
        swap_val=swap_china,
        swap_fuente=swap_fuente,
        tc_ref=v_tc,
        bm_ars_mill=v_bm_ars,
        bal_info=bal_info,
        composicion_activo=composicion_activo,
    )

    return {
        "corte_diario": f_brutas,
        "corte_encajes_t3": f_enc_t3,
        "corte_contable": periodo_bal or fecha_nota,
        "fuente_contable": fuente_bal,
        "resumen": {
            "reservas_brutas_musd": brutas_puente,
            "encajes_usd_t3_musd": encajes_puente,
            "reservas_netas_encajes_musd": v_neta_enc,
            "reservas_netas_fmi_musd": reservas_netas,
            "reservas_super_netas_musd": reservas_super_netas,
        },
        "puente_fmi": puente_fmi,
        "composicion_activo": composicion_activo,
        "estado_contable": estado_contable,
        "metodologia": (
            f"Las Reservas Netas deducen de las Reservas Brutas (t) los encajes en USD (t-3), el swap con China "
            f"(US$ {swap_china:,.0f} M · {swap_fuente}), organismos internacionales (US$ 809 M) y repos a 1 año (US$ 2.522 M). "
            "Las Reservas Súper Netas restan adicionalmente BOPREAL a 1 año (US$ 3.205 M) y los depósitos en USD del Gobierno Nacional en el BCRA."
        ),
    }


# ==============================================================================
# 6. MÓDULO DE LICITACIONES DEL TESORO Y COBERTURA DE VENCIMIENTOS
# ==============================================================================

def cargar_licitaciones_tesoro() -> list[dict]:
    seed_llamados = [
        {
            "fecha_licitacion": "2026-11-11",
            "fecha_liquidacion": "2026-11-13",
            "vencimientos_mill_ars": 6840000.0,
            "adjudicado_mill_ars": 7125000.0,
            "nota": "1er llamado noviembre",
        },
        {
            "fecha_licitacion": "2026-11-26",
            "fecha_liquidacion": "2026-11-28",
            "vencimientos_mill_ars": 5910000.0,
            "adjudicado_mill_ars": 5640000.0,
            "nota": "2do llamado noviembre",
        },
        {
            "fecha_licitacion": "2026-12-10",
            "fecha_liquidacion": "2026-12-14",
            "vencimientos_mill_ars": 7450000.0,
            "adjudicado_mill_ars": None,
            "nota": "Llamado vigente",
        },
    ]
    if not LICITACIONES_JSON.exists():
        try:
            with open(LICITACIONES_JSON, "w", encoding="utf-8") as f:
                json.dump({"llamados": seed_llamados}, f, ensure_ascii=False, indent=2)
        except Exception:
            pass
        return seed_llamados

    try:
        with open(LICITACIONES_JSON, "r", encoding="utf-8") as f:
            raw = json.load(f)
        llamados = raw.get("llamados", raw) if isinstance(raw, dict) else raw
        return llamados if isinstance(llamados, list) else seed_llamados
    except Exception as e:
        log.warning(f"[Licitaciones] Error leyendo {LICITACIONES_JSON}: {e}")
        return seed_llamados


def construir_panel_licitaciones(df_d: pd.DataFrame, bal_cache: dict | None = None) -> dict:
    s_bcra_ars = df_d["dep_gn_ars"].dropna() if (not df_d.empty and "dep_gn_ars" in df_d.columns) else pd.Series(dtype=float)
    s_bancos_ars = df_d["dep_sp_bancos_ars"].dropna() if (not df_d.empty and "dep_sp_bancos_ars" in df_d.columns) else pd.Series(dtype=float)

    # Respaldo contable desde balser.xls si la serie diaria del BCRA no trae Depósitos GN en ARS
    if s_bcra_ars.empty:
        bal_info = bal_cache if bal_cache is not None else _parse_balance_bcra_excel()
        partidas = bal_info.get("partidas_ars", {})
        dep_bal = partidas.get("dep_gn_ars")
        if dep_bal is not None and abs(float(dep_bal)) > 0:
            divisor = 1000.0 if abs(float(dep_bal)) > 60000000.0 else 1.0
            val_mill = abs(float(dep_bal)) / divisor
            f_bal = bal_info.get("periodo_fecha") or datetime.now().strftime("%Y-%m-%d")
            s_bcra_ars = pd.Series([val_mill], index=pd.DatetimeIndex([pd.to_datetime(f_bal)]))

    f_bcra_act, v_bcra_act = _ultimo_par(s_bcra_ars)
    f_bancos_act, v_bancos_act = _ultimo_par(s_bancos_ars)

    liq_bcra_hoy = v_bcra_act if v_bcra_act is not None else 0.0
    liq_bancos_hoy = v_bancos_act if v_bancos_act is not None else 0.0
    liq_total_hoy = (liq_bcra_hoy + liq_bancos_hoy) if (v_bcra_act is not None or v_bancos_act is not None) else None
    fecha_liq_hoy = max(filter(None, [f_bcra_act, f_bancos_act]), default=None)

    llamados_raw = cargar_licitaciones_tesoro()
    llamados_proc: list[dict] = []

    tot_venc_cerrados = 0.0
    tot_adj_cerrados = 0.0

    for item in sorted(llamados_raw, key=lambda x: str(x.get("fecha_licitacion", ""))):
        f_lic = str(item.get("fecha_licitacion") or "")
        f_liq = str(item.get("fecha_liquidacion") or f_lic)
        venc = float(item.get("vencimientos_mill_ars") or 0.0)
        adj_raw = item.get("adjudicado_mill_ars")
        adj = float(adj_raw) if adj_raw is not None else None

        dt_ref = pd.to_datetime(f_liq) - pd.Timedelta(days=1)
        _, liq_bcra = _valor_en_o_antes(s_bcra_ars, dt_ref)
        _, liq_bancos = _valor_en_o_antes(s_bancos_ars, dt_ref)

        liq_bcra_val = liq_bcra if liq_bcra is not None else (v_bcra_act if v_bcra_act is not None else None)
        liq_bancos_val = liq_bancos if liq_bancos is not None else (v_bancos_act if v_bancos_act is not None else None)

        if liq_bcra_val is not None or liq_bancos_val is not None:
            liq_tot_val = (liq_bcra_val or 0.0) + (liq_bancos_val or 0.0)
        else:
            liq_tot_val = None

        cob_bcra_pct = (liq_bcra_val / venc * 100.0) if (liq_bcra_val is not None and venc > 0) else None
        cob_bcra_ratio = (liq_bcra_val / venc) if (liq_bcra_val is not None and venc > 0) else None

        cob_total_pct = (liq_tot_val / venc * 100.0) if (liq_tot_val is not None and venc > 0) else None
        cob_total_ratio = (liq_tot_val / venc) if (liq_tot_val is not None and venc > 0) else None

        rollover_min_bcra_pct = max(0.0, (venc - liq_bcra_val) / venc * 100.0) if (liq_bcra_val is not None and venc > 0) else None
        rollover_min_tot_pct = max(0.0, (venc - liq_tot_val) / venc * 100.0) if (liq_tot_val is not None and venc > 0) else None

        rollover_pct = (adj / venc * 100.0) if (adj is not None and venc > 0) else None
        efecto_neto = (adj - venc) if adj is not None else None
        colchon_bcra_post = (liq_bcra_val + efecto_neto) if (liq_bcra_val is not None and efecto_neto is not None) else None
        colchon_tot_post = (liq_tot_val + efecto_neto) if (liq_tot_val is not None and efecto_neto is not None) else None

        if adj is not None:
            tot_venc_cerrados += venc
            tot_adj_cerrados += adj

        llamados_proc.append(
            {
                "fecha_licitacion": f_lic,
                "fecha_liquidacion": f_liq,
                "vencimientos_mill_ars": venc,
                "vencimientos_bill_ars": round(venc / 1e6, 2),
                "liquidez_bcra_mill_ars": liq_bcra_val,
                "liquidez_bcra_bill_ars": round(liq_bcra_val / 1e6, 2) if liq_bcra_val is not None else None,
                "liquidez_bancos_mill_ars": liq_bancos_val,
                "liquidez_bancos_bill_ars": round(liq_bancos_val / 1e6, 2) if liq_bancos_val is not None else None,
                "liquidez_total_mill_ars": liq_tot_val,
                "liquidez_total_bill_ars": round(liq_tot_val / 1e6, 2) if liq_tot_val is not None else None,
                "cobertura_bcra_pct": cob_bcra_pct,
                "cobertura_bcra_ratio": cob_bcra_ratio,
                "cobertura_total_pct": cob_total_pct,
                "cobertura_total_ratio": cob_total_ratio,
                "rollover_minimo_bcra_pct": rollover_min_bcra_pct,
                "rollover_minimo_sin_emision_pct": rollover_min_tot_pct,
                "adjudicado_mill_ars": adj,
                "adjudicado_bill_ars": round(adj / 1e6, 2) if adj is not None else None,
                "rollover_pct": rollover_pct,
                "efecto_monetario_neto_mill_ars": efecto_neto,
                "efecto_monetario_neto_bill_ars": round(efecto_neto / 1e6, 2) if efecto_neto is not None else None,
                "colchon_bcra_post_pago_mill_ars": colchon_bcra_post,
                "colchon_bcra_post_pago_bill_ars": round(colchon_bcra_post / 1e6, 2) if colchon_bcra_post is not None else None,
                "colchon_post_pago_mill_ars": colchon_tot_post,
                "colchon_post_pago_bill_ars": round(colchon_tot_post / 1e6, 2) if colchon_tot_post is not None else None,
                "estado": "Liquidado" if adj is not None else "Pendiente de resultado",
                "nota": item.get("nota", ""),
            }
        )

    ultimo_llamado = llamados_proc[-1] if llamados_proc else {}
    ult_cerrado = next((x for x in reversed(llamados_proc) if x["adjudicado_mill_ars"] is not None), ultimo_llamado)
    rollover_acum_pct = (tot_adj_cerrados / tot_venc_cerrados * 100.0) if tot_venc_cerrados > 0 else None

    return {
        "titulo": "11. Licitaciones del Tesoro y Cobertura de Vencimientos",
        "unidad_visual": "Billones de pesos ($ bill.)",
        "fecha_liquidez_actual": fecha_liq_hoy,
        "resumen": {
            "vencimientos_ultimo_llamado_mill_ars": ultimo_llamado.get("vencimientos_mill_ars"),
            "vencimientos_ultimo_llamado_bill_ars": ultimo_llamado.get("vencimientos_bill_ars"),
            "fecha_ultimo_llamado": ultimo_llamado.get("fecha_licitacion"),
            "fecha_liquidacion_ultimo": ultimo_llamado.get("fecha_liquidacion"),
            "liquidez_actual_bcra_mill_ars": v_bcra_act,
            "liquidez_actual_bcra_bill_ars": round(v_bcra_act / 1e6, 2) if v_bcra_act is not None else None,
            "liquidez_actual_bancos_mill_ars": v_bancos_act,
            "liquidez_actual_bancos_bill_ars": round(v_bancos_act / 1e6, 2) if v_bancos_act is not None else None,
            "liquidez_actual_total_mill_ars": liq_total_hoy,
            "liquidez_actual_total_bill_ars": round(liq_total_hoy / 1e6, 2) if liq_total_hoy is not None else None,
            "cobertura_bcra_ultimo_pct": ultimo_llamado.get("cobertura_bcra_pct"),
            "cobertura_bcra_ultimo_ratio": ultimo_llamado.get("cobertura_bcra_ratio"),
            "cobertura_ultimo_llamado_pct": ultimo_llamado.get("cobertura_total_pct"),
            "cobertura_ultimo_llamado_ratio": ultimo_llamado.get("cobertura_total_ratio"),
            "rollover_minimo_bcra_ultimo_pct": ultimo_llamado.get("rollover_minimo_bcra_pct"),
            "rollover_minimo_ultimo_pct": ultimo_llamado.get("rollover_minimo_sin_emision_pct"),
            "rollover_ultimo_cerrado_pct": ult_cerrado.get("rollover_pct"),
            "efecto_neto_ultimo_cerrado_mill_ars": ult_cerrado.get("efecto_monetario_neto_mill_ars"),
            "efecto_neto_ultimo_cerrado_bill_ars": ult_cerrado.get("efecto_monetario_neto_bill_ars"),
            "colchon_bcra_post_pago_ultimo_cerrado_mill_ars": ult_cerrado.get("colchon_bcra_post_pago_mill_ars"),
            "colchon_post_pago_ultimo_cerrado_mill_ars": ult_cerrado.get("colchon_post_pago_mill_ars"),
            "rollover_acumulado_pct": rollover_acum_pct,
        },
        "llamados": list(reversed(llamados_proc)),
        "metodologia": (
            "Magnitudes expresadas en billones de pesos ($ bill. = millones de millones). Cobertura Caja BCRA = "
            "Depósitos del Gobierno Nacional en pesos en el BCRA (t-1) / Total a licitar. Cobertura Consolidada suma "
            "los Depósitos del Sector Público en pesos en bancos comerciales (que incluyen provincias y municipios). "
            "Un efecto monetario neto positivo absorbe liquidez; negativo inyecta pesos desde la caja del Tesoro."
        ),
    }


# ==============================================================================
# 7. PIPELINE PRINCIPAL DE LOS INDICADORES CANÓNICOS
# ==============================================================================

def build_observatorio():
    catalogo = cargar_catalogo_bcra()
    sheets_xlsm = _descargar_sheets_series_xlsm()
    bal_cache = _parse_balance_bcra_excel()
    fuentes_detalle: dict[str, dict] = {}
    series_diarias: dict[str, pd.Series] = {}

    specs_bcra = [
        (
            "tasa_pol_monetaria",
            [r"tasa de politica monetaria.*% n\.a", r"tasa de politica monetaria"],
            [26, 6],
            r"variacion|efectiva",
            "Tasa de Política Monetaria (BCRA)",
            "% TNA",
            0.0,
            300.0,
            False,
        ),
        (
            "tasa_tamar",
            [r"tamar.*bancos privados.*% n\.a", r"tamar.*bancos privados"],
            [44, 45, 43],
            r"variacion|efectiva|monto",
            "Tasa TAMAR Bancos Privados",
            "% TNA",
            0.0,
            300.0,
            False,
        ),
        (
            "tasa_badlar",
            [r"badlar.*bancos privados.*% n\.a", r"badlar.*bancos privados"],
            [7],
            r"variacion|efectiva|monto",
            "Tasa BADLAR Bancos Privados",
            "% TNA",
            0.0,
            300.0,
            False,
        ),
        (
            "tasa_adelantos",
            [r"adelantos en cuenta corriente.*% n\.a", r"prestamos personales.*% n\.a"],
            [13, 14, 12],
            r"(saldo|monto|variacion|efectiva)",
            "Tasa Préstamos / Adelantos Cta. Cte.",
            "% TNA",
            0.0,
            400.0,
            False,
        ),
        (
            "base_monetaria",
            [r"^base monetaria.*total", r"base monetaria.*millones"],
            [15],
            r"(variacion|factor|porcent|pib|pbi|usd|dolar)",
            "Base Monetaria Total",
            "Millones de $",
            100000.0,
            500000000.0,
            False,
        ),
        (
            "m2_privado",
            [r"m2 privado.*pesos", r"^m2 privado"],
            [1233, 28],
            r"(variacion|porcent|pib|pbi|real|usd|dolar)",
            "M2 Privado Transaccional",
            "Millones de $",
            100000.0,
            500000000.0,
            False,
        ),
        (
            "tc_mayorista",
            [r"tipo de cambio mayorista", r"comunicacion.*3500"],
            [5],
            r"(variacion|real|multilateral|minorista)",
            "Tipo de Cambio Mayorista (Com. A 3500)",
            "$ / USD",
            50.0,
            20000.0,
            False,
        ),
        (
            "prestamos_pesos",
            [r"prestamos.*sector privado.*pesos"],
            [24, 19],
            r"(variacion|tasa|porcent|dolares|moneda extranjera|usd)",
            "Préstamos al Sector Privado en Pesos",
            "Millones de $",
            100000.0,
            500000000.0,
            False,
        ),
        (
            "prestamos_usd",
            [r"prestamos.*sector privado.*moneda extranjera", r"prestamos.*sector privado.*dolares"],
            [25],
            r"(variacion|tasa|porcent|pesos|ars)",
            "Préstamos al Sector Privado en USD",
            "Millones de USD",
            500.0,
            100000.0,
            True,
        ),
        (
            "reservas_brutas",
            [r"reservas internacionales del bcra.*(dolares|usd)", r"^reservas internacionales del bcra$", r"^reservas internacionales"],
            [1],
            r"(variacion|oro|divisas|netas|colocaciones|pesos|ars)",
            "Reservas Internacionales Brutas",
            "Millones de USD",
            10000.0,
            120000.0,
            True,
        ),
        (
            "depositos_gn_usd",
            [r"depositos.*gobierno nacional.*(moneda extranjera|dolares)", r"gobierno nacional.*moneda extranjera"],
            [],
            r"(variacion|tasa|moneda nacional|pesos|ars)",
            "Depósitos USD Gobierno Nacional en BCRA",
            "Millones de USD",
            0.0,
            30000.0,
            True,
        ),
        (
            "dep_gn_ars",
            [
                r"depositos.*gobierno nacional.*(moneda nacional|pesos)",
                r"cuentas corrientes.*gobierno nacional.*(moneda nacional|pesos)",
                r"depositos.*sector publico.*bcra.*(moneda nacional|pesos)",
            ],
            [],
            r"(variacion|tasa|moneda extranjera|dolares|usd|adelantos|titulos)",
            "Depósitos ARS Gobierno Nacional en BCRA",
            "Millones de $",
            1000.0,
            60000000.0,
            False,
        ),
        (
            "dep_sp_bancos_ars",
            [
                r"depositos.*sector publico.*(entidades financieras|bancos).*(pesos|moneda nacional)",
                r"depositos.*sector publico.*(pesos|moneda nacional)",
            ],
            [],
            r"(variacion|tasa|moneda extranjera|dolares|usd|vista|plazo|bcra|banco central|sector privado|totales del sistema)",
            "Depósitos ARS Sector Público en Bancos Comerciales",
            "Millones de $",
            1000.0,
            60000000.0,
            False,
        ),
    ]

    for clave, patrones, fbacks, excl_bcra, nombre, unidad, vmin, vmax, solo_usd in specs_bcra:
        candidatos: list[tuple[pd.Series, str, str]] = []
        ids_cand, spots_map = resolver_bcra(catalogo, patrones, fbacks, excluir_patron=excl_bcra)

        for bid in ids_cand[:4]:
            meta = spots_map.get(bid, {})
            if solo_usd and _es_metadata_en_pesos(meta):
                continue
            s_try = fetch_bcra_serie(bid, spot_item=meta)
            s_val = _validar_serie(s_try, min_val=vmin, max_val=vmax)
            if not s_val.empty:
                candidatos.append((s_val, f"BCRA v4 id={bid}", "BCRA"))

        if clave == "tc_mayorista":
            s_may_ad = _validar_serie(
                fetch_argentinadatos("cotizaciones/dolares/mayorista", ["venta", "compra"]),
                min_val=vmin,
                max_val=vmax,
            )
            if not s_may_ad.empty:
                candidatos.append((s_may_ad, "ArgentinaDatos mayorista", "Mercado / BCRA"))

        if clave == "tasa_badlar":
            s_bad_ad = fetch_argentinadatos("finanzas/tasas/depositos30Dias", ["valor"])
            if not s_bad_ad.empty:
                if float(s_bad_ad.dropna().iloc[-1]) < 3.0:
                    s_bad_ad = s_bad_ad * 100.0
                s_bad_ad = _validar_serie(s_bad_ad, min_val=vmin, max_val=vmax)
                if not s_bad_ad.empty:
                    candidatos.append((s_bad_ad, "ArgentinaDatos depositos30Dias", "Mercado / BCRA"))

        if clave == "reservas_brutas":
            s_res_xlsm, id_res_xlsm = fetch_bcra_series_xlsm_reservas(sheets_xlsm)
            if not s_res_xlsm.empty:
                candidatos.append((s_res_xlsm, id_res_xlsm, "BCRA"))

            s_res_dg, id_res_dg = fetch_datos_gob_reservas_diarias()
            if not s_res_dg.empty:
                candidatos.append((s_res_dg, id_res_dg, "BCRA / datos.gob.ar"))

            s_res_ad = _validar_serie(
                fetch_argentinadatos("finanzas/reservas", ["valor", "reservas"]),
                min_val=10000.0,
                max_val=120000.0,
            )
            if not s_res_ad.empty:
                candidatos.append((s_res_ad, "ArgentinaDatos reservas", "BCRA / Mercado"))

            if clave in ("dep_gn_ars", "dep_sp_bancos_ars"):
                s_dep_xlsm, id_dep_xlsm = fetch_bcra_series_xlsm_deposito(
                 sheets_xlsm,
                 es_bcra_gn=(clave == "dep_gn_ars"),
         )
         if not s_dep_xlsm.empty:
             candidatos.append((s_dep_xlsm, id_dep_xlsm, "BCRA"))

         if clave == "dep_sp_bancos_ars":
             s_dep_dg, id_dep_dg = fetch_datos_gob_depositos_sp_ars()
             if not s_dep_dg.empty:
                 candidatos.append((s_dep_dg, id_dep_dg, "BCRA / datos.gob.ar"))
            if not s_dep_xlsm.empty:
                candidatos.append((s_dep_xlsm, id_dep_xlsm, "BCRA"))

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

    s_tc_ref = series_diarias.get("tc_mayorista")
    s_enc_ok, id_enc_usado, org_enc_usado = obtener_serie_encajes_usd(catalogo, sheets_xlsm, s_tc_ref)
    if not s_enc_ok.empty:
        series_diarias["encajes_usd"] = s_enc_ok
    f_enc_u, v_enc_u = _ultimo_par(s_enc_ok)
    fuentes_detalle["encajes_usd"] = {
        "nombre": "Encajes / Ctas. Ctes. USD en BCRA",
        "organismo": org_enc_usado,
        "frecuencia": "Diaria",
        "id": id_enc_usado if not s_enc_ok.empty else f"Balance / Nota BCRA ({PARAMETROS_PASIVOS_BCRA['fecha_nota_contable']})",
        "unidad": "Millones de USD",
        "ultima_fecha": f_enc_u or PARAMETROS_PASIVOS_BCRA["fecha_nota_contable"],
        "ultimo_valor": v_enc_u if v_enc_u is not None else PARAMETROS_PASIVOS_BCRA["encajes_usd_fallback_musd"],
        "estado": "ok",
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
            s_enc_clean = df_d["encajes_usd"].dropna().abs()
            if not s_enc_clean.empty:
                s_enc_t3_own = s_enc_clean.shift(3)
                df_d["encajes_usd_t3"] = s_enc_t3_own.reindex(df_d.index).ffill(limit=2)
                res_neta = df_d["reservas_brutas"] - df_d["encajes_usd_t3"]
                if not res_neta.dropna().empty:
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

    hoy = datetime.now().strftime("%Y-%m-%d")
    idx_m = pd.date_range(FECHA_INICIO, hoy, freq="MS")
    df_m = pd.DataFrame(index=idx_m)
    df_m.index.name = "fecha"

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

        df_m["tasa_real_ex_ante_12m"] = (((1.0 + tea_dec) / (1.0 + (df_m["rem_12m"] / 100.0))) - 1.0) * 100.0
        df_m["tasa_real_ex_ante_1m"] = (((1.0 + tem_dec) / (1.0 + (df_m["rem_1m"] / 100.0))) - 1.0) * 100.0
        df_m["tasa_real_ex_post_1m"] = (((1.0 + tem_dec) / (1.0 + (df_m["ipc_mensual"] / 100.0))) - 1.0) * 100.0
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

    reservas_panel = construir_panel_reservas(
        df_d,
        catalogo,
        origen_encajes_serie=id_enc_usado if not s_enc_ok.empty else "BCRA",
        bal_cache=bal_cache,
    )
    licitaciones_panel = construir_panel_licitaciones(df_d, bal_cache=bal_cache)

    v_res_fmi = reservas_panel["resumen"].get("reservas_netas_fmi_musd")
    v_res_super = reservas_panel["resumen"].get("reservas_super_netas_musd")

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
    f_tr_ante, v_tr_ante = _ult_m("tasa_real_ex_ante_12m")
    f_tr_post, v_tr_post = _ult_m("tasa_real_ex_post_1m")
    _, v_tea_ref = _ult_m("tea_referencia")

    sec_ref = f"TAMAR ref.: {v_tam:.2f}% TNA" if v_tam is not None else (f"BADLAR: {v_bad_ref:.2f}% TNA" if v_bad_ref is not None else "BCRA")
    sec_tr = f"Ex-Post últ. IPC: {v_tr_post:+.2f}% m/m · TEA: {v_tea_ref:.1f}%" if (v_tr_post is not None and v_tea_ref is not None) else "Ecuación de Fisher"
    sec_res = f"Netas: US$ {v_res_fmi:,.0f}M · Súper Netas: US$ {v_res_super:,.0f}M" if (v_res_fmi is not None and v_res_super is not None) else "BCRA"

    lic_res = licitaciones_panel.get("resumen", {})
    v_lic_bill = lic_res.get("vencimientos_ultimo_llamado_bill_ars")
    f_lic_ult = lic_res.get("fecha_ultimo_llamado")
    v_cob_bcra = lic_res.get("cobertura_bcra_ultimo_pct")
    v_rat_bcra = lic_res.get("cobertura_bcra_ultimo_ratio")

    indicadores_9 = [
        {
            "id": "inflacion",
            "sec": "sec-1",
            "nombre": "1. Inflación",
            "que_mide": "Variación del nivel general de precios",
            "uso_pm": "Objetivo central de la política monetaria.",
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
            "uso_pm": "Principal instrumento de política monetaria.",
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
            "uso_pm": "Permite observar la expansión o contracción de liquidez.",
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
            "uso_pm": "Incide en precios transables y expectativas cambiarias.",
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
            "uso_pm": "Canal de transmisión crediticio hacia la demanda agregada.",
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
            "uso_pm": "Mide el nivel de actividad real y la brecha de producto.",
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
            "uso_pm": "Ancla nominal de contratos y decisiones de tasa.",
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
            "que_mide": "Tasas pasivas de depósitos (BADLAR/TAMAR) y activas",
            "uso_pm": "Reflejan la transmisión financiera de la política monetaria.",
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
            "que_mide": "Activos externos del BCRA: Brutas, Netas, Súper Netas y Balance",
            "uso_pm": "Respaldo externo y capacidad de absorción de choques.",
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
            "que_mide": "Rendimiento efectivo de la tasa de referencia descontando inflación",
            "uso_pm": "Determina el sesgo contractivo o expansivo de la política monetaria.",
            "frecuencia": "Mensual",
            "fecha": f_tr_ante or f_tr_post,
            "valor": v_tr_ante if v_tr_ante is not None else v_tr_post,
            "unidad": "% real (Ex-Ante 12m)",
            "secundario": sec_tr,
            "fuente_id": "Cruce BCRA v4 + REM + IPC",
        },
        {
            "id": "licitaciones_tesoro",
            "sec": "sec-11",
            "nombre": "11. Licitaciones y cobertura del Tesoro",
            "que_mide": "Vencimientos totales a licitar vs. liquidez del Tesoro (BCRA + Bancos)",
            "uso_pm": "Evalúa la cobertura de caja previa, el rollover mínimo y el colchón post-pago.",
            "frecuencia": "Por llamado",
            "fecha": f_lic_ult,
            "valor": v_lic_bill,
            "unidad": "bill. $ (a licitar)",
            "secundario": (
                f"Cob. Caja BCRA: {v_cob_bcra:.1f}% ({v_rat_bcra:.2f}x)"
                if (v_cob_bcra is not None and v_rat_bcra is not None)
                else "MECON / BCRA"
            ),
            "fuente_id": "MECON + BCRA (GN + SP Bancos)",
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
        "licitaciones_panel": _sanitizar(licitaciones_panel),
        "fuentes_detalle": _sanitizar(fuentes_detalle),
        "diario": _sanitizar(df_d_out.to_dict(orient="records")) if not df_d_out.empty else [],
        "mensual": _sanitizar(df_m_out.to_dict(orient="records")),
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    log.info("=== RESUMEN DE EJECUCIÓN OPM v7.5 ===")
    for k, info in fuentes_detalle.items():
        log.info(
            f" - {k:<20} | estado={info['estado']:<9} | fecha={str(info['ultima_fecha']):<10} | valor={info['ultimo_valor']} | fuente={info['id']}"
        )


if __name__ == "__main__":
    build_observatorio()
