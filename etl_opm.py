import io
import json
import math
import re
import ssl
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import urllib3
from requests.adapters import HTTPAdapter

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

VERSION_METODOLOGIA = "OPM v3.5 · Regímenes Monetarios, Balance BCRA & Comparativa Internacional"
FECHA_INICIO = "2018-01-01"
URL_JSON_PUBLICADO = "https://juancisco-polmon.github.io/opm-tablero-datos/opm_tablero.json"

OUTPUT_JSON = Path("opm_tablero.json")
OUTPUT_PARQUET = Path("opm_base_maestra.parquet")
OUTPUT_STATA = Path("opm_series_svar.dta")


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


def crear_sesion() -> requests.Session:
    s = requests.Session()
    s.headers.update(
        {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
            "Accept": "application/json, text/plain, text/csv, */*",
            "Accept-Language": "es-AR,es;q=0.9,en;q=0.8",
        }
    )
    adapter = LegacyTLSAdapter(max_retries=2)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


SESSION = crear_sesion()


def _norm_txt(txt: str) -> str:
    txt = unicodedata.normalize("NFKD", str(txt or "")).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", txt.lower()).strip()


# ==============================================================================
# CONECTORES OFICIALES (BCRA, DATOS ARGENTINA, ARGENTINADATOS, FRED)
# ==============================================================================

def cargar_catalogo_bcra() -> tuple[list[dict], str]:
    urls = [
        "https://api.bcra.gob.ar/estadisticas/v3.0/monetarias",
        "https://api.bcra.gob.ar/estadisticas/v2.0/principalesvariables",
    ]
    ultimo_err = "Sin respuesta"
    for url in urls:
        try:
            r = SESSION.get(url, timeout=20, verify=False)
            if r.status_code != 200:
                ultimo_err = f"HTTP {r.status_code} en {url}"
                continue
            payload = r.json()
            results = payload.get("results", payload if isinstance(payload, list) else [])
            if isinstance(results, list) and len(results) > 0:
                return results, f"OK ({len(results)} variables en catálogo BCRA)"
        except Exception as exc:
            ultimo_err = f"{type(exc).__name__}: {exc}"
    return [], ultimo_err


def resolver_id_bcra(catalogo: list[dict], patrones: list[str], ids_fallback: list[int]) -> tuple[list[int], dict | None]:
    encontrados: list[int] = []
    spot_item: dict | None = None
    for pat in patrones:
        rx = re.compile(pat, re.IGNORECASE)
        for item in catalogo:
            desc = _norm_txt(item.get("descripcion") or item.get("description") or "")
            vid = item.get("idVariable") or item.get("id")
            if vid is not None and rx.search(desc):
                vid_int = int(vid)
                if vid_int not in encontrados:
                    encontrados.append(vid_int)
                if spot_item is None:
                    spot_item = item
    for fid in ids_fallback:
        if fid not in encontrados:
            encontrados.append(fid)
    return encontrados, spot_item


def fetch_bcra_variable(var_id: int, desde: str = FECHA_INICIO) -> tuple[pd.Series, str]:
    hasta = datetime.now().strftime("%Y-%m-%d")
    fechas_v3: list[pd.Timestamp] = []
    valores_v3: list[float] = []
    offset = 0
    limit = 1000
    status_info = ""

    for _ in range(10):
        url_v3 = (
            f"https://api.bcra.gob.ar/estadisticas/v3.0/monetarias/{var_id}"
            f"?desde={desde}&hasta={hasta}&limit={limit}&offset={offset}"
        )
        try:
            r = SESSION.get(url_v3, timeout=18, verify=False)
            status_info = f"v3 HTTP {r.status_code}"
            if r.status_code != 200:
                break
            payload = r.json()
            results = payload.get("results", payload if isinstance(payload, list) else [])
            if not results:
                break
            for item in results:
                f_str = item.get("fecha") or item.get("date")
                v_num = item.get("valor") if "valor" in item else item.get("value")
                if f_str is not None and v_num is not None:
                    fechas_v3.append(pd.to_datetime(f_str))
                    valores_v3.append(float(v_num))
            if len(results) < limit:
                break
            offset += limit
        except Exception as exc:
            status_info = f"v3 {type(exc).__name__}"
            break

    if fechas_v3:
        s = pd.Series(valores_v3, index=pd.DatetimeIndex(fechas_v3)).sort_index()
        return s[~s.index.duplicated(keep="last")], "OK BCRA v3.0"

    url_v2 = f"https://api.bcra.gob.ar/estadisticas/v2.0/datosvariable/{var_id}/{desde}/{hasta}"
    try:
        r = SESSION.get(url_v2, timeout=18, verify=False)
        status_info += f" | v2 HTTP {r.status_code}"
        if r.status_code == 200:
            payload = r.json()
            results = payload.get("results", payload if isinstance(payload, list) else [])
            fechas = []
            valores = []
            for item in results:
                f_str = item.get("fecha") or item.get("date")
                v_num = item.get("valor") if "valor" in item else item.get("value")
                if f_str is not None and v_num is not None:
                    fechas.append(pd.to_datetime(f_str))
                    valores.append(float(v_num))
            if fechas:
                s = pd.Series(valores, index=pd.DatetimeIndex(fechas)).sort_index()
                return s[~s.index.duplicated(keep="last")], "OK BCRA v2.0"
    except Exception as exc:
        status_info += f" | v2 {type(exc).__name__}"

    return pd.Series(dtype=float), status_info


def fetch_datos_argentina_id(series_id: str, start_date: str = FECHA_INICIO) -> tuple[pd.Series, str]:
    url = (
        f"https://apis.datos.gob.ar/series/api/series/"
        f"?ids={series_id}&start_date={start_date}&limit=5000&format=json"
    )
    try:
        r = SESSION.get(url, timeout=18, verify=False)
        if r.status_code != 200:
            return pd.Series(dtype=float), f"HTTP {r.status_code}"
        data = r.json().get("data", [])
        if not data:
            return pd.Series(dtype=float), "Respuesta vacía"
        fechas = [pd.to_datetime(row[0]) for row in data if row[1] is not None]
        valores = [float(row[1]) for row in data if row[1] is not None]
        if not fechas:
            return pd.Series(dtype=float), "Todos nulos"
        s = pd.Series(valores, index=pd.DatetimeIndex(fechas)).sort_index()
        return s[~s.index.duplicated(keep="last")], "OK"
    except Exception as exc:
        return pd.Series(dtype=float), f"{type(exc).__name__}"


def fetch_datos_argentina_multi(
    ids_candidatos: list[str],
    query_busqueda: str | None = None,
    periodicidad: str | None = None,
    start_date: str = FECHA_INICIO,
) -> tuple[pd.Series, str | None, str]:
    ultimo_diag = "Sin candidatos"
    for sid in ids_candidatos:
        s, diag = fetch_datos_argentina_id(sid, start_date=start_date)
        if not s.empty:
            return s, sid, f"OK ({sid})"
        ultimo_diag = f"{sid}: {diag}"

    if query_busqueda:
        try:
            url_q = f"https://apis.datos.gob.ar/series/api/search/?q={quote(query_busqueda)}&limit=10"
            rq = SESSION.get(url_q, timeout=18, verify=False)
            if rq.status_code == 200:
                hits = rq.json().get("result", [])
                for hit in hits:
                    field = hit.get("field", {})
                    sid_found = field.get("id") or hit.get("id")
                    freq_found = _norm_txt(field.get("frequency") or "")
                    if periodicidad and freq_found and periodicidad not in freq_found:
                        continue
                    if sid_found:
                        s, diag = fetch_datos_argentina_id(sid_found, start_date=start_date)
                        if not s.empty:
                            return s, sid_found, f"OK búsqueda ({sid_found})"
            else:
                ultimo_diag += f" | search HTTP {rq.status_code}"
        except Exception as exc:
            ultimo_diag += f" | search {type(exc).__name__}"

    return pd.Series(dtype=float), None, ultimo_diag


def fetch_fred_series(series_id: str, start_date: str = FECHA_INICIO) -> tuple[pd.Series, str]:
    """Descarga series internacionales de FRED (St. Louis Fed) sin requerir API key."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start_date}"
    try:
        r = SESSION.get(url, timeout=18, verify=False)
        if r.status_code != 200:
            return pd.Series(dtype=float), f"FRED HTTP {r.status_code}"
        df_f = pd.read_csv(io.StringIO(r.text))
        if df_f.shape[1] < 2 or df_f.empty:
            return pd.Series(dtype=float), "CSV FRED vacío"
        col_fecha = df_f.columns[0]
        col_val = df_f.columns[1]
        fechas = pd.to_datetime(df_f[col_fecha], errors="coerce")
        valores = pd.to_numeric(df_f[col_val], errors="coerce")
        mask = fechas.notna() & valores.notna()
        if int(mask.sum()) == 0:
            return pd.Series(dtype=float), "Sin valores numéricos en FRED"
        s = pd.Series(valores[mask].values, index=pd.DatetimeIndex(fechas[mask])).sort_index()
        s = s[~s.index.duplicated(keep="last")]
        return s.resample("MS").last(), f"OK vía FRED ({series_id})"
    except Exception as exc:
        return pd.Series(dtype=float), f"FRED {type(exc).__name__}"


def fetch_argentinadatos_dolar(casa: str) -> pd.Series:
    url = f"https://api.argentinadatos.com/v1/cotizaciones/dolares/{casa}"
    try:
        r = SESSION.get(url, timeout=18, verify=False)
        if r.status_code != 200:
            return pd.Series(dtype=float)
        rows = r.json()
        if not isinstance(rows, list):
            return pd.Series(dtype=float)
        fechas = []
        valores = []
        for item in rows:
            f_str = item.get("fecha")
            venta = item.get("venta")
            compra = item.get("compra")
            val = venta if venta is not None else compra
            if f_str and val is not None and f_str >= FECHA_INICIO:
                fechas.append(pd.to_datetime(f_str))
                valores.append(float(val))
        if not fechas:
            return pd.Series(dtype=float)
        s = pd.Series(valores, index=pd.DatetimeIndex(fechas)).sort_index()
        return s[~s.index.duplicated(keep="last")]
    except Exception:
        return pd.Series(dtype=float)


def fetch_argentinadatos_endpoint(path: str, val_keys: list[str]) -> pd.Series:
    url = f"https://api.argentinadatos.com/v1/{path}"
    try:
        r = SESSION.get(url, timeout=18, verify=False)
        if r.status_code != 200:
            return pd.Series(dtype=float)
        rows = r.json()
        if not isinstance(rows, list):
            return pd.Series(dtype=float)
        fechas = []
        valores = []
        for item in rows:
            f_str = item.get("fecha")
            val = None
            for vk in val_keys:
                if item.get(vk) is not None:
                    val = item.get(vk)
                    break
            if f_str and val is not None and f_str >= FECHA_INICIO:
                fechas.append(pd.to_datetime(f_str))
                valores.append(float(val))
        if not fechas:
            return pd.Series(dtype=float)
        s = pd.Series(valores, index=pd.DatetimeIndex(fechas)).sort_index()
        return s[~s.index.duplicated(keep="last")]
    except Exception:
        return pd.Series(dtype=float)


def a_mensual_fin(s: pd.Series) -> pd.Series:
    return pd.Series(dtype=float) if s.empty else s.resample("MS").last()


def a_mensual_prom(s: pd.Series) -> pd.Series:
    return pd.Series(dtype=float) if s.empty else s.resample("MS").mean()


def a_mensual_suma(s: pd.Series) -> pd.Series:
    return pd.Series(dtype=float) if s.empty else s.resample("MS").sum(min_count=1)


def _get_serie_num(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=float)


# ==============================================================================
# CONCILIACIÓN DE BASE MONETARIA Y ESTADO CONTABLE DE RESERVAS
# ==============================================================================

def conciliar_base_monetaria(df: pd.DataFrame) -> pd.DataFrame:
    bm_fin = _get_serie_num(df, "base_monetaria_fin")
    df["variacion_bm_mes"] = bm_fin.diff()

    ext = _get_serie_num(df, "factor_bm_externo_mes")
    adel = _get_serie_num(df, "factor_bm_adelantos_tesoro_mes")
    util = _get_serie_num(df, "factor_bm_utilidades_tesoro_mes")
    sist = _get_serie_num(df, "factor_bm_bcra_mes")

    tiene_4 = (
        df["variacion_bm_mes"].notna()
        & ext.notna()
        & adel.notna()
        & util.notna()
        & sist.notna()
    )
    suma_4 = ext + adel + util + sist
    df["factor_bm_otros_mes"] = np.where(tiene_4, df["variacion_bm_mes"] - suma_4, np.nan)
    df["verificacion_suma_bm_mes"] = np.where(tiene_4, suma_4 + df["factor_bm_otros_mes"], np.nan)
    df["error_cierre_bm_mes"] = np.where(
        tiene_4, df["variacion_bm_mes"] - df["verificacion_suma_bm_mes"], np.nan
    )
    return df


def calcular_estado_contable_reservas(df: pd.DataFrame, alertas: list[str]) -> pd.DataFrame:
    ruta_bal = Path("balance_bcra_pasivos_usd.csv")
    if ruta_bal.exists():
        try:
            df_b = pd.read_csv(ruta_bal)
            if "fecha" in df_b.columns and not df_b.empty:
                df_b["fecha"] = pd.to_datetime(df_b["fecha"]).dt.to_period("M").dt.to_timestamp()
                df_b = df_b.sort_values("fecha").groupby("fecha", as_index=True).last()
                for col_b in [
                    "encajes_usd_bcra_fin",
                    "swap_china_usd_fin",
                    "depositos_tesoro_usd_fin",
                    "otros_pasivos_usd_cp_fin",
                    "obligaciones_fmi_oos_12m_fin",
                    "bopreal_servicios_12m_fin",
                ]:
                    if col_b in df_b.columns:
                        s_b = pd.to_numeric(df_b[col_b], errors="coerce").reindex(df.index)
                        df[col_b] = _get_serie_num(df, col_b).combine_first(s_b)
        except Exception as exc:
            alertas.append(f"ADVERTENCIA lectura {ruta_bal}: {exc}")

    brutas = _get_serie_num(df, "reservas_brutas_fin")
    encajes = _get_serie_num(df, "encajes_usd_bcra_fin")
    swap = _get_serie_num(df, "swap_china_usd_fin")
    dep_tes_usd = _get_serie_num(df, "depositos_tesoro_usd_fin")
    otros_cp = _get_serie_num(df, "otros_pasivos_usd_cp_fin")
    fmi_12m = _get_serie_num(df, "obligaciones_fmi_oos_12m_fin")
    bopreal_12m = _get_serie_num(df, "bopreal_servicios_12m_fin")

    df["reservas_netas_sin_encajes_fin"] = np.where(
        brutas.notna() & encajes.notna(),
        brutas - encajes.abs(),
        np.nan,
    )

    tiene_pasivos_bal = brutas.notna() & encajes.notna() & swap.notna()
    pasivos_bal = (
        encajes.abs().fillna(0.0)
        + swap.abs().fillna(0.0)
        + dep_tes_usd.abs().fillna(0.0)
        + otros_cp.abs().fillna(0.0)
    )
    df["pasivos_cp_balance_usd_fin"] = np.where(tiene_pasivos_bal, pasivos_bal, np.nan)
    df["reservas_netas_contables_fin"] = np.where(tiene_pasivos_bal, brutas - pasivos_bal, np.nan)

    oblig_12m = fmi_12m.abs().fillna(0.0) + bopreal_12m.abs().fillna(0.0)
    df["obligaciones_usd_12m_fin"] = np.where(tiene_pasivos_bal, oblig_12m, np.nan)
    df["reservas_netas_fmi_fin"] = np.where(tiene_pasivos_bal, brutas - pasivos_bal - oblig_12m, np.nan)

    df["comp_neg_encajes_usd"] = np.where(encajes.notna(), -encajes.abs(), np.nan)
    df["comp_neg_swap_usd"] = np.where(swap.notna(), -swap.abs(), np.nan)
    df["comp_neg_otros_pasivos_usd"] = np.where(
        tiene_pasivos_bal,
        -(dep_tes_usd.abs().fillna(0.0) + otros_cp.abs().fillna(0.0) + oblig_12m),
        np.nan,
    )

    if int(tiene_pasivos_bal.sum()) == 0:
        alertas.append(
            "NOTA CONTABLE RESERVAS: Para habilitar la serie completa de Reservas Netas (criterio FMI) descontando Swap PBOC y vencimientos a 12m, "
            "cargá las filas mensuales del Balance Semanal del BCRA en 'balance_bcra_pasivos_usd.csv'."
        )

    return df


# ==============================================================================
# REGÍMENES MONETARIOS E HITOS INSTITUCIONALES
# ==============================================================================

def obtener_regimenes_monetarios() -> list[dict]:
    return [
        {
            "codigo": "R1",
            "titulo": "1. Metas de Inflación y Crisis Cambiaria (Transición LEBAC)",
            "inicio": "2018-01",
            "fin": "2018-09",
            "color": "rgba(158, 42, 43, 0.08)",
            "borde": "rgba(158, 42, 43, 0.45)",
            "instrumento_principal": "LEBAC a corto plazo y tasa de política monetaria (corredor de pases)",
            "tasa_referencia": "Tasa de Política Monetaria / LEBAC (escalada de 27,25% a 60% TNA)",
            "encajes": "Subas escalonadas de efectivo mínimo en pesos integrables en efectivo y BOTES 2020",
            "regimen_cambiario": "Flotación con intervenciones discrecionales en el MULC",
            "mecanismo_esterilizacion": "Colocación directa de LEBAC a bancos y público no bancario",
            "fuente_oficial": "BCRA · Comunicaciones 'A' y Política Monetaria 2018",
            "hitos_puntuales": [
                {"fecha": "2018-04-25", "evento": "Inicio de corrida cambiaria y ventas de reservas en MULC", "norma": "Informe Monetario BCRA"},
                {"fecha": "2018-08-13", "evento": "Anuncio de programa de cancelación y desarme progresivo de LEBAC", "norma": "Com. P 50826"},
            ],
        },
        {
            "codigo": "R2",
            "titulo": "2. Agregados Monetarios (Base Monetaria Cero) y Zonas de No Intervención",
            "inicio": "2018-10",
            "fin": "2019-12",
            "color": "rgba(61, 90, 128, 0.08)",
            "borde": "rgba(61, 90, 128, 0.45)",
            "instrumento_principal": "LELIQ a 7 días exclusivas para entidades financieras",
            "tasa_referencia": "Tasa de LELIQ determinada por subasta diaria (pico > 85% TNA)",
            "encajes": "Encajes elevados integrables parcialmente con LELIQ",
            "regimen_cambiario": "Bandas cambiarias (ZNI) hasta abr-2019; luego control de cambios (cepo) desde sep-2019",
            "mecanismo_esterilizacion": "Esterilización endógena vía LELIQ y restricción cuantitativa de Base Monetaria",
            "fuente_oficial": "BCRA · Programa Monetario oct-2018 / Com. A 6770",
            "hitos_puntuales": [
                {"fecha": "2018-10-01", "evento": "Lanzamiento de metas de Base Monetaria y Zonas de No Intervención", "norma": "Com. A 6573"},
                {"fecha": "2019-09-01", "evento": "Restablecimiento de controles cambiarios y límite de compra USD 10.000", "norma": "DNU 609/2019 y Com. A 6770"},
            ],
        },
        {
            "codigo": "R3",
            "titulo": "3. Dominancia Fiscal COVID-19 y Expansión de Pasivos Remunerados",
            "inicio": "2020-01",
            "fin": "2023-11",
            "color": "rgba(184, 98, 27, 0.08)",
            "borde": "rgba(184, 98, 27, 0.45)",
            "instrumento_principal": "LELIQ a 28 días, Pases Pasivos a 1 día y NOTALIQ",
            "tasa_referencia": "Tasa de Política Monetaria fijada por Directorio (hasta 133% TNA en oct-2023)",
            "encajes": "Franquicias de encaje vinculadas a líneas de crédito productivo y tenencia de títulos públicos",
            "regimen_cambiario": "Crawling peg administrado con restricciones cambiarias y brecha > 100%",
            "mecanismo_esterilizacion": "Asistencia al Tesoro (Adelantos y Utilidades) parcialmente esterilizada con LELIQ/Pases",
            "fuente_oficial": "BCRA · Informes Monetarios Mensuales 2020–2023",
            "hitos_puntuales": [
                {"fecha": "2020-03-20", "evento": "Expansión monetaria extraordinaria por emergencia sanitaria COVID-19", "norma": "Balances BCRA 2020"},
                {"fecha": "2022-07-28", "evento": "Aceleración de tasas de LELIQ y compra de títulos del Tesoro en mercado secundario", "norma": "Com. A 7556"},
            ],
        },
        {
            "codigo": "R4",
            "titulo": "4. Saneamiento de Hoja de Balance, Migración Pases → LEFI y Emisión Cero",
            "inicio": "2023-12",
            "fin": "2025-04",
            "color": "rgba(27, 67, 50, 0.08)",
            "borde": "rgba(27, 67, 50, 0.45)",
            "instrumento_principal": "Pases Pasivos a 1 día (hasta jul-2024) y Letras Fiscales de Liquidez (LEFI)",
            "tasa_referencia": "Tasa de Pases / LEFI en sendero descendente (100% → 29% TNA)",
            "encajes": "Normalización progresiva de encajes bancarios",
            "regimen_cambiario": "Sinceramiento inicial ($800) y crawling peg fijo del 2% mensual (luego 1% en feb-2025)",
            "mecanismo_esterilizacion": "Superávit fiscal financiero, cierre de asistencia monetaria al Tesoro y traspaso de deuda remunerada del BCRA al Tesoro",
            "fuente_oficial": "BCRA · Objetivos y Planes 2024 / Com. A 8060",
            "hitos_puntuales": [
                {"fecha": "2023-12-13", "evento": "Salto discreto del tipo de cambio oficial y reemplazo de LELIQ por Pases a 1 día", "norma": "Com. A 7918"},
                {"fecha": "2024-07-22", "evento": "Extinción de Pases Pasivos del BCRA y entrada en vigencia de las LEFI emitidas por el Tesoro", "norma": "Com. A 8060 / Res. Conj. MECON"},
            ],
        },
        {
            "codigo": "R5",
            "titulo": "5. Flotación entre Bandas Cambiarias, Extinción de LEFI y Control de Liquidez",
            "inicio": "2025-04",
            "fin": None,
            "color": "rgba(29, 78, 137, 0.09)",
            "borde": "rgba(29, 78, 137, 0.50)",
            "instrumento_principal": "Operaciones de mercado abierto, encajes remunerados/no remunerados y tasa endógena",
            "tasa_referencia": "Tasa endógena de mercado (TAMAR / caución / licitaciones del Tesoro)",
            "encajes": "Readecuación de efectivos mínimos tras el desarme de LEFI en julio de 2025",
            "regimen_cambiario": "Flotación administrada dentro de bandas cambiarias móviles y flexibilización cambiaria",
            "mecanismo_esterilizacion": "Superávit fiscal, rollover de deuda del Tesoro y depósitos del Gobierno Nacional en el BCRA",
            "fuente_oficial": "BCRA · Fase 3 del Programa Económico (abr-2025 en adelante)",
            "hitos_puntuales": [
                {"fecha": "2025-04-14", "evento": "Salida parcial del cepo cambiario e inicio de esquema de bandas divergentes", "norma": "Com. A 8226"},
                {"fecha": "2025-07-10", "evento": "Liquidación definitiva de las LEFI: pasivos remunerados del BCRA en $0", "norma": "Com. A 8270"},
            ],
        },
    ]


# ==============================================================================
# CONSTRUCCIÓN DEL DATASET MAESTRO
# ==============================================================================

def _sanitizar_json(obj):
    if isinstance(obj, dict):
        return {k: _sanitizar_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitizar_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        if math.isnan(float(obj)) or math.isinf(float(obj)):
            return None
        return round(float(obj), 4)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def _cargar_respaldo_anterior() -> pd.DataFrame:
    fuentes_json = []
    if OUTPUT_JSON.exists():
        try:
            fuentes_json.append(json.loads(OUTPUT_JSON.read_text(encoding="utf-8")))
        except Exception:
            pass
    try:
        r = SESSION.get(URL_JSON_PUBLICADO, timeout=12, verify=False)
        if r.status_code == 200:
            fuentes_json.append(r.json())
    except Exception:
        pass

    dfs = []
    for payload in fuentes_json:
        rows = payload.get("data", [])
        if rows:
            d = pd.DataFrame(rows)
            if "fecha" in d.columns:
                d["fecha"] = pd.to_datetime(d["fecha"])
                dfs.append(d.set_index("fecha"))

    if not dfs:
        return pd.DataFrame()
    res = dfs[0]
    for extra in dfs[1:]:
        res = res.combine_first(extra)
    return res


def build_observatorio_dataset():
    alertas: list[str] = []
    fuentes_detalle: dict[str, dict] = {}
    df_prev = _cargar_respaldo_anterior()

    hoy = datetime.now().strftime("%Y-%m-%d")
    idx_mensual = pd.date_range(FECHA_INICIO, hoy, freq="MS")
    df = pd.DataFrame(index=idx_mensual)
    df.index.name = "fecha"

    catalogo_bcra, diag_cat = cargar_catalogo_bcra()
    if not catalogo_bcra:
        alertas.append(f"DIAGNÓSTICO API BCRA: {diag_cat}. Se activan respaldos vía Datos Argentina y ArgentinaDatos.")

    bcra_specs = [
        {
            "clave": "reservas_brutas",
            "col": "reservas_brutas_fin",
            "patrones": [r"reservas internacionales.*bcra"],
            "bcra_ids": [1],
            "dg_ids": ["174.1_RRII_ART_D_0_0_24"],
            "query": "reservas internacionales bcra",
            "agg": "fin",
            "nombre": "Reservas Internacionales Brutas",
            "unidad": "Millones de USD",
        },
        {
            "clave": "encajes_usd_bcra",
            "col": "encajes_usd_bcra_fin",
            "patrones": [r"cuentas corrientes.*moneda extranjera", r"encajes.*moneda extranjera"],
            "bcra_ids": [18, 108],
            "dg_ids": [],
            "query": "cuentas corrientes en moneda extranjera bcra",
            "agg": "fin",
            "nombre": "Cuentas Corrientes / Encajes en USD en BCRA",
            "unidad": "Millones de USD",
        },
        {
            "clave": "compras_divisas_bcra",
            "col": "compras_divisas_bcra_mes",
            "patrones": [r"compra neta de divisas.*millones.*dolares", r"intervencion.*mercado.*cambios.*dolares"],
            "bcra_ids": [27],
            "dg_ids": [],
            "query": "compra neta divisas bcra dolares",
            "agg": "suma",
            "nombre": "Compras Netas de Divisas BCRA en MULC",
            "unidad": "Millones de USD",
        },
        {
            "clave": "tc_mayorista",
            "col": "tc_mayorista_prom",
            "patrones": [r"tipo de cambio mayorista", r"comunicacion.*3500"],
            "bcra_ids": [5],
            "dg_ids": ["168.1_T_CAMBIOR_D_0_0_26"],
            "query": "tipo de cambio referencia comunicacion 3500",
            "agg": "prom",
            "nombre": "Tipo de Cambio Mayorista Com. A 3500",
            "unidad": "$ / USD",
        },
        {
            "clave": "tasa_badlar",
            "col": "tasa_badlar_prom",
            "patrones": [r"badlar.*bancos privados.*% n\.a"],
            "bcra_ids": [7],
            "dg_ids": ["89.2_TS_INTELAR_0_D_20"],
            "query": "badlar bancos privados",
            "agg": "prom",
            "nombre": "Tasa BADLAR Bancos Privados",
            "unidad": "% TNA",
        },
        {
            "clave": "tasa_tamar",
            "col": "tasa_tamar_prom",
            "patrones": [r"tamar.*bancos privados.*% n\.a", r"tamar.*bancos privados"],
            "bcra_ids": [44, 43, 45],
            "dg_ids": [],
            "query": "tamar bancos privados",
            "agg": "prom",
            "nombre": "Tasa TAMAR Bancos Privados",
            "unidad": "% TNA",
        },
        {
            "clave": "base_monetaria",
            "col": "base_monetaria_fin",
            "patrones": [r"^base monetaria.*total", r"base monetaria.*millones"],
            "bcra_ids": [15],
            "dg_ids": ["172.3_BASE_MONET_0_D_16"],
            "query": "base monetaria total bcra",
            "agg": "fin",
            "nombre": "Base Monetaria Total",
            "unidad": "Millones de $",
        },
        {
            "clave": "m2_privado",
            "col": "m2_privado",
            "patrones": [r"m2 privado.*pesos", r"^m2 privado"],
            "bcra_ids": [28],
            "dg_ids": ["172.3_M2_PRIVADO_0_D_14"],
            "query": "m2 privado pesos",
            "agg": "prom",
            "nombre": "M2 Privado Transaccional",
            "unidad": "Millones de $",
        },
        {
            "clave": "m3_privado",
            "col": "m3_privado",
            "patrones": [r"m3 privado.*pesos", r"^m3 privado"],
            "bcra_ids": [29],
            "dg_ids": ["172.3_M3_PRIVADO_0_D_14"],
            "query": "m3 privado pesos",
            "agg": "prom",
            "nombre": "M3 Privado Amplio",
            "unidad": "Millones de $",
        },
        {
            "clave": "depositos_privados_pesos",
            "col": "depositos_privados_pesos",
            "patrones": [r"depositos.*sector privado.*pesos"],
            "bcra_ids": [21],
            "dg_ids": ["172.3_DEPOSITOS_S_0_D_27"],
            "query": "depositos sector privado en pesos",
            "agg": "fin",
            "nombre": "Depósitos del Sector Privado en Pesos",
            "unidad": "Millones de $",
        },
        {
            "clave": "dep_cc_privado",
            "col": "_dep_cc_privado",
            "patrones": [r"cuentas corrientes.*sector privado.*pesos"],
            "bcra_ids": [22],
            "dg_ids": [],
            "query": "cuentas corrientes sector privado en pesos",
            "agg": "fin",
            "nombre": "Cuentas Corrientes Privado Pesos",
            "unidad": "Millones de $",
        },
        {
            "clave": "dep_ca_privado",
            "col": "_dep_ca_privado",
            "patrones": [r"cajas de ahorro.*sector privado.*pesos"],
            "bcra_ids": [23],
            "dg_ids": [],
            "query": "cajas de ahorro sector privado en pesos",
            "agg": "fin",
            "nombre": "Cajas de Ahorro Privado Pesos",
            "unidad": "Millones de $",
        },
        {
            "clave": "dep_pf_privado",
            "col": "_dep_pf_privado",
            "patrones": [r"plazo fijo.*sector privado.*pesos"],
            "bcra_ids": [25, 20],
            "dg_ids": [],
            "query": "plazo fijo sector privado en pesos",
            "agg": "fin",
            "nombre": "Depósitos a Plazo Fijo Privado Pesos",
            "unidad": "Millones de $",
        },
        {
            "clave": "prestamos_privado_pesos",
            "col": "prestamos_privado_pesos",
            "patrones": [r"prestamos.*sector privado.*pesos"],
            "bcra_ids": [24],
            "dg_ids": ["172.3_PRESTAMOS_S_0_D_27"],
            "query": "prestamos al sector privado en pesos",
            "agg": "fin",
            "nombre": "Préstamos al Sector Privado en Pesos",
            "unidad": "Millones de $",
        },
        {
            "clave": "depositos_gob_nac_bcra",
            "col": "depositos_gob_nac_bcra_fin",
            "patrones": [r"depositos del gobierno nacional.*bcra"],
            "bcra_ids": [19],
            "dg_ids": [],
            "query": "depositos gobierno nacional bcra",
            "agg": "fin",
            "nombre": "Depósitos Gobierno Nacional en BCRA",
            "unidad": "Millones de $",
        },
        {
            "clave": "factor_bm_externo",
            "col": "factor_bm_externo_mes",
            "patrones": [r"compra neta de divisas.*sector privado", r"sector externo.*base monetaria"],
            "bcra_ids": [47],
            "dg_ids": [],
            "query": "compra neta de divisas base monetaria",
            "agg": "suma",
            "nombre": "Factor BM · Sector Externo",
            "unidad": "Millones de $",
        },
        {
            "clave": "factor_bm_adelantos_tesoro",
            "col": "factor_bm_adelantos_tesoro_mes",
            "patrones": [r"adelantos transitorios.*base monetaria", r"adelantos transitorios.*tesoro"],
            "bcra_ids": [48],
            "dg_ids": [],
            "query": None,
            "agg": "suma",
            "nombre": "Factor BM · Adelantos Transitorios al Tesoro",
            "unidad": "Millones de $",
        },
        {
            "clave": "factor_bm_utilidades_tesoro",
            "col": "factor_bm_utilidades_tesoro_mes",
            "patrones": [r"transferencia de utilidades.*base monetaria", r"utilidades.*tesoro"],
            "bcra_ids": [49],
            "dg_ids": [],
            "query": None,
            "agg": "suma",
            "nombre": "Factor BM · Transferencia Utilidades al Tesoro",
            "unidad": "Millones de $",
        },
        {
            "clave": "factor_bm_bcra",
            "col": "factor_bm_bcra_mes",
            "patrones": [r"pases.*leliq.*base monetaria", r"operaciones.*sistema financiero.*base monetaria"],
            "bcra_ids": [50],
            "dg_ids": [],
            "query": None,
            "agg": "suma",
            "nombre": "Factor BM · Operaciones Sistema Financiero",
            "unidad": "Millones de $",
        },
    ]

    ultimas_fechas_diarias: dict[str, str] = {}

    for spec in bcra_specs:
        clave = spec["clave"]
        col_name = spec["col"]
        agg = spec["agg"]
        s_raw = pd.Series(dtype=float)
        id_usado = ""
        nota_diag = ""

        ids_candidatos, spot_item = resolver_id_bcra(catalogo_bcra, spec["patrones"], spec["bcra_ids"])

        for bid in ids_candidatos:
            s_try, diag_b = fetch_bcra_variable(bid)
            if not s_try.empty:
                s_raw = s_try
                id_usado = f"BCRA id={bid}"
                nota_diag = f"Activo vía BCRA API (id={bid})"
                break
            nota_diag = f"BCRA id={bid}: {diag_b}"

        if s_raw.empty and spot_item and spot_item.get("fecha") and spot_item.get("valor") is not None:
            s_raw = pd.Series([float(spot_item["valor"])], index=pd.DatetimeIndex([pd.to_datetime(spot_item["fecha"])]))
            id_usado = f"BCRA spot id={spot_item.get('idVariable')}"
            nota_diag = "Dato puntual rescatado de catálogo BCRA"

        if s_raw.empty and (spec["dg_ids"] or spec["query"]):
            s_dg, sid_ok, diag_dg = fetch_datos_argentina_multi(spec["dg_ids"], query_busqueda=spec["query"])
            if not s_dg.empty:
                s_raw = s_dg
                id_usado = sid_ok or "Datos Argentina"
                nota_diag = f"Activo vía Datos Argentina ({sid_ok})"
            else:
                nota_diag += f" | DatosGob: {diag_dg}"

        if not s_raw.empty:
            ultimas_fechas_diarias[clave] = s_raw.index.max().strftime("%Y-%m-%d")
            s_m = (
                a_mensual_fin(s_raw)
                if agg == "fin"
                else a_mensual_prom(s_raw)
                if agg == "prom"
                else a_mensual_suma(s_raw)
            )
            df[col_name] = s_m.reindex(df.index)
            if not col_name.startswith("_"):
                fuentes_detalle[clave] = {
                    "nombre_completo": spec["nombre"],
                    "organismo": "BCRA",
                    "id": id_usado,
                    "unidad": spec["unidad"],
                    "primera_obs": s_m.dropna().index.min().strftime("%Y-%m-%d"),
                    "ultima_obs": s_m.dropna().index.max().strftime("%Y-%m-%d"),
                    "n_obs": int(s_m.dropna().shape[0]),
                    "ultima_fecha_diaria": ultimas_fechas_diarias[clave],
                    "ultimo_valor": float(s_m.dropna().iloc[-1]),
                    "estado": "ok",
                    "nota": nota_diag,
                }
        else:
            df[col_name] = np.nan
            if not col_name.startswith("_"):
                fuentes_detalle[clave] = {
                    "nombre_completo": spec["nombre"],
                    "organismo": "BCRA",
                    "id": f"BCRA id={ids_candidatos[0]}",
                    "unidad": spec["unidad"],
                    "primera_obs": None,
                    "ultima_obs": None,
                    "n_obs": 0,
                    "ultima_fecha_diaria": None,
                    "ultimo_valor": None,
                    "estado": "pendiente",
                    "nota": nota_diag,
                }

    # Respaldo ArgentinaDatos para TC Mayorista y Tasas 30d
    if _get_serie_num(df, "tc_mayorista_prom").dropna().shape[0] < 12:
        s_may_ad = a_mensual_prom(fetch_argentinadatos_dolar("mayorista")).reindex(df.index)
        if not s_may_ad.dropna().empty:
            df["tc_mayorista_prom"] = _get_serie_num(df, "tc_mayorista_prom").combine_first(s_may_ad)
            fuentes_detalle["tc_mayorista"].update(
                {
                    "id": "ArgentinaDatos mayorista",
                    "primera_obs": df["tc_mayorista_prom"].dropna().index.min().strftime("%Y-%m-%d"),
                    "ultima_obs": df["tc_mayorista_prom"].dropna().index.max().strftime("%Y-%m-%d"),
                    "n_obs": int(df["tc_mayorista_prom"].dropna().shape[0]),
                    "ultimo_valor": float(df["tc_mayorista_prom"].dropna().iloc[-1]),
                    "estado": "ok",
                    "nota": "Activo vía respaldo ArgentinaDatos.",
                }
            )

    if _get_serie_num(df, "tasa_badlar_prom").dropna().shape[0] < 12:
        s_tasa_ad = a_mensual_prom(fetch_argentinadatos_endpoint("finanzas/tasas/depositos30Dias", ["valor"])).reindex(df.index)
        if not s_tasa_ad.dropna().empty:
            df["tasa_badlar_prom"] = _get_serie_num(df, "tasa_badlar_prom").combine_first(s_tasa_ad)
            fuentes_detalle["tasa_badlar"].update(
                {
                    "id": "ArgentinaDatos depositos30Dias",
                    "primera_obs": df["tasa_badlar_prom"].dropna().index.min().strftime("%Y-%m-%d"),
                    "ultima_obs": df["tasa_badlar_prom"].dropna().index.max().strftime("%Y-%m-%d"),
                    "n_obs": int(df["tasa_badlar_prom"].dropna().shape[0]),
                    "ultimo_valor": float(df["tasa_badlar_prom"].dropna().iloc[-1]),
                    "estado": "ok",
                    "nota": "Activo vía respaldo ArgentinaDatos.",
                }
            )

    # 2. Pasivos Remunerados Consolidados (LEBAC + LELIQ + Pases + LEFI)
    ids_pasivos, _ = resolver_id_bcra(catalogo_bcra, [r"leliq", r"pases pasivos", r"lefi", r"lebac"], [30, 31, 41, 42])
    stocks_pasivos = []
    for pid in ids_pasivos[:6]:
        s_p, _ = fetch_bcra_variable(pid)
        if not s_p.empty:
            stocks_pasivos.append(a_mensual_fin(s_p).reindex(df.index))
    if stocks_pasivos:
        df["stock_reg_monetaria_fin"] = pd.concat(stocks_pasivos, axis=1).sum(axis=1, min_count=1)
        df.loc[df.index >= "2025-07-01", "stock_reg_monetaria_fin"] = df.loc[
            df.index >= "2025-07-01", "stock_reg_monetaria_fin"
        ].fillna(0.0)
    else:
        df["stock_reg_monetaria_fin"] = np.nan

    # 3. Series INDEC, REM, ITCRM, MECON y PIB desde Datos Argentina
    datos_gob_specs = [
        ("ipc_general", ["148.3_INIVELNAL_DICI_M_26"], "ipc nivel general nacional diciembre 2016", "mensual", "IPC Nacional Nivel General", "INDEC", "Índice Dic-2016=100"),
        ("ipc_nucleo", ["148.3_INUCLEONAL_DICI_M_19"], "ipc nucleo nacional diciembre 2016", "mensual", "IPC Nacional Núcleo", "INDEC", "Índice Dic-2016=100"),
        ("ipc_regulados", ["148.3_IREGULANAL_DICI_M_22"], "ipc regulados nacional diciembre 2016", "mensual", "IPC Nacional Regulados", "INDEC", "Índice Dic-2016=100"),
        ("rem_inflacion_12m_prom", ["430.1_MEDIANA_IP_12_M_0_0_27_97"], "rem mediana inflacion proximos 12 meses", "mensual", "Expectativa REM 12 Meses", "BCRA", "% i.a."),
        ("rem_inflacion_1m_prom", ["430.1_MEDIANA_IP_1_M_0_0_26_92"], "rem mediana inflacion mensual", "mensual", "Expectativa REM Próximo Mes", "BCRA", "% m/m"),
        ("emae", ["143.3_NO_PR_2004_A_21"], "emae nivel general", "mensual", "EMAE Nivel General", "INDEC", "Índice 2004=100"),
        ("salario_total", ["149.1_SOR_2016_0_14"], "indice salarios total registrado no registrado", "mensual", "Índice de Salarios Total", "INDEC", "Índice Oct-2016=100"),
        ("itcrm", ["116.4_ITCRM_2015_D_31"], "tipo de cambio real multilateral itcrm", None, "ITCRM", "BCRA", "Índice 17-dic-2015=100"),
        ("resultado_primario_spn", ["452.3_RESULTADO_RIO_0_M_18"], "resultado primario sector publico nacional", "mensual", "Resultado Primario SPN", "MECON", "Millones de $"),
        ("resultado_financiero_spn", ["452.3_RESULTADO_ERO_0_M_20"], "resultado financiero sector publico nacional", "mensual", "Resultado Financiero SPN", "MECON", "Millones de $"),
        ("pib_nominal_trimestral", ["9.2_PPC_2004_T_23"], "producto interno bruto precios corrientes", "trimestral", "PIB a Precios Corrientes", "INDEC", "Millones de $"),
    ]

    for clave, sids, q_busq, per, nombre_largo, org, unidad in datos_gob_specs:
        s_dg, sid_ok, diag_dg = fetch_datos_argentina_multi(sids, query_busqueda=q_busq, periodicidad=per)
        if not s_dg.empty:
            s_m = s_dg.resample("MS").last().reindex(df.index)
            df[clave] = s_m
            fuentes_detalle[clave] = {
                "nombre_completo": nombre_largo,
                "organismo": org,
                "id": sid_ok or "Datos Gob",
                "unidad": unidad,
                "primera_obs": s_m.dropna().index.min().strftime("%Y-%m-%d"),
                "ultima_obs": s_m.dropna().index.max().strftime("%Y-%m-%d"),
                "n_obs": int(s_m.dropna().shape[0]),
                "ultima_fecha_diaria": None,
                "ultimo_valor": float(s_m.dropna().iloc[-1]),
                "estado": "ok",
                "nota": diag_dg,
            }
        else:
            df[clave] = np.nan
            fuentes_detalle[clave] = {
                "nombre_completo": nombre_largo,
                "organismo": org,
                "id": sids[0] if sids else "Búsqueda catálogo",
                "unidad": unidad,
                "primera_obs": None,
                "ultima_obs": None,
                "n_obs": 0,
                "ultima_fecha_diaria": None,
                "ultimo_valor": None,
                "estado": "pendiente",
                "nota": diag_dg,
            }

    # 4. Política Monetaria Internacional (FRED: Fed, BCE, Brasil BCB, IPC EE.UU.)
    fred_specs = [
        ("fed_funds_rate", "FEDFUNDS", "Tasa de Política Monetaria EE.UU. (Federal Funds)", "Federal Reserve", "% TNA"),
        ("ecb_deposit_rate", "ECBDFR", "Tasa de Facilidad de Depósito Zona Euro (BCE)", "Banco Central Europeo", "% TNA"),
        ("bcb_selic_proxy", "IRSTCI01BRM156N", "Tasa Interbancaria / Selic Proxy Brasil", "Banco Central do Brasil / FRED", "% TNA"),
        ("_us_cpi", "CPIAUCSL", "IPC EE.UU. (BLS / FRED)", "BLS / FRED", "Índice 1982-84=100"),
    ]
    for clave_f, fid, nombre_f, org_f, unid_f in fred_specs:
        s_fr, diag_fr = fetch_fred_series(fid)
        if not s_fr.empty:
            s_m = s_fr.reindex(df.index)
            df[clave_f] = s_m
            if not clave_f.startswith("_"):
                fuentes_detalle[clave_f] = {
                    "nombre_completo": nombre_f,
                    "organismo": org_f,
                    "id": f"FRED:{fid}",
                    "unidad": unid_f,
                    "primera_obs": s_m.dropna().index.min().strftime("%Y-%m-%d"),
                    "ultima_obs": s_m.dropna().index.max().strftime("%Y-%m-%d"),
                    "n_obs": int(s_m.dropna().shape[0]),
                    "ultima_fecha_diaria": None,
                    "ultimo_valor": float(s_m.dropna().iloc[-1]),
                    "estado": "ok",
                    "nota": diag_fr,
                }
        else:
            df[clave_f] = np.nan
            if not clave_f.startswith("_"):
                fuentes_detalle[clave_f] = {
                    "nombre_completo": nombre_f,
                    "organismo": org_f,
                    "id": f"FRED:{fid}",
                    "unidad": unid_f,
                    "primera_obs": None,
                    "ultima_obs": None,
                    "n_obs": 0,
                    "ultima_fecha_diaria": None,
                    "ultimo_valor": None,
                    "estado": "pendiente",
                    "nota": diag_fr,
                }

    us_cpi = _get_serie_num(df, "_us_cpi")
    df["us_cpi_interanual"] = us_cpi.pct_change(12, fill_method=None) * 100.0
    fed_nom = _get_serie_num(df, "fed_funds_rate")
    df["fed_real_rate_ia"] = np.where(
        fed_nom.notna() & df["us_cpi_interanual"].notna(),
        (((1.0 + fed_nom / 100.0) / (1.0 + df["us_cpi_interanual"] / 100.0)) - 1.0) * 100.0,
        np.nan,
    )

    # 5. Inflación local (% m/m y % i.a.) + respaldo ArgentinaDatos
    for pref, col_idx in [("ipc", "ipc_general"), ("ipc_nucleo", "ipc_nucleo"), ("ipc_regulados", "ipc_regulados")]:
        s_i = _get_serie_num(df, col_idx)
        df[f"{pref}_mensual"] = s_i.pct_change(1, fill_method=None) * 100.0
        df[f"{pref}_interanual"] = s_i.pct_change(12, fill_method=None) * 100.0

    if df["ipc_mensual"].dropna().empty:
        s_inf_m = fetch_argentinadatos_endpoint("finanzas/indices/inflacion", ["valor"]).resample("MS").last().reindex(df.index)
        s_inf_ia = fetch_argentinadatos_endpoint("finanzas/indices/inflacionInteranual", ["valor"]).resample("MS").last().reindex(df.index)
        if not s_inf_m.dropna().empty:
            df["ipc_mensual"] = s_inf_m
            df["ipc_interanual"] = s_inf_ia
            fuentes_detalle["ipc_general"].update(
                {
                    "id": "ArgentinaDatos inflacion",
                    "primera_obs": s_inf_m.dropna().index.min().strftime("%Y-%m-%d"),
                    "ultima_obs": s_inf_m.dropna().index.max().strftime("%Y-%m-%d"),
                    "n_obs": int(s_inf_m.dropna().shape[0]),
                    "ultimo_valor": float(s_inf_m.dropna().iloc[-1]),
                    "estado": "ok",
                    "nota": "Activo vía respaldo ArgentinaDatos.",
                }
            )

    # 6. Brechas Cambiarias CCL y MEP
    s_ccl = a_mensual_prom(fetch_argentinadatos_dolar("contadoconliqui")).reindex(df.index)
    s_mep = a_mensual_prom(fetch_argentinadatos_dolar("bolsa")).reindex(df.index)
    tc_may = _get_serie_num(df, "tc_mayorista_prom")

    df["brecha_ccl"] = np.where(s_ccl.notna() & tc_may.notna() & (tc_may > 0), ((s_ccl / tc_may) - 1.0) * 100.0, np.nan)
    df["brecha_mep"] = np.where(s_mep.notna() & tc_may.notna() & (tc_may > 0), ((s_mep / tc_may) - 1.0) * 100.0, np.nan)

    fuentes_detalle["brecha_cambiaria"] = {
        "nombre_completo": "Brechas Cambiarias CCL y MEP vs. TC Mayorista Com. A 3500",
        "organismo": "BCRA / ArgentinaDatos",
        "id": "CCL & MEP / Com. A 3500",
        "unidad": "%",
        "primera_obs": df["brecha_ccl"].dropna().index.min().strftime("%Y-%m-%d") if not df["brecha_ccl"].dropna().empty else None,
        "ultima_obs": df["brecha_ccl"].dropna().index.max().strftime("%Y-%m-%d") if not df["brecha_ccl"].dropna().empty else None,
        "n_obs": int(df["brecha_ccl"].dropna().shape[0]),
        "ultima_fecha_diaria": ultimas_fechas_diarias.get("tc_mayorista"),
        "ultimo_valor": float(df["brecha_ccl"].dropna().iloc[-1]) if not df["brecha_ccl"].dropna().empty else None,
        "estado": "ok" if not df["brecha_ccl"].dropna().empty else "pendiente",
        "nota": "Calculado sobre promedios mensuales contra TC Mayorista.",
    }

    # 7. CSVs opcionales locales
    for csv_opt in ["rem_bcra_historico.csv", "licitaciones_finanzas_detalle.csv"]:
        p_opt = Path(csv_opt)
        if p_opt.exists():
            try:
                df_o = pd.read_csv(p_opt)
                if "fecha" in df_o.columns:
                    df_o["fecha"] = pd.to_datetime(df_o["fecha"]).dt.to_period("M").dt.to_timestamp()
                    df_o = df_o.sort_values("fecha").groupby("fecha", as_index=True).last()
                    for c in df_o.columns:
                        s_o = pd.to_numeric(df_o[c], errors="coerce").reindex(df.index)
                        df[c] = _get_serie_num(df, c).combine_first(s_o)
            except Exception as exc:
                alertas.append(f"ADVERTENCIA lectura {csv_opt}: {exc}")

    # 8. Resguardo anti-regresión
    if not df_prev.empty:
        for col_p in df_prev.columns:
            if col_p in {"itcrm_metodo", "corte_diario_obs"}:
                continue
            s_prev = pd.to_numeric(df_prev[col_p], errors="coerce").reindex(df.index)
            if col_p in df.columns:
                df[col_p] = _get_serie_num(df, col_p).combine_first(s_prev)
            else:
                df[col_p] = s_prev

    # 9. Conciliación Base Monetaria y Estado Contable de Reservas Netas
    df = conciliar_base_monetaria(df)
    df = calcular_estado_contable_reservas(df, alertas)

    # 10. Agregados reales, Velocidad y Tasas Reales (% TEA)
    ipc_idx = _get_serie_num(df, "ipc_general")
    m2 = _get_serie_num(df, "m2_privado")
    m3 = _get_serie_num(df, "m3_privado")
    sal = _get_serie_num(df, "salario_total")
    emae = _get_serie_num(df, "emae")
    pib_q = _get_serie_num(df, "pib_nominal_trimestral")

    df["m2_priv_real"] = np.where(m2.notna() & ipc_idx.notna(), (m2 / ipc_idx) * 100.0, np.nan)
    df["m3_priv_real"] = np.where(m3.notna() & ipc_idx.notna(), (m3 / ipc_idx) * 100.0, np.nan)
    df["salario_real_total"] = np.where(sal.notna() & ipc_idx.notna(), (sal / ipc_idx) * 100.0, np.nan)
    df["velocidad_circulacion_m2"] = np.where(
        emae.notna() & df["m2_priv_real"].notna() & (df["m2_priv_real"] > 0),
        (emae / df["m2_priv_real"]) * 100.0,
        np.nan,
    )
    df["velocidad_pib_m2"] = np.where(
        pib_q.notna() & m2.notna() & (m2 > 0),
        (pib_q * 4.0) / m2,
        np.nan,
    )

    pi_m = _get_serie_num(df, "ipc_mensual") / 100.0
    rem_1m = _get_serie_num(df, "rem_inflacion_1m_prom") / 100.0
    rem_12m = _get_serie_num(df, "rem_inflacion_12m_prom") / 100.0

    for tasa_key, out_prefix in [("tasa_badlar_prom", "badlar"), ("tasa_tamar_prom", "tamar")]:
        tna = _get_serie_num(df, tasa_key) / 100.0
        i_30d = tna * (30.0 / 365.0)
        r_mensual_tea = (((1.0 + i_30d) / (1.0 + pi_m)) ** (365.0 / 30.0) - 1.0) * 100.0
        df[f"{out_prefix}_real_ma3_tea"] = r_mensual_tea.rolling(3, min_periods=3).mean()

        tea_nom = ((1.0 + i_30d) ** (365.0 / 30.0)) - 1.0
        pi_ia = _get_serie_num(df, "ipc_interanual") / 100.0
        df[f"{out_prefix}_real_interanual"] = (((1.0 + tea_nom) / (1.0 + pi_ia)) - 1.0) * 100.0
        df[f"{out_prefix}_real_exante_12m"] = (((1.0 + tea_nom) / (1.0 + rem_12m)) - 1.0) * 100.0
        df[f"{out_prefix}_real_exante_1m_tea"] = (((1.0 + i_30d) / (1.0 + rem_1m)) ** (365.0 / 30.0) - 1.0) * 100.0

    for f_col in ["resultado_primario_spn", "resultado_financiero_spn"]:
        s_f = _get_serie_num(df, f_col)
        s_12m = s_f.rolling(12, min_periods=12).sum()
        df[f"{f_col}_12m"] = s_12m
        pib_4q = pib_q.ffill(limit=2) * 4.0
        df[f"{f_col.replace('_spn', '_pib_trim_pct')}"] = np.where(
            pib_q.notna() & s_12m.notna() & (pib_q > 0),
            (s_12m / (pib_q * 4.0)) * 100.0,
            np.nan,
        )
        df[f"{f_col.replace('_spn', '_pib_mensual_pct')}"] = np.where(
            pib_4q.notna() & s_12m.notna() & (pib_4q > 0),
            (s_12m / pib_4q) * 100.0,
            np.nan,
        )

    dep_p = _get_serie_num(df, "depositos_privados_pesos")
    prest_p = _get_serie_num(df, "prestamos_privado_pesos")
    cc_p = _get_serie_num(df, "_dep_cc_privado")
    ca_p = _get_serie_num(df, "_dep_ca_privado")
    pf_p = _get_serie_num(df, "_dep_pf_privado")

    vista_p = cc_p + ca_p
    df["share_vista_dep_privados"] = np.where(
        dep_p.notna() & vista_p.notna() & (dep_p > 0),
        (vista_p / dep_p) * 100.0,
        np.nan,
    )
    df["share_plazo_dep_privados"] = np.where(
        dep_p.notna() & pf_p.notna() & (dep_p > 0),
        (pf_p / dep_p) * 100.0,
        np.nan,
    )
    df["prestamos_sobre_depositos_privados"] = np.where(
        dep_p.notna() & prest_p.notna() & (dep_p > 0),
        (prest_p / dep_p) * 100.0,
        np.nan,
    )

    df["itcrm_prom"] = _get_serie_num(df, "itcrm")
    df["itcrm_metodo"] = np.where(df["itcrm_prom"].notna(), "BCRA / Datos Gob (Base 17-dic-2015=100)", None)

    df = df.drop(columns=["_dep_cc_privado", "_dep_ca_privado", "_dep_pf_privado", "_us_cpi"], errors="ignore")

    mes_actual = pd.Timestamp.now().to_period("M").to_timestamp()
    fecha_diaria_max = max(ultimas_fechas_diarias.values()) if ultimas_fechas_diarias else None
    df["corte_diario_obs"] = np.where(df.index == mes_actual, fecha_diaria_max, None)

    df_out = df.reset_index()
    df_out["fecha"] = df_out["fecha"].dt.strftime("%Y-%m-%d")
    records = _sanitizar_json(df_out.to_dict(orient="records"))

    activas = sum(1 for v in fuentes_detalle.values() if v.get("estado") == "ok")
    total_f = len(fuentes_detalle)
    ultimo_mes_completo = (mes_actual - pd.DateOffset(months=1)).strftime("%Y-%m-%d")

    payload = {
        "version_metodologia": VERSION_METODOLOGIA,
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "ultimo_mes_completo": ultimo_mes_completo,
        "cobertura_resumen": {"activas": activas, "total": total_f},
        "alertas_validacion": alertas,
        "regimenes_monetarios": obtener_regimenes_monetarios(),
        "fuentes_detalle": fuentes_detalle,
        "data": records,
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    try:
        df_num = df.drop(columns=["itcrm_metodo", "corte_diario_obs"], errors="ignore")
        df_num.to_parquet(OUTPUT_PARQUET)
        df_stata = df_num.copy()
        df_stata.columns = [c[:32] for c in df_stata.columns]
        df_stata.to_stata(OUTPUT_STATA, write_index=True, version=118)
    except Exception:
        pass

    print(f"\n[OK] Generado {OUTPUT_JSON} ({len(records)} meses, {activas}/{total_f} fuentes activas).")


if __name__ == "__main__":
    build_observatorio_dataset()
