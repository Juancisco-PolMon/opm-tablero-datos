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

VERSION_METODOLOGIA = "OPM v4.0 · Consenso Monetario & Doble Frecuencia (Diaria T-1 / Mensual M-1)"
FECHA_INICIO = "2020-01-01"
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
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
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


# ==============================================================================
# CONECTORES OFICIALES (BCRA v3.0, DATOS ARGENTINA, ARGENTINADATOS, FRED)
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
                ultimo_err = f"HTTP {r.status_code}"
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
            if spot_item is None:
                for item in catalogo:
                    if int(item.get("idVariable") or item.get("id") or -1) == fid:
                        spot_item = item
                        break
    return encontrados, spot_item


def fetch_bcra_variable(var_id: int, spot_item: dict | None = None, desde: str = FECHA_INICIO) -> tuple[pd.Series, str]:
    hasta = datetime.now().strftime("%Y-%m-%d")
    fechas: list[pd.Timestamp] = []
    valores: list[float] = []
    offset = 0
    limit = 1000
    diag = ""

    for _ in range(8):
        url_v3 = (
            f"https://api.bcra.gob.ar/estadisticas/v3.0/monetarias/{var_id}"
            f"?desde={desde}&hasta={hasta}&limit={limit}&offset={offset}"
        )
        try:
            r = SESSION.get(url_v3, timeout=18, verify=False)
            diag = f"v3 HTTP {r.status_code}"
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
                    fechas.append(pd.to_datetime(f_str))
                    valores.append(float(v_num))
            if len(results) < limit:
                break
            offset += limit
        except Exception as exc:
            diag = f"v3 {type(exc).__name__}"
            break

    # Inyectar el último dato spot del catálogo BCRA para garantizar actualización T-1
    if spot_item and int(spot_item.get("idVariable") or spot_item.get("id") or -1) == var_id:
        f_spot = spot_item.get("fecha") or spot_item.get("date")
        v_spot = spot_item.get("valor") if "valor" in spot_item else spot_item.get("value")
        if f_spot and v_spot is not None:
            fechas.append(pd.to_datetime(f_spot))
            valores.append(float(v_spot))

    if fechas:
        s = pd.Series(valores, index=pd.DatetimeIndex(fechas)).sort_index()
        s = s[~s.index.duplicated(keep="last")]
        return s[s.index >= pd.to_datetime(desde)], f"OK BCRA id={var_id} (últ. {s.index.max().strftime('%Y-%m-%d')})"

    return pd.Series(dtype=float), diag


def fetch_datos_argentina_multi(
    ids_candidatos: list[str],
    query_busqueda: str | None = None,
    periodicidad: str | None = None,
    start_date: str = FECHA_INICIO,
) -> tuple[pd.Series, str | None, str]:
    ultimo_diag = "Sin candidatos"
    for sid in ids_candidatos:
        url = f"https://apis.datos.gob.ar/series/api/series/?ids={sid}&start_date={start_date}&limit=5000&format=json"
        try:
            r = SESSION.get(url, timeout=18, verify=False)
            if r.status_code == 200:
                data = r.json().get("data", [])
                fechas = [pd.to_datetime(row[0]) for row in data if row[1] is not None]
                valores = [float(row[1]) for row in data if row[1] is not None]
                if fechas:
                    s = pd.Series(valores, index=pd.DatetimeIndex(fechas)).sort_index()
                    s = s[~s.index.duplicated(keep="last")]
                    return s, sid, f"OK ({sid} · últ. {s.index.max().strftime('%Y-%m-%d')})"
            ultimo_diag = f"{sid}: HTTP {r.status_code}"
        except Exception as exc:
            ultimo_diag = f"{sid}: {type(exc).__name__}"

    if query_busqueda:
        try:
            url_q = f"https://apis.datos.gob.ar/series/api/search/?q={quote(query_busqueda)}&limit=10"
            rq = SESSION.get(url_q, timeout=18, verify=False)
            if rq.status_code == 200:
                for hit in rq.json().get("result", []):
                    field = hit.get("field", {})
                    sid_found = field.get("id") or hit.get("id")
                    freq_found = _norm_txt(field.get("frequency") or "")
                    if periodicidad and freq_found and periodicidad not in freq_found:
                        continue
                    if sid_found:
                        s_alt, sid_ok, diag_alt = fetch_datos_argentina_multi([sid_found], None, None, start_date)
                        if not s_alt.empty:
                            return s_alt, sid_ok, diag_alt
        except Exception as exc:
            ultimo_diag += f" | search {type(exc).__name__}"

    return pd.Series(dtype=float), None, ultimo_diag


def fetch_argentinadatos_dolar(casa: str, desde: str = FECHA_INICIO) -> pd.Series:
    url = f"https://api.argentinadatos.com/v1/cotizaciones/dolares/{casa}"
    try:
        r = SESSION.get(url, timeout=18, verify=False)
        if r.status_code != 200:
            return pd.Series(dtype=float)
        fechas, valores = [], []
        for item in r.json():
            f_str = item.get("fecha")
            val = item.get("venta") if item.get("venta") is not None else item.get("compra")
            if f_str and val is not None and f_str >= desde:
                fechas.append(pd.to_datetime(f_str))
                valores.append(float(val))
        if not fechas:
            return pd.Series(dtype=float)
        s = pd.Series(valores, index=pd.DatetimeIndex(fechas)).sort_index()
        return s[~s.index.duplicated(keep="last")]
    except Exception:
        return pd.Series(dtype=float)


def fetch_argentinadatos_endpoint(path: str, val_keys: list[str], desde: str = FECHA_INICIO) -> pd.Series:
    url = f"https://api.argentinadatos.com/v1/{path}"
    try:
        r = SESSION.get(url, timeout=18, verify=False)
        if r.status_code != 200:
            return pd.Series(dtype=float)
        fechas, valores = [], []
        for item in r.json():
            f_str = item.get("fecha")
            val = next((item.get(vk) for vk in val_keys if item.get(vk) is not None), None)
            if f_str and val is not None and f_str >= desde:
                fechas.append(pd.to_datetime(f_str))
                valores.append(float(val))
        if not fechas:
            return pd.Series(dtype=float)
        s = pd.Series(valores, index=pd.DatetimeIndex(fechas)).sort_index()
        return s[~s.index.duplicated(keep="last")]
    except Exception:
        return pd.Series(dtype=float)


def fetch_fred_series(series_id: str, start_date: str = FECHA_INICIO) -> tuple[pd.Series, str]:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start_date}"
    try:
        r = SESSION.get(url, timeout=18, verify=False)
        if r.status_code != 200:
            return pd.Series(dtype=float), f"FRED HTTP {r.status_code}"
        df_f = pd.read_csv(io.StringIO(r.text))
        if df_f.shape[1] < 2 or df_f.empty:
            return pd.Series(dtype=float), "CSV vacío"
        fechas = pd.to_datetime(df_f.iloc[:, 0], errors="coerce")
        valores = pd.to_numeric(df_f.iloc[:, 1], errors="coerce")
        mask = fechas.notna() & valores.notna()
        if int(mask.sum()) == 0:
            return pd.Series(dtype=float), "Sin valores"
        s = pd.Series(valores[mask].values, index=pd.DatetimeIndex(fechas[mask])).sort_index()
        s = s[~s.index.duplicated(keep="last")].resample("MS").last()
        return s, f"OK FRED:{series_id} (últ. {s.index.max().strftime('%Y-%m')})"
    except Exception as exc:
        return pd.Series(dtype=float), f"FRED {type(exc).__name__}"


def _col_num(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce") if col in df.columns else pd.Series(np.nan, index=df.index)


# ==============================================================================
# CONSTRUCCIÓN DEL DATASET DUAL (DIARIO T-1 + MENSUAL M-1)
# ==============================================================================

def build_observatorio_dataset():
    fuentes_detalle: dict[str, dict] = {}
    series_diarias_raw: dict[str, pd.Series] = {}

    catalogo_bcra, diag_cat = cargar_catalogo_bcra()

    # 1. Series de Alta Frecuencia (Diarias BCRA)
    bcra_specs = [
        ("reservas_brutas", [r"reservas internacionales.*bcra"], [1], "fin", "Reservas Internacionales Brutas", "Millones de USD"),
        ("encajes_usd_bcra", [r"cuentas corrientes.*moneda extranjera", r"encajes.*moneda extranjera"], [18, 108], "fin", "Encajes / Ctas. Ctes. USD en BCRA", "Millones de USD"),
        ("base_monetaria", [r"^base monetaria.*total", r"base monetaria.*millones"], [15], "fin", "Base Monetaria Total", "Millones de $"),
        ("tc_mayorista", [r"tipo de cambio mayorista", r"comunicacion.*3500"], [5], "prom", "Tipo de Cambio Mayorista (Com. A 3500)", "$ / USD"),
        ("tasa_badlar", [r"badlar.*bancos privados.*% n\.a"], [7], "prom", "Tasa BADLAR Bancos Privados", "% TNA"),
        ("tasa_tamar", [r"tamar.*bancos privados.*% n\.a", r"tamar.*bancos privados"], [44, 43, 45], "prom", "Tasa TAMAR Bancos Privados", "% TNA"),
        ("m2_privado", [r"m2 privado.*pesos", r"^m2 privado"], [28], "prom", "M2 Privado Transaccional", "Millones de $"),
        ("depositos_privados_pesos", [r"depositos.*sector privado.*pesos"], [21], "fin", "Depósitos Sector Privado en Pesos", "Millones de $"),
        ("prestamos_privado_pesos", [r"prestamos.*sector privado.*pesos"], [24], "fin", "Préstamos al Sector Privado en Pesos", "Millones de $"),
        ("factor_bm_externo", [r"compra neta de divisas.*sector privado", r"sector externo.*base monetaria"], [47], "suma", "Factor BM · Sector Externo", "Millones de $"),
        ("factor_bm_adelantos", [r"adelantos transitorios.*base monetaria", r"adelantos transitorios.*tesoro"], [48], "suma", "Factor BM · Adelantos al Tesoro", "Millones de $"),
        ("factor_bm_utilidades", [r"transferencia de utilidades.*base monetaria"], [49], "suma", "Factor BM · Utilidades al Tesoro", "Millones de $"),
        ("factor_bm_bcra", [r"pases.*leliq.*base monetaria", r"operaciones.*sistema financiero.*base monetaria"], [50], "suma", "Factor BM · Operaciones Sistema Financiero", "Millones de $"),
    ]

    for clave, patrones, fbacks, agg, nombre, unidad in bcra_specs:
        ids_cand, spot_item = resolver_id_bcra(catalogo_bcra, patrones, fbacks)
        s_raw = pd.Series(dtype=float)
        id_ok = f"BCRA id={ids_cand[0]}"
        nota = diag_cat

        for bid in ids_cand:
            s_try, diag_b = fetch_bcra_variable(bid, spot_item=spot_item)
            if not s_try.empty:
                s_raw = s_try
                id_ok = f"BCRA id={bid}"
                nota = diag_b
                break
            nota = diag_b

        if not s_raw.empty:
            series_diarias_raw[clave] = s_raw
            fuentes_detalle[clave] = {
                "nombre": nombre,
                "organismo": "BCRA",
                "frecuencia": "Diaria",
                "id": id_ok,
                "unidad": unidad,
                "ultima_fecha": s_raw.index.max().strftime("%Y-%m-%d"),
                "ultimo_valor": float(s_raw.iloc[-1]),
                "n_obs": int(s_raw.shape[0]),
                "estado": "ok",
                "nota": nota,
            }
        else:
            fuentes_detalle[clave] = {
                "nombre": nombre,
                "organismo": "BCRA",
                "frecuencia": "Diaria",
                "id": id_ok,
                "unidad": unidad,
                "ultima_fecha": None,
                "ultimo_valor": None,
                "n_obs": 0,
                "estado": "pendiente",
                "nota": nota,
            }

    # Respaldo diario para TC Mayorista y Tasas si BCRA API falla
    if "tc_mayorista" not in series_diarias_raw:
        s_may_ad = fetch_argentinadatos_dolar("mayorista")
        if not s_may_ad.empty:
            series_diarias_raw["tc_mayorista"] = s_may_ad
            fuentes_detalle["tc_mayorista"].update({
                "id": "ArgentinaDatos mayorista",
                "ultima_fecha": s_may_ad.index.max().strftime("%Y-%m-%d"),
                "ultimo_valor": float(s_may_ad.iloc[-1]),
                "n_obs": int(s_may_ad.shape[0]),
                "estado": "ok",
                "nota": "Activo vía ArgentinaDatos",
            })

    if "tasa_badlar" not in series_diarias_raw:
        s_tasa_ad = fetch_argentinadatos_endpoint("finanzas/tasas/depositos30Dias", ["valor"])
        if not s_tasa_ad.empty:
            series_diarias_raw["tasa_badlar"] = s_tasa_ad
            fuentes_detalle["tasa_badlar"].update({
                "id": "ArgentinaDatos depositos30Dias",
                "ultima_fecha": s_tasa_ad.index.max().strftime("%Y-%m-%d"),
                "ultimo_valor": float(s_tasa_ad.iloc[-1]),
                "n_obs": int(s_tasa_ad.shape[0]),
                "estado": "ok",
                "nota": "Activo vía ArgentinaDatos",
            })

    # Cotizaciones financieras diarias (CCL y MEP)
    s_ccl_d = fetch_argentinadatos_dolar("contadoconliqui")
    s_mep_d = fetch_argentinadatos_dolar("bolsa")
    if not s_ccl_d.empty:
        series_diarias_raw["dolar_ccl"] = s_ccl_d
        fuentes_detalle["dolar_ccl"] = {
            "nombre": "Dólar Contado con Liquidación (CCL)",
            "organismo": "Mercado / ArgentinaDatos",
            "frecuencia": "Diaria",
            "id": "dolares/contadoconliqui",
            "unidad": "$ / USD",
            "ultima_fecha": s_ccl_d.index.max().strftime("%Y-%m-%d"),
            "ultimo_valor": float(s_ccl_d.iloc[-1]),
            "n_obs": int(s_ccl_d.shape[0]),
            "estado": "ok",
            "nota": f"OK (últ. {s_ccl_d.index.max().strftime('%Y-%m-%d')})",
        }
    if not s_mep_d.empty:
        series_diarias_raw["dolar_mep"] = s_mep_d

    # Construir DataFrame Diario Consolidado (últimos 450 días hábiles con actividad)
    df_diario = pd.DataFrame(series_diarias_raw).sort_index()
    if not df_diario.empty:
        df_diario = df_diario[df_diario.index >= (df_diario.index.max() - pd.Timedelta(days=550))]
        if "reservas_brutas" in df_diario.columns and "encajes_usd_bcra" in df_diario.columns:
            df_diario["reservas_netas_encajes"] = df_diario["reservas_brutas"] - df_diario["encajes_usd_bcra"].abs()
        if "dolar_ccl" in df_diario.columns and "tc_mayorista" in df_diario.columns:
            df_diario["brecha_ccl"] = ((df_diario["dolar_ccl"] / df_diario["tc_mayorista"]) - 1.0) * 100.0
        if "dolar_mep" in df_diario.columns and "tc_mayorista" in df_diario.columns:
            df_diario["brecha_mep"] = ((df_diario["dolar_mep"] / df_diario["tc_mayorista"]) - 1.0) * 100.0
        for tcol in ["tasa_badlar", "tasa_tamar"]:
            if tcol in df_diario.columns:
                i_30 = (df_diario[tcol] / 100.0) * (30.0 / 365.0)
                df_diario[f"{tcol}_tea"] = (((1.0 + i_30) ** (365.0 / 30.0)) - 1.0) * 100.0

    # 2. Construir DataFrame Mensual Estructural (desde 2020-01 hasta el mes actual)
    hoy = datetime.now().strftime("%Y-%m-%d")
    idx_mensual = pd.date_range(FECHA_INICIO, hoy, freq="MS")
    df_m = pd.DataFrame(index=idx_mensual)
    df_m.index.name = "fecha"

    agg_map = {
        "reservas_brutas": ("reservas_brutas_fin", "last"),
        "encajes_usd_bcra": ("encajes_usd_bcra_fin", "last"),
        "base_monetaria": ("base_monetaria_fin", "last"),
        "tc_mayorista": ("tc_mayorista_prom", "mean"),
        "dolar_ccl": ("dolar_ccl_prom", "mean"),
        "tasa_badlar": ("tasa_badlar_prom", "mean"),
        "tasa_tamar": ("tasa_tamar_prom", "mean"),
        "m2_privado": ("m2_privado", "mean"),
        "depositos_privados_pesos": ("depositos_privados_pesos", "last"),
        "prestamos_privado_pesos": ("prestamos_privado_pesos", "last"),
        "factor_bm_externo": ("factor_bm_externo_mes", "sum"),
        "factor_bm_adelantos": ("factor_bm_adelantos_mes", "sum"),
        "factor_bm_utilidades": ("factor_bm_utilidades_mes", "sum"),
        "factor_bm_bcra": ("factor_bm_bcra_mes", "sum"),
    }
    for raw_k, (col_m, how) in agg_map.items():
        if raw_k in series_diarias_raw and not series_diarias_raw[raw_k].empty:
            s_r = series_diarias_raw[raw_k]
            s_agg = s_r.resample("MS").last() if how == "last" else s_r.resample("MS").mean() if how == "mean" else s_r.resample("MS").sum(min_count=1)
            df_m[col_m] = s_agg.reindex(df_m.index)
        else:
            df_m[col_m] = np.nan

    # Series Mensuales INDEC, BCRA (REM / ITCRM) y MECON
    datos_gob_specs = [
        ("ipc_general", ["148.3_INIVELNAL_DICI_M_26"], "ipc nivel general nacional diciembre 2016", "mensual", "IPC Nacional Nivel General", "INDEC", "Índice Dic-2016=100"),
        ("ipc_nucleo", ["148.3_INUCLEONAL_DICI_M_19"], "ipc nucleo nacional diciembre 2016", "mensual", "IPC Nacional Núcleo", "INDEC", "Índice Dic-2016=100"),
        ("rem_inflacion_12m", ["430.1_MEDIANA_IP_12_M_0_0_27_97"], "rem mediana inflacion proximos 12 meses", "mensual", "Expectativa REM 12 Meses", "BCRA", "% i.a."),
        ("rem_inflacion_1m", ["430.1_MEDIANA_IP_1_M_0_0_26_92"], "rem mediana inflacion mensual", "mensual", "Expectativa REM Próximo Mes", "BCRA", "% m/m"),
        ("emae", ["143.3_NO_PR_2004_A_21"], "emae nivel general", "mensual", "EMAE Nivel General", "INDEC", "Índice 2004=100"),
        ("itcrm", ["116.4_ITCRM_2015_D_31"], "tipo de cambio real multilateral itcrm", None, "ITCRM Multilateral", "BCRA", "Índice Dic-2015=100"),
        ("resultado_primario_spn", ["452.3_RESULTADO_RIO_0_M_18"], "resultado primario sector publico nacional", "mensual", "Resultado Primario SPN", "MECON", "Millones de $"),
        ("resultado_financiero_spn", ["452.3_RESULTADO_ERO_0_M_20"], "resultado financiero sector publico nacional", "mensual", "Resultado Financiero SPN", "MECON", "Millones de $"),
    ]

    for clave, sids, q_busq, per, nombre, org, unidad in datos_gob_specs:
        s_dg, sid_ok, diag_dg = fetch_datos_argentina_multi(sids, query_busqueda=q_busq, periodicidad=per)
        if not s_dg.empty:
            s_mes = s_dg.resample("MS").last().reindex(df_m.index)
            df_m[clave] = s_mes
            fuentes_detalle[clave] = {
                "nombre": nombre,
                "organismo": org,
                "frecuencia": "Mensual",
                "id": sid_ok or sids[0],
                "unidad": unidad,
                "ultima_fecha": s_mes.dropna().index.max().strftime("%Y-%m"),
                "ultimo_valor": float(s_mes.dropna().iloc[-1]),
                "n_obs": int(s_mes.dropna().shape[0]),
                "estado": "ok",
                "nota": diag_dg,
            }
        else:
            df_m[clave] = np.nan
            fuentes_detalle[clave] = {
                "nombre": nombre,
                "organismo": org,
                "frecuencia": "Mensual",
                "id": sids[0],
                "unidad": unidad,
                "ultima_fecha": None,
                "ultimo_valor": None,
                "n_obs": 0,
                "estado": "pendiente",
                "nota": diag_dg,
            }

    # Respaldo IPC mensual/interanual vía ArgentinaDatos si INDEC API demora
    df_m["ipc_mensual"] = _col_num(df_m, "ipc_general").pct_change(1, fill_method=None) * 100.0
    df_m["ipc_interanual"] = _col_num(df_m, "ipc_general").pct_change(12, fill_method=None) * 100.0
    df_m["ipc_nucleo_mensual"] = _col_num(df_m, "ipc_nucleo").pct_change(1, fill_method=None) * 100.0
    df_m["ipc_nucleo_interanual"] = _col_num(df_m, "ipc_nucleo").pct_change(12, fill_method=None) * 100.0

    if df_m["ipc_mensual"].dropna().empty:
        s_inf_m = fetch_argentinadatos_endpoint("finanzas/indices/inflacion", ["valor"]).resample("MS").last().reindex(df_m.index)
        s_inf_ia = fetch_argentinadatos_endpoint("finanzas/indices/inflacionInteranual", ["valor"]).resample("MS").last().reindex(df_m.index)
        if not s_inf_m.dropna().empty:
            df_m["ipc_mensual"] = s_inf_m
            df_m["ipc_interanual"] = s_inf_ia
            fuentes_detalle["ipc_general"].update({
                "id": "ArgentinaDatos inflacion",
                "ultima_fecha": s_inf_m.dropna().index.max().strftime("%Y-%m"),
                "ultimo_valor": float(s_inf_m.dropna().iloc[-1]),
                "n_obs": int(s_inf_m.dropna().shape[0]),
                "estado": "ok",
                "nota": "Activo vía ArgentinaDatos",
            })

    # Benchmark Internacional (FRED: Fed, BCE, Brasil, IPC EE.UU.)
    for clave_f, fid, nom_f, org_f in [
        ("fed_funds_rate", "FEDFUNDS", "Tasa Federal Funds (EE.UU.)", "Federal Reserve"),
        ("ecb_deposit_rate", "ECBDFR", "Tasa Facilidad Depósito (BCE)", "Banco Central Europeo"),
        ("bcb_selic_proxy", "IRSTCI01BRM156N", "Tasa Interbancaria / Selic Proxy", "Banco Central do Brasil"),
        ("_us_cpi", "CPIAUCSL", "IPC EE.UU.", "BLS / FRED"),
    ]:
        s_fr, diag_fr = fetch_fred_series(fid)
        df_m[clave_f] = s_fr.reindex(df_m.index) if not s_fr.empty else np.nan
        if not clave_f.startswith("_"):
            fuentes_detalle[clave_f] = {
                "nombre": nom_f,
                "organismo": org_f,
                "frecuencia": "Mensual",
                "id": f"FRED:{fid}",
                "unidad": "% TNA",
                "ultima_fecha": s_fr.dropna().index.max().strftime("%Y-%m") if not s_fr.empty else None,
                "ultimo_valor": float(s_fr.dropna().iloc[-1]) if not s_fr.empty else None,
                "n_obs": int(s_fr.dropna().shape[0]) if not s_fr.empty else 0,
                "estado": "ok" if not s_fr.empty else "pendiente",
                "nota": diag_fr,
            }

    us_cpi_ia = _col_num(df_m, "_us_cpi").pct_change(12, fill_method=None) * 100.0
    fed_nom = _col_num(df_m, "fed_funds_rate")
    df_m["us_cpi_interanual"] = us_cpi_ia
    df_m["fed_real_rate"] = (((1.0 + fed_nom / 100.0) / (1.0 + us_cpi_ia / 100.0)) - 1.0) * 100.0
    df_m = df_m.drop(columns=["_us_cpi"], errors="ignore")

    # ==========================================================================
    # IDENTIDADES Y ECUACIONES DEL CONSENSO MONETARIO (MENSUAL)
    # ==========================================================================
    ipc_idx = _col_num(df_m, "ipc_general")
    bm = _col_num(df_m, "base_monetaria_fin")
    m2 = _col_num(df_m, "m2_privado")
    emae = _col_num(df_m, "emae")

    # 1. Saldos Monetarios Reales y Velocidad de Circulación (Teoría Cuantitativa Moderna)
    df_m["bm_real"] = (bm / ipc_idx) * 100.0
    df_m["m2_priv_real"] = (m2 / ipc_idx) * 100.0
    df_m["velocidad_m2"] = (emae / df_m["m2_priv_real"]) * 100.0

    # 2. Fuentes de Variación de la Base Monetaria (Hoja de Balance BCRA)
    df_m["variacion_bm_mes"] = bm.diff()
    suma_4 = (
        _col_num(df_m, "factor_bm_externo_mes")
        + _col_num(df_m, "factor_bm_adelantos_mes")
        + _col_num(df_m, "factor_bm_utilidades_mes")
        + _col_num(df_m, "factor_bm_bcra_mes")
    )
    df_m["factor_bm_otros_mes"] = df_m["variacion_bm_mes"] - suma_4

    # 3. Reservas Netas de Encajes y Brecha Cambiaria
    df_m["reservas_netas_encajes_fin"] = _col_num(df_m, "reservas_brutas_fin") - _col_num(df_m, "encajes_usd_bcra_fin").abs()
    df_m["brecha_ccl"] = ((_col_num(df_m, "dolar_ccl_prom") / _col_num(df_m, "tc_mayorista_prom")) - 1.0) * 100.0

    # 4. Ecuación de Fisher & Principio de Taylor: Tasas Nominales (% TEA) y Tasas Reales
    pi_m = _col_num(df_m, "ipc_mensual") / 100.0
    pi_ia = _col_num(df_m, "ipc_interanual") / 100.0
    rem_12m = _col_num(df_m, "rem_inflacion_12m") / 100.0
    rem_1m = _col_num(df_m, "rem_inflacion_1m") / 100.0

    for t_col, pref in [("tasa_badlar_prom", "badlar"), ("tasa_tamar_prom", "tamar")]:
        tna = _col_num(df_m, t_col) / 100.0
        i_30d = tna * (30.0 / 365.0)
        tea_nom = ((1.0 + i_30d) ** (365.0 / 30.0)) - 1.0
        df_m[f"{pref}_tea_nom"] = tea_nom * 100.0
        # Tasa real ex-post (media móvil 3m anualizada compuesta)
        r_m_tea = (((1.0 + i_30d) / (1.0 + pi_m)) ** (365.0 / 30.0) - 1.0) * 100.0
        df_m[f"{pref}_real_expost_ma3"] = r_m_tea.rolling(3, min_periods=3).mean()
        # Tasa real ex-ante 12m (Fisher con expectativas contemporáneas REM)
        df_m[f"{pref}_real_exante_12m"] = (((1.0 + tea_nom) / (1.0 + rem_12m)) - 1.0) * 100.0
        # Tasa real ex-ante 1m anualizada
        df_m[f"{pref}_real_exante_1m"] = (((1.0 + i_30d) / (1.0 + rem_1m)) ** (365.0 / 30.0) - 1.0) * 100.0

    # Serie unificada de tasa de referencia de mercado (BADLAR hasta sep-2024, TAMAR desde oct-2024)
    df_m["tasa_pol_tea_nom"] = _col_num(df_m, "tasa_tamar_prom").combine_first(_col_num(df_m, "tasa_badlar_prom"))
    i30_ref = (df_m["tasa_pol_tea_nom"] / 100.0) * (30.0 / 365.0)
    df_m["tasa_ref_tea"] = (((1.0 + i30_ref) ** (365.0 / 30.0)) - 1.0) * 100.0
    df_m["tasa_ref_real_expost"] = _col_num(df_m, "tamar_real_expost_ma3").combine_first(_col_num(df_m, "badlar_real_expost_ma3"))
    df_m["tasa_ref_real_exante"] = _col_num(df_m, "tamar_real_exante_12m").combine_first(_col_num(df_m, "badlar_real_exante_12m"))

    # 5. Resultado Fiscal Acumulado 12 Meses (Dominancia Fiscal)
    df_m["resultado_primario_12m"] = _col_num(df_m, "resultado_primario_spn").rolling(12, min_periods=12).sum()
    df_m["resultado_financiero_12m"] = _col_num(df_m, "resultado_financiero_spn").rolling(12, min_periods=12).sum()

    # Serialización JSON
    df_d_out = df_diario.reset_index().rename(columns={"index": "fecha"})
    if not df_d_out.empty:
        df_d_out["fecha"] = pd.to_datetime(df_d_out["fecha"]).dt.strftime("%Y-%m-%d")

    df_m_out = df_m.reset_index()
    df_m_out["fecha"] = df_m_out["fecha"].dt.strftime("%Y-%m-%d")

    activas = sum(1 for v in fuentes_detalle.values() if v.get("estado") == "ok")
    ultimo_corte_diario = df_d_out["fecha"].max() if not df_d_out.empty else None

    payload = {
        "version_metodologia": VERSION_METODOLOGIA,
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "ultimo_corte_diario": ultimo_corte_diario,
        "cobertura_resumen": {"activas": activas, "total": len(fuentes_detalle)},
        "fuentes_detalle": fuentes_detalle,
        "diario": _sanitizar_json(df_d_out.to_dict(orient="records")) if not df_d_out.empty else [],
        "mensual": _sanitizar_json(df_m_out.to_dict(orient="records")),
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    try:
        df_m.to_parquet(OUTPUT_PARQUET)
        df_st = df_m.copy()
        df_st.columns = [c[:32] for c in df_st.columns]
        df_st.to_stata(OUTPUT_STATA, write_index=True, version=118)
    except Exception:
        pass

    print(f"[OK] {OUTPUT_JSON} generado · Corte diario: {ultimo_corte_diario} · {activas}/{len(fuentes_detalle)} fuentes activas.")


if __name__ == "__main__":
    build_observatorio_dataset()
