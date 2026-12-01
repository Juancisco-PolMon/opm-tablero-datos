import io
import ssl
import time
import json
import requests
from requests.adapters import HTTPAdapter
import pandas as pd
import numpy as np
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) OPM-Observatorio/1.0",
    "Accept": "application/json, text/csv, */*"
}

class LegacySSLAdapter(HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):
        ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        try:
            ctx.set_ciphers("DEFAULT@SECLEVEL=1")
        except Exception:
            pass
        ctx.options |= getattr(ssl, "OP_LEGACY_SERVER_CONNECT", 0x4)
        kwargs["ssl_context"] = ctx
        return super().init_poolmanager(*args, **kwargs)

session_gob = requests.Session()
session_gob.headers.update(HEADERS)

session_bcra = requests.Session()
session_bcra.mount("https://", LegacySSLAdapter())
session_bcra.headers.update(HEADERS)

# ==============================================================================
# 1. EXTRACCIÓN CON BÚSQUEDA EN CATÁLOGO OFICIAL (EXTRACT)
# ==============================================================================

def descargar_serie_datos_gob(series_id: str, start_date: str = "2018-01-01") -> pd.Series:
    params = {
        "ids": series_id,
        "start_date": start_date,
        "limit": 5000,
        "format": "csv"
    }
    resp = session_gob.get("https://apis.datos.gob.ar/series/api/series/", params=params, timeout=25)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), parse_dates=["indice_tiempo"], index_col="indice_tiempo")
    serie = pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna().sort_index()
    return serie

def buscar_id_datos_gob(
    query: str,
    requerir_palabras: list = None,
    evitar_palabras: list = None,
    preferir_palabras: list = None
) -> str:
    params = {"q": query, "limit": 50}
    resp = session_gob.get("https://apis.datos.gob.ar/series/api/search/", params=params, timeout=25)
    resp.raise_for_status()
    resultados = resp.json().get("data", [])

    candidatos = []
    for item in resultados:
        field = item.get("field", {})
        sid = field.get("id", "")
        titulo = field.get("title", "").lower()
        units = field.get("units", "").lower()
        texto_completo = f"{titulo} {units}"
        fin = field.get("time_index_end", "")
        inicio = field.get("time_index_start", "")

        if not sid or fin < "2024-06-01" or inicio > "2020-01-01":
            continue
        if requerir_palabras and not all(p.lower() in texto_completo for p in requerir_palabras):
            continue
        if evitar_palabras and any(p.lower() in texto_completo for p in evitar_palabras):
            continue

        bonus = 0
        if preferir_palabras:
            bonus = sum(1 for p in preferir_palabras if p.lower() in texto_completo)
        candidatos.append((bonus, fin, sid, titulo))

    if not candidatos:
        return ""
    candidatos.sort(reverse=True)
    return candidatos[0][2]

def resolver_datos_gob(
    nombre: str,
    ids_candidatos: list,
    query_busqueda: str,
    requerir: list = None,
    evitar: list = None,
    preferir: list = None,
    start_date: str = "2018-01-01"
) -> tuple[pd.Series, str]:
    for sid in ids_candidatos:
        try:
            s = descargar_serie_datos_gob(sid, start_date=start_date)
            if len(s) >= 24 and str(s.index.max()) >= "2024-06-01":
                s.name = nombre
                return s, f"DatosGob ({sid})"
        except Exception:
            pass

    try:
        sid_encontrado = buscar_id_datos_gob(
            query_busqueda,
            requerir_palabras=requerir,
            evitar_palabras=evitar,
            preferir_palabras=preferir
        )
        if sid_encontrado:
            s = descargar_serie_datos_gob(sid_encontrado, start_date=start_date)
            if len(s) >= 24:
                s.name = nombre
                return s, f"DatosGob-Search ({sid_encontrado})"
    except Exception as e:
        print(f"[AVISO] Búsqueda fallida para {nombre}: {e}")

    return pd.Series(dtype=float, name=nombre), "ERROR"

def obtener_catalogo_bcra() -> dict:
    for version in ("v4.0", "v3.0"):
        try:
            resp = session_bcra.get(f"https://api.bcra.gob.ar/estadisticas/{version}/monetarias", timeout=10)
            if resp.status_code == 200:
                items = resp.json().get("results", [])
                if items:
                    return {"version": version, "items": items}
        except Exception:
            pass
    return {}

def descargar_bcra_directo(catalogo: dict, palabras_clave: list, desde: str, hasta: str) -> pd.Series:
    if not catalogo:
        return pd.Series(dtype=float)
    version = catalogo["version"]
    id_var = None
    for it in catalogo["items"]:
        desc = it.get("descripcion", "").lower()
        if all(p.lower() in desc for p in palabras_clave):
            id_var = it.get("idVariable")
            break
    if not id_var:
        return pd.Series(dtype=float)

    url = f"https://api.bcra.gob.ar/estadisticas/{version}/monetarias/{id_var}"
    todos = []
    offset = 0
    limit = 1000
    while True:
        resp = session_bcra.get(url, params={"desde": desde, "hasta": hasta, "limit": limit, "offset": offset}, timeout=15)
        if resp.status_code != 200:
            break
        results = resp.json().get("results", [])
        if not results:
            break
        registros = results[0].get("detalle", results) if isinstance(results[0], dict) and "detalle" in results[0] else results
        if not registros:
            break
        todos.extend(registros)
        if len(registros) < limit:
            break
        offset += limit
        time.sleep(0.15)

    if not todos:
        return pd.Series(dtype=float)
    df = pd.DataFrame(todos)
    if "fecha" not in df.columns or "valor" not in df.columns:
        return pd.Series(dtype=float)
    df["fecha"] = pd.to_datetime(df["fecha"])
    df = df.drop_duplicates(subset=["fecha"]).set_index("fecha").sort_index()
    return pd.to_numeric(df["valor"], errors="coerce").dropna()

# ==============================================================================
# 2. CONFIGURACIÓN DE SERIES Y CÁLCULO DE INDICADORES PUENTE
# ==============================================================================

SERIES_INDEC_CONFIG = {
    "emae_se": {
        "ids": ["143.3_NO_PR_2004_A_31"],
        "query": "emae desestacionalizado",
        "requerir": ["emae", "desestacionalizado"],
        "evitar": ["variacion"],
        "preferir": ["indice"]
    },
    "ipc_general": {
        "ids": ["148.3_INIVELNAL_DICI_M_26"],
        "query": "ipc nivel general nacional",
        "requerir": ["nivel general", "nacional"],
        "evitar": ["variacion", "gba", "pampeana"],
        "preferir": ["indice"]
    },
    "ipc_bienes": {
        "ids": ["148.3_IBIENESNAL_DICI_M_24"],
        "query": "ipc bienes nacional",
        "requerir": ["bienes", "nacional"],
        "evitar": ["variacion", "gba"],
        "preferir": ["indice"]
    },
    "ipc_servicios": {
        "ids": ["148.3_ISERVICNAL_DICI_M_27"],
        "query": "ipc servicios nacional",
        "requerir": ["servicios", "nacional"],
        "evitar": ["variacion", "gba"],
        "preferir": ["indice"]
    },
    "indice_salarios": {
        "ids": ["149.1_TL_INDICI_0_M_26", "149.1_TL_REGIS_0_M_31"],
        "query": "indice de salarios",
        "requerir": ["salario"],
        "evitar": ["variacion", "no registrado"],
        "preferir": ["total", "indice"]
    }
}

SERIES_BCRA_CONFIG = {
    "base_monetaria": {
        "bcra_kw": ["base monetaria", "total"],
        "gob_ids": ["174.1_BAS_MON_0_0_15", "331.2_BASE_MONETARIA_0_M_15"],
        "query": "base monetaria",
        "requerir": ["base monetaria"],
        "evitar": ["variacion", "circulacion", "billetes", "pib", "pbi"],
        "preferir": ["total", "millones"]
    },
    "m2_privado": {
        "bcra_kw": ["m2", "privado"],
        "gob_ids": ["174.1_M2_PRIV_0_0_10", "331.2_M2_PRIVADO_0_M_10"],
        "query": "m2 privado",
        "requerir": ["m2", "privado"],
        "evitar": ["variacion", "transaccional", "pib", "pbi", "dolares"],
        "preferir": ["millones", "pesos"]
    },
    "reservas_brutas": {
        "bcra_kw": ["reservas internacionales"],
        "gob_ids": ["175.1_RES_INT_0_0_19", "89.2_TS_INTEL_0_M_20"],
        "query": "reservas internacionales",
        "requerir": ["reservas", "internacionales"],
        "evitar": ["variacion", "oro", "deg"],
        "preferir": ["millones", "dolares"]
    },
    "tasa_adelantos": {
        "bcra_kw": ["adelantos en cuenta corriente"],
        "gob_ids": ["89.2_TS_ADEL_0_M_27"],
        "query": "adelantos en cuenta corriente",
        "requerir": ["adelantos"],
        "evitar": ["monto", "volumen", "variacion"],
        "preferir": ["tasa", "porcentaje", "tna"]
    },
    "tasa_plazo_fijo": {
        "bcra_kw": ["plazo fijo", "30"],
        "gob_ids": ["89.2_TS_PF_30_0_M_23", "89.2_TS_BADLAR_0_M_24"],
        "query": "tasa plazo fijo",
        "requerir": ["plazo fijo"],
        "evitar": ["uva", "monto", "volumen", "variacion", "dolares"],
        "preferir": ["30", "porcentaje", "tna"]
    },
    "tc_mayorista": {
        "bcra_kw": ["tipo de cambio mayorista"],
        "gob_ids": ["168.1_T_CAMBIOR_D_0_0_26"],
        "query": "tipo de cambio mayorista",
        "requerir": ["tipo de cambio"],
        "evitar": ["variacion", "real", "multilateral"],
        "preferir": ["mayorista", "3500", "referencia"]
    },
    "itcrm": {
        "bcra_kw": ["itcrm"],
        "gob_ids": ["116.3_ITCRM_0_0_5"],
        "query": "tipo de cambio real multilateral",
        "requerir": ["multilateral"],
        "evitar": ["variacion", "brasil", "eeuu", "china", "euro", "chile", "uruguay"],
        "preferir": ["itcrm", "indice"]
    }
}

def build_observatorio_dataset(start_date: str = "2018-01-01"):
    hoy = pd.Timestamp.today().strftime("%Y-%m-%d")
    fuentes_detalle = {}
    series_dict = {}

    for nombre, cfg in SERIES_INDEC_CONFIG.items():
        s, origen = resolver_datos_gob(
            nombre=nombre,
            ids_candidatos=cfg["ids"],
            query_busqueda=cfg["query"],
            requerir=cfg["requerir"],
            evitar=cfg["evitar"],
            preferir=cfg["preferir"],
            start_date=start_date
        )
        if not s.empty:
            s_mensual = s.resample("MS").last()
            series_dict[nombre] = s_mensual
            fuentes_detalle[nombre] = f"{origen} ({len(s_mensual)} meses, últ: {s_mensual.index.max().strftime('%Y-%m')})"
        else:
            fuentes_detalle[nombre] = "ERROR (0 obs)"
        print(f"[{nombre}] -> {fuentes_detalle[nombre]}")
        time.sleep(0.15)

    catalogo_bcra = obtener_catalogo_bcra()
    for nombre, cfg in SERIES_BCRA_CONFIG.items():
        s_raw = descargar_bcra_directo(catalogo_bcra, cfg["bcra_kw"], desde=start_date, hasta=hoy)
        origen = "BCRA-Directo"
        if s_raw.empty:
            s_raw, origen = resolver_datos_gob(
                nombre=nombre,
                ids_candidatos=cfg["gob_ids"],
                query_busqueda=cfg["query"],
                requerir=cfg["requerir"],
                evitar=cfg["evitar"],
                preferir=cfg["preferir"],
                start_date=start_date
            )

        if not s_raw.empty:
            s_prom = s_raw.resample("MS").mean()
            s_fin = s_raw.resample("MS").last()
            series_dict[f"{nombre}_prom"] = s_prom
            series_dict[f"{nombre}_fin"] = s_fin
            fuentes_detalle[nombre] = f"{origen} ({len(s_prom)} meses, últ: {s_prom.index.max().strftime('%Y-%m')})"
        else:
            fuentes_detalle[nombre] = "ERROR (0 obs)"

        print(f"[{nombre}] -> {fuentes_detalle[nombre]}")
        time.sleep(0.15)

    df = pd.DataFrame(series_dict)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df.index.name = "fecha"

    columnas_base = list(SERIES_INDEC_CONFIG.keys()) + [
        f"{k}_{s}" for k in SERIES_BCRA_CONFIG for s in ("prom", "fin")
    ]
    for col in columnas_base:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    m2_real_raw = df["m2_privado_prom"] / df["ipc_general"]
    df["m2_priv_real"] = (m2_real_raw / m2_real_raw.dropna().iloc[0]) * 100 if not m2_real_raw.dropna().empty else np.nan

    bm_real_raw = df["base_monetaria_prom"] / df["ipc_general"]
    df["bm_real"] = (bm_real_raw / bm_real_raw.dropna().iloc[0]) * 100 if not bm_real_raw.dropna().empty else np.nan

    df["brecha_remonetizacion_ia"] = (
        df["m2_priv_real"].pct_change(12, fill_method=None)
        - df["emae_se"].pct_change(12, fill_method=None)
    ) * 100

    mult = df["m2_privado_fin"] / df["base_monetaria_fin"]
    if not mult.dropna().empty:
        mediana = mult.dropna().median()
        if mediana > 100:
            mult = mult / 1000.0
        elif mediana < 0.01:
            mult = mult * 1000.0
    df["multiplicador_m2"] = mult

    df["spread_tasas"] = df["tasa_adelantos_prom"] - df["tasa_plazo_fijo_prom"]
    pi_ia = df["ipc_general"].pct_change(12, fill_method=None)
    df["tasa_activa_real_expost"] = (
        ((1 + df["tasa_adelantos_prom"] / 100) / (1 + pi_ia)) - 1
    ) * 100

    sal_real_raw = df["indice_salarios"] / df["ipc_general"]
    df["salario_real"] = (sal_real_raw / sal_real_raw.dropna().iloc[0]) * 100 if not sal_real_raw.dropna().empty else np.nan

    df["ratio_bienes_servicios"] = df["ipc_bienes"] / df["ipc_servicios"]
    df["itcrm"] = df["itcrm_prom"]

    var_tc_6m = df["tc_mayorista_prom"].pct_change(6, fill_method=None)
    var_tc_6m_estable = var_tc_6m.where(var_tc_6m.abs() >= 0.005)
    df["passthrough_bienes_6m"] = df["ipc_bienes"].pct_change(6, fill_method=None) / var_tc_6m_estable
    df["passthrough_servicios_6m"] = df["ipc_servicios"].pct_change(6, fill_method=None) / var_tc_6m_estable

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(how="all")
    return df, fuentes_detalle

# ==============================================================================
# 3. EXPORTACIÓN (LOAD)
# ==============================================================================

if __name__ == "__main__":
    panel, fuentes_detalle = build_observatorio_dataset(start_date="2018-01-01")

    panel.to_parquet("opm_base_maestra.parquet")
    df_stata = panel.astype("float64").reset_index()
    df_stata.to_stata("opm_series_svar.dta", write_index=False, version=118)

    df_web = panel.reset_index()
    df_web["fecha"] = df_web["fecha"].dt.strftime("%Y-%m-%d")
    df_web = df_web.astype(object).where(pd.notnull(df_web), None)

    payload = {
        "updated_at": pd.Timestamp.now(tz="America/Argentina/Buenos_Aires").strftime("%Y-%m-%d %H:%M ART"),
        "fuentes_detalle": fuentes_detalle,
        "data": df_web.to_dict(orient="records")
    }

    with open("opm_tablero.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)

    print(f"[FINALIZADO] Filas exportadas: {len(df_web)}")
