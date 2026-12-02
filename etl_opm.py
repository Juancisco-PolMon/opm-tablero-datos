import io
import os
import re
import sys
import ssl
import time
import json
import unicodedata
import requests
from requests.adapters import HTTPAdapter
import pandas as pd
import numpy as np
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

VERSION_METODOLOGIA = "2.0.0"

SERIES_CRITICAS = {
    "base_monetaria",
    "m2_privado",
    "reservas_brutas",
    "depositos_tesoro_bcra",
    "ipc_general",
    "tc_mayorista",
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) OPM-Observatorio/2.0",
    "Accept": "application/json, text/csv, */*",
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


def normalizar_texto(texto: str) -> str:
    if not texto:
        return ""
    nfd = unicodedata.normalize("NFD", str(texto))
    sin_tildes = "".join(c for c in nfd if unicodedata.category(c) != "Mn")
    return sin_tildes.lower().strip()


def contiene_palabra(texto_norm: str, patron_norm: str) -> bool:
    if len(patron_norm) <= 3 and patron_norm.isalnum():
        return bool(re.search(rf"\b{re.escape(patron_norm)}\b", texto_norm))
    return patron_norm in texto_norm


# ==============================================================================
# 1. EXTRACCIÓN (EXTRACT)
# ==============================================================================

def descargar_serie_datos_gob(series_id: str, start_date: str = "2018-01-01") -> pd.Series:
    params = {
        "ids": series_id,
        "start_date": start_date,
        "limit": 5000,
        "format": "csv",
    }
    resp = session_gob.get("https://apis.datos.gob.ar/series/api/series/", params=params, timeout=25)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), parse_dates=["indice_tiempo"], index_col="indice_tiempo")
    serie = pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna().sort_index()
    return serie


def buscar_id_datos_gob(
    query: str,
    requerir_palabras: list = None,
    evitar_en_titulo: list = None,
    preferir_palabras: list = None,
    requerir_en_id: str = None,
    max_start: str = "2020-01-01",
    min_end: str = "2024-06-01",
) -> tuple[str, str]:
    params = {"q": query, "limit": 60}
    resp = session_gob.get("https://apis.datos.gob.ar/series/api/search/", params=params, timeout=25)
    resp.raise_for_status()
    resultados = resp.json().get("data", [])

    req_norm = [normalizar_texto(p) for p in (requerir_palabras or [])]
    evit_norm = [normalizar_texto(p) for p in (evitar_en_titulo or [])]
    pref_norm = [normalizar_texto(p) for p in (preferir_palabras or [])]

    candidatos = []
    for item in resultados:
        field = item.get("field", {})
        sid = field.get("id", "")
        titulo_raw = field.get("title", "")
        titulo = normalizar_texto(titulo_raw)
        dataset_titulo = normalizar_texto(field.get("dataset_title", ""))
        units = normalizar_texto(field.get("units", ""))
        texto_completo = f"{titulo} {dataset_titulo} {units}"
        fin = field.get("time_index_end", "")
        inicio = field.get("time_index_start", "")

        if not sid or fin < min_end or (max_start and inicio > max_start):
            continue
        if requerir_en_id and requerir_en_id.lower() not in sid.lower():
            continue
        if req_norm and not all(contiene_palabra(texto_completo, p) for p in req_norm):
            continue
        if evit_norm and any(contiene_palabra(titulo, p) for p in evit_norm):
            continue

        bonus = sum(1 for p in pref_norm if contiene_palabra(texto_completo, p))
        candidatos.append((bonus, fin, -len(titulo), sid, titulo_raw))

    if not candidatos:
        return "", ""
    candidatos.sort(reverse=True)
    return candidatos[0][3], candidatos[0][4]


def resolver_datos_gob(
    nombre: str,
    ids_candidatos: list,
    query_busqueda: str,
    requerir: list = None,
    evitar: list = None,
    preferir: list = None,
    requerir_en_id: str = None,
    start_date: str = "2018-01-01",
    min_obs: int = 24,
    max_start: str = "2020-01-01",
    min_end: str = "2024-06-01",
) -> tuple[pd.Series, str, str, str]:
    """Devuelve (serie, serie_id, titulo_completo, origen_str)."""
    ultimo_err = ""
    for sid in ids_candidatos:
        try:
            s = descargar_serie_datos_gob(sid, start_date=start_date)
            if len(s) >= min_obs and str(s.index.max()) >= min_end:
                s.name = nombre
                return s, sid, sid, f"DatosGob ({sid})"
        except Exception as e:
            ultimo_err = str(e)

    try:
        sid_encontrado, titulo_encontrado = buscar_id_datos_gob(
            query_busqueda,
            requerir_palabras=requerir,
            evitar_en_titulo=evitar,
            preferir_palabras=preferir,
            requerir_en_id=requerir_en_id,
            max_start=max_start,
            min_end=min_end,
        )
        if sid_encontrado:
            s = descargar_serie_datos_gob(sid_encontrado, start_date=start_date)
            if len(s) >= min_obs:
                s.name = nombre
                return s, sid_encontrado, titulo_encontrado, f"DatosGob ({sid_encontrado}: {titulo_encontrado[:45]})"
    except Exception as e:
        ultimo_err = str(e)
        print(f"[AVISO] Búsqueda fallida para {nombre}: {e}")

    return pd.Series(dtype=float, name=nombre), "", "", f"ERROR: {ultimo_err or 'sin observaciones'}"


def obtener_catalogo_bcra() -> dict:
    for version in ("v4.0", "v3.0"):
        try:
            resp = session_bcra.get(f"https://api.bcra.gob.ar/estadisticas/{version}/monetarias", timeout=12)
            if resp.status_code == 200:
                items = resp.json().get("results", [])
                if items:
                    return {"version": version, "items": items}
        except Exception:
            pass
    return {}


def descargar_bcra_directo(
    catalogo: dict,
    grupos_palabras: list,
    evitar_palabras: list = None,
    solo_positivos: bool = False,
    min_valor_abs: float = None,
    desde: str = "2018-01-01",
    hasta: str = "2026-12-31",
) -> tuple[pd.Series, str, str, str]:
    """Devuelve (serie, id_str, desc_completa, origen_str)."""
    if not catalogo:
        return pd.Series(dtype=float), "", "", "ERROR: catálogo BCRA no disponible"

    version = catalogo["version"]
    evit_norm = [normalizar_texto(p) for p in (evitar_palabras or [])]

    candidatos = []
    for prioridad, kw_list in enumerate(grupos_palabras):
        kw_norm = [normalizar_texto(p) for p in kw_list]
        for it in catalogo["items"]:
            desc_raw = it.get("descripcion", "")
            desc_norm = normalizar_texto(desc_raw)
            if all(contiene_palabra(desc_norm, p) for p in kw_norm):
                if evit_norm and any(contiene_palabra(desc_norm, e) for e in evit_norm):
                    continue
                candidatos.append((prioridad, len(desc_norm), it.get("idVariable"), desc_raw))

    if not candidatos:
        return pd.Series(dtype=float), "", "", "ERROR: sin coincidencia en catálogo BCRA"

    candidatos.sort()

    for _, _, id_var, desc_raw in candidatos:
        url = f"https://api.bcra.gob.ar/estadisticas/{version}/monetarias/{id_var}"
        todos = []
        offset = 0
        limit = 1000
        while True:
            resp = session_bcra.get(
                url,
                params={"desde": desde, "hasta": hasta, "limit": limit, "offset": offset},
                timeout=15,
            )
            if resp.status_code != 200:
                break
            results = resp.json().get("results", [])
            if not results:
                break
            registros = (
                results[0].get("detalle", results)
                if isinstance(results[0], dict) and "detalle" in results[0]
                else results
            )
            if not registros:
                break
            todos.extend(registros)
            if len(registros) < limit:
                break
            offset += limit
            time.sleep(0.15)

        if not todos:
            continue

        df = pd.DataFrame(todos)
        if "fecha" not in df.columns or "valor" not in df.columns:
            continue
        df["fecha"] = pd.to_datetime(df["fecha"])
        df = df.drop_duplicates(subset=["fecha"]).set_index("fecha").sort_index()
        s = pd.to_numeric(df["valor"], errors="coerce").dropna()

        if s.empty:
            continue
        if solo_positivos and (s.median() <= 0 or (s < 0).mean() > 0.05):
            continue
        if min_valor_abs is not None and s.abs().max() < min_valor_abs:
            continue

        id_str = str(id_var)
        return s, id_str, desc_raw, f"BCRA [id={id_str}: {desc_raw[:45]}]"

    return pd.Series(dtype=float), "", "", "ERROR: series candidatas BCRA sin datos"


def normalizar_a_millones(s: pd.Series) -> pd.Series:
    if s.empty:
        return s
    if s.abs().max() > 5e8:
        return s / 1000.0
    return s


def alinear_escala_monetaria(numerador: pd.Series, denominador: pd.Series) -> pd.Series:
    ratio = numerador / denominador
    validos = ratio.dropna()
    if not validos.empty:
        mediana = validos.abs().median()
        if mediana > 20:
            ratio = ratio / 1000.0
        elif 0 < mediana < 0.005:
            ratio = ratio * 1000.0
    return ratio


# ==============================================================================
# 2. CONFIGURACIÓN DE SERIES (T2, T3, T4, T5, T6, T8, T10)
# ==============================================================================

SERIES_INDEC_CONFIG = {
    "emae_se": {
        "ids": ["143.3_NO_PR_2004_A_31"],
        "query": "emae desestacionalizado",
        "requerir": ["emae", "desestacionalizado"],
        "evitar": ["variacion"],
        "preferir": ["indice"],
    },
    "ipc_general": {
        "ids": ["148.3_INIVELNAL_DICI_M_26"],
        "query": "ipc nivel general nacional",
        "requerir": ["nivel general", "nacional"],
        "evitar": ["variacion", "gba", "pampeana"],
        "preferir": ["indice"],
    },
    "ipc_bienes": {
        "ids": [
            "148.3_IBIENESNAL_DICI_M_25",
            "148.3_IBIENESNAL_DICI_M_26",
            "148.3_IBIENESNAL_DICI_M_24",
            "148.3_IBIENESNAL_DICI_M_27",
        ],
        "query": "148.3 bienes nacional",
        "requerir": ["bienes", "nacional"],
        "evitar": ["variacion", "gba", "pampeana", "cuyo", "nea", "noa", "patagonia"],
        "preferir": ["diciembre 2016", "nacional"],
    },
    "ipc_servicios": {
        "ids": [
            "148.3_ISERVICNAL_DICI_M_28",
            "148.3_ISERVICNAL_DICI_M_27",
            "148.3_ISERVICNAL_DICI_M_26",
            "148.3_ISERVICNAL_DICI_M_29",
        ],
        "query": "148.3 servicios nacional",
        "requerir": ["servicios", "nacional"],
        "evitar": ["variacion", "gba", "pampeana", "cuyo", "nea", "noa", "patagonia"],
        "preferir": ["diciembre 2016", "nacional"],
    },
    "indice_salarios": {
        "ids": ["149.1_TL_INDIIOS_OCTU_0_21", "149.1_TL_INDICI_0_M_26"],
        "query": "indice de salarios",
        "requerir": ["salario"],
        "evitar": ["variacion", "no registrado"],
        "preferir": ["total", "indice"],
    },
}

SERIES_BCRA_CONFIG = {
    "base_monetaria": {
        "tipo": "stock",
        "en_pesos": True,
        "solo_positivos": True,
        "min_valor_abs": 10000,
        "bcra_kw": [["base monetaria", "total"], ["base monetaria"]],
        "bcra_evitar": ["variacion", "factor", "explicacion", "circulacion", "billetes", "pib", "%"],
        "gob_ids": ["174.1_BAS_MON_0_0_15", "331.2_BASE_MONETARIA_0_M_15"],
        "query": "base monetaria total",
        "requerir": ["base monetaria"],
        "evitar": ["variacion", "circulacion", "billetes", "pib", "pbi"],
        "preferir": ["total", "millones"],
    },
    "m2_privado": {
        "tipo": "stock",
        "en_pesos": True,
        "solo_positivos": True,
        "min_valor_abs": 10000,
        "bcra_kw": [["m2", "privado"], ["medios de pago", "privado"], ["m2"]],
        "bcra_evitar": [
            "tasa", "interes", "tm20", "badlar", "tamar", "variacion",
            "transaccional", "pib", "%", "dolares", "interanual", "mensual",
        ],
        "gob_ids": ["174.1_M2_PRIV_0_0_10", "331.2_M2_PRIVADO_0_M_10"],
        "query": "m2 privado",
        "requerir": ["m2", "privado"],
        "evitar": ["tasa", "tm20", "variacion", "transaccional", "pib", "pbi", "dolares"],
        "preferir": ["millones", "pesos"],
    },
    "depositos_privados_pesos_total": {
        "tipo": "stock",
        "en_pesos": True,
        "solo_positivos": True,
        "min_valor_abs": 10000,
        "bcra_kw": [
            ["depositos", "sector privado", "pesos"],
            ["depositos", "privado", "pesos"],
            ["total de depositos", "sector privado"],
        ],
        "bcra_evitar": ["variacion", "dolares", "plazo fijo", "caja de ahorros", "cuenta corriente", "%"],
        "gob_ids": ["174.1_DEP_SEC_PR_0_0_23", "89.2_DEP_SEC_PR_0_M_25"],
        "query": "depositos sector privado en pesos",
        "requerir": ["deposito", "privado", "pesos"],
        "evitar": ["variacion", "dolares", "pib", "%"],
        "preferir": ["total", "millones", "pesos"],
    },
    "reservas_brutas": {
        "tipo": "stock",
        "en_pesos": False,
        "solo_positivos": True,
        "min_valor_abs": 1000,
        "bcra_kw": [["reservas internacionales"]],
        "bcra_evitar": ["variacion", "oro", "deg", "%"],
        "gob_ids": ["175.1_RES_INT_0_0_19", "89.2_TS_INTEL_0_M_20"],
        "query": "reservas internacionales",
        "requerir": ["reservas", "internacionales"],
        "evitar": ["variacion", "oro", "deg"],
        "preferir": ["millones", "dolares"],
    },
    "tasa_adelantos": {
        "tipo": "stock",
        "en_pesos": False,
        "solo_positivos": True,
        "bcra_kw": [["adelantos en cuenta corriente"]],
        "bcra_evitar": ["monto", "volumen", "variacion"],
        "gob_ids": ["89.2_TS_ADEL_0_M_27"],
        "query": "adelantos en cuenta corriente",
        "requerir": ["adelantos"],
        "evitar": ["monto", "volumen", "variacion"],
        "preferir": ["tasa", "porcentaje", "tna"],
    },
    "tasa_prestamos_ref": {
        "tipo": "stock",
        "en_pesos": False,
        "solo_positivos": True,
        "bcra_kw": [
            ["prestamos personales"],
            ["documentos a sola firma"],
            ["tasa", "prestamos"],
        ],
        "bcra_evitar": ["monto", "volumen", "variacion", "mora", "morosidad"],
        "gob_ids": [],
        "query": "tasa prestamos personales bancos",
        "requerir": ["prestamos"],
        "evitar": ["monto", "volumen", "variacion", "mora"],
        "preferir": ["personales", "tna", "porcentaje"],
    },
    "tasa_politica_monetaria": {
        "tipo": "stock",
        "en_pesos": False,
        "solo_positivos": True,
        "bcra_kw": [
            ["tasa de politica monetaria"],
            ["pases pasivos"],
            ["leliq"],
        ],
        "bcra_evitar": ["monto", "volumen", "variacion", "% p.a."],
        "gob_ids": [],
        "query": "tasa de politica monetaria bcra",
        "requerir": ["tasa"],
        "evitar": ["monto", "volumen", "variacion"],
        "preferir": ["politica monetaria", "tna"],
    },
    "tc_mayorista": {
        "tipo": "stock",
        "en_pesos": False,
        "solo_positivos": True,
        "bcra_kw": [["tipo de cambio mayorista"], ["comunicacion", "3500"]],
        "bcra_evitar": ["variacion", "real", "multilateral", "%"],
        "gob_ids": ["168.1_T_CAMBIOR_D_0_0_26"],
        "query": "tipo de cambio mayorista",
        "requerir": ["tipo de cambio"],
        "evitar": ["variacion", "real", "multilateral"],
        "preferir": ["mayorista", "3500", "referencia"],
    },
    "itcrm": {
        "tipo": "stock",
        "en_pesos": False,
        "solo_positivos": True,
        "bcra_kw": [["tipo de cambio real multilateral"], ["itcrm"]],
        "bcra_evitar": ["variacion", "brasil", "eeuu", "china", "euro", "%"],
        "gob_ids": [
            "116.4_ITCRM_2015_D_36_3",
            "116.4_ITCRM_2015_D_36_5",
            "116.3_ITCRM_0_0_5",
            "116.4_ITCRM_0_0_5",
        ],
        "query": "itcrm",
        "requerir": ["multilateral"],
        "requerir_en_id": "itcrm",
        "evitar": ["variacion", "brasil", "eeuu", "china", "euro", "zona euro"],
        "preferir": ["multilateral", "indice"],
    },
    # T2: Buscar específicamente Gobierno Nacional / Tesoro Nacional (evitando municipales / provincias / entidades)
    "depositos_tesoro_bcra": {
        "tipo": "stock",
        "en_pesos": True,
        "solo_positivos": True,
        "min_valor_abs": 1000,
        "bcra_kw": [
            ["depositos", "gobierno nacional"],
            ["depositos", "tesoro nacional"],
            ["gobierno nacional", "depositos"],
            ["sector publico nacional", "depositos"],
        ],
        "bcra_evitar": [
            "municipal", "municipales", "provincial", "provinciales",
            "variacion", "dolares", "privado", "entidades", "bancos", "pib", "%",
        ],
        "gob_ids": ["174.1_DEP_GOB_NA_0_0_24", "331.2_DEPOSITOS_GOB_0_M_26"],
        "query": "depositos gobierno nacional tesoro bcra pesos",
        "requerir": ["deposito", "gobierno"],
        "evitar": [
            "municipal", "municipales", "provincial", "provinciales",
            "variacion", "dolares", "privado", "pib", "entidades",
        ],
        "preferir": ["gobierno nacional", "tesoro", "nacional", "bcra", "pesos"],
    },
    "prestamos_privado_pesos": {
        "tipo": "stock",
        "en_pesos": True,
        "solo_positivos": True,
        "min_valor_abs": 10000,
        "bcra_kw": [
            ["prestamos", "sector privado", "pesos"],
            ["prestamos", "privado", "pesos"],
            ["prestamos", "sector privado"],
        ],
        "bcra_evitar": [
            "prendarios", "hipotecarios", "personales", "adelantos",
            "documentos", "tarjetas", "otros", "variacion", "dolares",
            "tasa", "mora", "pib", "%", "uv",
        ],
        "gob_ids": ["174.1_PRE_SEC_PR_0_0_23", "89.2_PR_SEC_PR_0_M_29"],
        "query": "prestamos al sector privado en pesos",
        "requerir": ["prestamo", "privado", "pesos"],
        "evitar": ["prendarios", "hipotecarios", "personales", "variacion", "dolares", "tasa", "mora", "pib"],
        "preferir": ["pesos", "total", "millones"],
    },
    # T8: Factores de explicación de la base monetaria
    "factor_bm_externo": {
        "tipo": "flujo",
        "en_pesos": True,
        "solo_positivos": False,
        "bcra_kw": [
            ["compra", "divisas", "sector privado"],
            ["sector externo", "base monetaria"],
            ["sector externo"],
        ],
        "bcra_evitar": ["variacion", "%", "reservas", "deuda"],
        "gob_ids": ["174.2_SEC_EXT_0_0_15", "331.3_SECTOR_EXTERNO_0_M_15"],
        "query": "factores de explicacion de la base monetaria sector externo",
        "requerir": ["sector externo"],
        "evitar": ["variacion", "porcentaje"],
        "preferir": ["base monetaria", "explicacion", "factores"],
    },
    "factor_bm_tesoro": {
        "tipo": "flujo",
        "en_pesos": True,
        "solo_positivos": False,
        "bcra_kw": [
            ["efecto monetario", "tesoro"],
            ["operaciones", "tesoro"],
            ["sector publico", "base monetaria"],
            ["sector publico"],
        ],
        "bcra_evitar": ["resto", "variacion", "%", "depositos", "prestamos", "deuda"],
        "gob_ids": ["174.2_SEC_PUB_0_0_15", "331.3_SECTOR_PUBLICO_0_M_15"],
        "query": "factores de explicacion de la base monetaria sector publico",
        "requerir": ["sector publico"],
        "evitar": ["resto", "variacion", "porcentaje", "deuda"],
        "preferir": ["tesoro", "base monetaria", "explicacion"],
    },
    "factor_bm_bcra": {
        "tipo": "flujo",
        "en_pesos": True,
        "solo_positivos": False,
        "bcra_kw": [
            ["titulos", "bcra", "base monetaria"],
            ["pases", "base monetaria"],
            ["leliq", "base monetaria"],
            ["pasivos remunerados", "base monetaria"],
        ],
        "bcra_evitar": ["variacion", "%", "stock"],
        "gob_ids": [],
        "query": "factores de explicacion base monetaria titulos pases bcra",
        "requerir": ["base monetaria"],
        "evitar": ["variacion", "porcentaje"],
        "preferir": ["bcra", "pases", "titulos", "explicacion"],
    },
}


# ==============================================================================
# 3. CÁLCULOS ANALÍTICOS Y VALIDACIONES (T1, T3, T4, T6, T7, T8, T12)
# ==============================================================================

def calcular_tasas_reales(
    tna_pct: pd.Series,
    ipc_nivel: pd.Series = None,
    ipc_var_m_pct: pd.Series = None,
    ipc_var_ia_pct: pd.Series = None,
    rem_12m_pct: pd.Series = None,
) -> pd.DataFrame:
    """Calcula tasa_real_interanual, tasa_real_mensual_anualizada, tasa_real_ma3 y tasa_real_exante."""
    idx = tna_pct.index
    tna = pd.to_numeric(tna_pct, errors="coerce") / 100.0
    i_m = tna / 12.0
    i_ea = (1.0 + i_m) ** 12 - 1.0

    if ipc_var_m_pct is not None:
        pi_m = pd.to_numeric(ipc_var_m_pct, errors="coerce").reindex(idx) / 100.0
    elif ipc_nivel is not None:
        s_ipc = pd.to_numeric(ipc_nivel, errors="coerce").reindex(idx)
        pi_m = s_ipc.pct_change(1, fill_method=None)
    else:
        pi_m = pd.Series(np.nan, index=idx)

    if ipc_var_ia_pct is not None:
        pi_12m = pd.to_numeric(ipc_var_ia_pct, errors="coerce").reindex(idx) / 100.0
    elif ipc_nivel is not None:
        s_ipc = pd.to_numeric(ipc_nivel, errors="coerce").reindex(idx)
        pi_12m = s_ipc.pct_change(12, fill_method=None)
    else:
        pi_12m = pd.Series(np.nan, index=idx)

    r_m = (1.0 + i_m) / (1.0 + pi_m) - 1.0
    tasa_mens_anual = ((1.0 + r_m) ** 12 - 1.0) * 100.0
    tasa_ma3 = tasa_mens_anual.rolling(3, min_periods=3).mean()
    tasa_interanual = ((1.0 + i_ea) / (1.0 + pi_12m) - 1.0) * 100.0

    if rem_12m_pct is not None:
        rem_12m = pd.to_numeric(rem_12m_pct, errors="coerce").reindex(idx) / 100.0
        tasa_exante = ((1.0 + i_ea) / (1.0 + rem_12m) - 1.0) * 100.0
    else:
        tasa_exante = pd.Series(np.nan, index=idx)

    return pd.DataFrame(
        {
            "tasa_real_interanual": tasa_interanual,
            "tasa_real_mensual_anualizada": tasa_mens_anual,
            "tasa_real_ma3": tasa_ma3,
            "tasa_real_exante": tasa_exante,
        },
        index=idx,
    )


def obtener_tasa_pasiva_empalmada(catalogo_bcra: dict, start_date: str, hoy: str) -> tuple[pd.Series, pd.Series, dict]:
    s_tamar, id_t, desc_t, orig_tamar = descargar_bcra_directo(
        catalogo_bcra,
        grupos_palabras=[["tamar", "privados"], ["tamar"]],
        evitar_palabras=["variacion", "monto", "volumen", "dolares"],
        solo_positivos=True,
        desde="2024-01-01",
        hasta=hoy,
    )
    if s_tamar.empty:
        s_tamar, id_t, desc_t, orig_tamar = resolver_datos_gob(
            nombre="tamar",
            ids_candidatos=[],
            query_busqueda="tamar",
            requerir=["tamar"],
            evitar=["variacion", "monto", "volumen", "dolares"],
            preferir=["tna", "privados", "total"],
            start_date="2024-01-01",
            min_obs=3,
            max_start="2025-06-01",
            min_end="2025-01-01",
        )

    s_hist, id_h, desc_h, orig_hist = descargar_bcra_directo(
        catalogo_bcra,
        grupos_palabras=[["badlar", "privados"], ["badlar"]],
        evitar_palabras=["variacion", "dolares", "uva", "monto"],
        solo_positivos=True,
        desde=start_date,
        hasta=hoy,
    )
    if s_hist.empty:
        s_hist, id_h, desc_h, orig_hist = resolver_datos_gob(
            nombre="badlar_pf",
            ids_candidatos=["89.2_TS_BADLAR_0_M_24", "89.2_TS_PF_30_0_M_23"],
            query_busqueda="tasa badlar bancos privados",
            requerir=["badlar"],
            evitar=["variacion", "dolares", "uva", "monto"],
            preferir=["privados", "tna", "porcentaje"],
            start_date=start_date,
            min_obs=24,
            max_start="2020-01-01",
            min_end="2023-01-01",
        )

    tamar_prom = s_tamar.resample("MS").mean() if not s_tamar.empty else pd.Series(dtype=float)
    tamar_fin = s_tamar.resample("MS").last() if not s_tamar.empty else pd.Series(dtype=float)
    hist_prom = s_hist.resample("MS").mean() if not s_hist.empty else pd.Series(dtype=float)
    hist_fin = s_hist.resample("MS").last() if not s_hist.empty else pd.Series(dtype=float)

    s_prom = tamar_prom.combine_first(hist_prom) if not tamar_prom.empty else hist_prom
    s_fin = tamar_fin.combine_first(hist_fin) if not tamar_fin.empty else hist_fin

    if not s_prom.empty:
        meta = {
            "id": f"{id_t or 'N/D'}+{id_h or 'N/D'}",
            "nombre_completo": f"Empalme TAMAR ({desc_t or 's/d'}) + BADLAR ({desc_h or 's/d'})",
            "fuente": "BCRA / DatosGob",
            "estado": "ok",
            "n_obs": int(s_prom.notna().sum()),
            "primera_obs": s_prom.dropna().index.min().strftime("%Y-%m-%d"),
            "ultima_obs": s_prom.dropna().index.max().strftime("%Y-%m-%d"),
            "ultimo_valor": round(float(s_prom.dropna().iloc[-1]), 2),
            "nota": f"{orig_tamar} + {orig_hist}",
        }
    else:
        meta = {
            "id": "",
            "nombre_completo": "Empalme TAMAR / BADLAR bancos privados",
            "fuente": "BCRA / DatosGob",
            "estado": "error",
            "n_obs": 0,
            "primera_obs": None,
            "ultima_obs": None,
            "ultimo_valor": None,
            "nota": "ERROR (0 obs)",
        }
    return s_prom, s_fin, meta


def validar_panel(df: pd.DataFrame, fuentes_detalle: dict) -> list[str]:
    """Ejecuta validaciones automáticas (T12.3)."""
    alertas = []
    if df.empty:
        return ["ERROR crítico: DataFrame vacío."]

    # Fechas mensuales continuas y sin duplicados
    if not df.index.is_unique:
        alertas.append("ERROR crítico: fechas duplicadas en el índice mensual.")
    esperado = pd.date_range(df.index.min(), df.index.max(), freq="MS")
    if len(esperado) != len(df.index):
        alertas.append(f"ADVERTENCIA: huecos en calendario mensual ({len(df.index)} filas vs {len(esperado)} esperadas).")

    # Identidad multiplicador_m2 = m2 / base
    if {"multiplicador_m2", "m2_privado_fin", "base_monetaria_fin"}.issubset(df.columns):
        mask = df["multiplicador_m2"].notna() & df["m2_privado_fin"].notna() & df["base_monetaria_fin"].notna() & (df["base_monetaria_fin"] != 0)
        if mask.any():
            esperado_mult = df.loc[mask, "m2_privado_fin"] / df.loc[mask, "base_monetaria_fin"]
            diff_max = (df.loc[mask, "multiplicador_m2"] - esperado_mult).abs().max()
            if diff_max > 0.05:
                alertas.append(f"ADVERTENCIA identidad multiplicador_m2: desvío máx {diff_max:.4f}.")

    # Rangos plausibles básicos
    if "prestamos_sobre_depositos" in df.columns:
        fuera = df["prestamos_sobre_depositos"].dropna()
        fuera = fuera[(fuera < 0) | (fuera > 150)]
        if not fuera.empty:
            alertas.append(f"ADVERTENCIA rango prestamos_sobre_depositos: {len(fuera)} obs fuera de [0, 150]%.")

    if "ratio_bienes_servicios" in df.columns:
        ratio = df["ratio_bienes_servicios"].dropna()
        if not ratio.empty:
            ref = ratio.iloc[0]
            if ref and ref > 0:
                rel = ratio / ref
                fuera_r = rel[(rel < 0.3) | (rel > 3.0)]
                if not fuera_r.empty:
                    alertas.append(f"ADVERTENCIA rango ratio_bienes_servicios: {len(fuera_r)} obs fuera de [0.3, 3.0] vs base inicial.")

    return alertas


def build_observatorio_dataset(start_date: str = "2018-01-01"):
    hoy = pd.Timestamp.today().strftime("%Y-%m-%d")
    fuentes_detalle = {}
    series_dict = {}

    # 1. Series INDEC / Datos Argentina
    for nombre, cfg in SERIES_INDEC_CONFIG.items():
        s, sid, titulo, origen = resolver_datos_gob(
            nombre=nombre,
            ids_candidatos=cfg["ids"],
            query_busqueda=cfg["query"],
            requerir=cfg["requerir"],
            evitar=cfg["evitar"],
            preferir=cfg["preferir"],
            start_date=start_date,
        )
        if not s.empty:
            s_mensual = s.resample("MS").last()
            series_dict[nombre] = s_mensual
            fuentes_detalle[nombre] = {
                "id": sid,
                "nombre_completo": titulo,
                "fuente": "Datos Argentina (INDEC)",
                "estado": "ok",
                "n_obs": int(s_mensual.notna().sum()),
                "primera_obs": s_mensual.dropna().index.min().strftime("%Y-%m-%d"),
                "ultima_obs": s_mensual.dropna().index.max().strftime("%Y-%m-%d"),
                "ultimo_valor": round(float(s_mensual.dropna().iloc[-1]), 4),
                "nota": origen,
            }
        else:
            fuentes_detalle[nombre] = {
                "id": ",".join(cfg["ids"]),
                "nombre_completo": cfg["query"],
                "fuente": "Datos Argentina (INDEC)",
                "estado": "error",
                "n_obs": 0,
                "primera_obs": None,
                "ultima_obs": None,
                "ultimo_valor": None,
                "nota": origen,
            }
        print(f"[{nombre}] -> {fuentes_detalle[nombre]['estado']} ({fuentes_detalle[nombre]['ultima_obs']})")
        time.sleep(0.15)

    # 2. Series BCRA
    catalogo_bcra = obtener_catalogo_bcra()
    for nombre, cfg in SERIES_BCRA_CONFIG.items():
        s_raw, sid, desc_full, origen = descargar_bcra_directo(
            catalogo_bcra,
            grupos_palabras=cfg["bcra_kw"],
            evitar_palabras=cfg.get("bcra_evitar", []),
            solo_positivos=cfg.get("solo_positivos", False),
            min_valor_abs=cfg.get("min_valor_abs"),
            desde=start_date,
            hasta=hoy,
        )
        fuente_usada = "BCRA API"
        if s_raw.empty and cfg.get("gob_ids"):
            s_raw, sid, desc_full, origen = resolver_datos_gob(
                nombre=nombre,
                ids_candidatos=cfg["gob_ids"],
                query_busqueda=cfg["query"],
                requerir=cfg["requerir"],
                evitar=cfg["evitar"],
                preferir=cfg["preferir"],
                requerir_en_id=cfg.get("requerir_en_id"),
                start_date=start_date,
            )
            if not s_raw.empty:
                fuente_usada = "Datos Argentina (fallback)"

        if not s_raw.empty:
            if cfg.get("en_pesos"):
                s_raw = normalizar_a_millones(s_raw)

            if cfg.get("tipo") == "flujo":
                s_mes = s_raw.resample("MS").sum(min_count=1)
                series_dict[f"{nombre}_mes"] = s_mes
                ult_val = float(s_mes.dropna().iloc[-1])
                fuentes_detalle[nombre] = {
                    "id": sid,
                    "nombre_completo": desc_full,
                    "fuente": fuente_usada,
                    "estado": "ok",
                    "n_obs": int(s_mes.notna().sum()),
                    "primera_obs": s_mes.dropna().index.min().strftime("%Y-%m-%d"),
                    "ultima_obs": s_mes.dropna().index.max().strftime("%Y-%m-%d"),
                    "ultimo_valor": round(ult_val, 2),
                    "nota": f"{origen} [flujo mensual]",
                }
            else:
                s_prom = s_raw.resample("MS").mean()
                s_fin = s_raw.resample("MS").last()
                series_dict[f"{nombre}_prom"] = s_prom
                series_dict[f"{nombre}_fin"] = s_fin
                ult_val = float(s_fin.dropna().iloc[-1])
                fuentes_detalle[nombre] = {
                    "id": sid,
                    "nombre_completo": desc_full,
                    "fuente": fuente_usada,
                    "estado": "ok",
                    "n_obs": int(s_prom.notna().sum()),
                    "primera_obs": s_prom.dropna().index.min().strftime("%Y-%m-%d"),
                    "ultima_obs": s_prom.dropna().index.max().strftime("%Y-%m-%d"),
                    "ultimo_valor": round(ult_val, 4),
                    "nota": origen,
                }
        else:
            es_critica = nombre in SERIES_CRITICAS
            fuentes_detalle[nombre] = {
                "id": "",
                "nombre_completo": cfg["query"],
                "fuente": fuente_usada,
                "estado": "error" if es_critica else "advertencia",
                "n_obs": 0,
                "primera_obs": None,
                "ultima_obs": None,
                "ultimo_valor": None,
                "nota": origen,
            }
        print(f"[{nombre}] -> {fuentes_detalle[nombre]['estado']} ({fuentes_detalle[nombre]['ultima_obs']})")
        time.sleep(0.15)

    # 3. Tasa pasiva empalmada TAMAR / BADLAR
    pf_prom, pf_fin, meta_pf = obtener_tasa_pasiva_empalmada(catalogo_bcra, start_date=start_date, hoy=hoy)
    if not pf_prom.empty:
        series_dict["tasa_plazo_fijo_prom"] = pf_prom
        series_dict["tasa_plazo_fijo_fin"] = pf_fin
    fuentes_detalle["tasa_plazo_fijo"] = meta_pf

    # 4. Series adicionales documentadas como pendientes hasta confirmar ID oficial (T10)
    for serie_pend, desc_pend in [
        ("brecha_cambiaria", "Brecha cambiaria CCL / MEP vs. tipo de cambio mayorista"),
        ("rem_inflacion_12m", "Relevamiento de Expectativas de Mercado (REM BCRA) — Inflación esperada 12m"),
        ("morosidad_sistema", "Indicador de irregularidad / morosidad del crédito (BCRA)"),
    ]:
        fuentes_detalle[serie_pend] = {
            "id": "",
            "nombre_completo": desc_pend,
            "fuente": "Pendiente de ID oficial",
            "estado": "pendiente",
            "n_obs": 0,
            "primera_obs": None,
            "ultima_obs": None,
            "ultimo_valor": None,
            "nota": "Sin ID oficial verificado en catálogo automático",
        }

    # 5. Consolidación del panel mensual
    df = pd.DataFrame(series_dict)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df.index.name = "fecha"

    columnas_base = list(SERIES_INDEC_CONFIG.keys()) + ["tasa_plazo_fijo_prom", "tasa_plazo_fijo_fin"]
    for k, cfg in SERIES_BCRA_CONFIG.items():
        if cfg.get("tipo") == "flujo":
            columnas_base.append(f"{k}_mes")
        else:
            columnas_base.extend([f"{k}_prom", f"{k}_fin"])

    for col in columnas_base:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Saldos reales (Base 100 al inicio de la serie) + variaciones interanuales reales (T9)
    m2_real_raw = df["m2_privado_prom"] / df["ipc_general"]
    df["m2_priv_real"] = (m2_real_raw / m2_real_raw.dropna().iloc[0]) * 100 if not m2_real_raw.dropna().empty else np.nan
    df["m2_real_yoy"] = df["m2_priv_real"].pct_change(12, fill_method=None) * 100

    bm_real_raw = df["base_monetaria_prom"] / df["ipc_general"]
    df["bm_real"] = (bm_real_raw / bm_real_raw.dropna().iloc[0]) * 100 if not bm_real_raw.dropna().empty else np.nan
    df["bm_real_yoy"] = df["bm_real"].pct_change(12, fill_method=None) * 100

    cred_real_raw = df["prestamos_privado_pesos_prom"] / df["ipc_general"]
    df["credito_priv_real"] = (cred_real_raw / cred_real_raw.dropna().iloc[0]) * 100 if not cred_real_raw.dropna().empty else np.nan
    df["credito_real_yoy"] = df["credito_priv_real"].pct_change(12, fill_method=None) * 100

    sal_real_raw = df["indice_salarios"] / df["ipc_general"]
    df["salario_real"] = (sal_real_raw / sal_real_raw.dropna().iloc[0]) * 100 if not sal_real_raw.dropna().empty else np.nan
    df["salario_real_yoy"] = df["salario_real"].pct_change(12, fill_method=None) * 100

    df["brecha_remonetizacion_ia"] = (
        df["m2_priv_real"].pct_change(12, fill_method=None)
        - df["emae_se"].pct_change(12, fill_method=None)
    ) * 100

    # Multiplicador y ratios de liquidez/crédito (T2 y T6)
    df["multiplicador_m2"] = alinear_escala_monetaria(df["m2_privado_fin"], df["base_monetaria_fin"])
    df["colchon_tesoro_bm"] = alinear_escala_monetaria(df["depositos_tesoro_bcra_fin"], df["base_monetaria_fin"]) * 100
    df["prestamos_sobre_depositos"] = alinear_escala_monetaria(
        df["prestamos_privado_pesos_prom"], df["depositos_privados_pesos_total_prom"]
    ) * 100
    df["prestamos_sobre_m2"] = alinear_escala_monetaria(
        df["prestamos_privado_pesos_prom"], df["m2_privado_prom"]
    ) * 100

    # Tasa activa de referencia y tres versiones de tasa real (T1 y T5)
    tasa_credito_base = df["tasa_prestamos_ref_prom"].combine_first(df["tasa_adelantos_prom"])
    df["spread_tasas"] = tasa_credito_base - df["tasa_plazo_fijo_prom"]

    tasas_reales_df = calcular_tasas_reales(
        tna_pct=tasa_credito_base,
        ipc_nivel=df["ipc_general"],
    )
    for col_r in tasas_reales_df.columns:
        df[col_r] = tasas_reales_df[col_r]
    # Se conserva tasa_activa_real_expost apuntando a tasa_real_interanual para retrocompatibilidad
    df["tasa_activa_real_expost"] = df["tasa_real_interanual"]

    # ITCRM / Proxy (T3) y Precios Relativos Bienes / Servicios (T4)
    if df["itcrm_prom"].notna().any():
        df["itcrm_es_proxy"] = False
    else:
        ipc_eeuu_proxy = pd.Series(100.0, index=df.index)
        proxy = (df["tc_mayorista_prom"] * ipc_eeuu_proxy) / df["ipc_general"]
        base_p = proxy.dropna().iloc[0] if not proxy.dropna().empty else 1.0
        df["itcrm_prom"] = (proxy / base_p) * 100.0
        df["itcrm_fin"] = df["itcrm_prom"]
        df["itcrm_es_proxy"] = True
        fuentes_detalle["itcrm"] = {
            "id": "PROXY_TC_IPC",
            "nombre_completo": "Proxy TC Real Bilateral (TC mayorista / IPC Nacional)",
            "fuente": "Cálculo interno OPM",
            "estado": "advertencia",
            "n_obs": int(df["itcrm_prom"].notna().sum()),
            "primera_obs": df["itcrm_prom"].dropna().index.min().strftime("%Y-%m-%d") if df["itcrm_prom"].notna().any() else None,
            "ultima_obs": df["itcrm_prom"].dropna().index.max().strftime("%Y-%m-%d") if df["itcrm_prom"].notna().any() else None,
            "ultimo_valor": round(float(df["itcrm_prom"].dropna().iloc[-1]), 2) if df["itcrm_prom"].notna().any() else None,
            "nota": "ITCRM oficial sin datos en fuente; se publicó proxy rotulado.",
        }
    ratio_bs = df["ipc_bienes"] / df["ipc_servicios"]
    if not ratio_bs.dropna().empty:
        # Normalizado a enero 2018 (o primer dato disponible) = 100
        base_r = ratio_bs.loc["2018-01-01"] if "2018-01-01" in ratio_bs.index and pd.notna(ratio_bs.loc["2018-01-01"]) else ratio_bs.dropna().iloc[0]
        df["ratio_bienes_servicios"] = (ratio_bs / base_r) * 100.0
    else:
        df["ratio_bienes_servicios"] = np.nan

    # Factores de base monetaria y variación total (T8)
    for f_col in ["factor_bm_externo_mes", "factor_bm_tesoro_mes", "factor_bm_bcra_mes"]:
        if f_col not in df.columns:
            df[f_col] = np.nan
    df["variacion_bm_mes"] = df["base_monetaria_fin"].diff()
    suma_factores = (
        df["factor_bm_externo_mes"].fillna(0)
        + df["factor_bm_tesoro_mes"].fillna(0)
        + df["factor_bm_bcra_mes"].fillna(0)
    )
    ambos_presentes = df["variacion_bm_mes"].notna() & (
        df["factor_bm_externo_mes"].notna() | df["factor_bm_tesoro_mes"].notna() | df["factor_bm_bcra_mes"].notna()
    )
    df["factor_bm_otros_mes"] = np.where(ambos_presentes, df["variacion_bm_mes"] - suma_factores, np.nan)

    # Marca de mes parcial (T7.1)
    insumos_clave = ["base_monetaria_fin", "m2_privado_fin", "ipc_general", "reservas_brutas_fin"]
    df["mes_parcial"] = df[insumos_clave].isna().any(axis=1)

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(how="all")
    return df, fuentes_detalle


def exportar_diccionario_variables(path: str = "diccionario_variables.csv"):
    filas = [
        ("fecha", "Primer día de cada mes (YYYY-MM-DD)", "Fecha", "Panel OPM"),
        ("mes_parcial", "True si falta algún insumo clave en el mes", "Booleano", "ETL OPM"),
        ("colchon_tesoro_bm", "Depósitos Gobierno/Tesoro en BCRA (fin mes) / Base Monetaria (fin mes)", "%", "BCRA"),
        ("m2_priv_real", "M2 Privado deflactado por IPC Nacional", "Índice", "BCRA / INDEC"),
        ("m2_real_yoy", "Variación interanual del M2 Privado Real", "% i.a.", "BCRA / INDEC"),
        ("bm_real", "Base Monetaria deflactada por IPC Nacional", "Índice", "BCRA / INDEC"),
        ("bm_real_yoy", "Variación interanual de la Base Monetaria Real", "% i.a.", "BCRA / INDEC"),
        ("credito_priv_real", "Préstamos al sector privado en $ deflactados por IPC Nacional", "Índice", "BCRA / INDEC"),
        ("prestamos_sobre_depositos", "Préstamos al sector privado en $ / Depósitos privados totales en $", "%", "BCRA"),
        ("prestamos_sobre_m2", "Préstamos al sector privado en $ / M2 privado", "%", "BCRA"),
        ("tasa_real_interanual", "Tasa efectiva anual contra inflación interanual retrospectiva (12m)", "% TNA/EA", "BCRA / INDEC"),
        ("tasa_real_mensual_anualizada", "Tasa mensual anualizada deflactada por inflación mensual corriente", "% EA", "BCRA / INDEC"),
        ("tasa_real_ma3", "Media móvil de 3 meses de tasa_real_mensual_anualizada", "% EA", "BCRA / INDEC"),
        ("tasa_real_exante", "Tasa efectiva anual contra expectativa de inflación REM 12m", "% EA", "BCRA REM"),
        ("itcrm_prom", "ITCRM BCRA (o proxy bilateral si itcrm_es_proxy=True)", "Índice", "BCRA / INDEC"),
        ("itcrm_es_proxy", "Indica si ITCRM usa proxy bilateral en vez de serie oficial", "Booleano", "ETL OPM"),
        ("ratio_bienes_servicios", "Cociente entre niveles de IPC Bienes e IPC Servicios (INDEC)", "Índice", "INDEC"),
    ]
    pd.DataFrame(filas, columns=["variable", "definicion", "unidad", "fuente"]).to_csv(path, index=False, encoding="utf-8")


# ==============================================================================
# 4. EXPORTACIÓN CON CORTE ESTRICTO (T12.1)
# ==============================================================================

if __name__ == "__main__":
    permitir_parcial = "--permitir-parcial" in sys.argv or os.environ.get("OPM_ALLOW_PARTIAL") == "1"

    panel, fuentes_detalle = build_observatorio_dataset(start_date="2018-01-01")
    alertas = validar_panel(panel, fuentes_detalle)
    for al in alertas:
        print(f"[{al}]")

    criticas_rotas = [
        k for k, info in fuentes_detalle.items()
        if k in SERIES_CRITICAS and info.get("estado") == "error"
    ]

    if criticas_rotas and not permitir_parcial:
        print(f"[ABORTADO - T12] Series críticas con error: {', '.join(criticas_rotas)}. No se sobrescriben los archivos publicados.")
        sys.exit(1)

    completos = panel.index[~panel["mes_parcial"]]
    ultimo_mes_completo = completos.max().strftime("%Y-%m-%d") if len(completos) > 0 else None

    panel.to_parquet("opm_base_maestra.parquet")
    df_stata = panel.astype("float64").reset_index()
    df_stata.to_stata("opm_series_svar.dta", write_index=False, version=118)
    exportar_diccionario_variables("diccionario_variables.csv")

    df_web = panel.reset_index()
    df_web["fecha"] = df_web["fecha"].dt.strftime("%Y-%m-%d")
    df_web = df_web.astype(object).where(pd.notnull(df_web), None)

    payload = {
        "version_metodologia": VERSION_METODOLOGIA,
        "updated_at": pd.Timestamp.now(tz="America/Argentina/Buenos_Aires").strftime("%Y-%m-%d %H:%M ART"),
        "ultimo_mes_completo": ultimo_mes_completo,
        "alertas_validacion": alertas,
        "fuentes_detalle": fuentes_detalle,
        "data": df_web.to_dict(orient="records"),
    }

    with open("opm_tablero.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)

    print(f"[FINALIZADO] Filas exportadas: {len(df_web)} | Último mes completo: {ultimo_mes_completo}")
