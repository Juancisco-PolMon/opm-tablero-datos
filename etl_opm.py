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

VERSION_METODOLOGIA = "3.1.0"

SERIES_CRITICAS = {
    "base_monetaria",
    "m2_privado",
    "reservas_brutas",
    "depositos_tesoro_bcra",
    "ipc_general",
    "tc_mayorista",
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) OPM-Observatorio/3.1",
    "Accept": "application/json, text/csv, */*",
}


class VerifiedLegacySSLAdapter(HTTPAdapter):
    """Mantiene validación estricta de certificados X.509 y hostname con renegociación TLS."""

    def init_poolmanager(self, *args, **kwargs):
        ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)
        ctx.check_hostname = True
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.options |= getattr(ssl, "OP_LEGACY_SERVER_CONNECT", 0x4)
        kwargs["ssl_context"] = ctx
        return super().init_poolmanager(*args, **kwargs)


session_std = requests.Session()
session_std.headers.update(HEADERS)

session_bcra = requests.Session()
session_bcra.mount("https://", VerifiedLegacySSLAdapter())
session_bcra.headers.update(HEADERS)


def normalizar_texto(texto: str) -> str:
    """Elimina tildes/diacríticos y pasa a minúsculas."""
    if not texto:
        return ""
    nfd = unicodedata.normalize("NFD", str(texto))
    sin_tildes = "".join(c for c in nfd if unicodedata.category(c) != "Mn")
    return sin_tildes.lower().strip()


def contiene_palabra(texto_norm: str, patron_norm: str) -> bool:
    """Evita falsos positivos por subcadenas (ej. 'm2' dentro de 'tm20' o 'publico' en 'republica')."""
    if len(patron_norm) <= 3 and patron_norm.isalnum():
        return bool(re.search(rf"\b{re.escape(patron_norm)}\b", texto_norm))
    return patron_norm in texto_norm


def validar_es_flujo_monetario(s: pd.Series, nombre: str) -> tuple[bool, str]:
    """
    Guardia estadística (Prioridad 1.3): rechaza saldos/stocks que intenten ingresarse como flujos
    de expansión o absorción de Base Monetaria.
    """
    s_clean = pd.to_numeric(s, errors="coerce").dropna()
    if len(s_clean) < 12:
        return False, "menos de 12 observaciones válidas"

    # Un flujo monetario mensual de regulación/externo debe presentar tanto expansión (+) como absorción (-)
    # o variaciones bruscas alrededor de cero, nunca una trayectoria estrictamente positiva de stock acumulado.
    prop_positivos = (s_clean > 0).mean()
    prop_negativos = (s_clean < 0).mean()
    if prop_positivos > 0.96 and prop_negativos == 0:
        # Verificar si además crece/persiste como saldo acumulado
        cv = s_clean.std() / abs(s_clean.mean()) if s_clean.mean() != 0 else 0
        if cv < 1.5 and s_clean.min() > 0:
            return False, f"comportamiento de saldo/stock positivo (96%+ positivos, mín={s_clean.min():,.1f})"
    return True, "flujo validado"


# ==============================================================================
# 1. EXTRACCIÓN CON VERIFICACIÓN DE METADATOS Y TLS ESTRICTO
# ==============================================================================

def descargar_serie_datos_gob(series_id: str, start_date: str = "2018-01-01") -> pd.Series:
    params = {
        "ids": series_id,
        "start_date": start_date,
        "limit": 5000,
        "format": "csv",
    }
    resp = session_std.get("https://apis.datos.gob.ar/series/api/series/", params=params, timeout=25)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), parse_dates=["indice_tiempo"], index_col="indice_tiempo")
    serie = pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna().sort_index()
    return serie


def consultar_metadato_datos_gob(series_id: str) -> dict:
    """Consulta título, dataset y unidad oficial de un ID específico en Datos Argentina."""
    try:
        resp = session_std.get(
            "https://apis.datos.gob.ar/series/api/search/",
            params={"q": series_id, "limit": 15},
            timeout=20,
        )
        resp.raise_for_status()
        for item in resp.json().get("data", []):
            field = item.get("field", {})
            if field.get("id", "").strip() == series_id.strip():
                return field
    except Exception:
        pass
    return {}


def buscar_id_datos_gob(
    query: str,
    requerir_palabras: list = None,
    evitar_en_titulo: list = None,
    preferir_palabras: list = None,
    requerir_en_id: str = None,
    dataset_id_pref: str = None,
    max_start: str = "2020-01-01",
    min_end: str = "2024-06-01",
) -> tuple[str, str]:
    params = {"q": query, "limit": 80}
    resp = session_std.get("https://apis.datos.gob.ar/series/api/search/", params=params, timeout=25)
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
        if dataset_id_pref and sid.startswith(dataset_id_pref):
            bonus += 5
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
    dataset_id_pref: str = None,
    validar_titulo_candidatos: bool = False,
    start_date: str = "2018-01-01",
    min_obs: int = 24,
    max_start: str = "2020-01-01",
    min_end: str = "2024-06-01",
) -> tuple[pd.Series, str, str, str]:
    """Devuelve (serie, serie_id, titulo_completo, origen_str) verificando título cuando se exige."""
    ultimo_err = ""
    req_norm = [normalizar_texto(p) for p in (requerir or [])]
    evit_norm = [normalizar_texto(p) for p in (evitar or [])]

    for sid in ids_candidatos:
        try:
            meta_f = consultar_metadato_datos_gob(sid)
            titulo_oficial = meta_f.get("title", "")
            if validar_titulo_candidatos:
                if not titulo_oficial:
                    continue
                t_norm = normalizar_texto(titulo_oficial)
                if req_norm and not all(contiene_palabra(t_norm, p) for p in req_norm):
                    continue
                if evit_norm and any(contiene_palabra(t_norm, p) for p in evit_norm):
                    continue

            s = descargar_serie_datos_gob(sid, start_date=start_date)
            if len(s) >= min_obs and str(s.index.max()) >= min_end:
                s.name = nombre
                label_titulo = titulo_oficial or sid
                return s, sid, label_titulo, f"DatosGob ({sid}: {label_titulo[:50]})"
        except Exception as e:
            ultimo_err = str(e)

    try:
        sid_encontrado, titulo_encontrado = buscar_id_datos_gob(
            query_busqueda,
            requerir_palabras=requerir,
            evitar_en_titulo=evitar,
            preferir_palabras=preferir,
            requerir_en_id=requerir_en_id,
            dataset_id_pref=dataset_id_pref,
            max_start=max_start,
            min_end=min_end,
        )
        if sid_encontrado:
            s = descargar_serie_datos_gob(sid_encontrado, start_date=start_date)
            if len(s) >= min_obs and str(s.index.max()) >= min_end:
                s.name = nombre
                return s, sid_encontrado, titulo_encontrado, f"DatosGob ({sid_encontrado}: {titulo_encontrado[:50]})"
    except Exception as e:
        ultimo_err = str(e)
        print(f"[AVISO] Búsqueda fallida para {nombre}: {e}")

    return pd.Series(dtype=float, name=nombre), "", "", f"ERROR: {ultimo_err or 'sin observaciones verificadas'}"


def obtener_catalogo_bcra() -> dict:
    for ses in (session_std, session_bcra):
        for version in ("v4.0", "v3.0"):
            try:
                resp = ses.get(f"https://api.bcra.gob.ar/estadisticas/{version}/monetarias", timeout=15)
                if resp.status_code == 200:
                    items = resp.json().get("results", [])
                    if items:
                        return {"version": version, "items": items, "session": ses}
            except Exception as e:
                print(f"[AVISO TLS/Red BCRA {version}]: {e}")
    return {}


def descargar_bcra_directo(
    catalogo: dict,
    grupos_palabras: list,
    evitar_palabras: list = None,
    ids_bloqueados: set = None,
    solo_positivos: bool = False,
    es_flujo_monetario: bool = False,
    min_valor_abs: float = None,
    desde: str = "2018-01-01",
    hasta: str = "2026-12-31",
) -> tuple[pd.Series, str, str, str]:
    """Devuelve (serie, id_str, desc_completa, origen_str) con bloqueo de IDs y guardia stock/flujo."""
    if not catalogo:
        return pd.Series(dtype=float), "", "", "ERROR: catálogo BCRA no disponible"

    version = catalogo["version"]
    ses = catalogo.get("session", session_bcra)
    evit_norm = [normalizar_texto(p) for p in (evitar_palabras or [])]
    bloqueados = {str(x) for x in (ids_bloqueados or set())}

    candidatos = []
    for prioridad, kw_list in enumerate(grupos_palabras):
        kw_norm = [normalizar_texto(p) for p in kw_list]
        for it in catalogo["items"]:
            id_var = str(it.get("idVariable", ""))
            if id_var in bloqueados:
                continue
            desc_raw = it.get("descripcion", "")
            desc_norm = normalizar_texto(desc_raw)
            if all(contiene_palabra(desc_norm, p) for p in kw_norm):
                if evit_norm and any(contiene_palabra(desc_norm, e) for e in evit_norm):
                    continue
                candidatos.append((prioridad, len(desc_norm), id_var, desc_raw))

    if not candidatos:
        return pd.Series(dtype=float), "", "", "ERROR: sin coincidencia aprobada en catálogo BCRA"

    candidatos.sort()

    for _, _, id_var, desc_raw in candidatos:
        url = f"https://api.bcra.gob.ar/estadisticas/{version}/monetarias/{id_var}"
        todos = []
        offset = 0
        limit = 1000
        while True:
            resp = ses.get(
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
        if es_flujo_monetario:
            s_mes_test = s.resample("MS").sum(min_count=1)
            ok_flujo, motivo = validar_es_flujo_monetario(s_mes_test, desc_raw)
            if not ok_flujo:
                print(f"[RECHAZADO STOCK EN FLUJO] BCRA id={id_var} ({desc_raw}): {motivo}")
                continue

        return s, id_var, desc_raw, f"BCRA [id={id_var}: {desc_raw[:55]}]"

    return pd.Series(dtype=float), "", "", "ERROR: series candidatas BCRA sin datos válidos"


def verificar_unidad_millones(s: pd.Series, nombre: str, alertas: list) -> pd.Series:
    """Valida orden de magnitud esperado en millones de pesos sin alteración silenciosa."""
    if s.empty:
        return s
    med = s.abs().median()
    if med > 1e9:
        alertas.append(f"ADVERTENCIA unidad [{nombre}]: mediana={med:,.0f} sugiere miles de pesos; revisar metadatos.")
    return s


# ==============================================================================
# 2. CATÁLOGO DE EXTRACCIÓN (INDEC Y BCRA)
# ==============================================================================

SERIES_INDEC_CONFIG = {
    "emae_se": {
        "ids": ["143.3_NO_PR_2004_A_31"],
        "query": "emae desestacionalizado",
        "requerir": ["emae", "desestacionalizado"],
        "evitar": ["variacion"],
        "preferir": ["indice"],
        "universo": "Actividad económica agregada desestacionalizada",
        "unidad": "Índice (2004=100)",
    },
    "ipc_general": {
        "ids": ["148.3_INIVELNAL_DICI_M_26"],
        "query": "ipc nivel general nacional",
        "requerir": ["nivel general", "nacional"],
        "evitar": ["variacion", "gba", "pampeana"],
        "preferir": ["indice"],
        "universo": "Total Nacional — Nivel General",
        "unidad": "Índice (Dic 2016=100)",
    },
    "ipc_bienes": {
        "ids": [
            "148.3_IBIENESNAL_DICI_M_25",
            "148.3_IBIENESNAL_DICI_M_26",
            "148.3_IBIENESNAL_DICI_M_24",
            "148.3_IBIENESNAL_DICI_M_27",
        ],
        "query": "ipc bienes nivel general nacional indice",
        "requerir": ["bienes", "nacional", "indice"],
        "evitar": ["variacion", "gba", "pampeana", "cuyo", "nea", "noa", "patagonia"],
        "preferir": ["indice", "diciembre 2016", "nacional"],
        "universo": "Total Nacional — Categoría Bienes",
        "unidad": "Índice (Dic 2016=100)",
    },
    "ipc_servicios": {
        "ids": [
            "148.3_ISERVICNAL_DICI_M_28",
            "148.3_ISERVICNAL_DICI_M_27",
            "148.3_ISERVICNAL_DICI_M_26",
            "148.3_ISERVICNAL_DICI_M_29",
        ],
        "query": "ipc servicios nivel general nacional indice",
        "requerir": ["servicios", "nacional", "indice"],
        "evitar": ["variacion", "gba", "pampeana", "cuyo", "nea", "noa", "patagonia"],
        "preferir": ["indice", "diciembre 2016", "nacional"],
        "universo": "Total Nacional — Categoría Servicios",
        "unidad": "Índice (Dic 2016=100)",
    },
    # Prioridad 1.1: Separación estricta entre Sector Privado Registrado, Nivel General y Sector Público
    "indice_salarios_registrado": {
        "ids": [
            "149.1_SOR_PRI_RE_OCTU_0_28",
            "149.1_SP_REG_OCTU_0_25",
            "149.1_TL_INDICI_0_M_26",
        ],
        "validar_titulo_candidatos": True,
        "dataset_id_pref": "149.1",
        "query": "indice de salarios sector privado registrado octubre 2016",
        "requerir": ["salario", "privado", "registrado"],
        "evitar": ["no registrado", "publico", "nivel general", "variacion"],
        "preferir": ["privado", "registrado", "octubre 2016"],
        "universo": "INDEC — Índice de Salarios: Sector Privado Registrado (excluye no registrados y sector público)",
        "unidad": "Índice (Oct 2016=100)",
    },
    "indice_salarios_general": {
        "ids": ["149.1_TL_INDIIOS_OCTU_0_21"],
        "validar_titulo_candidatos": True,
        "dataset_id_pref": "149.1",
        "query": "indice de salarios nivel general octubre 2016",
        "requerir": ["salario", "nivel general"],
        "evitar": ["privado", "publico", "no registrado", "variacion"],
        "preferir": ["nivel general", "octubre 2016"],
        "universo": "INDEC — Índice de Salarios: Nivel General (total agregado)",
        "unidad": "Índice (Oct 2016=100)",
    },
    "indice_salarios_publico": {
        "ids": ["149.1_SOR_PUB_OCTU_0_18"],
        "validar_titulo_candidatos": True,
        "dataset_id_pref": "149.1",
        "query": "indice de salarios sector publico octubre 2016",
        "requerir": ["salario", "publico"],
        "evitar": ["privado", "registrado", "nivel general", "variacion"],
        "preferir": ["publico", "octubre 2016"],
        "universo": "INDEC — Índice de Salarios: Sector Público",
        "unidad": "Índice (Oct 2016=100)",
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
        "universo": "BCRA — Circulación monetaria + cuentas corrientes en pesos en BCRA",
        "unidad": "Millones de $",
    },
    "circulante_publico": {
        "tipo": "stock",
        "en_pesos": True,
        "solo_positivos": True,
        "min_valor_abs": 5000,
        "bcra_kw": [
            ["billetes y monedas en poder del publico"],
            ["circulante en poder del publico"],
        ],
        "bcra_evitar": ["variacion", "pib", "%", "entidades"],
        "gob_ids": ["174.1_BIL_MON_0_0_32", "331.2_CIRCULANTE_0_M_15"],
        "query": "billetes y monedas en poder del publico",
        "requerir": ["poder del publico"],
        "evitar": ["variacion", "pib", "%"],
        "preferir": ["billetes", "publico", "millones"],
        "universo": "Sector Privado No Financiero — Billetes y monedas en poder del público",
        "unidad": "Millones de $",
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
        "universo": "Sector Privado No Financiero — Circulante en poder del público + depósitos a la vista en $",
        "unidad": "Millones de $",
    },
    "depositos_privados_pesos_total": {
        "tipo": "stock",
        "en_pesos": True,
        "solo_positivos": True,
        "min_valor_abs": 10000,
        "ids_bloqueados": {"91"},
        "bcra_kw": [
            ["depositos", "sector privado", "pesos"],
            ["depositos", "privado", "pesos"],
        ],
        "bcra_evitar": [
            "publico", "publicos", "cedros", "gobierno",
            "variacion", "dolares", "plazo fijo", "caja de ahorros", "cuenta corriente", "%",
        ],
        "gob_ids": ["174.1_DEP_SEC_PR_0_0_23", "89.2_DEP_SEC_PR_0_M_25"],
        "query": "depositos sector privado no financiero en pesos",
        "requerir": ["deposito", "privado", "pesos"],
        "evitar": ["publico", "publicos", "cedros", "gobierno", "variacion", "dolares", "pib", "%"],
        "preferir": ["sector privado", "millones", "pesos"],
        "universo": "Sector Privado No Financiero — Total depósitos en pesos (vista + plazo)",
        "unidad": "Millones de $",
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
        "universo": "BCRA — Stock bruto de reservas internacionales",
        "unidad": "Millones de USD",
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
        "universo": "Entidades financieras — Adelantos en cuenta corriente en pesos",
        "unidad": "% TNA",
    },
    "tasa_politica_monetaria": {
        "tipo": "stock",
        "en_pesos": False,
        "solo_positivos": True,
        "ids_bloqueados": {"195"},
        "bcra_kw": [["tasa de politica monetaria"]],
        "bcra_evitar": ["margen", "notaliq", "dias", "spread", "monto", "volumen", "variacion", "% p.a."],
        "gob_ids": [],
        "query": "tasa de politica monetaria bcra",
        "requerir": ["politica monetaria"],
        "evitar": ["margen", "notaliq", "dias", "spread", "monto", "volumen", "variacion"],
        "preferir": ["politica monetaria", "tna"],
        "universo": "BCRA — Tasa de referencia de política monetaria (sujeta a cambios de instrumento)",
        "unidad": "% TNA",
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
        "universo": "Mercado Único y Libre de Cambios — Com. A 3500",
        "unidad": "$ por USD",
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
        "query": "tipo de cambio real multilateral",
        "requerir": ["tipo de cambio real", "multilateral"],
        "evitar": ["variacion", "brasil", "eeuu", "china", "euro", "zona euro"],
        "preferir": ["multilateral", "indice"],
        "universo": "BCRA — Índice de Tipo de Cambio Real Multilateral",
        "unidad": "Índice (17-dic-2015=100)",
    },
    # Prioridad 1.2: Depósitos del Gobierno en BC
