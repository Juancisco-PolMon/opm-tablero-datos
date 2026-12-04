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

VERSION_METODOLOGIA = "3.0.1"

SERIES_CRITICAS = {
    "base_monetaria",
    "m2_privado",
    "reservas_brutas",
    "depositos_tesoro_bcra",
    "ipc_general",
    "tc_mayorista",
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) OPM-Observatorio/3.0",
    "Accept": "application/json, text/csv, */*",
}


class VerifiedLegacySSLAdapter(HTTPAdapter):
    """Mantiene validación estricta de certificados y hostname, habilitando renegociación TLS si el servidor lo exige."""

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
    """Evita falsos positivos por subcadenas (ej. 'm2' dentro de 'tm20')."""
    if len(patron_norm) <= 3 and patron_norm.isalnum():
        return bool(re.search(rf"\b{re.escape(patron_norm)}\b", texto_norm))
    return patron_norm in texto_norm


# ==============================================================================
# 1. EXTRACCIÓN CON VALIDACIÓN DE METADATOS Y TLS VERIFICADO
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
            if len(s) >= min_obs and str(s.index.max()) >= min_end:
                s.name = nombre
                return s, sid_encontrado, titulo_encontrado, f"DatosGob ({sid_encontrado}: {titulo_encontrado[:45]})"
    except Exception as e:
        ultimo_err = str(e)
        print(f"[AVISO] Búsqueda fallida para {nombre}: {e}")

    return pd.Series(dtype=float, name=nombre), "", "", f"ERROR: {ultimo_err or 'sin observaciones'}"


def obtener_catalogo_bcra() -> dict:
    for ses in (session_std, session_bcra):
        for version in ("v4.0", "v3.0"):
            try:
                resp = ses.get(f"https://api.bcra.gob.ar/estadisticas/{version}/monetarias", timeout=12)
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
    min_valor_abs: float = None,
    desde: str = "2018-01-01",
    hasta: str = "2026-12-31",
) -> tuple[pd.Series, str, str, str]:
    """Devuelve (serie, id_str, desc_completa, origen_str) con bloqueo explícito de IDs inválidos."""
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

        return s, id_var, desc_raw, f"BCRA [id={id_var}: {desc_raw[:50]}]"

    return pd.Series(dtype=float), "", "", "ERROR: series candidatas BCRA sin datos"


def verificar_unidad_millones(s: pd.Series, nombre: str, alertas: list) -> pd.Series:
    """Valida orden de magnitud esperado en millones de pesos sin alteración silenciosa."""
    if s.empty:
        return s
    med = s.abs().median()
    if med > 1e9:
        alertas.append(f"ADVERTENCIA unidad [{nombre}]: mediana={med:,.0f} sugiere miles de pesos; revisar metadatos.")
    return s


# ==============================================================================
# 2. CATÁLOGO Y REGLAS DE SELECCIÓN DE SERIES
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
  def obtener_salarios_privado_registrado_indec(start_date: str = "2018-01-01") -> tuple[pd.Series, dict]:
    """
    Descarga y verifica la serie oficial del Índice de Salarios del Sector Privado Registrado (INDEC)
    desde la API de Series de Tiempo de Datos Argentina.
    Rechaza explícitamente Nivel General, Total Registrado o Sector Público.
    """
    url_search = "https://apis.datos.gob.ar/series/api/search/"
    url_series = "https://apis.datos.gob.ar/series/api/series/"

    serie_id_verificada = None
    meta_campo = {}

    try:
        resp_s = session_std.get(
            url_search,
            params={
                "q": "indice de salarios sector privado registrado",
                "dataset_source": "Instituto Nacional de Estadística y Censos (INDEC)",
                "limit": 25,
            },
            timeout=25,
        )
        resp_s.raise_for_status()
        resultados = resp_s.json().get("result", [])

        for item in resultados:
            field = item.get("field", {})
            titulo = str(field.get("title", "")).lower()
            desc = str(field.get("description", "")).lower()
            frec = str(field.get("frequency", "")).lower()
            texto = f"{titulo} {desc}"

            es_priv_reg = ("privado registrado" in texto) and ("salario" in texto)
            es_excluido = any(
                excl in texto
                for excl in ["nivel general", "total registrado", "sector público", "sector publico", "no registrado"]
            )
            es_mensual = ("mensual" in frec) or (frec == "")

            if es_priv_reg and not es_excluido and es_mensual:
                serie_id_verificada = field.get("id")
                meta_campo = field
                break

        if not serie_id_verificada:
            raise ValueError("No se encontró un ID oficial exclusivo de 'Sector privado registrado' en INDEC.")

        resp_d = session_std.get(
            url_series,
            params={
                "ids": serie_id_verificada,
                "start_date": start_date,
                "format": "json",
                "metadata": "full",
            },
            timeout=25,
        )
        resp_d.raise_for_status()
        payload = resp_d.json()

        # Revalidación estricta sobre la metadata devuelta por el endpoint /series/
        meta_full = (payload.get("meta") or [{}])[1].get("field", {}) if len(payload.get("meta", [])) > 1 else meta_campo
        titulo_final = str(meta_full.get("title", meta_campo.get("title", ""))).strip()
        if "privado registrado" not in titulo_final.lower() or "general" in titulo_final.lower():
            raise ValueError(f"Metadata inconsistente para {serie_id_verificada}: '{titulo_final}'")

        registros = {}
        for fila in payload.get("data", []):
            if len(fila) >= 2 and fila[1] is not None:
                fecha_dt = pd.to_datetime(fila[0]).to_period("M").to_timestamp()
                registros[fecha_dt] = float(fila[1])

        s_sal = pd.Series(registros, name="indice_salarios_priv_reg").sort_index()
        s_sal = s_sal[s_sal.index >= pd.to_datetime(start_date)]

        # Control de continuidad mensual (sin huecos internos)
        idx_esperado = pd.date_range(s_sal.index.min(), s_sal.index.max(), freq="MS")
        huecos = len(idx_esperado.difference(s_sal.index))
        estado = "ok" if huecos == 0 else "advertencia"

        return s_sal, {
            "id": serie_id_verificada,
            "nombre_completo": titulo_final,
            "fuente": "INDEC · Índice de Salarios (API Datos Argentina)",
            "universo": "Trabajadores asalariados registrados del sector privado (SIPA)",
            "unidad": meta_full.get("units", "Índice (Base octubre 2016 = 100)"),
            "moneda": "ARS (índice nominal)",
            "frecuencia": "Mensual",
            "clasificacion": "Índice",
            "estado": estado,
            "n_obs": int(s_sal.notna().sum()),
            "primera_obs": s_sal.index.min().strftime("%Y-%m-%d"),
            "ultima_obs": s_sal.index.max().strftime("%Y-%m-%d"),
            "ultimo_valor": round(float(s_sal.iloc[-1]), 2),
            "transformacion": "Deflactado por IPC Nacional Nivel General (INDEC) sobre meses coincidentes sin imputación.",
            "nota": f"Serie verificada contra catálogo oficial INDEC. Huecos mensuales detectados: {huecos}.",
        }

    except Exception as e:
        print(f"[ERROR] indice_salarios_priv_reg: {e}")
        return pd.Series(dtype=float, name="indice_salarios_priv_reg"), {
            "id": serie_id_verificada or "NO_VERIFICADO",
            "nombre_completo": "Índice de Salarios · Sector Privado Registrado (INDEC)",
            "fuente": "INDEC · API Datos Argentina",
            "universo": "Trabajadores asalariados registrados del sector privado",
            "unidad": "Índice (Base octubre 2016 = 100)",
            "moneda": "ARS (índice nominal)",
            "frecuencia": "Mensual",
            "clasificacion": "Índice",
            "estado": "pendiente",
            "n_obs": 0,
            "primera_obs": None,
            "ultima_obs": None,
            "ultimo_valor": None,
            "transformacion": "Sin transformación aplicada (serie no disponible o no verificada).",
            "nota": f"Bloqueado por control de calidad: {e}. No se sustituye por Nivel General.",
        }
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
        "bcra_kw": [
            ["tasa de politica monetaria"],
        ],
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
    "depositos_tesoro_bcra": {
        "tipo": "stock",
        "en_pesos": True,
        "solo_positivos": True,
        "min_valor_abs": 1000,
        "bcra_kw": [
            ["depositos", "gobierno nacional"],
            ["depositos", "tesoro nacional"],
            ["gobierno nacional", "depositos"],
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
        "universo": "BCRA — Depósitos del Gobierno Nacional en pesos",
        "unidad": "Millones de $",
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
        "universo": "Sector Privado No Financiero — Total préstamos en pesos",
        "unidad": "Millones de $",
    },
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
        "universo": "Factores de explicación de la BM — Sector externo (+ expansión / - absorción)",
        "unidad": "Millones de $",
    },
    "factor_bm_adelantos_tesoro": {
        "tipo": "flujo",
        "en_pesos": True,
        "solo_positivos": False,
        "bcra_kw": [
            ["adelantos transitorios", "tesoro nacional"],
            ["adelantos transitorios", "tesoro"],
            ["efecto monetario", "adelantos transitorios"],
        ],
        "bcra_evitar": ["resto", "variacion", "%", "depositos", "prestamos", "deuda"],
        "gob_ids": ["174.2_SEC_PUB_0_0_15", "331.3_SECTOR_PUBLICO_0_M_15"],
        "query": "factores de explicacion base monetaria adelantos transitorios tesoro",
        "requerir": ["adelantos"],
        "evitar": ["resto", "variacion", "porcentaje", "deuda"],
        "preferir": ["tesoro", "adelantos transitorios", "base monetaria"],
        "universo": "Factores de explicación de la BM — Adelantos transitorios al Tesoro Nacional (no incluye transferencias de utilidades ni operaciones de títulos)",
        "unidad": "Millones de $",
    },
    "factor_bm_bcra": {
        "tipo": "flujo",
        "en_pesos": True,
        "solo_positivos": False,
        "ids_bloqueados": {"154"},
        "bcra_kw": [
            ["operaciones con el sistema financiero"],
            ["regulacion monetaria"],
            ["operaciones de mercado abierto"],
            ["lefi"],
            ["pases", "leliq"],
            ["titulos", "bcra"],
            ["otras operaciones", "base monetaria"],
        ],
        "bcra_evitar": ["pases activos", "variacion", "%", "stock", "tasa", "interes", "depositos", "prestamos"],
        "gob_ids": ["174.2_SIS_FIN_0_0_15", "331.3_SISTEMA_FINANCIERO_0_M_15", "174.2_OTR_OPE_0_0_15"],
        "query": "factores de explicacion de la base monetaria sistema financiero",
        "requerir": ["sistema financiero"],
        "evitar": ["variacion", "porcentaje", "depositos", "prestamos"],
        "preferir": ["base monetaria", "explicacion", "factores"],
        "universo": "Factores de explicación de la BM — Operaciones con el sistema financiero / regulación monetaria (+ expansión / - absorción)",
        "unidad": "Millones de $",
    },
    "rem_inflacion_12m": {
        "tipo": "stock",
        "en_pesos": False,
        "solo_positivos": False,
        "bcra_kw": [
            ["inflacion esperada", "12 meses"],
            ["rem", "12 meses"],
            ["expectativas de inflacion", "12 meses"],
        ],
        "bcra_evitar": ["mensual", "interanual corriente", "nucleo"],
        "gob_ids": ["430.1_MEDIANA_IP_12_M_0_0_27", "430.1_PROMEDIO_IP_12_M_0_0_28"],
        "query": "rem inflacion proximos 12 meses mediana",
        "requerir": ["12 meses"],
        "evitar": ["mensual", "nucleo", "tipo de cambio"],
        "preferir": ["mediana", "inflacion", "rem"],
        "universo": "REM BCRA — Mediana de expectativa de inflación próximos 12 meses",
        "unidad": "% i.a.",
    },
    "morosidad_sistema": {
        "tipo": "stock",
        "en_pesos": False,
        "solo_positivos": True,
        "bcra_kw": [
            ["irregularidad", "sector privado"],
            ["cartera irregular", "sector privado"],
        ],
        "bcra_evitar": ["variacion", "monto", "hipotecarios", "prendarios", "personales", "tarjetas"],
        "gob_ids": ["89.2_IR_CAR_PR_0_M_26"],
        "query": "irregularidad cartera sector privado",
        "requerir": ["irregular"],
        "evitar": ["variacion", "monto", "hipotecarios", "prendarios"],
        "preferir": ["privado", "total", "porcentaje"],
        "universo": "Entidades financieras — Irregularidad de financiaciones al sector privado",
        "unidad": "%",
    },
}


# ==============================================================================
# 3. CÁLCULOS ANALÍTICOS UNIFICADOS
# ==============================================================================

def calcular_tasas_reales_completas(
    tna_pct: pd.Series,
    ipc_nivel: pd.Series,
    prefijo: str,
    rem_12m_pct: pd.Series = None,
) -> pd.DataFrame:
    """
    Calcula y distingue explícitamente:
    - *_real_mensual_tna: anualización lineal equivalente a TNA (r_m * 12)
    - *_real_mensual_tea: capitalización efectiva anual ((1 + r_m)^12 - 1)
    - *_real_ma3_tna / *_real_ma3_tea: medias móviles de 3 meses consecutivos
    - *_real_interanual: tasa efectiva anual contra inflación interanual 12m
    - *_real_exante: solo cuando rem_12m_pct tiene observaciones válidas
    """
    idx = tna_pct.index
    tna = pd.to_numeric(tna_pct, errors="coerce") / 100.0
    i_m = tna / 12.0
    i_ea = (1.0 + i_m) ** 12 - 1.0

    s_ipc = pd.to_numeric(ipc_nivel, errors="coerce").reindex(idx)
    pi_m = s_ipc.pct_change(1, fill_method=None)
    pi_12m = s_ipc.pct_change(12, fill_method=None)

    r_m = (1.0 + i_m) / (1.0 + pi_m) - 1.0
    tasa_mens_tna = (r_m * 12.0) * 100.0
    tasa_mens_tea = ((1.0 + r_m) ** 12 - 1.0) * 100.0

    tasa_ma3_tna = tasa_mens_tna.rolling(3, min_periods=3).mean()
    tasa_ma3_tea = tasa_mens_tea.rolling(3, min_periods=3).mean()
    tasa_interanual = ((1.0 + i_ea) / (1.0 + pi_12m) - 1.0) * 100.0

    if rem_12m_pct is not None and pd.to_numeric(rem_12m_pct, errors="coerce").notna().any():
        rem_12m = pd.to_numeric(rem_12m_pct, errors="coerce").reindex(idx) / 100.0
        tasa_exante = ((1.0 + i_ea) / (1.0 + rem_12m) - 1.0) * 100.0
    else:
        tasa_exante = pd.Series(np.nan, index=idx)

    return pd.DataFrame(
        {
            f"{prefijo}_real_mensual_tna": tasa_mens_tna,
            f"{prefijo}_real_mensual_tea": tasa_mens_tea,
            f"{prefijo}_real_ma3_tna": tasa_ma3_tna,
            f"{prefijo}_real_ma3_tea": tasa_ma3_tea,
            f"{prefijo}_real_interanual": tasa_interanual,
            f"{prefijo}_real_exante": tasa_exante,
        },
        index=idx,
    )


def obtener_tasa_tamar_pura(catalogo_bcra: dict, start_date: str, hoy: str) -> tuple[pd.Series, pd.Series, dict]:
    """Descarga TAMAR pura sin empalme histórico con BADLAR."""
    s_tamar, id_t, desc_t, orig_tamar = descargar_bcra_directo(
        catalogo_bcra,
        grupos_palabras=[["tamar", "privados"], ["tamar"]],
        evitar_palabras=["variacion", "monto", "volumen", "dolares"],
        solo_positivos=True,
        desde=start_date,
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
            start_date=start_date,
            min_obs=1,
            max_start="2026-12-01",
            min_end="2024-10-01",
        )

    tamar_prom = s_tamar.resample("MS").mean() if not s_tamar.empty else pd.Series(dtype=float)
    tamar_fin = s_tamar.resample("MS").last() if not s_tamar.empty else pd.Series(dtype=float)

    if not tamar_prom.empty:
        meta = {
            "id": id_t or "N/D",
            "nombre_completo": f"TAMAR pura sin empalme ({desc_t or 's/d'})",
            "fuente": "BCRA / DatosGob",
            "universo": "Depósitos a plazo fijo mayoristas en pesos (30–35 días)",
            "unidad": "% TNA",
            "estado": "ok",
            "n_obs": int(tamar_prom.notna().sum()),
            "primera_obs": tamar_prom.dropna().index.min().strftime("%Y-%m-%d"),
            "ultima_obs": tamar_prom.dropna().index.max().strftime("%Y-%m-%d"),
            "ultimo_valor": round(float(tamar_prom.dropna().iloc[-1]), 2),
            "nota": f"{orig_tamar} (sin empalme histórico BADLAR)",
        }
    else:
        meta = {
            "id": "",
            "nombre_completo": "TAMAR pura sin empalme",
            "fuente": "BCRA / DatosGob",
            "universo": "Depósitos a plazo fijo mayoristas en pesos",
            "unidad": "% TNA",
            "estado": "advertencia",
            "n_obs": 0,
            "primera_obs": None,
            "ultima_obs": None,
            "ultimo_valor": None,
            "nota": "Sin observaciones TAMAR disponibles",
        }
    return tamar_prom, tamar_fin, meta

def obtener_ipc_eeuu_fred(start_date: str = "2018-01-01") -> tuple[pd.Series, dict]:
    """Descarga IPC de EE.UU. (CUSR0000SA0) desde la API oficial del BLS con respaldo en FRED."""
    anio_inicio = str(pd.to_datetime(start_date).year)
    anio_fin = str(pd.Timestamp.today().year)
    try:
        resp = session_std.post(
            "https://api.bls.gov/publicAPI/v1/timeseries/data/",
            json={"seriesid": ["CUSR0000SA0"], "startyear": anio_inicio, "endyear": anio_fin},
            timeout=25,
        )
        resp.raise_for_status()
        payload = resp.json()
        series_list = payload.get("Results", {}).get("series", [])
        if series_list and series_list[0].get("data"):
            registros = []
            for row in series_list[0]["data"]:
                periodo = row.get("period", "")
                if periodo.startswith("M") and periodo != "M13":
                    fecha_str = f"{row['year']}-{periodo[1:]}-01"
                    registros.append((pd.to_datetime(fecha_str), float(row["value"])))
            if registros:
                s_us = pd.Series(dict(registros)).sort_index()
                s_us = s_us[s_us.index >= pd.to_datetime(start_date)]
                return s_us, {
                    "id": "CUSR0000SA0 (BLS)",
                    "nombre_completo": "Consumer Price Index for All Urban Consumers: All Items (U.S. City Average, SA)",
                    "fuente": "U.S. Bureau of Labor Statistics (API oficial)",
                    "universo": "Precios al consumidor EE.UU. (desestacionalizado)",
                    "unidad": "Índice (1982-1984=100)",
                    "estado": "ok",
                    "n_obs": int(s_us.notna().sum()),
                    "primera_obs": s_us.index.min().strftime("%Y-%m-%d"),
                    "ultima_obs": s_us.index.max().strftime("%Y-%m-%d"),
                    "ultimo_valor": round(float(s_us.iloc[-1]), 3),
                    "nota": "Fuente primaria oficial de CPIAUCSL; utilizado para TCR bilateral Argentina–EE.UU.",
                }
    except Exception as e:
        print(f"[AVISO] API BLS CUSR0000SA0: {e}")

    try:
        resp = session_std.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL", timeout=20)
        resp.raise_for_status()
        df_us = pd.read_csv(io.StringIO(resp.text))
        col_fecha, col_val = df_us.columns[0], df_us.columns[1]
        df_us[col_fecha] = pd.to_datetime(df_us[col_fecha], errors="coerce")
        df_us[col_val] = pd.to_numeric(df_us[col_val], errors="coerce")
        df_us = df_us.dropna().set_index(col_fecha).sort_index()
        s_us = df_us[col_val].resample("MS").last()
        s_us = s_us[s_us.index >= pd.to_datetime(start_date)]
        if not s_us.empty:
            return s_us, {
                "id": "CPIAUCSL",
                "nombre_completo": "Consumer Price Index for All Urban Consumers (FRED)",
                "fuente": "FRED / BLS",
                "universo": "Precios al consumidor EE.UU. (desestacionalizado)",
                "unidad": "Índice (1982-1984=100)",
                "estado": "ok",
                "n_obs": int(s_us.notna().sum()),
                "primera_obs": s_us.index.min().strftime("%Y-%m-%d"),
                "ultima_obs": s_us.index.max().strftime("%Y-%m-%d"),
                "ultimo_valor": round(float(s_us.iloc[-1]), 3),
                "nota": "Utilizado exclusivamente para TCR bilateral Argentina–EE.UU.",
            }
    except Exception as e:
        print(f"[AVISO] Fallback FRED CPIAUCSL: {e}")

    return pd.Series(dtype=float), {
        "id": "CUSR0000SA0",
        "nombre_completo": "IPC Estados Unidos (BLS / FRED)",
        "fuente": "U.S. Bureau of Labor Statistics",
        "universo": "Precios al consumidor EE.UU.",
        "unidad": "Índice",
        "estado": "pendiente",
        "n_obs": 0,
        "primera_obs": None,
        "ultima_obs": None,
        "ultimo_valor": None,
        "nota": "Sin conexión con BLS/FRED; se publica TC mayorista deflactado por IPC local.",
    }



def obtener_dolares_financieros(start_date: str = "2018-01-01") -> tuple[dict, dict]:
    """Descarga series históricas de CCL y MEP."""
    series_fx = {}
    endpoints = {
        "tc_ccl": "https://api.argentinadatos.com/v1/cotizaciones/dolares/contadoconliqui",
        "tc_mep": "https://api.argentinadatos.com/v1/cotizaciones/dolares/bolsa",
    }

    for clave, url in endpoints.items():
        try:
            resp = session_std.get(url, timeout=20)
            resp.raise_for_status()
            registros = resp.json()
            if not registros:
                continue
            df_fx = pd.DataFrame(registros)
            if "fecha" not in df_fx.columns or "venta" not in df_fx.columns:
                continue
            df_fx["fecha"] = pd.to_datetime(df_fx["fecha"], errors="coerce")
            df_fx["venta"] = pd.to_numeric(df_fx["venta"], errors="coerce")
            df_fx = df_fx.dropna(subset=["fecha", "venta"]).drop_duplicates(subset=["fecha"]).set_index("fecha").sort_index()
            df_fx = df_fx[df_fx.index >= pd.to_datetime(start_date)]
            if not df_fx.empty:
                series_fx[f"{clave}_prom"] = df_fx["venta"].resample("MS").mean()
                series_fx[f"{clave}_fin"] = df_fx["venta"].resample("MS").last()
        except Exception as e:
            print(f"[AVISO] No se pudo descargar {clave}: {e}")

    if "tc_ccl_prom" in series_fx and not series_fx["tc_ccl_prom"].empty:
        s_ref = series_fx["tc_ccl_prom"].dropna()
        meta = {
            "id": "CCL_MEP_ARGENTINADATOS",
            "nombre_completo": "Cotizaciones históricas Dólar CCL y MEP (venta)",
            "fuente": "ArgentinaDatos / Mercado",
            "universo": "Tipo de cambio implícito financiero",
            "unidad": "$ por USD",
            "estado": "ok",
            "n_obs": int(s_ref.notna().sum()),
            "primera_obs": s_ref.index.min().strftime("%Y-%m-%d"),
            "ultima_obs": s_ref.index.max().strftime("%Y-%m-%d"),
            "ultimo_valor": round(float(s_ref.iloc[-1]), 2),
            "nota": "Brecha calculada sobre TC mayorista BCRA (Com. A 3500)",
        }
    else:
        meta = {
            "id": "",
            "nombre_completo": "Brecha cambiaria CCL / MEP vs. tipo de cambio mayorista",
            "fuente": "ArgentinaDatos / Mercado",
            "universo": "Tipo de cambio implícito financiero",
            "unidad": "%",
            "estado": "pendiente",
            "n_obs": 0,
            "primera_obs": None,
            "ultima_obs": None,
            "ultimo_valor": None,
            "nota": "Sin respuesta del endpoint de dólares financieros",
        }
    return series_fx, meta


def validar_panel(df: pd.DataFrame, fuentes_detalle: dict) -> list[str]:
    """Ejecuta controles automáticos de integridad temporal, identidades contables y rangos."""
    alertas = []
    if df.empty:
        return ["ERROR crítico: DataFrame vacío."]

    if not df.index.is_unique:
        alertas.append("ERROR crítico: fechas duplicadas en el índice mensual.")
    esperado = pd.date_range(df.index.min(), df.index.max(), freq="MS")
    if len(esperado) != len(df.index):
        alertas.append(f"ADVERTENCIA continuidad: {len(df.index)} filas vs {len(esperado)} meses calendario esperados.")

    if {"multiplicador_m2", "m2_privado_fin", "base_monetaria_fin"}.issubset(df.columns):
        mask = (
            df["multiplicador_m2"].notna()
            & df["m2_privado_fin"].notna()
            & df["base_monetaria_fin"].notna()
            & (df["base_monetaria_fin"] != 0)
        )
        if mask.any():
            esperado_mult = df.loc[mask, "m2_privado_fin"] / df.loc[mask, "base_monetaria_fin"]
            diff_max = (df.loc[mask, "multiplicador_m2"] - esperado_mult).abs().max()
            if diff_max > 0.05:
                alertas.append(f"ADVERTENCIA identidad multiplicador_m2: desvío máx {diff_max:.4f}.")

    if "prestamos_sobre_depositos_privados" in df.columns:
        fuera = df["prestamos_sobre_depositos_privados"].dropna()
        fuera = fuera[(fuera < 0) | (fuera > 150)]
        if not fuera.empty:
            alertas.append(f"ADVERTENCIA rango prestamos_sobre_depositos_privados: {len(fuera)} obs fuera de [0, 150]%.")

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
    alertas_previas = []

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
                "universo": cfg["universo"],
                "unidad": cfg["unidad"],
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
                "universo": cfg["universo"],
                "unidad": cfg["unidad"],
                "estado": "error" if nombre in SERIES_CRITICAS else "advertencia",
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
            ids_bloqueados=cfg.get("ids_bloqueados"),
            solo_positivos=cfg.get("solo_positivos", False),
            min_valor_abs=cfg.get("min_valor_abs"),
            desde=start_date,
            hasta=hoy,
        )
        fuente_usada = "BCRA API"
        es_fallback = False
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
                es_fallback = True

        if not s_raw.empty:
            if cfg.get("en_pesos"):
                s_raw = verificar_unidad_millones(s_raw, nombre, alertas_previas)

            estado_serie = "advertencia" if (nombre == "depositos_tesoro_bcra" and es_fallback) else "ok"

            if cfg.get("tipo") == "flujo":
                s_mes = s_raw.resample("MS").sum(min_count=1)
                series_dict[f"{nombre}_mes"] = s_mes
                ult_val = float(s_mes.dropna().iloc[-1])
                fuentes_detalle[nombre] = {
                    "id": sid,
                    "nombre_completo": desc_full,
                    "fuente": fuente_usada,
                    "universo": cfg["universo"],
                    "unidad": cfg["unidad"],
                    "estado": estado_serie,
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
                    "universo": cfg["universo"],
                    "unidad": cfg["unidad"],
                    "estado": estado_serie,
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
                "universo": cfg["universo"],
                "unidad": cfg["unidad"],
                "estado": "error" if es_critica else "pendiente",
                "n_obs": 0,
                "primera_obs": None,
                "ultima_obs": None,
                "ultimo_valor": None,
                "nota": origen,
            }
        print(f"[{nombre}] -> {fuentes_detalle[nombre]['estado']} ({fuentes_detalle[nombre]['ultima_obs']})")
        time.sleep(0.15)

    # 3. Tasa pasiva TAMAR pura (sin empalme con BADLAR)
    pf_prom, pf_fin, meta_pf = obtener_tasa_tamar_pura(catalogo_bcra, start_date=start_date, hoy=hoy)
    if not pf_prom.empty:
        series_dict["tasa_plazo_fijo_prom"] = pf_prom
        series_dict["tasa_plazo_fijo_fin"] = pf_fin
    fuentes_detalle["tasa_plazo_fijo"] = meta_pf

    # 4. IPC EE.UU. (FRED / fallback) y Dólares financieros (CCL / MEP)
    s_ipc_us, meta_ipc_us = obtener_ipc_eeuu_fred(start_date=start_date)
    if not s_ipc_us.empty:
        series_dict["ipc_eeuu"] = s_ipc_us
    fuentes_detalle["ipc_eeuu"] = meta_ipc_us
    print(f"[ipc_eeuu] -> {meta_ipc_us['estado']} ({meta_ipc_us['ultima_obs']})")

    series_fx, meta_brecha = obtener_dolares_financieros(start_date=start_date)
    series_dict.update(series_fx)
    fuentes_detalle["brecha_cambiaria"] = meta_brecha
    print(f"[brecha_cambiaria] -> {meta_brecha['estado']} ({meta_brecha['ultima_obs']})")

    # 5. Consolidación en calendario mensual continuo
    df_raw = pd.DataFrame(series_dict)
    df_raw.index = pd.to_datetime(df_raw.index)
    df_raw = df_raw.sort_index()
    if not df_raw.empty:
        idx_continuo = pd.date_range(df_raw.index.min(), df_raw.index.max(), freq="MS")
        df = df_raw.reindex(idx_continuo)
    else:
        df = df_raw
    df.index.name = "fecha"

    columnas_base = list(SERIES_INDEC_CONFIG.keys()) + ["tasa_plazo_fijo_prom", "tasa_plazo_fijo_fin", "ipc_eeuu"]
    for k, cfg in SERIES_BCRA_CONFIG.items():
        if cfg.get("tipo") == "flujo":
            columnas_base.append(f"{k}_mes")
        else:
            columnas_base.extend([f"{k}_prom", f"{k}_fin"])

    for col in columnas_base:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Saldos reales (Base 100 al inicio de la serie)
    m2_real_raw = df["m2_privado_prom"] / df["ipc_general"]
    df["m2_priv_real"] = (m2_real_raw / m2_real_raw.dropna().iloc[0]) * 100 if not m2_real_raw.dropna().empty else np.nan
    df["m2_real_yoy"] = df["m2_priv_real"].pct_change(12, fill_method=None) * 100

    bm_real_raw = df["base_monetaria_prom"] / df["ipc_general"]
    df["bm_real"] = (bm_real_raw / bm_real_raw.dropna().iloc[0]) * 100 if not bm_real_raw.dropna().empty else np.nan
    df["bm_real_yoy"] = df["bm_real"].pct_change(12, fill_method=None) * 100

    cred_real_raw = df["prestamos_privado_pesos_prom"] / df["ipc_general"]
    df["credito_priv_real"] = (cred_real_raw / cred_real_raw.dropna().iloc[0]) * 100 if not cred_real_raw.dropna().empty else np.nan
    df["credito_real_yoy"] = df["credito_priv_real"].pct_change(12, fill_method=None) * 100

    sal_real_raw = df["indice_salarios_registrado"] / df["ipc_general"]
    df["salario_real_registrado"] = (sal_real_raw / sal_real_raw.dropna().iloc[0]) * 100 if not sal_real_raw.dropna().empty else np.nan
    df["salario_real_registrado_yoy"] = df["salario_real_registrado"].pct_change(12, fill_method=None) * 100
    df["salario_real"] = df["salario_real_registrado"]

    df["brecha_remonetizacion_ia"] = (
        df["m2_priv_real"].pct_change(12, fill_method=None)
        - df["emae_se"].pct_change(12, fill_method=None)
    ) * 100

    # Ratios con universo institucional homogéneo y misma convención temporal
    df["multiplicador_m2"] = df["m2_privado_fin"] / df["base_monetaria_fin"]
    df["colchon_tesoro_bm"] = (df["depositos_tesoro_bcra_fin"] / df["base_monetaria_fin"]) * 100.0
    df["prestamos_sobre_depositos_privados"] = (
        df["prestamos_privado_pesos_prom"] / df["depositos_privados_pesos_total_prom"]
    ) * 100.0
    df["prestamos_sobre_depositos"] = df["prestamos_sobre_depositos_privados"]
    df["prestamos_sobre_m2"] = (df["prestamos_privado_pesos_prom"] / df["m2_privado_prom"]) * 100.0

    # Tasas reales unificadas por instrumento (TAMAR y Adelantos) con distinción TNA eq. vs TEA
    df["spread_tasas"] = df["tasa_adelantos_prom"] - df["tasa_plazo_fijo_prom"]

    rem_serie = (
        df["rem_inflacion_12m_prom"]
        if "rem_inflacion_12m_prom" in df.columns and df["rem_inflacion_12m_prom"].notna().any()
        else None
    )

    df_tamar_real = calcular_tasas_reales_completas(
        tna_pct=df["tasa_plazo_fijo_prom"],
        ipc_nivel=df["ipc_general"],
        prefijo="tamar",
        rem_12m_pct=rem_serie,
    )
    df_adelantos_real = calcular_tasas_reales_completas(
        tna_pct=df["tasa_adelantos_prom"],
        ipc_nivel=df["ipc_general"],
        prefijo="adelantos",
        rem_12m_pct=rem_serie,
    )
    for extra_df in (df_tamar_real, df_adelantos_real):
        for col_r in extra_df.columns:
            df[col_r] = extra_df[col_r]

    df["tasa_real_mensual_tna"] = df["tamar_real_mensual_tna"]
    df["tasa_real_mensual_tea"] = df["tamar_real_mensual_tea"]
    df["tasa_real_mensual_anualizada"] = df["tamar_real_mensual_tna"]
    df["tasa_real_ma3"] = df["tamar_real_ma3_tna"]
    df["tasa_real_interanual"] = df["tamar_real_interanual"]
    df["tasa_real_exante"] = df["tamar_real_exante"]

    # Brecha cambiaria CCL y MEP (%)
    for col_fx in ["tc_ccl_prom", "tc_ccl_fin", "tc_mep_prom", "tc_mep_fin"]:
        if col_fx not in df.columns:
            df[col_fx] = np.nan
        df[col_fx] = pd.to_numeric(df[col_fx], errors="coerce")
    df["brecha_ccl"] = ((df["tc_ccl_prom"] / df["tc_mayorista_prom"]) - 1.0) * 100.0
    df["brecha_mep"] = ((df["tc_mep_prom"] / df["tc_mayorista_prom"]) - 1.0) * 100.0

    # Separar explícitamente ITCRM oficial, TCR bilateral EE.UU. y TC deflactado por IPC local
    tc_def_local = df["tc_mayorista_prom"] / df["ipc_general"]
    if not tc_def_local.dropna().empty:
        df["tc_mayorista_deflactado_ipc"] = (tc_def_local / tc_def_local.dropna().iloc[0]) * 100.0
    else:
        df["tc_mayorista_deflactado_ipc"] = np.nan

    if df["ipc_eeuu"].notna().any():
        tcr_us = (df["tc_mayorista_prom"] * df["ipc_eeuu"]) / df["ipc_general"]
        df["tcr_bilateral_eeuu"] = (tcr_us / tcr_us.dropna().iloc[0]) * 100.0 if not tcr_us.dropna().empty else np.nan
    else:
        df["tcr_bilateral_eeuu"] = np.nan

    if df["itcrm_prom"].notna().any():
        df["itcrm_es_proxy"] = False
        df["itcrm_metodo"] = "ITCRM oficial BCRA"
    elif df["tcr_bilateral_eeuu"].notna().any():
        df["itcrm_prom"] = df["tcr_bilateral_eeuu"]
        df["itcrm_fin"] = df["tcr_bilateral_eeuu"]
        df["itcrm_es_proxy"] = True
        df["itcrm_metodo"] = "Proxy TCR Bilateral Argentina–EE.UU. (TC mayorista × CPIAUCSL / IPC Nacional)"
        fuentes_detalle["itcrm"] = {
            "id": "PROXY_TCR_BILATERAL_EEUU",
            "nombre_completo": "Proxy Tipo de Cambio Real Bilateral Argentina–EE.UU. (con CPIAUCSL)",
            "fuente": "BCRA / INDEC / FRED",
            "universo": "Bilateral Argentina–EE.UU.",
            "unidad": "Índice (Base inicio=100)",
            "estado": "advertencia",
            "n_obs": int(df["itcrm_prom"].notna().sum()),
            "primera_obs": df["itcrm_prom"].dropna().index.min().strftime("%Y-%m-%d"),
            "ultima_obs": df["itcrm_prom"].dropna().index.max().strftime("%Y-%m-%d"),
            "ultimo_valor": round(float(df["itcrm_prom"].dropna().iloc[-1]), 2),
            "nota": "ITCRM multilateral sin datos; se utiliza TCR bilateral genuino con IPC EE.UU.",
        }
    else:
        df["itcrm_prom"] = df["tc_mayorista_deflactado_ipc"]
        df["itcrm_fin"] = df["tc_mayorista_deflactado_ipc"]
        df["itcrm_es_proxy"] = True
        df["itcrm_metodo"] = "Tipo de cambio mayorista deflactado por IPC argentino (sin IPC externo)"
        fuentes_detalle["itcrm"] = {
            "id": "TC_DEFLACTADO_IPC_AR",
            "nombre_completo": "Tipo de cambio mayorista deflactado por IPC argentino",
            "fuente": "BCRA / INDEC",
            "universo": "TC nominal Com. A 3500 / IPC Nacional (sin precios externos)",
            "unidad": "Índice (Base inicio=100)",
            "estado": "advertencia",
            "n_obs": int(df["itcrm_prom"].notna().sum()),
            "primera_obs": df["itcrm_prom"].dropna().index.min().strftime("%Y-%m-%d") if df["itcrm_prom"].notna().any() else None,
            "ultima_obs": df["itcrm_prom"].dropna().index.max().strftime("%Y-%m-%d") if df["itcrm_prom"].notna().any() else None,
            "ultimo_valor": round(float(df["itcrm_prom"].dropna().iloc[-1]), 2) if df["itcrm_prom"].notna().any() else None,
            "nota": "Sin ITCRM ni IPC externo; muestra únicamente TC mayorista deflactado por IPC local.",
        }

    # Precios relativos Bienes / Servicios (Base 100 en enero 2018 o primer dato)
    ratio_bs = df["ipc_bienes"] / df["ipc_servicios"]
    if not ratio_bs.dropna().empty:
        base_r = (
            ratio_bs.loc["2018-01-01"]
            if "2018-01-01" in ratio_bs.index and pd.notna(ratio_bs.loc["2018-01-01"])
            else ratio_bs.dropna().iloc[0]
        )
        df["ratio_bienes_servicios"] = (ratio_bs / base_r) * 100.0
    else:
        df["ratio_bienes_servicios"] = np.nan

    # Conciliación estricta de Base Monetaria SIN fillna(0)
    factores_cols = ["factor_bm_externo_mes", "factor_bm_adelantos_tesoro_mes", "factor_bm_bcra_mes"]
    for f_col in factores_cols:
        if f_col not in df.columns:
            df[f_col] = np.nan
    df["factor_bm_tesoro_mes"] = df["factor_bm_adelantos_tesoro_mes"]

    df["variacion_bm_mes"] = df["base_monetaria_fin"].diff(1)
    df["cobertura_factores_bm"] = df[factores_cols].notna().sum(axis=1)
    df["conciliacion_bm_completa"] = df["variacion_bm_mes"].notna() & (df["cobertura_factores_bm"] == 3)
    suma_estricta = df["factor_bm_externo_mes"] + df["factor_bm_adelantos_tesoro_mes"] + df["factor_bm_bcra_mes"]
    df["factor_bm_otros_mes"] = np.where(df["conciliacion_bm_completa"], df["variacion_bm_mes"] - suma_estricta, np.nan)

    # Marca de mes parcial
    insumos_clave = ["base_monetaria_fin", "m2_privado_fin", "ipc_general", "reservas_brutas_fin"]
    df["mes_parcial"] = df[insumos_clave].isna().any(axis=1)

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(how="all")
    alertas = alertas_previas + validar_panel(df, fuentes_detalle)
    return df, fuentes_detalle, alertas


def exportar_diccionario_variables(path: str = "diccionario_variables.csv"):
    filas = [
        ("fecha", "Primer día de cada mes (YYYY-MM-DD)", "t", "Fecha", "Calendario mensual", "Panel OPM"),
        ("mes_parcial", "True si falta algún insumo clave en el mes", "any(isna)", "Booleano", "Insumos clave", "ETL OPM"),
        ("colchon_tesoro_bm", "Depósitos Gobierno Nacional en BCRA / Base Monetaria", "Dep_Gob_fin / BM_fin * 100", "%", "Stocks fin de mes", "BCRA"),
        ("m2_priv_real", "M2 Privado deflactado por IPC Nacional", "(M2_priv_prom / IPC) base 100", "Índice", "Sector privado", "BCRA / INDEC"),
        ("bm_real", "Base Monetaria deflactada por IPC Nacional", "(BM_prom / IPC) base 100", "Índice", "BCRA", "BCRA / INDEC"),
        ("credito_priv_real", "Préstamos al sector privado en $ deflactados por IPC", "(Prestamos_priv / IPC) base 100", "Índice", "Sector privado", "BCRA / INDEC"),
        ("prestamos_sobre_depositos_privados", "Préstamos sector privado en $ / Depósitos sector privado en $ (Stata: prest_sobre_dep_priv)", "Prestamos_priv_prom / Dep_priv_prom * 100", "%", "Sector privado no financiero", "BCRA"),
        ("tasa_plazo_fijo_prom", "TAMAR pura sin empalme histórico (promedio mensual)", "Promedio mensual diario", "% TNA", "Plazo fijo mayorista", "BCRA"),
        ("tamar_real_mensual_tna", "Tasa real mensual TAMAR anualizada linealmente (TNA eq.)", "((1+i_m)/(1+pi_m)-1)*12*100", "% TNA eq.", "TAMAR / IPC", "BCRA / INDEC"),
        ("tamar_real_mensual_tea", "Tasa real mensual TAMAR capitalizada (TEA)", "(((1+i_m)/(1+pi_m))^12 - 1)*100", "% TEA", "TAMAR / IPC", "BCRA / INDEC"),
        ("tamar_real_ma3_tna", "Media móvil 3 meses de tasa real mensual TAMAR (TNA eq.)", "Rolling(3).mean()", "% TNA eq.", "TAMAR / IPC", "BCRA / INDEC"),
        ("tamar_real_interanual", "Tasa efectiva anual TAMAR vs. inflación interanual 12m", "((1+i_ea)/(1+pi_12m)-1)*100", "% EA", "TAMAR / IPC", "BCRA / INDEC"),
        ("tamar_real_exante", "Tasa efectiva anual TAMAR vs. REM 12m (NaN sin REM)", "((1+i_ea)/(1+rem_12m)-1)*100", "% EA", "TAMAR / REM", "BCRA"),
        ("adelantos_real_ma3_tna", "Media móvil 3 meses de tasa real de adelantos (TNA eq.)", "Rolling(3).mean()", "% TNA eq.", "Adelantos / IPC", "BCRA / INDEC"),
        ("salario_real_registrado", "Índice de salarios sector privado registrado deflactado por IPC", "(Sal_reg / IPC) base 100", "Índice", "Sector privado registrado", "INDEC"),
        ("tcr_bilateral_eeuu", "Tipo de cambio real bilateral Argentina–EE.UU.", "(TC_may * CPIAUCSL / IPC_AR) base 100", "Índice", "Bilateral EE.UU.", "BCRA / INDEC / FRED"),
        ("tc_mayorista_deflactado_ipc", "TC mayorista deflactado por IPC argentino (sin precios externos)", "(TC_may / IPC_AR) base 100", "Índice", "Doméstico", "BCRA / INDEC"),
        ("itcrm_prom", "ITCRM oficial BCRA (o proxy explícito según itcrm_metodo)", "Según itcrm_metodo", "Índice", "Multilateral / Proxy", "BCRA / OPM"),
        ("ratio_bienes_servicios", "Cociente entre niveles de IPC Bienes e IPC Servicios", "(IPC_Bienes / IPC_Servicios) base 100", "Índice", "Total Nacional", "INDEC"),
        ("factor_bm_externo_mes", "Variación mensual de BM explicada por sector externo (+ expansión / - absorción)", "Suma flujos mensuales", "Millones de $", "BCRA", "BCRA"),
        ("factor_bm_adelantos_tesoro_mes", "Variación mensual de BM por adelantos transitorios al Tesoro (+ expansión)", "Suma flujos mensuales", "Millones de $", "BCRA / Tesoro", "BCRA"),
        ("factor_bm_bcra_mes", "Variación mensual de BM por operaciones con el sistema financiero (+ expansión / - absorción)", "Suma flujos mensuales", "Millones de $", "BCRA", "BCRA"),
        ("cobertura_factores_bm", "Cantidad de factores principales de BM disponibles en el mes (0 a 3)", "Conteo no nulos", "Entero", "Control calidad", "ETL OPM"),
        ("conciliacion_bm_completa", "True solo si dBM y los 3 factores principales están observados", "cobertura == 3", "Booleano", "Control calidad", "ETL OPM"),
        ("factor_bm_otros_mes", "Residual de conciliación de BM (solo calculado si conciliacion_bm_completa=True)", "dBM - (Ext + Adel + BCRA)", "Millones de $", "BCRA", "ETL OPM"),
        ("brecha_ccl", "Brecha cambiaria entre Dólar CCL y TC Mayorista", "(CCL / TC_may - 1)*100", "%", "Mercado / MULC", "Mercado / BCRA"),
        ("brecha_mep", "Brecha cambiaria entre Dólar MEP y TC Mayorista", "(MEP / TC_may - 1)*100", "%", "Mercado / MULC", "Mercado / BCRA"),
    ]
    pd.DataFrame(
        filas,
        columns=["variable", "definicion", "formula", "unidad", "universo", "fuente"],
    ).to_csv(path, index=False, encoding="utf-8")


# ==============================================================================
# 4. EXPORTACIÓN CON CORTE ESTRICTO
# ==============================================================================

if __name__ == "__main__":
    permitir_parcial = "--permitir-parcial" in sys.argv or os.environ.get("OPM_ALLOW_PARTIAL") == "1"

    panel, fuentes_detalle, alertas = build_observatorio_dataset(start_date="2018-01-01")
    for al in alertas:
        print(f"[{al}]")

    criticas_rotas = [
        k for k, info in fuentes_detalle.items()
        if k in SERIES_CRITICAS and info.get("estado") == "error"
    ]

    if criticas_rotas and not permitir_parcial:
        print(f"[ABORTADO] Series críticas con error: {', '.join(criticas_rotas)}. No se sobrescriben los archivos publicados.")
        sys.exit(1)

    completos = panel.index[~panel["mes_parcial"]]
    ultimo_mes_completo = completos.max().strftime("%Y-%m-%d") if len(completos) > 0 else None

    panel.to_parquet("opm_base_maestra.parquet")

    renombre_stata = {
        "depositos_privados_pesos_total_prom": "dep_priv_pesos_prom",
        "depositos_privados_pesos_total_fin": "dep_priv_pesos_fin",
        "prestamos_sobre_depositos_privados": "prest_sobre_dep_priv",
    }
    df_stata = (
        panel.select_dtypes(include=[np.number, "bool"])
        .rename(columns=renombre_stata)
        .astype("float64")
        .reset_index()
    )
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
