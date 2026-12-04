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

VERSION_METODOLOGIA = "3.2.0"

SERIES_CRITICAS = {
    "base_monetaria",
    "m2_privado",
    "reservas_brutas",
    "depositos_gob_nac_bcra",
    "ipc_general",
    "tc_mayorista",
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) OPM-Observatorio/3.2",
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

def descargar_serie_datos_gob(series_id: str, start_date: str = "2018-01-01") -> tuple[pd.Series, dict]:
    """Descarga una serie de Datos Argentina junto con sus metadatos oficiales."""
    params = {
        "ids": series_id,
        "start_date": start_date,
        "limit": 5000,
        "format": "json",
        "metadata": "full",
    }
    resp = session_std.get("https://apis.datos.gob.ar/series/api/series/", params=params, timeout=25)
    resp.raise_for_status()
    payload = resp.json()

    meta_list = payload.get("meta") or []
    field_meta = meta_list[1].get("field", {}) if len(meta_list) > 1 and isinstance(meta_list[1], dict) else {}

    registros = {}
    for fila in payload.get("data", []):
        if len(fila) >= 2 and fila[1] is not None:
            fecha_dt = pd.to_datetime(fila[0], errors="coerce")
            val = pd.to_numeric(fila[1], errors="coerce")
            if pd.notna(fecha_dt) and pd.notna(val):
                registros[fecha_dt] = float(val)

    serie = pd.Series(registros, dtype=float).sort_index()
    return serie, field_meta


def buscar_id_datos_gob(
    query: str,
    requerir_palabras: list = None,
    evitar_en_titulo: list = None,
    preferir_palabras: list = None,
    requerir_en_id: str = None,
    dataset_source_req: str = None,
    max_start: str = "2020-01-01",
    min_end: str = "2024-06-01",
) -> tuple[str, str, dict]:
    params = {"q": query, "limit": 60}
    if dataset_source_req:
        params["dataset_source"] = dataset_source_req

    resp = session_std.get("https://apis.datos.gob.ar/series/api/search/", params=params, timeout=25)
    resp.raise_for_status()
    payload = resp.json()
    resultados = payload.get("data") or payload.get("result") or []

    req_norm = [normalizar_texto(p) for p in (requerir_palabras or [])]
    evit_norm = [normalizar_texto(p) for p in (evitar_en_titulo or [])]
    pref_norm = [normalizar_texto(p) for p in (preferir_palabras or [])]

    candidatos = []
    for item in resultados:
        field = item.get("field", {})
        sid = field.get("id", "")
        titulo_raw = field.get("title", "")
        titulo = normalizar_texto(titulo_raw)
        desc = normalizar_texto(field.get("description", ""))
        dataset_titulo = normalizar_texto(field.get("dataset_title", ""))
        units = normalizar_texto(field.get("units", ""))
        texto_completo = f"{titulo} {desc} {dataset_titulo} {units}"
        fin = str(field.get("time_index_end", ""))
        inicio = str(field.get("time_index_start", ""))

        if not sid or fin < min_end or (max_start and inicio > max_start):
            continue
        if requerir_en_id and requerir_en_id.lower() not in sid.lower():
            continue
        if req_norm and not all(contiene_palabra(texto_completo, p) for p in req_norm):
            continue
        if evit_norm and any(contiene_palabra(f"{titulo} {desc}", p) for p in evit_norm):
            continue

        bonus = sum(1 for p in pref_norm if contiene_palabra(texto_completo, p))
        candidatos.append((bonus, fin, -len(titulo), sid, titulo_raw, field))

    if not candidatos:
        return "", "", {}
    candidatos.sort(reverse=True)
    return candidatos[0][3], candidatos[0][4], candidatos[0][5]


def _aplicar_conversion_unidad_metadata(s: pd.Series, meta: dict, etiqueta: str) -> tuple[pd.Series, str]:
    """Convierte explícitamente de miles a millones de pesos solo cuando la metadata oficial lo declara."""
    unidad_oficial = normalizar_texto(meta.get("units", ""))
    if "miles de pesos" in unidad_oficial:
        return s / 1000.0, f"{etiqueta} [convertido explícitamente de miles a millones de $]"
    return s, etiqueta


def resolver_datos_gob(
    nombre: str,
    ids_candidatos: list,
    query_busqueda: str,
    requerir: list = None,
    evitar: list = None,
    preferir: list = None,
    requerir_en_id: str = None,
    dataset_source_req: str = None,
    start_date: str = "2018-01-01",
    min_obs: int = 24,
    max_start: str = "2020-01-01",
    min_end: str = "2024-06-01",
) -> tuple[pd.Series, str, str, str]:
    """Devuelve (serie, serie_id, titulo_completo, origen_str) verificando metadata oficial."""
    ultimo_err = ""
    evit_norm = [normalizar_texto(p) for p in (evitar or [])]
    req_norm = [normalizar_texto(p) for p in (requerir or [])]

    for sid in ids_candidatos:
        try:
            s, meta = descargar_serie_datos_gob(sid, start_date=start_date)
            titulo_oficial = str(meta.get("title", "")).strip()
            titulo_norm = normalizar_texto(f"{titulo_oficial} {meta.get('description', '')}")

            if titulo_oficial:
                if evit_norm and any(contiene_palabra(titulo_norm, e) for e in evit_norm):
                    ultimo_err = f"ID {sid} rechazado por metadata excluida: '{titulo_oficial}'"
                    continue
                if req_norm and not all(contiene_palabra(titulo_norm, r) for r in req_norm):
                    ultimo_err = f"ID {sid} no cumple palabras requeridas en metadata: '{titulo_oficial}'"
                    continue

            if len(s) >= min_obs and str(s.index.max()) >= min_end:
                etiqueta = titulo_oficial or sid
                s, etiqueta = _aplicar_conversion_unidad_metadata(s, meta, etiqueta)
                s.name = nombre
                return s, sid, etiqueta, f"DatosGob ({sid}: {etiqueta[:55]})"
        except Exception as e:
            ultimo_err = str(e)

    try:
        sid_encontrado, titulo_encontrado, _ = buscar_id_datos_gob(
            query_busqueda,
            requerir_palabras=requerir,
            evitar_en_titulo=evitar,
            preferir_palabras=preferir,
            requerir_en_id=requerir_en_id,
            dataset_source_req=dataset_source_req,
            max_start=max_start,
            min_end=min_end,
        )
        if sid_encontrado:
            s, meta_series = descargar_serie_datos_gob(sid_encontrado, start_date=start_date)
            titulo_final = str(meta_series.get("title") or titulo_encontrado).strip()
            titulo_norm = normalizar_texto(f"{titulo_final} {meta_series.get('description', '')}")

            if evit_norm and any(contiene_palabra(titulo_norm, e) for e in evit_norm):
                raise ValueError(f"Metadata inválida tras descarga ({sid_encontrado}): '{titulo_final}'")
            if req_norm and not all(contiene_palabra(titulo_norm, r) for r in req_norm):
                raise ValueError(f"Metadata incompleta tras descarga ({sid_encontrado}): '{titulo_final}'")

            if len(s) >= min_obs and str(s.index.max()) >= min_end:
                s, titulo_final = _aplicar_conversion_unidad_metadata(s, meta_series, titulo_final)
                s.name = nombre
                return s, sid_encontrado, titulo_final, f"DatosGob ({sid_encontrado}: {titulo_final[:55]})"
    except Exception as e:
        ultimo_err = str(e)
        print(f"[AVISO] Búsqueda/validación fallida para {nombre}: {e}")

    return pd.Series(dtype=float, name=nombre), "", "", f"ERROR: {ultimo_err or 'sin observaciones verificadas'}"


def obtener_salarios_privado_registrado_indec(start_date: str = "2018-01-01") -> tuple[pd.Series, dict]:
    """
    Descarga y verifica la serie oficial del Índice de Salarios del Sector Privado Registrado (INDEC).
    Rechaza explícitamente Nivel General, Total Registrado, Sector Público y Sector Privado No Registrado.
    """
    s_raw, sid, titulo_final, origen = resolver_datos_gob(
        nombre="indice_salarios_priv_reg",
        ids_candidatos=[],
        query_busqueda="indice de salarios sector privado registrado",
        requerir=["salario", "privado registrado"],
        evitar=["nivel general", "total registrado", "sector publico", "no registrado", "variacion"],
        preferir=["indice", "octubre 2016", "privado registrado"],
        dataset_source_req="Instituto Nacional de Estadística y Censos (INDEC)",
        start_date=start_date,
        min_obs=24,
        max_start="2020-01-01",
        min_end="2024-06-01",
    )

    if s_raw.empty:
        return pd.Series(dtype=float, name="indice_salarios_priv_reg"), {
            "id": "NO_VERIFICADO",
            "nombre_completo": "Índice de Salarios · Sector Privado Registrado (INDEC)",
            "organismo": "INDEC",
            "fuente": "INDEC · API Datos Argentina",
            "url": "https://apis.datos.gob.ar/series/api/search/?q=indice+de+salarios+sector+privado+registrado",
            "universo": "Trabajadores asalariados registrados del sector privado (SIPA)",
            "unidad": "Índice (Base octubre 2016 = 100)",
            "moneda": "ARS (índice nominal)",
            "frecuencia": "Mensual",
            "clasificacion": "Índice",
            "estado": "pendiente",
            "n_obs": 0,
            "primera_obs": None,
            "ultima_obs": None,
            "ultimo_valor": None,
            "transformacion": "Sin transformación aplicada (serie no verificada).",
            "nota": f"Bloqueado por control de calidad: {origen}. Nunca se sustituye por Nivel General.",
        }

    s_mensual = s_raw.resample("MS").last()
    idx_esperado = pd.date_range(s_mensual.index.min(), s_mensual.index.max(), freq="MS")
    huecos = len(idx_esperado.difference(s_mensual.index))
    estado = "ok" if huecos == 0 else "advertencia"

    return s_mensual, {
        "id": sid,
        "nombre_completo": titulo_final,
        "organismo": "INDEC",
        "fuente": "INDEC · Índice de Salarios (API Datos Argentina)",
        "url": f"https://apis.datos.gob.ar/series/api/series/?ids={sid}",
        "universo": "Trabajadores asalariados registrados del sector privado (SIPA)",
        "unidad": "Índice (Base octubre 2016 = 100)",
        "moneda": "ARS (índice nominal)",
        "frecuencia": "Mensual",
        "clasificacion": "Índice",
        "estado": estado,
        "n_obs": int(s_mensual.notna().sum()),
        "primera_obs": s_mensual.index.min().strftime("%Y-%m-%d"),
        "ultima_obs": s_mensual.index.max().strftime("%Y-%m-%d"),
        "ultimo_valor": round(float(s_mensual.iloc[-1]), 2),
        "transformacion": "Deflactado por IPC Nacional Nivel General (INDEC) sobre períodos coincidentes sin imputación.",
        "nota": f"{origen}. Verificado exclusivamente contra Sector Privado Registrado. Huecos mensuales: {huecos}.",
    }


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
    validar_como_flujo: bool = False,
    desde: str = "2018-01-01",
    hasta: str = "2026-12-31",
) -> tuple[pd.Series, str, str, str]:
    """Devuelve (serie, id_str, desc_completa, origen_str) con bloqueo explícito de IDs inválidos y control stock vs flujo."""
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
        if validar_como_flujo:
            # Un flujo de variación de BM admite expansión (+) y absorción (-); rechaza saldos estrictamente positivos de alta magnitud
            if len(s) > 30 and (s > 0).all() and s.median() > 50000:
                print(f"[BLOQUEADO STOCK->FLUJO] id={id_var} ('{desc_raw}') parece un saldo diario, no un flujo de BM.")
                continue

        return s, id_var, desc_raw, f"BCRA [id={id_var}: {desc_raw[:55]}]"

    return pd.Series(dtype=float), "", "", "ERROR: series candidatas BCRA sin datos válidos"


def verificar_unidad_explicita(s: pd.Series, nombre: str, cfg: dict, alertas: list) -> pd.Series:
    """
    Aplica conversión explícita configurada (factor_conversion) y verifica rangos sin inferir unidades por magnitud.
    """
    if s.empty:
        return s

    factor = cfg.get("factor_conversion", 1.0)
    if factor is None:
        alertas.append(f"ADVERTENCIA unidad [{nombre}]: factor_conversion no definido; se conserva serie sin transformar.")
        return s

    s_conv = s * float(factor)
    rango_min = cfg.get("rango_min")
    rango_max = cfg.get("rango_max")
    if rango_min is not None and (s_conv < rango_min).any():
        alertas.append(f"ADVERTENCIA rango [{nombre}]: valores por debajo de {rango_min} ({cfg.get('unidad')}).")
    if rango_max is not None and (s_conv > rango_max).any():
        alertas.append(f"ADVERTENCIA rango [{nombre}]: valores por encima de {rango_max} ({cfg.get('unidad')}).")
    return s_conv


# ==============================================================================
# 2. CATÁLOGO CENTRALIZADO Y REGLAS DE SELECCIÓN DE SERIES
# ==============================================================================

SERIES_INDEC_CONFIG = {
    "emae_se": {
        "ids": ["143.3_NO_PR_2004_A_31"],
        "query": "emae desestacionalizado",
        "requerir": ["emae", "desestacionalizado"],
        "evitar": ["variacion"],
        "preferir": ["indice"],
        "organismo": "INDEC",
        "universo": "Actividad económica agregada desestacionalizada",
        "unidad": "Índice (2004=100)",
        "moneda": "ARS constantes (índice)",
        "frecuencia": "Mensual",
        "clasificacion": "Índice",
    },
    "ipc_general": {
        "ids": ["148.3_INIVELNAL_DICI_M_26"],
        "query": "ipc nivel general nacional",
        "requerir": ["nivel general", "nacional"],
        "evitar": ["variacion", "gba", "pampeana"],
        "preferir": ["indice"],
        "organismo": "INDEC",
        "universo": "Total Nacional — Nivel General",
        "unidad": "Índice (Dic 2016=100)",
        "moneda": "ARS (índice de precios)",
        "frecuencia": "Mensual",
        "clasificacion": "Índice",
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
        "organismo": "INDEC",
        "universo": "Total Nacional — Categoría Bienes",
        "unidad": "Índice (Dic 2016=100)",
        "moneda": "ARS (índice de precios)",
        "frecuencia": "Mensual",
        "clasificacion": "Índice",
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
        "organismo": "INDEC",
        "universo": "Total Nacional — Categoría Servicios",
        "unidad": "Índice (Dic 2016=100)",
        "moneda": "ARS (índice de precios)",
        "frecuencia": "Mensual",
        "clasificacion": "Índice",
    },
}

SERIES_BCRA_CONFIG = {
    "base_monetaria": {
        "tipo": "stock",
        "clasificacion": "Stock",
        "moneda": "ARS",
        "frecuencia_origen": "Diaria",
        "factor_conversion": 1.0,
        "solo_positivos": True,
        "min_valor_abs": 10000,
        "rango_min": 0,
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
        "clasificacion": "Stock",
        "moneda": "ARS",
        "frecuencia_origen": "Diaria",
        "factor_conversion": 1.0,
        "solo_positivos": True,
        "min_valor_abs": 10000,
        "rango_min": 0,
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
        "clasificacion": "Stock",
        "moneda": "ARS",
        "frecuencia_origen": "Diaria",
        "factor_conversion": 1.0,
        "solo_positivos": True,
        "min_valor_abs": 10000,
        "rango_min": 0,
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
        "clasificacion": "Stock",
        "moneda": "USD",
        "frecuencia_origen": "Diaria",
        "factor_conversion": 1.0,
        "solo_positivos": True,
        "min_valor_abs": 1000,
        "rango_min": 0,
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
        "clasificacion": "Tasa",
        "moneda": "ARS",
        "frecuencia_origen": "Diaria",
        "factor_conversion": 1.0,
        "solo_positivos": True,
        "rango_min": 0,
        "rango_max": 500,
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
        "clasificacion": "Tasa",
        "moneda": "ARS",
        "frecuencia_origen": "Diaria",
        "factor_conversion": 1.0,
        "solo_positivos": True,
        "rango_min": 0,
        "rango_max": 500,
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
        "clasificacion": "Tasa / Precio",
        "moneda": "ARS/USD",
        "frecuencia_origen": "Diaria",
        "factor_conversion": 1.0,
        "solo_positivos": True,
        "rango_min": 1,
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
        "clasificacion": "Índice",
        "moneda": "Multilateral (índice)",
        "frecuencia_origen": "Diaria",
        "factor_conversion": 1.0,
        "solo_positivos": True,
        "rango_min": 10,
        "rango_max": 1000,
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
    "depositos_gob_nac_bcra": {
        "tipo": "stock",
        "clasificacion": "Stock",
        "moneda": "ARS",
        "frecuencia_origen": "Diaria / Mensual",
        "factor_conversion": 1.0,
        "solo_positivos": True,
        "min_valor_abs": 1000,
        "rango_min": 0,
        "bcra_kw": [
            ["depositos", "gobierno nacional", "pesos"],
            ["depositos del gobierno nacional y otros", "pesos"],
            ["depositos", "gobierno nacional"],
        ],
        "bcra_evitar": [
            "otras monedas", "moneda extranjera", "dolares", "usd",
            "sector publico", "entidades", "bancos",
            "municipal", "municipales", "provincial", "provinciales",
            "variacion", "privado", "pib", "%",
        ],
        "gob_ids": ["174.1_DEP_GOB_NA_0_0_24", "331.2_DEPOSITOS_GOB_0_M_26", "300.1_AP_PAS_DEPROS_0_M_30"],
        "query": "depositos gobierno nacional pesos bcra",
        "requerir": ["deposito", "gobierno"],
        "evitar": [
            "otras monedas", "moneda extranjera", "dolares", "usd",
            "municipal", "municipales", "provincial", "provinciales",
            "variacion", "privado", "pib", "entidades",
        ],
        "preferir": ["gobierno nacional", "pesos", "bcra", "millones"],
        "universo": "BCRA — Depósitos del Gobierno Nacional y otros en pesos (incluye Tesoro Nacional y otros entes públicos nacionales; sin apertura aislada del Tesoro)",
        "unidad": "Millones de $",
    },
    "prestamos_privado_pesos": {
        "tipo": "stock",
        "clasificacion": "Stock",
        "moneda": "ARS",
        "frecuencia_origen": "Diaria",
        "factor_conversion": 1.0,
        "solo_positivos": True,
        "min_valor_abs": 10000,
        "rango_min": 0,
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
        "clasificacion": "Flujo",
        "moneda": "ARS",
        "frecuencia_origen": "Diaria / Mensual",
        "factor_conversion": 1.0,
        "solo_positivos": False,
        "validar_flujo": True,
        "bcra_kw": [
            ["compra", "divisas", "sector privado"],
            ["sector externo", "base monetaria"],
            ["sector externo"],
        ],
        "bcra_evitar": ["variacion", "%", "reservas", "deuda", "saldo", "stock"],
        "gob_ids": ["174.2_SEC_EXT_0_0_15", "331.3_SECTOR_EXTERNO_0_M_15"],
        "query": "factores de explicacion de la base monetaria sector externo",
        "requerir": ["sector externo"],
        "evitar": ["variacion", "porcentaje", "saldo", "stock"],
        "preferir": ["base monetaria", "explicacion", "factores"],
        "universo": "Factores de explicación de la BM — Sector externo (+ expansión / - absorción)",
        "unidad": "Millones de $",
    },
    "factor_bm_adelantos_tesoro": {
        "tipo": "flujo",
        "clasificacion": "Flujo",
        "moneda": "ARS",
        "frecuencia_origen": "Diaria / Mensual",
        "factor_conversion": 1.0,
        "solo_positivos": False,
        "validar_flujo": True,
        "bcra_kw": [
            ["adelantos transitorios", "tesoro nacional"],
            ["adelantos transitorios", "tesoro"],
            ["efecto monetario", "adelantos transitorios"],
        ],
        "bcra_evitar": ["resto", "variacion", "%", "depositos", "prestamos", "deuda", "saldo", "stock"],
        "gob_ids": ["174.2_SEC_PUB_0_0_15", "331.3_SECTOR_PUBLICO_0_M_15"],
        "query": "factores de explicacion base monetaria adelantos transitorios tesoro",
        "requerir": ["adelantos"],
        "evitar": ["resto", "variacion", "porcentaje", "deuda", "saldo", "stock"],
        "preferir": ["tesoro", "adelantos transitorios", "base monetaria"],
        "universo": "Factores de explicación de la BM — Adelantos transitorios al Tesoro Nacional (+ expansión; no incluye utilidades ni resto sector público)",
        "unidad": "Millones de $",
    },
    "factor_bm_bcra": {
        "tipo": "flujo",
        "clasificacion": "Flujo",
        "moneda": "ARS",
        "frecuencia_origen": "Diaria / Mensual",
        "factor_conversion": 1.0,
        "solo_positivos": False,
        "validar_flujo": True,
        "ids_bloqueados": {"154"},
        # Prohibido incluir keywords de saldos/stocks (ej. "lefi", "pases", "leliq") como flujo de BM
        "bcra_kw": [
            ["operaciones con el sistema financiero"],
            ["sector financiero", "base monetaria"],
            ["regulacion monetaria", "base monetaria"],
            ["operaciones de mercado abierto", "base monetaria"],
        ],
        "bcra_evitar": [
            "lefi", "leliq", "notaliq", "pases pasivos", "pases activos",
            "saldo", "stock", "tenencia", "cartera", "variacion", "%",
            "tasa", "interes", "depositos", "prestamos",
        ],
        "gob_ids": ["174.2_SIS_FIN_0_0_15", "331.3_SISTEMA_FINANCIERO_0_M_15"],
        "query": "factores de explicacion de la base monetaria sistema financiero",
        "requerir": ["sistema financiero"],
        "evitar": ["lefi", "leliq", "saldo", "stock", "variacion", "porcentaje", "depositos", "prestamos"],
        "preferir": ["base monetaria", "explicacion", "factores"],
        "universo": "Factores de explicación de la BM — Operaciones con el sistema financiero (+ expansión / - absorción; excluye saldos de LEFI)",
        "unidad": "Millones de $",
    },
    "rem_inflacion_12m": {
        "tipo": "stock",
        "clasificacion": "Tasa (expectativa)",
        "moneda": "ARS",
        "frecuencia_origen": "Mensual",
        "factor_conversion": 1.0,
        "solo_positivos": False,
        "rango_min": -20,
        "rango_max": 1000,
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
        "clasificacion": "Tasa / Ratio",
        "moneda": "ARS/USD",
        "frecuencia_origen": "Mensual",
        "factor_conversion": 1.0,
        "solo_positivos": True,
        "rango_min": 0,
        "rango_max": 100,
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
            "organismo": "BCRA",
            "fuente": "BCRA / DatosGob",
            "universo": "Depósitos a plazo fijo mayoristas en pesos (30–35 días)",
            "unidad": "% TNA",
            "moneda": "ARS",
            "frecuencia": "Mensual (promedio y fin de mes desde diaria)",
            "clasificacion": "Tasa",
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
            "organismo": "BCRA",
            "fuente": "BCRA / DatosGob",
            "universo": "Depósitos a plazo fijo mayoristas en pesos",
            "unidad": "% TNA",
            "moneda": "ARS",
            "frecuencia": "Mensual",
            "clasificacion": "Tasa",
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
                    "id": "CUSR0000SA0",
                    "nombre_completo": "Consumer Price Index for All Urban Consumers: All Items (U.S. City Average, SA)",
                    "organismo": "U.S. Bureau of Labor Statistics (BLS)",
                    "fuente": "U.S. Bureau of Labor Statistics (API oficial)",
                    "universo": "Precios al consumidor EE.UU. (desestacionalizado)",
                    "unidad": "Índice (1982-1984=100)",
                    "moneda": "USD (índice de precios)",
                    "frecuencia": "Mensual",
                    "clasificacion": "Índice",
                    "estado": "ok",
                    "n_obs": int(s_us.notna().sum()),
                    "primera_obs": s_us.index.min().strftime("%Y-%m-%d"),
                    "ultima_obs": s_us.index.max().strftime("%Y-%m-%d"),
                    "ultimo_valor": round(float(s_us.iloc[-1]), 3),
                    "nota": "Fuente primaria oficial de CPIAUCSL; utilizado exclusivamente para TCR bilateral Argentina–EE.UU.",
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
                "organismo": "Federal Reserve Bank of St. Louis / BLS",
                "fuente": "FRED / BLS",
                "universo": "Precios al consumidor EE.UU. (desestacionalizado)",
                "unidad": "Índice (1982-1984=100)",
                "moneda": "USD (índice de precios)",
                "frecuencia": "Mensual",
                "clasificacion": "Índice",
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
        "organismo": "U.S. Bureau of Labor Statistics (BLS)",
        "fuente": "U.S. Bureau of Labor Statistics",
        "universo": "Precios al consumidor EE.UU.",
        "unidad": "Índice (1982-1984=100)",
        "moneda": "USD (índice de precios)",
        "frecuencia": "Mensual",
        "clasificacion": "Índice",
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
            "organismo": "Mercado / ArgentinaDatos",
            "fuente": "ArgentinaDatos / Mercado",
            "universo": "Tipo de cambio implícito financiero",
            "unidad": "$ por USD",
            "moneda": "ARS/USD",
            "frecuencia": "Mensual (promedio y fin de mes desde diaria)",
            "clasificacion": "Tasa / Precio",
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
            "organismo": "Mercado / ArgentinaDatos",
            "fuente": "ArgentinaDatos / Mercado",
            "universo": "Tipo de cambio implícito financiero",
            "unidad": "%",
            "moneda": "Adimensional (%)",
            "frecuencia": "Mensual",
            "clasificacion": "Ratio",
            "estado": "pendiente",
            "n_obs": 0,
            "primera_obs": None,
            "ultima_obs": None,
            "ultimo_valor": None,
            "nota": "Sin respuesta del endpoint de dólares financieros",
        }
    return series_fx, meta


def validar_panel(df: pd.DataFrame, fuentes_detalle: dict) -> list[str]:
    """Ejecuta controles automáticos de integridad temporal, identidades contables, saltos y vigencia."""
    alertas = []
    if df.empty:
        return ["ERROR crítico: DataFrame vacío."]

    if not df.index.is_unique:
        alertas.append("ERROR crítico: fechas duplicadas en el índice mensual.")
    esperado = pd.date_range(df.index.min(), df.index.max(), freq="MS")
    if len(esperado) != len(df.index):
        alertas.append(f"ADVERTENCIA continuidad: {len(df.index)} filas vs {len(esperado)} meses calendario esperados.")

    # Verificación de identidad multiplicador M2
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

    # Verificación de identidad conciliación de Base Monetaria en meses completos
    if {"conciliacion_bm_completa", "variacion_bm_mes", "suma_factores_identificados_mes", "factor_bm_otros_mes"}.issubset(df.columns):
        m_bm = df["conciliacion_bm_completa"].fillna(False)
        if m_bm.any():
            res_check = df.loc[m_bm, "variacion_bm_mes"] - (
                df.loc[m_bm, "suma_factores_identificados_mes"] + df.loc[m_bm, "factor_bm_otros_mes"]
            )
            if res_check.abs().max() > 1.0:
                alertas.append(f"ERROR identidad conciliacion_bm: desvío contable máx {res_check.abs().max():.2f} mill. $.")

    # Verificación de rango préstamos / depósitos privados
    if "prestamos_sobre_depositos_privados" in df.columns:
        fuera = df["prestamos_sobre_depositos_privados"].dropna()
        fuera = fuera[(fuera < 0) | (fuera > 150)]
        if not fuera.empty:
            alertas.append(f"ADVERTENCIA rango prestamos_sobre_depositos_privados: {len(fuera)} obs fuera de [0, 150]%.")

    # Verificación de saltos extremos intermensuales en stocks (>80% mensual)
    for col_stock in ["base_monetaria_fin", "m2_privado_fin", "reservas_brutas_fin", "depositos_gob_nac_bcra_fin"]:
        if col_stock in df.columns:
            var_m = df[col_stock].pct_change(1, fill_method=None).abs()
            saltos = var_m[var_m > 0.80]
            if not saltos.empty:
                fechas_s = ", ".join(d.strftime("%Y-%m") for d in saltos.index[:5])
                alertas.append(f"ADVERTENCIA salto extremo [{col_stock}]: variación mensual >80% en {fechas_s}.")

    # Verificación de desactualización (> 95 días respecto de la fecha actual)
    hoy = pd.Timestamp.today()
    for nombre, meta in fuentes_detalle.items():
        ult = meta.get("ultima_obs")
        if ult and meta.get("estado") in ("ok", "advertencia"):
            dias_rezago = (hoy - pd.to_datetime(ult)).days
            if dias_rezago > 95:
                alertas.append(f"ADVERTENCIA vigencia [{nombre}]: última observación {ult} ({dias_rezago} días de rezago).")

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
                "organismo": cfg.get("organismo", "INDEC"),
                "fuente": "Datos Argentina (INDEC)",
                "url": f"https://apis.datos.gob.ar/series/api/series/?ids={sid}",
                "universo": cfg["universo"],
                "unidad": cfg["unidad"],
                "moneda": cfg.get("moneda", "ARS"),
                "frecuencia": cfg.get("frecuencia", "Mensual"),
                "clasificacion": cfg.get("clasificacion", "Índice"),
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
                "organismo": cfg.get("organismo", "INDEC"),
                "fuente": "Datos Argentina (INDEC)",
                "universo": cfg["universo"],
                "unidad": cfg["unidad"],
                "moneda": cfg.get("moneda", "ARS"),
                "frecuencia": cfg.get("frecuencia", "Mensual"),
                "clasificacion": cfg.get("clasificacion", "Índice"),
                "estado": "error" if nombre in SERIES_CRITICAS else "advertencia",
                "n_obs": 0,
                "primera_obs": None,
                "ultima_obs": None,
                "ultimo_valor": None,
                "nota": origen,
            }
        print(f"[{nombre}] -> {fuentes_detalle[nombre]['estado']} ({fuentes_detalle[nombre]['ultima_obs']})")
        time.sleep(0.15)

    # 1.b Índice de Salarios del Sector Privado Registrado (INDEC - verificación estricta)
    s_sal_priv, meta_sal_priv = obtener_salarios_privado_registrado_indec(start_date=start_date)
    if not s_sal_priv.empty:
        series_dict["indice_salarios_priv_reg"] = s_sal_priv
    fuentes_detalle["indice_salarios_priv_reg"] = meta_sal_priv
    print(f"[indice_salarios_priv_reg] -> {meta_sal_priv['estado']} ({meta_sal_priv['ultima_obs']})")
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
            validar_como_flujo=cfg.get("validar_flujo", False),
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
            s_raw = verificar_unidad_explicita(s_raw, nombre, cfg, alertas_previas)

            estado_serie = "ok"
            nota_extra = origen
            if nombre == "depositos_gob_nac_bcra":
                estado_serie = "advertencia"
                nota_extra = (
                    f"{origen} | Cobertura institucional: el BCRA publica el rubro agregado "
                    "'Depósitos del Gobierno Nacional y otros' (Nota 4.11 Estados Contables), que incluye "
                    "cuentas del Tesoro Nacional y de otros organismos públicos nacionales en el BCRA."
                )

            if cfg.get("tipo") == "flujo":
                s_mes = s_raw.resample("MS").sum(min_count=1)
                series_dict[f"{nombre}_mes"] = s_mes
                ult_val = float(s_mes.dropna().iloc[-1])
                fuentes_detalle[nombre] = {
                    "id": sid,
                    "nombre_completo": desc_full,
                    "organismo": "BCRA",
                    "fuente": fuente_usada,
                    "universo": cfg["universo"],
                    "unidad": cfg["unidad"],
                    "moneda": cfg.get("moneda", "ARS"),
                    "frecuencia": "Mensual (suma de flujos)",
                    "clasificacion": cfg.get("clasificacion", "Flujo"),
                    "estado": estado_serie,
                    "n_obs": int(s_mes.notna().sum()),
                    "primera_obs": s_mes.dropna().index.min().strftime("%Y-%m-%d"),
                    "ultima_obs": s_mes.dropna().index.max().strftime("%Y-%m-%d"),
                    "ultimo_valor": round(ult_val, 2),
                    "nota": f"{nota_extra} [flujo mensual]",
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
                    "organismo": "BCRA",
                    "fuente": fuente_usada,
                    "universo": cfg["universo"],
                    "unidad": cfg["unidad"],
                    "moneda": cfg.get("moneda", "ARS"),
                    "frecuencia": f"Mensual (prom. y fin de mes; origen {cfg.get('frecuencia_origen', 'Diaria')})",
                    "clasificacion": cfg.get("clasificacion", "Stock"),
                    "estado": estado_serie,
                    "n_obs": int(s_prom.notna().sum()),
                    "primera_obs": s_prom.dropna().index.min().strftime("%Y-%m-%d"),
                    "ultima_obs": s_prom.dropna().index.max().strftime("%Y-%m-%d"),
                    "ultimo_valor": round(ult_val, 4),
                    "nota": nota_extra,
                }
        else:
            es_critica = nombre in SERIES_CRITICAS
            fuentes_detalle[nombre] = {
                "id": "",
                "nombre_completo": cfg["query"],
                "organismo": "BCRA",
                "fuente": fuente_usada,
                "universo": cfg["universo"],
                "unidad": cfg["unidad"],
                "moneda": cfg.get("moneda", "ARS"),
                "frecuencia": "Mensual",
                "clasificacion": cfg.get("clasificacion", "Stock"),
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

    # 4. IPC EE.UU. (BLS / FRED) y Dólares financieros (CCL / MEP)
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

    columnas_base = (
        list(SERIES_INDEC_CONFIG.keys())
        + ["indice_salarios_priv_reg", "tasa_plazo_fijo_prom", "tasa_plazo_fijo_fin", "ipc_eeuu"]
    )
    for k, cfg in SERIES_BCRA_CONFIG.items():
        if cfg.get("tipo") == "flujo":
            columnas_base.append(f"{k}_mes")
        else:
            columnas_base.extend([f"{k}_prom", f"{k}_fin"])

    for col in columnas_base:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Saldos reales (Base 100 al primer período común válido, sin imputación)
    m2_real_raw = df["m2_privado_prom"] / df["ipc_general"]
    df["m2_priv_real"] = (m2_real_raw / m2_real_raw.dropna().iloc[0]) * 100 if not m2_real_raw.dropna().empty else np.nan
    df["m2_real_yoy"] = df["m2_priv_real"].pct_change(12, fill_method=None) * 100

    bm_real_raw = df["base_monetaria_prom"] / df["ipc_general"]
    df["bm_real"] = (bm_real_raw / bm_real_raw.dropna().iloc[0]) * 100 if not bm_real_raw.dropna().empty else np.nan
    df["bm_real_yoy"] = df["bm_real"].pct_change(12, fill_method=None) * 100

    cred_real_raw = df["prestamos_privado_pesos_prom"] / df["ipc_general"]
    df["credito_priv_real"] = (cred_real_raw / cred_real_raw.dropna().iloc[0]) * 100 if not cred_real_raw.dropna().empty else np.nan
    df["credito_real_yoy"] = df["credito_priv_real"].pct_change(12, fill_method=None) * 100

    # Salario real del sector privado registrado (exclusivamente sobre meses con dato salarial + IPC)
    sal_real_raw = np.where(
        df["indice_salarios_priv_reg"].notna() & df["ipc_general"].notna() & (df["ipc_general"] > 0),
        df["indice_salarios_priv_reg"] / df["ipc_general"],
        np.nan,
    )
    s_sal_real_raw = pd.Series(sal_real_raw, index=df.index)
    df["salario_real_priv_reg"] = (
        (s_sal_real_raw / s_sal_real_raw.dropna().iloc[0]) * 100.0 if not s_sal_real_raw.dropna().empty else np.nan
    )
    df["salario_real_priv_reg_yoy"] = df["salario_real_priv_reg"].pct_change(12, fill_method=None) * 100.0
    # Alias de compatibilidad hacia atrás
    df["indice_salarios_registrado"] = df["indice_salarios_priv_reg"]
    df["salario_real_registrado"] = df["salario_real_priv_reg"]
    df["salario_real_registrado_yoy"] = df["salario_real_priv_reg_yoy"]
    df["salario_real"] = df["salario_real_priv_reg"]

    # Indicadores de demanda de dinero (descriptivos)
    df["brecha_remonetizacion_ia"] = (
        df["m2_priv_real"].pct_change(12, fill_method=None)
        - df["emae_se"].pct_change(12, fill_method=None)
    ) * 100.0
    m2_emae_raw = df["m2_priv_real"] / df["emae_se"]
    df["m2_sobre_emae"] = (m2_emae_raw / m2_emae_raw.dropna().iloc[0]) * 100.0 if not m2_emae_raw.dropna().empty else np.nan
    vel_raw = df["emae_se"] / df["m2_priv_real"]
    df["velocidad_circulacion_proxy"] = (vel_raw / vel_raw.dropna().iloc[0]) * 100.0 if not vel_raw.dropna().empty else np.nan

    # Depósitos del Gobierno Nacional y otros en BCRA (con alias de compatibilidad hacia atrás)
    df["depositos_tesoro_bcra_prom"] = df["depositos_gob_nac_bcra_prom"]
    df["depositos_tesoro_bcra_fin"] = df["depositos_gob_nac_bcra_fin"]
    df["multiplicador_m2"] = df["m2_privado_fin"] / df["base_monetaria_fin"]
    df["colchon_tesoro_bm"] = (df["depositos_gob_nac_bcra_fin"] / df["base_monetaria_fin"]) * 100.0
    df["variacion_depositos_gob_nac_mes"] = df["depositos_gob_nac_bcra_fin"].diff(1)
    df["variacion_depositos_tesoro_mes"] = df["variacion_depositos_gob_nac_mes"]

    # Ratio préstamos / depósitos privados estrictamente en períodos comunes
    mask_pd_comun = (
        df["prestamos_privado_pesos_prom"].notna()
        & df["depositos_privados_pesos_total_prom"].notna()
        & (df["depositos_privados_pesos_total_prom"] > 0)
    )
    df["prestamos_sobre_depositos_privados"] = np.where(
        mask_pd_comun,
        (df["prestamos_privado_pesos_prom"] / df["depositos_privados_pesos_total_prom"]) * 100.0,
        np.nan,
    )
    df["prestamos_sobre_depositos"] = df["prestamos_sobre_depositos_privados"]
    df["prestamos_sobre_m2"] = (df["prestamos_privado_pesos_prom"] / df["m2_privado_prom"]) * 100.0

    # Trazabilidad de cobertura común entre préstamos y depósitos privados
    ult_prest = df["prestamos_privado_pesos_prom"].dropna().index.max() if df["prestamos_privado_pesos_prom"].notna().any() else None
    ult_dep = df["depositos_privados_pesos_total_prom"].dropna().index.max() if df["depositos_privados_pesos_total_prom"].notna().any() else None
    ult_comun_pd = df["prestamos_sobre_depositos_privados"].dropna().index.max() if df["prestamos_sobre_depositos_privados"].notna().any() else None
    desfase_pd = (ult_prest != ult_dep) if (ult_prest is not None and ult_dep is not None) else True
    if desfase_pd and ult_prest is not None and ult_dep is not None:
        alertas_previas.append(
            f"ADVERTENCIA cobertura préstamos/depósitos: préstamos hasta {ult_prest.strftime('%Y-%m')} "
            f"vs depósitos hasta {ult_dep.strftime('%Y-%m')}. Ratio truncado al último período común "
            f"({ult_comun_pd.strftime('%Y-%m') if ult_comun_pd is not None else 'N/D'})."
        )
    fuentes_detalle["prestamos_sobre_depositos_privados"] = {
        "id": "RATIO_PREST_DEP_PRIV",
        "nombre_completo": "Ratio Préstamos / Depósitos del Sector Privado No Financiero en pesos",
        "organismo": "BCRA / OPM",
        "fuente": "BCRA API (cálculo OPM sobre períodos comunes)",
        "universo": "Sector Privado No Financiero — Préstamos en $ / Depósitos en $ (promedios mensuales)",
        "unidad": "%",
        "moneda": "Adimensional (%)",
        "frecuencia": "Mensual",
        "clasificacion": "Ratio",
        "estado": "advertencia" if desfase_pd else "ok",
        "n_obs": int(df["prestamos_sobre_depositos_privados"].notna().sum()),
        "primera_obs": df["prestamos_sobre_depositos_privados"].dropna().index.min().strftime("%Y-%m-%d") if ult_comun_pd is not None else None,
        "ultima_obs": ult_comun_pd.strftime("%Y-%m-%d") if ult_comun_pd is not None else None,
        "ultimo_valor": round(float(df["prestamos_sobre_depositos_privados"].dropna().iloc[-1]), 2) if ult_comun_pd is not None else None,
        "ultima_obs_prestamos": ult_prest.strftime("%Y-%m-%d") if ult_prest is not None else None,
        "ultima_obs_depositos": ult_dep.strftime("%Y-%m-%d") if ult_dep is not None else None,
        "nota": (
            f"Último período común: {ult_comun_pd.strftime('%Y-%m') if ult_comun_pd is not None else 'N/D'} "
            f"(Préstamos: {ult_prest.strftime('%Y-%m') if ult_prest is not None else 'N/D'}, "
            f"Depósitos: {ult_dep.strftime('%Y-%m') if ult_dep is not None else 'N/D'})."
        ),
    }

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
        df["itcrm_metodo"] = "Proxy TCR Bilateral Argentina–EE.UU. (TC mayorista × IPC EE.UU. / IPC Nacional)"
        fuentes_detalle["itcrm"] = {
            "id": "PROXY_TCR_BILATERAL_EEUU",
            "nombre_completo": "Proxy Tipo de Cambio Real Bilateral Argentina–EE.UU.",
            "organismo": "BCRA / INDEC / BLS",
            "fuente": "BCRA / INDEC / BLS-FRED",
            "universo": "Bilateral Argentina–EE.UU.",
            "unidad": "Índice (Base inicio=100)",
            "moneda": "Índice real bilateral",
            "frecuencia": "Mensual",
            "clasificacion": "Índice",
            "estado": "advertencia",
            "n_obs": int(df["itcrm_prom"].notna().sum()),
            "primera_obs": df["itcrm_prom"].dropna().index.min().strftime("%Y-%m-%d"),
            "ultima_obs": df["itcrm_prom"].dropna().index.max().strftime("%Y-%m-%d"),
            "ultimo_valor": round(float(df["itcrm_prom"].dropna().iloc[-1]), 2),
            "nota": "ITCRM multilateral sin datos; se utiliza TCR bilateral genuino con evolución efectiva del IPC EE.UU.",
        }
    else:
        df["itcrm_prom"] = df["tc_mayorista_deflactado_ipc"]
        df["itcrm_fin"] = df["tc_mayorista_deflactado_ipc"]
        df["itcrm_es_proxy"] = True
        df["itcrm_metodo"] = "Tipo de cambio mayorista deflactado por IPC argentino (sin IPC externo)"
        fuentes_detalle["itcrm"] = {
            "id": "TC_DEFLACTADO_IPC_AR",
            "nombre_completo": "Tipo de cambio mayorista deflactado por IPC argentino",
            "organismo": "BCRA / INDEC",
            "fuente": "BCRA / INDEC",
            "universo": "TC nominal Com. A 3500 / IPC Nacional (sin precios externos)",
            "unidad": "Índice (Base inicio=100)",
            "moneda": "Índice deflactado local",
            "frecuencia": "Mensual",
            "clasificacion": "Índice",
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
    df["suma_factores_identificados_mes"] = np.where(
        df["conciliacion_bm_completa"],
        df["factor_bm_externo_mes"] + df["factor_bm_adelantos_tesoro_mes"] + df["factor_bm_bcra_mes"],
        np.nan,
    )
    df["factor_bm_otros_mes"] = np.where(
        df["conciliacion_bm_completa"],
        df["variacion_bm_mes"] - df["suma_factores_identificados_mes"],
        np.nan,
    )

    def _diagnostico_faltantes_bm(row) -> str:
        if pd.isna(row["variacion_bm_mes"]):
            return "sin_variacion_bm"
        faltantes = [c for c in factores_cols if pd.isna(row[c])]
        return "ninguno" if not faltantes else ",".join(faltantes)

    df["factores_bm_faltantes"] = df.apply(_diagnostico_faltantes_bm, axis=1)
    df["estado_conciliacion_bm"] = np.where(
        df["conciliacion_bm_completa"],
        "completa",
        np.where(df["variacion_bm_mes"].isna(), "sin_datos_bm", "incompleta"),
    )

    n_bm_completos = int(df["conciliacion_bm_completa"].sum())
    if n_bm_completos == 0:
        alertas_previas.append(
            "ADVERTENCIA conciliación BM: ningún mes cuenta con los 3 factores primarios simultáneamente; "
            "el residual (factor_bm_otros_mes) se mantiene en NaN para no absorber factores no observados."
        )

    # Marca de mes parcial
    insumos_clave = ["base_monetaria_fin", "m2_privado_fin", "ipc_general", "reservas_brutas_fin"]
    df["mes_parcial"] = df[insumos_clave].isna().any(axis=1)

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(how="all")
    alertas = alertas_previas + validar_panel(df, fuentes_detalle)
    return df, fuentes_detalle, alertas


def exportar_diccionario_variables(
    fuentes_detalle: dict,
    path_csv: str = "diccionario_variables.csv",
    path_json: str = "diccionario_variables.json",
):
    """Exporta el diccionario centralizado de variables en CSV y JSON sincronizado con fuentes_detalle."""

    def _rango_obs(clave: str) -> str:
        info = fuentes_detalle.get(clave, {})
        p, u = info.get("primera_obs"), info.get("ultima_obs")
        return f"{p} a {u}" if p and u else "Sin datos disponibles"

    definiciones_derivadas = [
        ("fecha", "Primer día de cada mes (YYYY-MM-DD)", "t", "Fecha", "Calendario", "Fecha", "Calendario mensual", "Panel OPM", "N/A", "2018-01-01 - vigente", "Índice temporal continuo"),
        ("mes_parcial", "True si falta algún insumo clave en el mes", "any(isna)", "Booleano", "N/A", "Control", "Insumos clave", "ETL OPM", "N/A", "2018-01-01 - vigente", "Bandera de completitud mensual"),
        ("indice_salarios_priv_reg", "Índice de salarios del sector privado registrado", "Serie oficial INDEC", "Índice (Oct 2016=100)", "ARS", "Índice", "Trabajadores privados registrados (SIPA)", "INDEC", fuentes_detalle.get("indice_salarios_priv_reg", {}).get("id", ""), _rango_obs("indice_salarios_priv_reg"), "Excluye sector público y no registrado"),
        ("salario_real_priv_reg", "Salario real del sector privado registrado", "(Sal_priv_reg / IPC) base 100", "Índice (Inicio=100)", "ARS constantes", "Índice", "Trabajadores privados registrados (SIPA)", "INDEC", fuentes_detalle.get("indice_salarios_priv_reg", {}).get("id", ""), _rango_obs("indice_salarios_priv_reg"), "Calculado solo en meses con ambos datos sin imputación"),
        ("depositos_gob_nac_bcra_fin", "Depósitos del Gobierno Nacional y otros en BCRA (fin de mes)", "Saldo fin de mes en pesos", "Millones de $", "ARS", "Stock", "BCRA — Gobierno Nacional y otros entes públicos nacionales", "BCRA", fuentes_detalle.get("depositos_gob_nac_bcra", {}).get("id", ""), _rango_obs("depositos_gob_nac_bcra"), fuentes_detalle.get("depositos_gob_nac_bcra", {}).get("nota", "")),
        ("colchon_tesoro_bm", "Depósitos Gobierno Nacional y otros en BCRA / Base Monetaria", "Dep_Gob_Nac_fin / BM_fin * 100", "%", "Adimensional (%)", "Ratio", "Stocks fin de mes", "BCRA", fuentes_detalle.get("depositos_gob_nac_bcra", {}).get("id", ""), _rango_obs("depositos_gob_nac_bcra"), "No aísla exclusivamente la cuenta del Tesoro Nacional por cobertura de fuente oficial"),
        ("variacion_depositos_gob_nac_mes", "Variación mensual de depósitos del Gobierno Nacional y otros en BCRA", "Dep_Gob_Nac_fin(t) - Dep_Gob_Nac_fin(t-1)", "Millones de $", "ARS", "Flujo derivado", "Stock fin de mes", "BCRA", fuentes_detalle.get("depositos_gob_nac_bcra", {}).get("id", ""), _rango_obs("depositos_gob_nac_bcra"), "Variación de saldo en pesos (+ aumento de depósitos)"),
        ("m2_priv_real", "M2 Privado deflactado por IPC Nacional", "(M2_priv_prom / IPC) base 100", "Índice (Inicio=100)", "ARS constantes", "Índice", "Sector privado no financiero", "BCRA / INDEC", "DERIVADA", "2018-01-01 - vigente", "Promedio mensual deflactado"),
        ("m2_sobre_emae", "Ratio M2 privado real / EMAE desestacionalizado", "(M2_priv_real / EMAE_se) base 100", "Índice (Inicio=100)", "Adimensional", "Ratio", "Demanda real relativa de dinero", "BCRA / INDEC", "DERIVADA", "2018-01-01 - vigente", "Indicador descriptivo de saldos reales por unidad de actividad"),
        ("velocidad_circulacion_proxy", "Proxy inversa de saldos reales sobre actividad (EMAE / M2 real)", "(EMAE_se / M2_priv_real) base 100", "Índice (Inicio=100)", "Adimensional", "Ratio", "Velocidad de circulación proxy", "BCRA / INDEC", "DERIVADA", "2018-01-01 - vigente", "Indicador descriptivo, no medición directa de equilibrio"),
        ("bm_real", "Base Monetaria deflactada por IPC Nacional", "(BM_prom / IPC) base 100", "Índice (Inicio=100)", "ARS constantes", "Índice", "BCRA", "BCRA / INDEC", "DERIVADA", "2018-01-01 - vigente", "Promedio mensual deflactado"),
        ("credito_priv_real", "Préstamos al sector privado en $ deflactados por IPC", "(Prestamos_priv / IPC) base 100", "Índice (Inicio=100)", "ARS constantes", "Índice", "Sector privado no financiero", "BCRA / INDEC", "DERIVADA", "2018-01-01 - vigente", "Promedio mensual deflactado"),
        ("prestamos_sobre_depositos_privados", "Préstamos sector privado en $ / Depósitos sector privado en $", "Prestamos_priv_prom / Dep_priv_prom * 100", "%", "Adimensional (%)", "Ratio", "Sector privado no financiero", "BCRA", "RATIO_PREST_DEP_PRIV", _rango_obs("prestamos_sobre_depositos_privados"), fuentes_detalle.get("prestamos_sobre_depositos_privados", {}).get("nota", "")),
        ("tasa_plazo_fijo_prom", "TAMAR pura sin empalme histórico (promedio mensual)", "Promedio mensual diario", "% TNA", "ARS", "Tasa", "Plazo fijo mayorista", "BCRA", fuentes_detalle.get("tasa_plazo_fijo", {}).get("id", ""), _rango_obs("tasa_plazo_fijo"), "Sin empalme histórico BADLAR"),
        ("tamar_real_mensual_tna", "Tasa real mensual TAMAR anualizada linealmente (TNA eq.)", "((1+i_m)/(1+pi_m)-1)*12*100", "% TNA eq.", "ARS constantes", "Tasa real", "TAMAR / IPC", "BCRA / INDEC", "DERIVADA", "2024-10-01 - vigente", "Anualización lineal de tasa real efectiva mensual"),
        ("tamar_real_mensual_tea", "Tasa real mensual TAMAR capitalizada (TEA)", "(((1+i_m)/(1+pi_m))^12 - 1)*100", "% TEA", "ARS constantes", "Tasa real", "TAMAR / IPC", "BCRA / INDEC", "DERIVADA", "2024-10-01 - vigente", "Capitalización compuesta a 12 meses"),
        ("tamar_real_interanual", "Tasa efectiva anual TAMAR vs. inflación interanual 12m", "((1+i_ea)/(1+pi_12m)-1)*100", "% EA", "ARS constantes", "Tasa real", "TAMAR / IPC", "BCRA / INDEC", "DERIVADA", "2024-10-01 - vigente", "Horizonte homogéneo de 12 meses"),
        ("tamar_real_exante", "Tasa efectiva anual TAMAR vs. REM 12m (NaN sin REM)", "((1+i_ea)/(1+rem_12m)-1)*100", "% EA", "ARS constantes", "Tasa real ex ante", "TAMAR / REM", "BCRA", "DERIVADA", "Según REM", "No sustituye expectativas faltantes por inflación observada"),
        ("tcr_bilateral_eeuu", "Tipo de cambio real bilateral Argentina–EE.UU.", "(TC_may * IPC_EEUU / IPC_AR) base 100", "Índice (Inicio=100)", "Índice real", "Índice", "Bilateral EE.UU.", "BCRA / INDEC / BLS", "PROXY_TCR_BILATERAL_EEUU", "2018-01-01 - vigente", "Utiliza evolución efectiva del IPC EE.UU."),
        ("tc_mayorista_deflactado_ipc", "TC mayorista deflactado por IPC argentino (sin precios externos)", "(TC_may / IPC_AR) base 100", "Índice (Inicio=100)", "Índice deflactado", "Índice", "Doméstico", "BCRA / INDEC", "TC_DEFLACTADO_IPC_AR", "2018-01-01 - vigente", "No incorpora precios externos"),
        ("itcrm_prom", "ITCRM oficial BCRA (o proxy explícito según itcrm_metodo)", "Según itcrm_metodo", "Índice", "Índice real", "Índice", "Multilateral / Proxy", "BCRA / OPM", fuentes_detalle.get("itcrm", {}).get("id", ""), _rango_obs("itcrm"), fuentes_detalle.get("itcrm", {}).get("nota", "")),
        ("factor_bm_externo_mes", "Variación mensual de BM explicada por sector externo (+ expansión / - absorción)", "Suma flujos mensuales", "Millones de $", "ARS", "Flujo", "BCRA", "BCRA", fuentes_detalle.get("factor_bm_externo", {}).get("id", ""), _rango_obs("factor_bm_externo"), "Convención: + expansión / - absorción"),
        ("factor_bm_adelantos_tesoro_mes", "Variación mensual de BM por adelantos transitorios al Tesoro (+ expansión)", "Suma flujos mensuales", "Millones de $", "ARS", "Flujo", "BCRA / Tesoro", "BCRA", fuentes_detalle.get("factor_bm_adelantos_tesoro", {}).get("id", ""), _rango_obs("factor_bm_adelantos_tesoro"), "Solo adelantos transitorios"),
        ("factor_bm_bcra_mes", "Variación mensual de BM por operaciones con el sistema financiero (+ expansión / - absorción)", "Suma flujos mensuales", "Millones de $", "ARS", "Flujo", "BCRA", "BCRA", fuentes_detalle.get("factor_bm_bcra", {}).get("id", ""), _rango_obs("factor_bm_bcra"), "Excluye saldos/stocks de LEFI"),
        ("cobertura_factores_bm", "Cantidad de factores principales de BM disponibles en el mes (0 a 3)", "Conteo no nulos", "Entero", "Adimensional", "Control", "Control calidad", "ETL OPM", "N/A", "2018-01-01 - vigente", "Exige 3/3 para conciliación completa"),
        ("conciliacion_bm_completa", "True solo si dBM y los 3 factores principales están observados", "cobertura == 3", "Booleano", "N/A", "Control", "Control calidad", "ETL OPM", "N/A", "2018-01-01 - vigente", "Impide imputación automática con cero"),
        ("factor_bm_otros_mes", "Residual de conciliación de BM (solo calculado si conciliacion_bm_completa=True)", "dBM - (Ext + Adel + BCRA)", "Millones de $", "ARS", "Flujo residual", "BCRA", "ETL OPM", "N/A", "Según disponibilidad", "NaN cuando falta algún factor primario"),
        ("brecha_ccl", "Brecha cambiaria entre Dólar CCL y TC Mayorista", "(CCL / TC_may - 1)*100", "%", "Adimensional (%)", "Ratio", "Mercado / MULC", "Mercado / BCRA", "CCL_MEP_ARGENTINADATOS", _rango_obs("brecha_cambiaria"), "Cotización venta"),
        ("brecha_mep", "Brecha cambiaria entre Dólar MEP y TC Mayorista", "(MEP / TC_may - 1)*100", "%", "Adimensional (%)", "Ratio", "Mercado / MULC", "Mercado / BCRA", "CCL_MEP_ARGENTINADATOS", _rango_obs("brecha_cambiaria"), "Cotización venta"),
    ]
    cols = [
        "variable", "definicion", "formula", "unidad", "moneda", "clasificacion",
        "universo", "fuente", "id_oficial", "cobertura_temporal", "notas_metodologicas",
    ]
    df_dic = pd.DataFrame(definiciones_derivadas, columns=cols)
    df_dic.to_csv(path_csv, index=False, encoding="utf-8")
    with open(path_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "version_metodologia": VERSION_METODOLOGIA,
                "variables": df_dic.to_dict(orient="records"),
                "series_fuente": fuentes_detalle,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


def exportar_auditoria_bm(df: pd.DataFrame, path: str = "auditoria_base_monetaria.csv"):
    """Exporta tabla mensual de auditoría de conciliación de la Base Monetaria."""
    cols_aud = [
        "base_monetaria_fin",
        "variacion_bm_mes",
        "factor_bm_externo_mes",
        "factor_bm_adelantos_tesoro_mes",
        "factor_bm_bcra_mes",
        "suma_factores_identificados_mes",
        "factor_bm_otros_mes",
        "cobertura_factores_bm",
        "estado_conciliacion_bm",
        "factores_bm_faltantes",
    ]
    disponibles = [c for c in cols_aud if c in df.columns]
    df[disponibles].reset_index().to_csv(path, index=False, encoding="utf-8")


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
    # Garantía de nombres únicos <= 32 caracteres para Stata 118
    cols_stata_unicas = []
    vistos_stata = set()
    for c in df_stata.columns:
        base_c = c[:32]
        cand = base_c
        n_dup = 1
        while cand in vistos_stata:
            suf = f"_{n_dup}"
            cand = f"{base_c[:32 - len(suf)]}{suf}"
            n_dup += 1
        vistos_stata.add(cand)
        cols_stata_unicas.append(cand)
    df_stata.columns = cols_stata_unicas
    df_stata.to_stata("opm_series_svar.dta", write_index=False, version=118)

    exportar_diccionario_variables(fuentes_detalle, "diccionario_variables.csv", "diccionario_variables.json")
    exportar_auditoria_bm(panel, "auditoria_base_monetaria.csv")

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
