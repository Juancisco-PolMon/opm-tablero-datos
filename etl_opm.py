import io
import json
import os
import re
import ssl
import sys
import time
import urllib3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

VERSION_METODOLOGIA = "OPM-3.0.2"
VINTAGES_DIR = Path("vintages")


# ==============================================================================
# 0. SESIÓN HTTP CON SOPORTE TLS LEGACY Y HELPERS DE SERIES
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


def crear_sesion_http() -> requests.Session:
    s = requests.Session()
    s.headers.update(
        {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            "Accept": "application/json, text/csv, */*",
            "Accept-Language": "es-AR,es;q=0.9,en;q=0.8",
        }
    )
    adapter = LegacyTLSAdapter(max_retries=2)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


SESSION = crear_sesion_http()


def _get_serie_num(df: pd.DataFrame, col: str) -> pd.Series:
    """Devuelve siempre una pd.Series numérica alineada a df.index, incluso si la columna no existe."""
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype="float64")


# ==============================================================================
# 1. NORMALIZACIÓN DE ABREVIATURAS Y DESCUBRIMIENTO EN CATÁLOGOS OFICIALES
# ==============================================================================

ABREVIATURAS_MAP = {
    "gob": "gobierno",
    "nac": "nacional",
    "dep": "depositos",
    "depros": "depositos",
    "priv": "privado",
    "pub": "publico",
    "ext": "externo",
    "fin": "financiero",
    "mon": "monetaria",
    "ind": "indice",
    "sal": "salarios",
    "reg": "registrado",
    "nuc": "nucleo",
    "est": "estacional",
    "serv": "servicios",
    "pas": "pasivos",
    "act": "activos",
    "res": "reservas",
    "int": "internacionales",
    "tit": "titulos",
    "bcra": "banco central",
    "spn": "sector publico nacional",
    "prest": "prestamos",
    "tot": "total",
    "prom": "promedio",
    "var": "variacion",
    "ia": "interanual",
    "mens": "mensual",
    "trim": "trimestral",
}


def normalizar_texto(texto: str) -> str:
    if not texto:
        return ""
    txt = str(texto).lower()
    for k, v in {"á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u", "ü": "u", "ñ": "n"}.items():
        txt = txt.replace(k, v)
    tokens = re.findall(r"[a-z0-9]+", txt)
    expandidos = []
    for tok in tokens:
        expandidos.append(tok)
        if tok in ABREVIATURAS_MAP:
            expandidos.extend(ABREVIATURAS_MAP[tok].split())
    return " ".join(dict.fromkeys(expandidos))


def es_frecuencia_mensual_valida(sid: str, freq_meta: str, titulo: str) -> bool:
    sid_up = (sid or "").upper()
    if "_T_" in sid_up or "_A_" in sid_up or "_S_" in sid_up:
        return False
    f_norm = normalizar_texto(freq_meta)
    if f_norm:
        if any(x in f_norm for x in ["trimestral", "anual", "semestral", "quarterly", "annual"]):
            return False
        if any(x in f_norm for x in ["mensual", "monthly", "diaria", "daily", "p1m", "p1d"]):
            return True
    t_norm = normalizar_texto(titulo)
    if "trimestral" in t_norm or "anual" in t_norm:
        return False
    return "_M_" in sid_up or "_D_" in sid_up or "_0_M_" in sid_up or "_0_0_" in sid_up


def descargar_serie_datos_gob(sid: str, start_date: str = "2018-01-01") -> tuple[pd.Series, dict, str]:
    url = "https://apis.datos.gob.ar/series/api/series/"
    params = {"ids": sid, "start_date": start_date, "limit": 5000, "format": "json"}
    try:
        r = SESSION.get(url, params=params, timeout=20, verify=False)
        if r.status_code != 200:
            return pd.Series(dtype=float), {}, f"HTTP {r.status_code} en ID {sid}"
        js = r.json()
        if "errors" in js and js["errors"]:
            return pd.Series(dtype=float), {}, f"Error API DatosGob ({sid}): {js['errors'][0]}"
        rows = js.get("data", [])
        meta_list = js.get("meta", [])
        meta_field = {}
        if len(meta_list) >= 2 and isinstance(meta_list[1], dict):
            meta_field = meta_list[1].get("field", {}) or meta_list[1]
        if not rows:
            return pd.Series(dtype=float), meta_field, f"Sin observaciones en {sid}"

        fechas, valores = [], []
        for row in rows:
            if len(row) >= 2 and row[1] is not None:
                fechas.append(row[0])
                valores.append(float(row[1]))
        if not fechas:
            return pd.Series(dtype=float), meta_field, f"Todos los valores nulos en {sid}"

        s = pd.Series(valores, index=pd.to_datetime(fechas), name=sid).sort_index()
        s = s[~s.index.duplicated(keep="last")]
        return s, meta_field, "ok"
    except Exception as exc:
        return pd.Series(dtype=float), {}, f"Excepción DatosGob ({sid}): {exc}"


def buscar_y_resolver_datos_gob(
    nombre: str,
    cfg: dict,
    start_date: str = "2018-01-01",
    min_obs: int = 6,
) -> tuple[pd.Series, str, str, str, str]:
    frecuencia_req = cfg.get("frecuencia", "Mensual")
    requerir = [normalizar_texto(w) for w in cfg.get("requerir", [])]
    evitar = [normalizar_texto(w) for w in cfg.get("evitar", [])]
    preferir = [normalizar_texto(w) for w in cfg.get("preferir", [])]
    unidad_req = [normalizar_texto(u) for u in cfg.get("unidad_requerida", [])]

    ids_conocidos = list(cfg.get("ids_conocidos", []))
    candidatos_ids = list(ids_conocidos)
    scores_map = {sid: 10 for sid in ids_conocidos}
    query = cfg.get("query", "")

    if query:
        try:
            r = SESSION.get(
                "https://apis.datos.gob.ar/series/api/search/",
                params={"q": query, "limit": 45},
                timeout=20,
                verify=False,
            )
            if r.status_code == 200:
                hits = r.json().get("data", [])
                scored = []
                for h in hits:
                    field = h.get("field", {}) or {}
                    dataset = h.get("dataset", {}) or {}
                    sid = field.get("id") or h.get("id")
                    if not sid:
                        continue
                    titulo = field.get("title", "")
                    desc = field.get("description", "")
                    unidad = field.get("units", "")
                    freq = field.get("frequency", "") or dataset.get("accrualPeriodicity", "")

                    if frecuencia_req == "Mensual" and not es_frecuencia_mensual_valida(sid, freq, titulo):
                        continue
                    if frecuencia_req == "Trimestral" and "_T_" not in sid.upper() and "trimestral" not in normalizar_texto(freq):
                        continue

                    blob = normalizar_texto(f"{sid} {titulo} {desc} {unidad}")
                    if any(bad in blob for bad in evitar if bad):
                        continue
                    if requerir and not all(req in blob for req in requerir if req):
                        continue
                    if unidad_req and not any(u in normalizar_texto(unidad) for u in unidad_req):
                        continue

                    score = sum(2 for p in preferir if p and p in blob)
                    scored.append((score, sid))

                scored.sort(key=lambda x: x[0], reverse=True)
                for sc, sid in scored:
                    if sid not in candidatos_ids:
                        candidatos_ids.append(sid)
                        scores_map[sid] = sc
        except Exception:
            pass

    if not candidatos_ids:
        return (
            pd.Series(dtype=float),
            "",
            cfg.get("universo", nombre),
            cfg.get("unidad", ""),
            f"Sin candidatos compatibles en catálogo Datos Argentina para '{query}'",
        )

    hoy_dt = pd.Timestamp.today()
    validos = []
    ultimo_motivo = "Sin datos"

    for sid in candidatos_ids[:10]:
        s, meta, status = descargar_serie_datos_gob(sid, start_date=start_date)
        if s.empty:
            ultimo_motivo = status
            continue

        titulo = meta.get("title") or sid
        desc = meta.get("description") or ""
        unidad = meta.get("units") or cfg.get("unidad", "")
        freq = meta.get("frequency") or ""

        if frecuencia_req == "Mensual" and not es_frecuencia_mensual_valida(sid, freq, titulo):
            ultimo_motivo = f"Descartado {sid}: frecuencia no mensual ({freq or 'ID no mensual'})"
            continue

        blob = normalizar_texto(f"{sid} {titulo} {desc} {unidad}")
        if any(bad in blob for bad in evitar if bad):
            ultimo_motivo = f"Descartado {sid} ({titulo}): contiene término excluido"
            continue
        if requerir and not all(req in blob for req in requerir if req):
            ultimo_motivo = f"Descartado {sid} ({titulo}): no cumple palabras requeridas tras normalizar"
            continue
        if unidad_req and unidad and not any(u in normalizar_texto(unidad) for u in unidad_req):
            ultimo_motivo = f"Descartado {sid}: unidad '{unidad}' incompatible"
            continue

        if frecuencia_req == "Trimestral":
            s_m = s.resample("QS").last()
        elif cfg.get("tipo") == "flujo":
            s_m = s.resample("MS").sum(min_count=1)
        elif cfg.get("agg") == "mean":
            s_m = s.resample("MS").mean()
        else:
            s_m = s.resample("MS").last()

        n_valid = int(s_m.notna().sum())
        if n_valid < min_obs:
            ultimo_motivo = f"Descartado {sid}: observaciones insuficientes ({n_valid} < {min_obs})"
            continue

        ult_fecha = s_m.dropna().index.max()
        sc = scores_map.get(sid, 0) + sum(2 for p in preferir if p and p in blob)
        validos.append((ult_fecha, sc, n_valid, s_m, sid, titulo, unidad))

        # Si ya encontramos una serie vigente (rezago <= 90 días), cortamos sin descargar el resto
        if (hoy_dt - ult_fecha).days <= 90:
            break

    if validos:
        # Prioriza la serie con última fecha más reciente; desempata por relevancia y longitud
        validos.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        _, _, _, s_best, sid_best, tit_best, uni_best = validos[0]
        return s_best, sid_best, tit_best, uni_best, "Validado en catálogo Datos Argentina"

    return (
        pd.Series(dtype=float),
        "",
        cfg.get("universo", nombre),
        cfg.get("unidad", ""),
        ultimo_motivo,
    )


# ==============================================================================
# 2. CONECTOR DIRECTO BCRA (CON PAGINACIÓN Y VALIDACIÓN DE CATÁLOGO)
# ==============================================================================


def obtener_catalogo_bcra() -> list[dict]:
    for u in [
        "https://api.bcra.gob.ar/estadisticas/v4.0/monetarias",
        "https://api.bcra.gob.ar/estadisticas/v3.0/monetarias",
        "https://api.bcra.gob.ar/estadisticas/v2.0/principalesvariables",
    ]:
        try:
            r = SESSION.get(u, timeout=15, verify=False)
            if r.status_code == 200:
                res = r.json().get("results", [])
                if isinstance(res, list) and res:
                    return res
        except Exception:
            continue
    return []


def descargar_variable_bcra_por_id(
    id_var: int,
    desde: str = "2018-01-01",
    hasta: str | None = None,
) -> tuple[pd.Series, str | None, str]:
    if hasta is None:
        hasta = pd.Timestamp.today().strftime("%Y-%m-%d")

    fechas, valores = [], []
    exito_api = False

    for ver in ["v4.0", "v3.0"]:
        fechas, valores = [], []
        offset, limit = 0, 1000
        while True:
            url = f"https://api.bcra.gob.ar/estadisticas/{ver}/monetarias/{id_var}"
            params = {"desde": desde, "hasta": hasta, "limit": limit, "offset": offset}
            try:
                r = SESSION.get(url, params=params, timeout=20, verify=False)
                if r.status_code != 200:
                    break
                res = r.json().get("results", [])
                if not res:
                    exito_api = len(fechas) > 0
                    break
                exito_api = True
                for item in res:
                    # En v4.0 puede venir anidado en item["detalle"] o directo en item
                    if "detalle" in item and isinstance(item["detalle"], list):
                        for d_it in item["detalle"]:
                            f, v = d_it.get("fecha"), d_it.get("valor")
                            if f is not None and v is not None:
                                fechas.append(f)
                                valores.append(float(v))
                    else:
                        f, v = item.get("fecha"), item.get("valor")
                        if f is not None and v is not None:
                            fechas.append(f)
                            valores.append(float(v))
                if len(res) < limit:
                    break
                offset += limit
            except Exception:
                break
        if exito_api and fechas:
            break

    if not fechas:
        url_v2 = f"https://api.bcra.gob.ar/estadisticas/v2.0/DatosVariable/{id_var}/{desde}/{hasta}"
        try:
            r = SESSION.get(url_v2, timeout=20, verify=False)
            if r.status_code == 200:
                for item in r.json().get("results", []):
                    f, v = item.get("fecha"), item.get("valor")
                    if f is not None and v is not None:
                        fechas.append(f)
                        valores.append(float(v))
        except Exception as exc:
            return pd.Series(dtype=float), None, f"Error conexión BCRA id={id_var}: {exc}"

    if not fechas:
        return pd.Series(dtype=float), None, f"BCRA id={id_var} sin datos en {desde}..{hasta}"

    s = pd.Series(valores, index=pd.to_datetime(fechas), name=f"bcra_{id_var}").sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s, s.index.max().strftime("%Y-%m-%d"), "ok"


def resolver_variable_bcra(
    catalogo: list[dict],
    ids_preferidos: list[int],
    grupos_kw: list[list[str]],
    evitar_kw: list[str] | None = None,
    desde: str = "2018-01-01",
    hasta: str | None = None,
) -> tuple[pd.Series, str, str, str | None, str]:
    evitar_norm = [normalizar_texto(w) for w in (evitar_kw or [])]
    cat_by_id = {int(item["idVariable"]): item for item in catalogo if "idVariable" in item}

    # Para IDs explícitos conocidos, solo aplicamos evitar_kw para no descartar por ligeras variaciones de redacción
    for vid in ids_preferidos:
        item = cat_by_id.get(int(vid))
        desc = item.get("descripcion", f"Variable BCRA {vid}") if item else f"Variable BCRA {vid}"
        desc_norm = normalizar_texto(desc)
        if item and evitar_norm and any(bad in desc_norm for bad in evitar_norm if bad):
            continue
        s, ult_d, _ = descargar_variable_bcra_por_id(int(vid), desde=desde, hasta=hasta)
        if not s.empty:
            return s, str(vid), desc, ult_d, f"BCRA API directa (id={vid})"

    for grp in grupos_kw:
        grp_norm = [normalizar_texto(k) for k in grp]
        for item in catalogo:
            vid = item.get("idVariable")
            desc = item.get("descripcion", "")
            desc_norm = normalizar_texto(desc)
            if evitar_norm and any(bad in desc_norm for bad in evitar_norm if bad):
                continue
            if all(k in desc_norm for k in grp_norm):
                s, ult_d, _ = descargar_variable_bcra_por_id(int(vid), desde=desde, hasta=hasta)
                if not s.empty:
                    return s, str(vid), desc, ult_d, f"BCRA API catálogo (id={vid})"

    return (
        pd.Series(dtype=float),
        "",
        " / ".join(" ".join(g) for g in grupos_kw),
        None,
        "Sin respuesta de API BCRA directa",
    )


# ==============================================================================
# 3. CONFIGURACIÓN DE SERIES (INDEC, BCRA, MECON Y EXTERNAS)
# ==============================================================================

SERIES_CRITICAS = {"base_monetaria", "m2_privado", "ipc_general", "tc_mayorista"}

SERIES_INDEC_CONFIG = {
    "ipc_general": {
        "ids_conocidos": ["148.3_INIVELNAL_DICI_M_26"],
        "query": "ipc nivel general nacional diciembre 2016",
        "requerir": ["nivel general"],
        "evitar": ["variacion", "interanual", "gba", "pampeana", "cuyo", "nea", "noa", "patagonia"],
        "preferir": ["nacional", "diciembre 2016"],
        "organismo": "INDEC",
        "universo": "Total Nacional — IPC Nivel General",
        "unidad": "Índice (Dic 2016=100)",
        "frecuencia": "Mensual",
        "clasificacion": "Índice",
    },
    "ipc_nucleo": {
        "ids_conocidos": ["148.3_INUCLEONAL_DICI_M_19"],
        "query": "ipc nucleo nacional diciembre 2016",
        "requerir": ["nucleo"],
        "evitar": ["variacion", "interanual", "gba", "pampeana", "cuyo", "nea", "noa", "patagonia"],
        "preferir": ["nacional", "diciembre 2016"],
        "organismo": "INDEC",
        "universo": "Total Nacional — IPC Núcleo",
        "unidad": "Índice (Dic 2016=100)",
        "frecuencia": "Mensual",
        "clasificacion": "Índice",
    },
    "ipc_regulados": {
        "ids_conocidos": ["148.3_IREGULANAL_DICI_M_22"],
        "query": "ipc regulados nacional diciembre 2016",
        "requerir": ["regulados"],
        "evitar": ["variacion", "interanual", "gba", "pampeana", "cuyo", "nea", "noa", "patagonia"],
        "preferir": ["nacional", "diciembre 2016"],
        "organismo": "INDEC",
        "universo": "Total Nacional — IPC Regulados",
        "unidad": "Índice (Dic 2016=100)",
        "frecuencia": "Mensual",
        "clasificacion": "Índice",
    },
    "ipc_bienes": {
        "ids_conocidos": ["148.3_IBIENESNAL_DICI_M_19"],
        "query": "ipc bienes nacional mensual diciembre 2016",
        "requerir": ["bienes"],
        "evitar": ["variacion", "interanual", "gba", "trimestral"],
        "preferir": ["nacional", "diciembre 2016", "bienes"],
        "organismo": "INDEC",
        "universo": "Total Nacional — IPC Bienes",
        "unidad": "Índice (Dic 2016=100)",
        "frecuencia": "Mensual",
        "clasificacion": "Índice",
    },
    "ipc_servicios": {
        "ids_conocidos": ["148.3_ISERVICNAL_DICI_M_22"],
        "query": "ipc servicios nacional mensual diciembre 2016",
        "requerir": ["servicios"],
        "evitar": ["variacion", "interanual", "gba", "trimestral"],
        "preferir": ["nacional", "diciembre 2016", "servicios"],
        "organismo": "INDEC",
        "universo": "Total Nacional — IPC Servicios",
        "unidad": "Índice (Dic 2016=100)",
        "frecuencia": "Mensual",
        "clasificacion": "Índice",
    },
    "emae_se": {
        "ids_conocidos": ["143.3_NO_PR_2004_A_31"],
        "query": "emae desestacionalizado indice 2004",
        "requerir": ["desestacionalizado"],
        "evitar": ["variacion", "tendencia"],
        "preferir": ["emae", "desestacionalizado"],
        "organismo": "INDEC",
        "universo": "EMAE Desestacionalizado",
        "unidad": "Índice (2004=100)",
        "frecuencia": "Mensual",
        "clasificacion": "Índice",
    },
    "emae_original": {
        "ids_conocidos": ["143.3_NO_PR_2004_A_21"],
        "query": "emae original indice 2004",
        "requerir": ["emae"],
        "evitar": ["variacion", "desestacionalizado", "tendencia"],
        "preferir": ["original", "2004"],
        "organismo": "INDEC",
        "universo": "EMAE Nivel General Original",
        "unidad": "Índice (2004=100)",
        "frecuencia": "Mensual",
        "clasificacion": "Índice",
    },
    "indice_salarios_total": {
        "ids_conocidos": ["149.1_TL_INDIIOS_OCTU_0_21"],
        "query": "indice salarios total nivel general",
        "requerir": ["salarios"],
        "evitar": ["variacion", "publico", "privado registrado"],
        "preferir": ["total", "nivel general", "salarios"],
        "organismo": "INDEC",
        "universo": "Índice de Salarios Total (INDEC · incluye sector no registrado)",
        "unidad": "Índice (Oct 2016=100)",
        "frecuencia": "Mensual",
        "clasificacion": "Índice",
    },
    "pib_nominal_trimestral": {
        "ids_conocidos": ["9.2_PPC_2004_T_21", "9.1_PPC_2004_T_20"],
        "query": "producto interno bruto precios corrientes millones",
        "requerir": ["precios corrientes"],
        "evitar": ["variacion", "dolares", "per capita", "constantes"],
        "preferir": ["producto interno bruto", "millones"],
        "organismo": "INDEC",
        "universo": "Cuentas Nacionales — PIB a precios corrientes",
        "unidad": "Millones de $",
        "frecuencia": "Trimestral",
        "clasificacion": "Flujo trimestral",
    },
}

SERIES_DATOS_GOB_MON_FISCAL = {
    "depositos_gob_nac_bcra": {
        "ids_conocidos": ["300.1_AP_PAS_DEPROS_0_M_30"],
        "query": "depositos gobierno nacional bcra millones",
        "requerir": ["depositos", "gobierno", "nacional"],
        "evitar": ["dolares", "extranjera", "provincial"],
        "preferir": ["gobierno nacional", "otros"],
        "organismo": "BCRA / Datos Argentina",
        "universo": "BCRA — Depósitos del Gobierno Nacional y otros en pesos",
        "unidad": "Millones de $",
        "frecuencia": "Mensual",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "m2_privado": {
        "ids_conocidos": ["331.2_SALDO_M2_PR_0_M_22"],
        "query": "m2 privado pesos millones bcra",
        "requerir": ["m2", "privado"],
        "evitar": ["variacion", "dolares", "interanual"],
        "preferir": ["m2", "privado", "pesos"],
        "organismo": "BCRA / Datos Argentina",
        "universo": "Sector privado no financiero en pesos (M2)",
        "unidad": "Millones de $",
        "frecuencia": "Mensual",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "m3_privado": {
        "ids_conocidos": ["331.2_SALDO_M3_PR_0_M_22"],
        "query": "m3 privado pesos millones bcra",
        "requerir": ["m3", "privado"],
        "evitar": ["variacion", "dolares", "interanual"],
        "preferir": ["m3", "privado", "pesos"],
        "organismo": "BCRA / Datos Argentina",
        "universo": "Sector privado no financiero en pesos (M3 = M2 + Plazo Fijo)",
        "unidad": "Millones de $",
        "frecuencia": "Mensual",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "depositos_privados_pesos": {
        "ids_conocidos": [],
        "query": "depositos sector privado pesos millones bcra",
        "requerir": ["depositos", "privado", "pesos"],
        "evitar": ["variacion", "dolares", "extranjera", "tasa"],
        "preferir": ["sector privado", "pesos", "total"],
        "organismo": "BCRA / Datos Argentina",
        "universo": "Depósitos del sector privado no financiero en pesos",
        "unidad": "Millones de $",
        "frecuencia": "Mensual",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "depositos_vista_privados": {
        "ids_conocidos": [],
        "query": "depositos a la vista sector privado pesos millones",
        "requerir": ["depositos", "vista", "privado"],
        "evitar": ["variacion", "dolares", "extranjera"],
        "preferir": ["vista", "privado", "pesos"],
        "organismo": "BCRA / Datos Argentina",
        "universo": "Depósitos a la vista del sector privado en pesos",
        "unidad": "Millones de $",
        "frecuencia": "Mensual",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "depositos_plazo_privados": {
        "ids_conocidos": [],
        "query": "depositos plazo fijo sector privado pesos millones",
        "requerir": ["plazo", "privado"],
        "evitar": ["variacion", "dolares", "extranjera", "tasa", "uva"],
        "preferir": ["plazo", "privado", "pesos"],
        "organismo": "BCRA / Datos Argentina",
        "universo": "Depósitos a plazo fijo del sector privado en pesos",
        "unidad": "Millones de $",
        "frecuencia": "Mensual",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "prestamos_privado_pesos": {
        "ids_conocidos": ["331.2_SALDO_PR_PR_0_M_26"],
        "query": "prestamos sector privado pesos millones bcra",
        "requerir": ["prestamos", "privado"],
        "evitar": ["variacion", "dolares", "extranjera", "tasa"],
        "preferir": ["prestamos", "sector privado", "pesos"],
        "organismo": "BCRA / Datos Argentina",
        "universo": "Préstamos al sector privado no financiero en pesos",
        "unidad": "Millones de $",
        "frecuencia": "Mensual",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "resultado_primario_spn": {
        "ids_conocidos": ["452.3_RESULTADO_RIO_0_M_18", "379.9_RESULTADO_RIO_0_M_20"],
        "query": "resultado primario sector publico nacional millones",
        "requerir": ["resultado", "primario"],
        "evitar": ["pib", "porcentaje", "provincial", "acumulado"],
        "preferir": ["resultado primario", "sector publico nacional"],
        "organismo": "MECON · Secretaría de Hacienda",
        "universo": "Sector Público Nacional — Resultado Primario Base Caja",
        "unidad": "Millones de $",
        "frecuencia": "Mensual",
        "clasificacion": "Flujo",
        "tipo": "flujo",
    },
    "resultado_financiero_spn": {
        "ids_conocidos": ["452.3_RESULTADO_ERO_0_M_20", "379.9_RESULTADO_ERO_0_M_22"],
        "query": "resultado financiero sector publico nacional millones",
        "requerir": ["resultado", "financiero"],
        "evitar": ["pib", "porcentaje", "provincial", "acumulado"],
        "preferir": ["resultado financiero", "sector publico nacional"],
        "organismo": "MECON · Secretaría de Hacienda",
        "universo": "Sector Público Nacional — Resultado Financiero Base Caja",
        "unidad": "Millones de $",
        "frecuencia": "Mensual",
        "clasificacion": "Flujo",
        "tipo": "flujo",
    },
    "colocaciones_deuda_pesos": {
        "ids_conocidos": [],
        "query": "colocaciones deuda tesoro pesos valor efectivo millones",
        "requerir": ["colocaciones"],
        "evitar": ["dolares", "externa", "provincial"],
        "preferir": ["pesos", "efectivo"],
        "organismo": "MECON · Secretaría de Finanzas",
        "universo": "Licitaciones de deuda del Tesoro Nacional en pesos",
        "unidad": "Millones de $",
        "frecuencia": "Mensual",
        "clasificacion": "Flujo",
        "tipo": "flujo",
    },
    "vencimientos_deuda_pesos": {
        "ids_conocidos": [],
        "query": "vencimientos deuda tesoro pesos millones",
        "requerir": ["vencimientos"],
        "evitar": ["dolares", "externa", "provincial"],
        "preferir": ["deuda", "pesos"],
        "organismo": "MECON · Secretaría de Finanzas",
        "universo": "Vencimientos de deuda del Tesoro Nacional en pesos",
        "unidad": "Millones de $",
        "frecuencia": "Mensual",
        "clasificacion": "Flujo",
        "tipo": "flujo",
    },
    "vencimientos_deuda_dolares": {
        "ids_conocidos": [],
        "query": "vencimientos deuda moneda extranjera dolares millones",
        "requerir": ["vencimientos"],
        "evitar": ["pesos", "provincial"],
        "preferir": ["dolares", "moneda extranjera"],
        "organismo": "MECON · Secretaría de Finanzas",
        "universo": "Servicios de deuda del Tesoro en moneda extranjera",
        "unidad": "Millones de USD",
        "frecuencia": "Mensual",
        "clasificacion": "Flujo",
        "tipo": "flujo",
    },
    "deuda_pesos_tasa_fija": {
        "ids_conocidos": [],
        "query": "deuda publica pesos tasa fija millones",
        "requerir": ["deuda", "pesos", "tasa", "fija"],
        "evitar": ["dolares", "externa", "intereses"],
        "preferir": ["tasa fija", "pesos"],
        "organismo": "MECON · Secretaría de Finanzas",
        "universo": "Deuda Pública Nacional en pesos a tasa fija",
        "unidad": "Millones de $",
        "frecuencia": "Mensual",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "deuda_pesos_cer": {
        "ids_conocidos": [],
        "query": "deuda publica pesos ajustable cer millones",
        "requerir": ["deuda", "cer"],
        "evitar": ["dolares", "externa", "coeficiente"],
        "preferir": ["cer", "pesos"],
        "organismo": "MECON · Secretaría de Finanzas",
        "universo": "Deuda Pública Nacional en pesos ajustable por CER",
        "unidad": "Millones de $",
        "frecuencia": "Mensual",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "deuda_pesos_dollar_linked": {
        "ids_conocidos": [],
        "query": "deuda publica moneda extranjera pagadera en pesos dollar linked",
        "requerir": ["deuda", "linked"],
        "evitar": ["externa", "organismos"],
        "preferir": ["linked", "pesos"],
        "organismo": "MECON · Secretaría de Finanzas",
        "universo": "Deuda Pública Nacional vinculada al dólar (Dollar Linked / Dual)",
        "unidad": "Millones de $",
        "frecuencia": "Mensual",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "deuda_tenedores_privados": {
        "ids_conocidos": [],
        "query": "deuda publica tenedores sector privado millones",
        "requerir": ["deuda", "privado"],
        "evitar": ["externa", "per capita"],
        "preferir": ["privado", "deuda"],
        "organismo": "MECON · Secretaría de Finanzas",
        "universo": "Tenencias de deuda pública del Sector Privado",
        "unidad": "Millones de $",
        "frecuencia": "Mensual",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
}


# ==============================================================================
# 4. CONECTORES EXTERNOS (FRED CPI, ITCRM OFICIAL, REM BCRA, CCL/MEP)
# ==============================================================================


def obtener_ipc_eeuu_fred(start_date: str = "2018-01-01") -> tuple[pd.Series, dict]:
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL"
    try:
        r = SESSION.get(url, timeout=20, verify=False)
        if r.status_code == 200 and "CPIAUCSL" in r.text:
            df_f = pd.read_csv(io.StringIO(r.text))
            d_col, v_col = df_f.columns[0], df_f.columns[1]
            df_f[d_col] = pd.to_datetime(df_f[d_col], errors="coerce")
            df_f[v_col] = pd.to_numeric(df_f[v_col], errors="coerce")
            df_f = df_f.dropna(subset=[d_col, v_col]).set_index(d_col)
            s = df_f[v_col].resample("MS").last()
            s = s[s.index >= pd.to_datetime(start_date)]
            if not s.empty:
                return s, {
                    "id": "CPIAUCSL",
                    "nombre_completo": "Consumer Price Index for All Urban Consumers (U.S. City Average)",
                    "organismo": "BLS / FRED St. Louis",
                    "fuente": "FRED CSV directo",
                    "unidad": "Índice (1982-84=100)",
                    "clasificacion": "Índice",
                    "estado": "ok",
                    "n_obs": int(s.notna().sum()),
                    "primera_obs": s.index.min().strftime("%Y-%m-%d"),
                    "ultima_obs": s.index.max().strftime("%Y-%m-%d"),
                    "ultima_fecha_diaria": s.index.max().strftime("%Y-%m-%d"),
                    "ultimo_valor": round(float(s.iloc[-1]), 3),
                    "nota": "Descarga CSV directa desde FRED",
                }
        err = f"HTTP {r.status_code}"
    except Exception as exc:
        err = str(exc)

    return pd.Series(dtype=float), {
        "id": "CPIAUCSL",
        "nombre_completo": "IPC EE.UU. (CPIAUCSL)",
        "organismo": "BLS / FRED",
        "fuente": "FRED CSV",
        "unidad": "Índice",
        "clasificacion": "Índice",
        "estado": "pendiente",
        "n_obs": 0,
        "primera_obs": None,
        "ultima_obs": None,
        "ultima_fecha_diaria": None,
        "ultimo_valor": None,
        "nota": f"Pendiente de fuente: {err}",
    }


def obtener_itcrm_oficial(
    catalogo_bcra: list[dict], start_date: str = "2018-01-01", hoy: str = ""
) -> tuple[pd.Series, pd.Series, dict]:
    s_bcra, vid, desc, ult_d, nota = resolver_variable_bcra(
        catalogo_bcra,
        ids_preferidos=[],
        grupos_kw=[["itcrm"], ["tipo", "cambio", "real", "multilateral"]],
        evitar_kw=["bilateral"],
        desde=start_date,
        hasta=hoy,
    )
    if not s_bcra.empty:
        s_prom = s_bcra.resample("MS").mean()
        s_fin = s_bcra.resample("MS").last()
        return s_prom, s_fin, {
            "id": f"BCRA_{vid}",
            "nombre_completo": desc,
            "organismo": "BCRA",
            "fuente": "BCRA API directa",
            "unidad": "Índice (17-dic-2015=100)",
            "clasificacion": "Índice",
            "estado": "ok",
            "n_obs": int(s_prom.notna().sum()),
            "primera_obs": s_prom.dropna().index.min().strftime("%Y-%m-%d"),
            "ultima_obs": s_prom.dropna().index.max().strftime("%Y-%m-%d"),
            "ultima_fecha_diaria": ult_d,
            "ultimo_valor": round(float(s_prom.dropna().iloc[-1]), 2),
            "nota": f"{nota} · Último diario: {ult_d}",
        }

    for url_xls in [
        "https://www.bcra.gob.ar/Pdfs/PublicacionesEstadisticas/ITCRMSerie.xls",
        "https://www.bcra.gob.ar/Pdfs/PublicacionesEstadisticas/ITCRMSerie.xlsx",
    ]:
        try:
            r = SESSION.get(url_xls, timeout=20, verify=False)
            if r.status_code == 200 and len(r.content) > 2000:
                df_x = pd.read_excel(io.BytesIO(r.content), sheet_name=0)
                header_row = None
                for i in range(min(15, len(df_x))):
                    row_str = " ".join(str(x).lower() for x in df_x.iloc[i].tolist())
                    if "fecha" in row_str and "itcrm" in row_str:
                        header_row = i
                        break
                if header_row is not None:
                    df_x.columns = [str(c).strip() for c in df_x.iloc[header_row].tolist()]
                    df_x = df_x.iloc[header_row + 1 :].copy()
                    col_f = [c for c in df_x.columns if "fecha" in c.lower()][0]
                    col_v = [c for c in df_x.columns if c.lower().strip() == "itcrm" or "itcrm" in c.lower()][0]
                    df_x[col_f] = pd.to_datetime(df_x[col_f], errors="coerce")
                    df_x[col_v] = pd.to_numeric(df_x[col_v], errors="coerce")
                    df_x = df_x.dropna(subset=[col_f, col_v]).set_index(col_f).sort_index()
                    df_x = df_x[df_x.index >= pd.to_datetime(start_date)]
                    if not df_x.empty:
                        ult_d = df_x.index.max().strftime("%Y-%m-%d")
                        s_prom = df_x[col_v].resample("MS").mean()
                        s_fin = df_x[col_v].resample("MS").last()
                        return s_prom, s_fin, {
                            "id": "ITCRMSerie.xls",
                            "nombre_completo": "Índice de Tipo de Cambio Real Multilateral (Planilla Oficial BCRA)",
                            "organismo": "BCRA",
                            "fuente": "BCRA Planilla Oficial XLS",
                            "unidad": "Índice (17-dic-2015=100)",
                            "clasificacion": "Índice",
                            "estado": "ok",
                            "n_obs": int(s_prom.notna().sum()),
                            "primera_obs": s_prom.dropna().index.min().strftime("%Y-%m-%d"),
                            "ultima_obs": s_prom.dropna().index.max().strftime("%Y-%m-%d"),
                            "ultima_fecha_diaria": ult_d,
                            "ultimo_valor": round(float(s_prom.dropna().iloc[-1]), 2),
                            "nota": f"Descargado desde planilla oficial BCRA (hasta {ult_d})",
                        }
        except Exception:
            continue

    s_gob, sid, titulo, unidad, nota_gob = buscar_y_resolver_datos_gob(
        "itcrm",
        {
            "ids_conocidos": ["116.4_TCRZE_2015_D_36_4"],
            "query": "indice tipo de cambio real multilateral itcrm",
            "requerir": ["itcrm"],
            "evitar": ["bilateral"],
            "preferir": ["multilateral", "itcrm"],
            "frecuencia": "Mensual",
            "unidad": "Índice (17-dic-2015=100)",
        },
        start_date=start_date,
    )
    if not s_gob.empty:
        ult_m = s_gob.dropna().index.max().strftime("%Y-%m-%d")
        return s_gob, s_gob, {
            "id": sid,
            "nombre_completo": titulo,
            "organismo": "BCRA / Datos Argentina",
            "fuente": "Datos Argentina (espejo)",
            "unidad": unidad,
            "clasificacion": "Índice",
            "estado": "ok",
            "n_obs": int(s_gob.notna().sum()),
            "primera_obs": s_gob.dropna().index.min().strftime("%Y-%m-%d"),
            "ultima_obs": ult_m,
            "ultima_fecha_diaria": ult_m,
            "ultimo_valor": round(float(s_gob.dropna().iloc[-1]), 2),
            "nota": f"{nota_gob} (espejo Datos Argentina)",
        }

    return pd.Series(dtype=float), pd.Series(dtype=float), {
        "id": "",
        "nombre_completo": "Índice de Tipo de Cambio Real Multilateral (ITCRM)",
        "organismo": "BCRA",
        "fuente": "BCRA / Datos Argentina",
        "unidad": "Índice (17-dic-2015=100)",
        "clasificacion": "Índice",
        "estado": "pendiente",
        "n_obs": 0,
        "primera_obs": None,
        "ultima_obs": None,
        "ultima_fecha_diaria": None,
        "ultimo_valor": None,
        "nota": f"Pendiente de fuente: {nota_gob}",
    }


def obtener_rem_bcra(
    catalogo_bcra: list[dict], start_date: str = "2018-01-01", hoy: str = ""
) -> tuple[pd.Series, pd.Series, dict, dict]:
    s_12m = pd.Series(dtype=float)
    s_1m = pd.Series(dtype=float)
    meta_12m, meta_1m = None, None

    if os.path.exists("rem_bcra_historico.csv"):
        try:
            df_rem = pd.read_csv("rem_bcra_historico.csv")
            df_rem["fecha"] = pd.to_datetime(df_rem["fecha"]).dt.to_period("M").dt.to_timestamp()
            df_rem = df_rem.set_index("fecha").sort_index()
            if "rem_12m" in df_rem.columns:
                s_12m = pd.to_numeric(df_rem["rem_12m"], errors="coerce").dropna()
            if "rem_1m" in df_rem.columns:
                s_1m = pd.to_numeric(df_rem["rem_1m"], errors="coerce").dropna()
        except Exception:
            pass

    if s_12m.empty:
        s_b12, vid12, desc12, ult12, _ = resolver_variable_bcra(
            catalogo_bcra,
            ids_preferidos=[29],
            grupos_kw=[["rem", "12", "mediana"], ["inflacion", "esperada", "12"]],
            evitar_kw=["nucleo", "promedio"],
            desde=start_date,
            hasta=hoy,
        )
        if not s_b12.empty:
            s_12m = s_b12.resample("MS").last()
            meta_12m = {
                "id": f"BCRA_{vid12}",
                "nombre_completo": desc12,
                "organismo": "BCRA",
                "fuente": "BCRA API oficial",
                "unidad": "% i.a.",
                "clasificacion": "Expectativa",
                "estado": "ok",
                "n_obs": int(s_12m.notna().sum()),
                "primera_obs": s_12m.index.min().strftime("%Y-%m-%d"),
                "ultima_obs": s_12m.index.max().strftime("%Y-%m-%d"),
                "ultima_fecha_diaria": ult12,
                "ultimo_valor": round(float(s_12m.iloc[-1]), 2),
                "nota": "Mediana oficial REM BCRA (próximos 12 meses)",
            }

    if s_12m.empty:
        s_g12, sid12, tit12, _, nota_g12 = buscar_y_resolver_datos_gob(
            "rem_inflacion_12m",
            {
                "ids_conocidos": ["430.1_MEDIANA_IP_12_M_0_0_27"],
                "query": "rem inflacion proximos 12 meses mediana",
                "requerir": ["rem", "12"],
                "evitar": ["nucleo", "promedio", "top 10"],
                "preferir": ["mediana", "12 meses"],
                "frecuencia": "Mensual",
                "unidad": "% i.a.",
            },
            start_date=start_date,
        )
        if not s_g12.empty:
            s_12m = s_g12
            meta_12m = {
                "id": sid12,
                "nombre_completo": tit12,
                "organismo": "BCRA / Datos Argentina",
                "fuente": "Datos Argentina (espejo REM)",
                "unidad": "% i.a.",
                "clasificacion": "Expectativa",
                "estado": "ok",
                "n_obs": int(s_12m.notna().sum()),
                "primera_obs": s_12m.index.min().strftime("%Y-%m-%d"),
                "ultima_obs": s_12m.index.max().strftime("%Y-%m-%d"),
                "ultima_fecha_diaria": s_12m.index.max().strftime("%Y-%m-%d"),
                "ultimo_valor": round(float(s_12m.iloc[-1]), 2),
                "nota": nota_g12,
            }

    if meta_12m is None:
        meta_12m = {
            "id": "",
            "nombre_completo": "REM — Mediana expectativa inflación próximos 12 meses",
            "organismo": "BCRA",
            "fuente": "BCRA / Datos Argentina",
            "unidad": "% i.a.",
            "clasificacion": "Expectativa",
            "estado": "pendiente",
            "n_obs": 0,
            "primera_obs": None,
            "ultima_obs": None,
            "ultima_fecha_diaria": None,
            "ultimo_valor": None,
            "nota": "Pendiente de fuente: no disponible en API BCRA ni en catálogo Datos Argentina",
        }

    if s_1m.empty:
        s_b1, vid1, desc1, ult1, nota1 = resolver_variable_bcra(
            catalogo_bcra,
            ids_preferidos=[],
            grupos_kw=[["rem", "proximo", "mes", "mediana"], ["inflacion", "esperada", "mensual", "mediana"]],
            evitar_kw=["12", "nucleo", "interanual"],
            desde=start_date,
            hasta=hoy,
        )
        if not s_b1.empty:
            s_1m = s_b1.resample("MS").last()
            meta_1m = {
                "id": f"BCRA_{vid1}",
                "nombre_completo": desc1,
                "organismo": "BCRA",
                "fuente": "BCRA API oficial",
                "unidad": "% mensual",
                "clasificacion": "Expectativa",
                "estado": "ok",
                "n_obs": int(s_1m.notna().sum()),
                "primera_obs": s_1m.index.min().strftime("%Y-%m-%d"),
                "ultima_obs": s_1m.index.max().strftime("%Y-%m-%d"),
                "ultima_fecha_diaria": ult1,
                "ultimo_valor": round(float(s_1m.iloc[-1]), 2),
                "nota": nota1,
            }

    if meta_1m is None:
        meta_1m = {
            "id": "",
            "nombre_completo": "REM — Mediana expectativa inflación próximo mes (1m)",
            "organismo": "BCRA",
            "fuente": "BCRA Planilla REM",
            "unidad": "% mensual",
            "clasificacion": "Expectativa",
            "estado": "pendiente",
            "n_obs": 0,
            "primera_obs": None,
            "ultima_obs": None,
            "ultima_fecha_diaria": None,
            "ultimo_valor": None,
            "nota": "Pendiente de fuente: el BCRA publica el REM 1m en planilla Excel (agregá 'rem_bcra_historico.csv' con fecha,rem_1m,rem_12m para activarlo)",
        }

    return s_12m, s_1m, meta_12m, meta_1m


def obtener_dolares_financieros(start_date: str = "2018-01-01") -> tuple[dict, dict]:
    endpoints = {
        "tc_ccl": "https://api.argentinadatos.com/v1/cotizaciones/dolares/contadoconliqui",
        "tc_mep": "https://api.argentinadatos.com/v1/cotizaciones/dolares/bolsa",
    }
    out = {}
    ult_fechas = []
    for pref, url in endpoints.items():
        try:
            r = SESSION.get(url, timeout=20, verify=False)
            if r.status_code == 200:
                fechas, vals = [], []
                for item in r.json():
                    f = item.get("fecha")
                    v = item.get("venta") or item.get("compra")
                    if f and v is not None:
                        fechas.append(f)
                        vals.append(float(v))
                if fechas:
                    s = pd.Series(vals, index=pd.to_datetime(fechas)).sort_index()
                    s = s[~s.index.duplicated(keep="last")]
                    s = s[s.index >= pd.to_datetime(start_date)]
                    if not s.empty:
                        ult_fechas.append(s.index.max().strftime("%Y-%m-%d"))
                        out[f"{pref}_prom"] = s.resample("MS").mean()
                        out[f"{pref}_fin"] = s.resample("MS").last()
        except Exception:
            continue

    if "tc_ccl_prom" in out and not out["tc_ccl_prom"].empty:
        s_ccl = out["tc_ccl_prom"].dropna()
        ult_d = max(ult_fechas) if ult_fechas else s_ccl.index.max().strftime("%Y-%m-%d")
        meta = {
            "id": "ARGENTINADATOS_CCL_MEP",
            "nombre_completo": "Cotizaciones implícitas Dólar Contado con Liquidación (CCL) y Dólar MEP",
            "organismo": "ArgentinaDatos (mercado implícito)",
            "fuente": "ArgentinaDatos API v1",
            "unidad": "$ por USD / % brecha",
            "clasificacion": "Cotización / Spread",
            "estado": "ok",
            "n_obs": int(s_ccl.notna().sum()),
            "primera_obs": s_ccl.index.min().strftime("%Y-%m-%d"),
            "ultima_obs": s_ccl.index.max().strftime("%Y-%m-%d"),
            "ultima_fecha_diaria": ult_d,
            "ultimo_valor": round(float(s_ccl.iloc[-1]), 2),
            "nota": f"Brecha contra TC Mayorista BCRA Com. A 3500 (promedios mensuales; excluye TC minorista). Último diario: {ult_d}",
        }
    else:
        meta = {
            "id": "ARGENTINADATOS_CCL_MEP",
            "nombre_completo": "Cotizaciones implícitas Dólar CCL y MEP",
            "organismo": "ArgentinaDatos",
            "fuente": "ArgentinaDatos API v1",
            "unidad": "$ por USD",
            "clasificacion": "Cotización",
            "estado": "pendiente",
            "n_obs": 0,
            "primera_obs": None,
            "ultima_obs": None,
            "ultima_fecha_diaria": None,
            "ultimo_valor": None,
            "nota": "Pendiente de fuente: sin respuesta de api.argentinadatos.com",
        }
    return out, meta


# ==============================================================================
# 5. CRONOLOGÍA INSTITUCIONAL CON HITOS PUNTUALES Y NORMA OFICIAL
# ==============================================================================

REGIMENES_MONETARIOS = [
    {
        "inicio": "2018-01-01",
        "fin": "2018-09-30",
        "titulo": "Metas de Inflación y Política de LEBAC",
        "instrumento_principal": "LEBAC (Letras del BCRA a corto plazo)",
        "tasa_referencia": "Tasa de Política Monetaria / Corredor de Pases",
        "encajes": "Incrementos escalonados de encajes en pesos desde jun-2018",
        "regimen_cambiario": "Flotación con intervenciones discrecionales en el MULC",
        "mecanismo_esterilizacion": "Colocación primaria de LEBAC a entidades financieras y no bancarios",
        "fuente_oficial": "BCRA · Comunicaciones A 6437, A 6526 y A 6550",
    },
    {
        "inicio": "2018-10-01",
        "fin": "2019-12-09",
        "titulo": "Agregados Monetarios (Crecimiento Cero de Base Monetaria) y Zonas de No Intervención",
        "instrumento_principal": "LELIQ (Letras de Liquidez exclusivas para bancos) y encajes remunerados",
        "tasa_referencia": "Tasa LELIQ a 7 días (licitación diaria por subasta)",
        "encajes": "Encajes elevados integrables parcialmente con LELIQ y BOTE 2020 (Com. A 6550 / A 6569)",
        "regimen_cambiario": "Zonas de No Intervención (ZNI) cambiaria y control de cambios desde sep-2019 (DNU 609/2019)",
        "mecanismo_esterilizacion": "Desarme de LEBAC y absorción mediante LELIQ de 7 días",
        "fuente_oficial": "BCRA · Comunicaciones A 6574, A 6684 y A 6770",
    },
    {
        "inicio": "2019-12-10",
        "fin": "2023-12-09",
        "titulo": "Dominancia Fiscal, Financiamiento Monetario Directo/Indirecto y Control Cambiario Estricto",
        "instrumento_principal": "LELIQ a 28 días, Pases Pasivos a 1 día y compras de títulos públicos (puts)",
        "tasa_referencia": "Tasa de Política Monetaria LELIQ 28d y Pases Pasivos 1d",
        "encajes": "Franquicias de encaje vinculadas a líneas de crédito productivo e integración con bonos",
        "regimen_cambiario": "Control de cambios integral (CEPO), tipos de cambio diferenciales (PIE/Soja) y crawling peg",
        "mecanismo_esterilizacion": "Absorción de emisión fiscal (Adelantos/Utilidades) vía LELIQ y Pases Pasivos",
        "fuente_oficial": "BCRA · Comunicaciones A 6844, A 7001 y A 7532",
    },
    {
        "inicio": "2023-12-10",
        "fin": "2024-07-21",
        "titulo": "Saneamiento de Hoja de Balance: Desarme de LELIQ y Migración hacia Pases Pasivos",
        "instrumento_principal": "Pases Pasivos a 1 día y BOPREAL (serie 1 a 3 para deuda comercial)",
        "tasa_referencia": "Tasa de Pases Pasivos a 1 día (recortes sucesivos desde 100% hasta 40% TNA)",
        "encajes": "Reordenamiento de integración de encajes (Com. A 7922 / A 7988)",
        "regimen_cambiario": "Salto discreto del TC oficial ($800/USD el 13-dic-2023) y crawling peg fijo del 2% mensual",
        "mecanismo_esterilizacion": "Migración de pasivos remunerados del BCRA hacia letras del Tesoro (LECAPs)",
        "fuente_oficial": "BCRA · Comunicaciones A 7917, A 7922 y A 8018",
    },
    {
        "inicio": "2024-07-22",
        "fin": "2025-04-13",
        "titulo": "Emisión Cero, Sustitución de Pases por LEFI y Esterilización de Compras en MULC",
        "instrumento_principal": "LEFI (Letras Fiscales de Liquidez emitidas por el Tesoro y administradas por el BCRA)",
        "tasa_referencia": "Tasa LEFI (32%–40% TNA) y tasa pasiva mayorista TAMAR",
        "encajes": "Encajes sobre cuentas remuneradas y fondos comunes de inversión money market (Com. A 8032)",
        "regimen_cambiario": "Crawling peg 2% mensual (hasta ene-2025) y 1% mensual (desde feb-2025) + esquema blend 80/20",
        "mecanismo_esterilizacion": "Esterilización de compras de divisas en MULC mediante venta de dólares en CCL/MEP (Com. A 8065)",
        "fuente_oficial": "BCRA · Comunicaciones A 8060, A 8065 y A 8180",
    },
    {
        "inicio": "2025-04-14",
        "fin": None,
        "titulo": "Flotación entre Bandas Cambiarias, Extinción de LEFI y Regulación por Encajes y Liquidez",
        "instrumento_principal": "Operaciones de mercado abierto, encajes bancarios y licitaciones primarias del Tesoro (LECAPs/BONCAPs)",
        "tasa_referencia": "Tasa endógena de mercado (TAMAR / repo interbancario)",
        "encajes": "Suba de encajes efectivos y mayor exigencia de integración en efectivo en jul/ago-2025 (Com. A 8298 / A 8302)",
        "regimen_cambiario": "Salida del cepo para personas humanas y bandas cambiarias divergentes ($1.000–$1.400 iniciales, ajuste ±1% mensual)",
        "mecanismo_esterilizacion": "Superávit fiscal, rollover de deuda del Tesoro >100% y acumulación de depósitos del Tesoro en BCRA",
        "fuente_oficial": "BCRA · Comunicaciones A 8226 (abr-2025), extinción LEFI (jul-2025) y Com. A 8302 (ago-2025)",
        "hitos_puntuales": [
            {
                "fecha": "2025-04-14",
                "evento": "Levantamiento de restricciones cambiarias (personas humanas) y esquema de bandas divergentes",
                "norma": "BCRA Com. A 8226",
            },
            {
                "fecha": "2025-07-17",
                "evento": "Liquidación y extinción definitiva de las LEFI (stock cae a $0); migración a títulos del Tesoro",
                "norma": "Resolución Conjunta MECON-BCRA / Com. A 8274",
            },
            {
                "fecha": "2025-08-15",
                "evento": "Endurecimiento de encajes bancarios (+5 p.p. integración en efectivo); TAMAR escala de ~22% a ~66% TNA",
                "norma": "BCRA Com. A 8298 / A 8302",
            },
            {
                "fecha": "2025-11-01",
                "evento": "Normalización gradual de encajes y liquidez; TAMAR converge nuevamente a la zona de ~22% TNA",
                "norma": "BCRA Com. A 8341",
            },
        ],
    },
]


# ==============================================================================
# 6. CÁLCULOS ANALÍTICOS Y CONCILIACIONES
# ==============================================================================


def calcular_inflacion_y_expectativas(df: pd.DataFrame) -> pd.DataFrame:
    for col_idx, pref in [
        ("ipc_general", "ipc"),
        ("ipc_nucleo", "ipc_nucleo"),
        ("ipc_regulados", "ipc_regulados"),
    ]:
        s = _get_serie_num(df, col_idx)
        df[f"{pref}_mensual"] = s.pct_change(1, fill_method=None) * 100.0
        df[f"{pref}_interanual"] = s.pct_change(12, fill_method=None) * 100.0

    for col_rem in ["rem_inflacion_1m_prom", "rem_inflacion_12m_prom"]:
        df[col_rem] = _get_serie_num(df, col_rem)

    rem_1m_dec = df["rem_inflacion_1m_prom"] / 100.0
    df["rem_inflacion_1m_tea"] = np.where(
        rem_1m_dec.notna() & ((1.0 + rem_1m_dec) > 0),
        ((1.0 + rem_1m_dec) ** (365.0 / 30.0) - 1.0) * 100.0,
        np.nan,
    )
    return df


def calcular_tasas_reales_tea(
    tna_pct: pd.Series,
    ipc_nivel: pd.Series,
    prefijo: str,
    rem_12m_pct: pd.Series | None = None,
    rem_1m_pct: pd.Series | None = None,
) -> pd.DataFrame:
    idx = tna_pct.index
    tna = pd.to_numeric(tna_pct, errors="coerce").reindex(idx)
    ipc = pd.to_numeric(ipc_nivel, errors="coerce").reindex(idx)

    i_30d = (tna / 100.0) * (30.0 / 365.0)
    tea_nom = pd.Series(
        np.where((1.0 + i_30d) > 0, (1.0 + i_30d) ** (365.0 / 30.0) - 1.0, np.nan),
        index=idx,
    )

    pi_m = ipc.pct_change(1, fill_method=None)
    r_expost_30d = pd.Series(
        np.where(
            i_30d.notna() & pi_m.notna() & ((1.0 + pi_m) > 0),
            (1.0 + i_30d) / (1.0 + pi_m) - 1.0,
            np.nan,
        ),
        index=idx,
    )
    r_expost_m_tea = pd.Series(
        np.where(
            r_expost_30d.notna() & ((1.0 + r_expost_30d) > 0),
            ((1.0 + r_expost_30d) ** (365.0 / 30.0) - 1.0) * 100.0,
            np.nan,
        ),
        index=idx,
    )
    r_expost_ma3_tea = r_expost_m_tea.rolling(window=3, min_periods=3, center=False).mean()

    pi_ia = ipc.pct_change(12, fill_method=None)
    r_expost_ia = pd.Series(
        np.where(
            tea_nom.notna() & pi_ia.notna() & ((1.0 + pi_ia) > 0),
            ((1.0 + tea_nom) / (1.0 + pi_ia) - 1.0) * 100.0,
            np.nan,
        ),
        index=idx,
    )

    if rem_1m_pct is not None:
        rem_1m_t = pd.to_numeric(rem_1m_pct, errors="coerce").reindex(idx) / 100.0
        r_exante_1m_tea = np.where(
            i_30d.notna() & rem_1m_t.notna() & ((1.0 + rem_1m_t) > 0),
            (((1.0 + i_30d) / (1.0 + rem_1m_t)) ** (365.0 / 30.0) - 1.0) * 100.0,
            np.nan,
        )
    else:
        r_exante_1m_tea = np.full(len(idx), np.nan)

    if rem_12m_pct is not None:
        rem_12m_t = pd.to_numeric(rem_12m_pct, errors="coerce").reindex(idx) / 100.0
        r_exante_12m = np.where(
            tea_nom.notna() & rem_12m_t.notna() & ((1.0 + rem_12m_t) > 0),
            ((1.0 + tea_nom) / (1.0 + rem_12m_t) - 1.0) * 100.0,
            np.nan,
        )
    else:
        r_exante_12m = np.full(len(idx), np.nan)

    return pd.DataFrame(
        {
            f"{prefijo}_tea_nominal": tea_nom * 100.0,
            f"{prefijo}_real_mensual_tea": r_expost_m_tea,
            f"{prefijo}_real_ma3_tea": r_expost_ma3_tea,
            f"{prefijo}_real_interanual": r_expost_ia,
            f"{prefijo}_real_exante_1m_tea": r_exante_1m_tea,
            f"{prefijo}_real_exante_12m": r_exante_12m,
        },
        index=idx,
    )


def conciliar_base_monetaria(df: pd.DataFrame, alertas: list[str]) -> pd.DataFrame:
    def calcular_estado_contable_reservas(df: pd.DataFrame, alertas: list[str]) -> pd.DataFrame:
    """
    Descompone las Reservas Internacionales Brutas (BCRA id=1) en sus pasivos
    en moneda extranjera de corto plazo para estimar las Reservas Netas (criterio FMI).
    Permite complementar la API con el archivo opcional 'balance_bcra_pasivos_usd.csv'.
    """
    ruta_bal = "balance_bcra_pasivos_usd.csv"
    if os.path.exists(ruta_bal):
        try:
            df_b = pd.read_csv(ruta_bal)
            if "fecha" in df_b.columns:
                df_b["fecha"] = pd.to_datetime(df_b["fecha"]).dt.to_period("M").dt.to_timestamp()
                df_b = df_b.set_index("fecha")
                for col_b in [
                    "encajes_usd_bcra_fin",
                    "swap_china_usd_fin",
                    "otros_pasivos_usd_cp_fin",
                    "obligaciones_fmi_oos_12m_fin",
                    "bopreal_servicios_12m_fin",
                    "depositos_tesoro_usd_fin",
                ]:
                    if col_b in df_b.columns:
                        s_b = pd.to_numeric(df_b[col_b], errors="coerce").reindex(df.index)
                        df[col_b] = _get_serie_num(df, col_b).combine_first(s_b)
        except Exception as exc:
            alertas.append(f"ADVERTENCIA lectura {ruta_bal}: {exc}")

    brutas = _get_serie_num(df, "reservas_brutas_fin")
    encajes = _get_serie_num(df, "encajes_usd_bcra_fin")
    swap = _get_serie_num(df, "swap_china_usd_fin")
    otros_cp = _get_serie_num(df, "otros_pasivos_usd_cp_fin")
    dep_tes_usd = _get_serie_num(df, "depositos_tesoro_usd_fin")
    fmi_12m = _get_serie_num(df, "obligaciones_fmi_oos_12m_fin")
    bopreal_12m = _get_serie_num(df, "bopreal_servicios_12m_fin")

    # 1. Reservas Netas de Encajes (calculable 100% desde API cuando están encajes_usd_bcra_fin)
    df["reservas_netas_sin_encajes_fin"] = np.where(
        brutas.notna() & encajes.notna(),
        brutas - encajes,
        np.nan,
    )

    # 2. Pasivos contables de corto plazo en Balance BCRA (Encajes + Swap PBOC + Dep. Tesoro USD + Otros CP)
    # Solo se computa en meses donde al menos encajes y swap están cargados para no subestimar pasivos
    tiene_pasivos_bal = brutas.notna() & encajes.notna() & swap.notna()
    pasivos_bal = (
        encajes.fillna(0.0)
        + swap.fillna(0.0)
        + dep_tes_usd.fillna(0.0)
        + otros_cp.fillna(0.0)
    )
    df["pasivos_cp_balance_usd_fin"] = np.where(tiene_pasivos_bal, pasivos_bal, np.nan)

    # Reservas Netas Contables (Brutas - Pasivos de corto plazo del Balance BCRA)
    df["reservas_netas_contables_fin"] = np.where(
        tiene_pasivos_bal,
        brutas - pasivos_bal,
        np.nan,
    )

    # 3. Reservas Netas criterio FMI (descuenta además vencimientos a 12m de FMI/OOII y BOPREAL)
    oblig_12m = fmi_12m.fillna(0.0) + bopreal_12m.fillna(0.0)
    df["obligaciones_usd_12m_fin"] = np.where(tiene_pasivos_bal, oblig_12m, np.nan)
    df["reservas_netas_fmi_fin"] = np.where(
        tiene_pasivos_bal,
        brutas - pasivos_bal - oblig_12m,
        np.nan,
    )

    # Componentes en negativo para graficar la descomposición apilada bajo las Reservas Brutas
    df["comp_neg_encajes_usd"] = np.where(encajes.notna(), -encajes.abs(), np.nan)
    df["comp_neg_swap_usd"] = np.where(swap.notna(), -swap.abs(), np.nan)
    df["comp_neg_otros_pasivos_usd"] = np.where(
        tiene_pasivos_bal,
        -(dep_tes_usd.fillna(0.0) + otros_cp.fillna(0.0) + oblig_12m),
        np.nan,
    )

    if int(tiene_pasivos_bal.sum()) == 0:
        alertas.append(
            "NOTA CONTABLE RESERVAS: Reservas Brutas conectadas vía API BCRA (id=1). "
            "Para activar las Reservas Netas completas (descontando Swap PBOC y obligaciones a 12m del Balance Semanal), "
            "agregá el archivo 'balance_bcra_pasivos_usd.csv'."
        )

    return df
    bm_fin = _get_serie_num(df, "base_monetaria_fin")
    df["variacion_bm_mes"] = bm_fin.diff(1)

    f_ext = _get_serie_num(df, "factor_bm_externo_mes")
    f_adel = _get_serie_num(df, "factor_bm_adelantos_tesoro_mes")
    f_util = _get_serie_num(df, "factor_bm_utilidades_tesoro_mes")
    f_bcra = _get_serie_num(df, "factor_bm_bcra_mes")

    if f_util.notna().any():
        p_u, u_u = f_util.dropna().index.min(), f_util.dropna().index.max()
        en_rango_u = (df.index >= p_u) & (df.index <= u_u)
        util_eff = pd.Series(np.where(en_rango_u & f_util.isna(), 0.0, f_util), index=df.index)
    else:
        util_eff = pd.Series(0.0, index=df.index)

    completa = df["variacion_bm_mes"].notna() & f_ext.notna() & f_adel.notna() & f_bcra.notna()
    df["conciliacion_bm_completa"] = completa

    suma_id = f_ext + f_adel + util_eff + f_bcra
    df["suma_factores_identificados_mes"] = np.where(completa, suma_id, np.nan)
    df["factor_bm_otros_mes"] = np.where(completa, df["variacion_bm_mes"] - suma_id, np.nan)
    df["verificacion_suma_bm_mes"] = np.where(
        completa,
        df["suma_factores_identificados_mes"] + df["factor_bm_otros_mes"],
        np.nan,
    )
    df["error_cierre_bm_mes"] = np.where(
        completa,
        df["variacion_bm_mes"] - df["verificacion_suma_bm_mes"],
        np.nan,
    )

    if int(completa.sum()) == 0:
        alertas.append(
            "ADVERTENCIA conciliación BM: 0 meses con los 4 factores primarios simultáneos (se muestra factor externo activo y el cierre completo queda en null sin imputar ceros)."
        )

    if f_util.notna().any() and bm_fin.notna().any():
        ratio_u = (f_util.abs() / bm_fin) * 100.0
        for dt_out, pct_bm in ratio_u[ratio_u > 25.0].items():
            val_b = f_util.loc[dt_out] / 1e6
            alertas.append(
                f"NOTA CONTABLE utilidades BCRA ({dt_out.strftime('%Y-%m')}): giro de ${val_b:,.2f} billones "
                f"({pct_bm:.1f}% de la BM); separado de Adelantos Transitorios y contrapesado por absorción/depósitos del Tesoro."
            )

    return df


def calcular_canal_fiscal_ampliado(df: pd.DataFrame) -> pd.DataFrame:
    ruta_csv_fin = "licitaciones_finanzas_detalle.csv"
    if os.path.exists(ruta_csv_fin):
        try:
            df_man = pd.read_csv(ruta_csv_fin)
            if "fecha" in df_man.columns:
                df_man["fecha"] = pd.to_datetime(df_man["fecha"]).dt.to_period("M").dt.to_timestamp()
                df_man = df_man.set_index("fecha")
                for col_m in [
                    "colocaciones_deuda_pesos_mes",
                    "vencimientos_deuda_pesos_mes",
                    "coloc_tasa_fija_mes",
                    "coloc_cer_mes",
                    "coloc_dollar_linked_mes",
                    "absorcion_bancos_mes",
                    "absorcion_bcra_mes",
                    "absorcion_privados_mes",
                ]:
                    if col_m in df_man.columns:
                        s_man = pd.to_numeric(df_man[col_m], errors="coerce").reindex(df.index)
                        df[col_m] = _get_serie_num(df, col_m).combine_first(s_man)
        except Exception:
            pass

    for col_f, col_12m in [
        ("resultado_primario_spn_mes", "resultado_primario_spn_12m"),
        ("resultado_financiero_spn_mes", "resultado_financiero_spn_12m"),
    ]:
        s_f = _get_serie_num(df, col_f)
        df[col_12m] = s_f.rolling(12, min_periods=12).sum()

    df["resultado_primario_pib_trim_pct"] = np.nan
    df["resultado_financiero_pib_trim_pct"] = np.nan
    df["resultado_primario_pib_mensual_pct"] = np.nan

    pib_s = _get_serie_num(df, "pib_nominal_trimestral")
    if pib_s.notna().any():
        pib_q = pib_s.dropna()
        pib_4q = pib_q.rolling(4, min_periods=4).sum().reindex(df.index)
        df["resultado_primario_pib_trim_pct"] = (df["resultado_primario_spn_12m"] / pib_4q) * 100.0
        df["resultado_financiero_pib_trim_pct"] = (df["resultado_financiero_spn_12m"] / pib_4q) * 100.0

        emae_col = "emae_original" if ("emae_original" in df.columns and df["emae_original"].notna().any()) else "emae_se"
        s_emae = _get_serie_num(df, emae_col)
        s_ipc = _get_serie_num(df, "ipc_general")
        if s_emae.notna().any() and s_ipc.notna().any():
            idx_nom = s_emae * s_ipc
            trim_id = df.index.to_period("Q")
            suma_q = idx_nom.groupby(trim_id).transform("sum")
            cnt_q = idx_nom.groupby(trim_id).transform("count")
            pib_q_mes = pib_q.reindex(df.index).groupby(trim_id).transform("first")
            pib_m_est = np.where((cnt_q == 3) & (suma_q > 0) & pib_q_mes.notna(), pib_q_mes * (idx_nom / suma_q), np.nan)
            pib_m_12m = pd.Series(pib_m_est, index=df.index).rolling(12, min_periods=12).sum()
            df["resultado_primario_pib_mensual_pct"] = (df["resultado_primario_spn_12m"] / pib_m_12m) * 100.0

    coloc = _get_serie_num(df, "colocaciones_deuda_pesos_mes")
    venc = _get_serie_num(df, "vencimientos_deuda_pesos_mes")
    df["financiamiento_neto_tesoro_mes"] = np.where(coloc.notna() & venc.notna(), coloc - venc, np.nan)
    df["rollover_deuda_pesos_pct"] = np.where(coloc.notna() & venc.notna() & (venc > 0), (coloc / venc) * 100.0, np.nan)

    c_tf = _get_serie_num(df, "coloc_tasa_fija_mes")
    c_cer = _get_serie_num(df, "coloc_cer_mes")
    c_dl = _get_serie_num(df, "coloc_dollar_linked_mes")
    s_tf = _get_serie_num(df, "deuda_pesos_tasa_fija_prom")
    s_cer = _get_serie_num(df, "deuda_pesos_cer_prom")
    s_dl = _get_serie_num(df, "deuda_pesos_dollar_linked_prom")

    tiene_coloc = c_tf.notna() & c_cer.notna() & c_dl.notna()
    tiene_stock = s_tf.notna() & s_cer.notna() & s_dl.notna()
    tf = np.where(tiene_coloc, c_tf, np.where(tiene_stock, s_tf, np.nan))
    cer = np.where(tiene_coloc, c_cer, np.where(tiene_stock, s_cer, np.nan))
    dl = np.where(tiene_coloc, c_dl, np.where(tiene_stock, s_dl, np.nan))
    tot_i = tf + cer + dl
    val_i = np.isfinite(tot_i) & (tot_i > 0)

    df["share_deuda_tasa_fija"] = np.where(val_i, (tf / tot_i) * 100.0, np.nan)
    df["share_deuda_cer"] = np.where(val_i, (cer / tot_i) * 100.0, np.nan)
    df["share_deuda_dollar_linked"] = np.where(val_i, (dl / tot_i) * 100.0, np.nan)

    abs_bancos = _get_serie_num(df, "absorcion_bancos_mes").combine_first(_get_serie_num(df, "titulos_publicos_bancos_fin").diff(1))
    abs_bcra = _get_serie_num(df, "absorcion_bcra_mes").combine_first(_get_serie_num(df, "titulos_publicos_bcra_fin").diff(1))
    df["absorcion_bancos_neta_mes"] = abs_bancos
    df["absorcion_bcra_neta_mes"] = abs_bcra

    res_priv = pd.Series(
        np.where(
            df["financiamiento_neto_tesoro_mes"].notna() & abs_bancos.notna() & abs_bcra.notna(),
            df["financiamiento_neto_tesoro_mes"] - (abs_bancos + abs_bcra),
            np.nan,
        ),
        index=df.index,
    )
    df["absorcion_privados_neta_mes"] = (
        _get_serie_num(df, "absorcion_privados_mes")
        .combine_first(_get_serie_num(df, "deuda_tenedores_privados_fin").diff(1))
        .combine_first(res_priv)
    )
    df["esterilizacion_fiscal_bcra_mes"] = _get_serie_num(df, "depositos_gob_nac_bcra_fin").diff(1)
    return df


# ==============================================================================
# 7. VERSIONADO (VINTAGES) Y AUDITORÍA DE REVISIONES
# ==============================================================================


def guardar_vintage_y_auditar_revisiones(df: pd.DataFrame) -> list[str]:
    VINTAGES_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    prev_files = sorted(VINTAGES_DIR.glob("opm_vintage_*.parquet"))
    current_path = VINTAGES_DIR / f"opm_vintage_{ts}.parquet"
    df.to_parquet(current_path)

    avisos_rev = []
    if prev_files:
        prev_path = prev_files[-1]
        try:
            df_prev = pd.read_parquet(prev_path)
            cols_mon = ["base_monetaria_fin", "m2_privado_prom", "reservas_brutas_fin", "ipc_general"]
            comunes = df.index.intersection(df_prev.index)
            revisiones = []
            for col in cols_mon:
                if col in df.columns and col in df_prev.columns:
                    s_new = pd.to_numeric(df.loc[comunes, col], errors="coerce")
                    s_old = pd.to_numeric(df_prev.loc[comunes, col], errors="coerce")
                    mask = s_new.notna() & s_old.notna() & (s_old != 0)
                    diff_pct = ((s_new[mask] - s_old[mask]) / s_old[mask]).abs() * 100.0
                    for dt_c in diff_pct[diff_pct > 0.05].index[-3:]:
                        revisiones.append(
                            {
                                "fecha": dt_c.strftime("%Y-%m"),
                                "variable": col,
                                "anterior": round(float(s_old.loc[dt_c]), 2),
                                "actual": round(float(s_new.loc[dt_c]), 2),
                            }
                        )
            if revisiones:
                log_path = VINTAGES_DIR / "revisions_log.json"
                hist = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
                hist.append({"timestamp": ts, "contra_vintage": prev_path.name, "revisiones": revisiones})
                log_path.write_text(json.dumps(hist[-50:], indent=2, ensure_ascii=False), encoding="utf-8")
                resumen = "; ".join(
                    f"{r['variable']} ({r['fecha']}): {r['anterior']:,.0f} → {r['actual']:,.0f}" for r in revisiones[:4]
                )
                avisos_rev.append(f"REVISIONES VINTAGE vs {prev_path.name}: {resumen}")
        except Exception:
            pass
    return avisos_rev


# ==============================================================================
# 8. PIPELINE PRINCIPAL ETL
# ==============================================================================


def build_observatorio_dataset(start_date: str = "2018-01-01"):
    hoy = pd.Timestamp.today().strftime("%Y-%m-%d")
    fuentes_detalle = {}
    series_dict = {}
    alertas = []

    # 1. INDEC (Datos Argentina)
    for nombre, cfg in SERIES_INDEC_CONFIG.items():
        s_m, sid, titulo, unidad, nota = buscar_y_resolver_datos_gob(nombre, cfg, start_date=start_date)
        if not s_m.empty:
            series_dict[nombre] = s_m
            ult_m = s_m.dropna().index.max().strftime("%Y-%m-%d")
            fuentes_detalle[nombre] = {
                "id": sid,
                "nombre_completo": titulo,
                "organismo": cfg["organismo"],
                "fuente": "Datos Argentina (INDEC)",
                "universo": cfg["universo"],
                "unidad": unidad,
                "clasificacion": cfg["clasificacion"],
                "estado": "ok",
                "n_obs": int(s_m.notna().sum()),
                "primera_obs": s_m.dropna().index.min().strftime("%Y-%m-%d"),
                "ultima_obs": ult_m,
                "ultima_fecha_diaria": ult_m,
                "ultimo_valor": round(float(s_m.dropna().iloc[-1]), 3),
                "nota": nota,
            }
        else:
            fuentes_detalle[nombre] = {
                "id": "",
                "nombre_completo": cfg["universo"],
                "organismo": cfg["organismo"],
                "fuente": "Datos Argentina (INDEC)",
                "universo": cfg["universo"],
                "unidad": cfg["unidad"],
                "clasificacion": cfg["clasificacion"],
                "estado": "error" if nombre in SERIES_CRITICAS else "pendiente",
                "n_obs": 0,
                "primera_obs": None,
                "ultima_obs": None,
                "ultima_fecha_diaria": None,
                "ultimo_valor": None,
                "nota": f"Pendiente de fuente: {nota}",
            }
        time.sleep(0.08)

    # 2. Catálogo BCRA directo (con fallback automático a Datos Argentina)
    catalogo_bcra = obtener_catalogo_bcra()

    SERIES_BCRA_DIRECTAS = {
        "base_monetaria": {
            "ids": [15],
            "kw": [["base", "monetaria"]],
            "evitar": ["variacion", "externo", "adelantos", "utilidades", "pases"],
            "universo": "BCRA — Base Monetaria Total (Circulación monetaria + Cuentas corrientes en pesos)",
            "unidad": "Millones de $",
            "clasificacion": "Stock",
            "tipo": "stock",
            "fallback_gob": {
                "ids_conocidos": ["331.2_SALDO_BA_MO_0_M_16", "91.1_BM_0_0_16", "174.1_BASE_MONET_0_0_16"],
                "query": "base monetaria millones pesos bcra",
                "requerir": ["base", "monetaria"],
                "evitar": ["variacion", "externo", "adelantos", "utilidades", "pases", "dolares"],
                "preferir": ["base monetaria", "total", "millones"],
                "frecuencia": "Mensual",
                "unidad": "Millones de $",
            },
        },
        "reservas_brutas": {
            "ids": [1],
            "kw": [["reservas", "internacionales"]],
            "evitar": ["variacion", "oro"],
            "universo": "BCRA — Reservas Internacionales Brutas",
            "unidad": "Millones de USD",
            "clasificacion": "Stock",
            "tipo": "stock",
            "fallback_gob": {
                "ids_conocidos": ["174.1_RR_II_0_0_16", "92.1_RRI_0_0_12"],
                "query": "reservas internacionales millones dolares bcra",
                "requerir": ["reservas", "internacionales"],
                "evitar": ["variacion", "oro", "pesos"],
                "preferir": ["reservas internacionales", "millones"],
                "frecuencia": "Mensual",
                "unidad": "Millones de USD",
            },
        },
        "tc_mayorista": {
            "ids": [5],
            "kw": [["tipo", "cambio", "mayorista"], ["com", "3500"]],
            "evitar": ["minorista", "real", "multilateral"],
            "universo": "BCRA — Tipo de Cambio Mayorista de Referencia (Com. A 3500)",
            "unidad": "$ por USD",
            "clasificacion": "Cotización",
            "tipo": "stock",
            "fallback_gob": {
                "ids_conocidos": ["168.1_T_CAMBIOR_D_0_0_26"],
                "query": "tipo de cambio referencia comunicacion 3500 dolar",
                "requerir": ["cambio"],
                "evitar": ["minorista", "real", "multilateral", "variacion"],
                "preferir": ["3500", "referencia", "mayorista"],
                "frecuencia": "Mensual",
                "unidad": "$ por USD",
            },
        },
        "tasa_badlar": {
            "ids": [7],
            "kw": [["badlar", "bancos", "privados", "tna"]],
            "evitar": ["tea", "dolares"],
            "universo": "BCRA — Tasa BADLAR Bancos Privados en pesos (% TNA · 2018–presente)",
            "unidad": "% TNA",
            "clasificacion": "Tasa de interés",
            "tipo": "stock",
            "fallback_gob": {
                "ids_conocidos": ["89.1_TIB_0_0_20", "174.1_TASA_BADLAR_0_0_19"],
                "query": "tasa badlar bancos privados pesos tna",
                "requerir": ["badlar"],
                "evitar": ["tea", "dolares", "variacion"],
                "preferir": ["badlar", "privados"],
                "frecuencia": "Mensual",
                "unidad": "% TNA",
            },
        },
        "tasa_tamar": {
            "ids": [44],
            "kw": [["tamar", "bancos", "privados", "tna"], ["tamar", "tna"]],
            "evitar": ["tea", "dolares"],
            "universo": "BCRA — Tasa TAMAR Bancos Privados en pesos (% TNA · desde oct-2024)",
            "unidad": "% TNA",
            "clasificacion": "Tasa de interés",
            "tipo": "stock",
            "fallback_gob": {
                "ids_conocidos": [],
                "query": "tasa tamar bancos privados tna",
                "requerir": ["tamar"],
                "evitar": ["tea", "dolares"],
                "preferir": ["tamar", "privados"],
                "frecuencia": "Mensual",
                "unidad": "% TNA",
            },
        },
        "tasa_adelantos": {
            "ids": [],
            "kw": [["adelantos", "cuenta", "corriente", "tna"], ["prestamos", "adelantos", "tna"]],
            "evitar": ["transitorios", "tesoro", "tea"],
            "universo": "BCRA — Tasa activa por adelantos en cuenta corriente (% TNA)",
            "unidad": "% TNA",
            "clasificacion": "Tasa de interés",
            "tipo": "stock",
            "fallback_gob": {
                "ids_conocidos": [],
                "query": "tasa adelantos cuenta corriente pesos tna",
                "requerir": ["adelantos"],
                "evitar": ["transitorios", "tesoro", "tea", "dolares"],
                "preferir": ["adelantos", "cuenta corriente"],
                "frecuencia": "Mensual",
                "unidad": "% TNA",
            },
        },
        "factor_bm_externo": {
            "ids": [47],
            "kw": [["sector", "externo", "base", "monetaria"], ["factor", "externo"]],
            "evitar": ["reservas", "deuda"],
            "universo": "BCRA — Variación de Base Monetaria por Sector Externo (+ expansión / - absorción)",
            "unidad": "Millones de $",
            "clasificacion": "Flujo",
            "tipo": "flujo",
            "fallback_gob": {
                "ids_conocidos": [],
                "query": "sector externo base monetaria millones",
                "requerir": ["externo", "base", "monetaria"],
                "evitar": ["reservas", "deuda"],
                "preferir": ["sector externo", "base monetaria"],
                "frecuencia": "Mensual",
                "tipo": "flujo",
                "unidad": "Millones de $",
            },
        },
        "factor_bm_adelantos_tesoro": {
            "ids": [48],
            "kw": [["adelantos", "transitorios", "base", "monetaria"], ["adelantos", "transitorios"]],
            "evitar": ["tasa", "cuenta corriente"],
            "universo": "BCRA — Variación de Base Monetaria por Adelantos Transitorios al Tesoro",
            "unidad": "Millones de $",
            "clasificacion": "Flujo",
            "tipo": "flujo",
            "fallback_gob": {
                "ids_conocidos": [],
                "query": "adelantos transitorios base monetaria millones",
                "requerir": ["adelantos", "transitorios"],
                "evitar": ["tasa", "saldo"],
                "preferir": ["adelantos transitorios", "base monetaria"],
                "frecuencia": "Mensual",
                "tipo": "flujo",
                "unidad": "Millones de $",
            },
        },
        "factor_bm_utilidades_tesoro": {
            "ids": [49],
            "kw": [["transferencia", "utilidades", "base", "monetaria"], ["utilidades", "tesoro"]],
            "evitar": ["tasa"],
            "universo": "BCRA — Variación de Base Monetaria por Transferencia de Utilidades al Tesoro",
            "unidad": "Millones de $",
            "clasificacion": "Flujo",
            "tipo": "flujo",
            "fallback_gob": {
                "ids_conocidos": [],
                "query": "transferencia utilidades base monetaria millones",
                "requerir": ["utilidades", "base", "monetaria"],
                "evitar": ["tasa"],
                "preferir": ["utilidades", "tesoro"],
                "frecuencia": "Mensual",
                "tipo": "flujo",
                "unidad": "Millones de $",
            },
        },
        "factor_bm_bcra": {
            "ids": [50, 51],
            "kw": [["pases", "leliq", "base", "monetaria"], ["operaciones", "sistema", "financiero", "base", "monetaria"]],
            "evitar": ["saldo", "stock"],
            "universo": "BCRA — Variación de Base Monetaria por Operaciones con el Sistema Financiero",
            "unidad": "Millones de $",
            "clasificacion": "Flujo",
            "tipo": "flujo",
            "fallback_gob": {
                "ids_conocidos": [],
                "query": "pases leliq base monetaria millones",
                "requerir": ["base", "monetaria"],
                "evitar": ["saldo", "stock", "externo", "adelantos"],
                "preferir": ["pases", "leliq", "sistema financiero"],
                "frecuencia": "Mensual",
                "tipo": "flujo",
                "unidad": "Millones de $",
            },
        },
        "compras_divisas_bcra": {
            "ids": [],
            "kw": [["compra", "neta", "divisas"], ["intervencion", "cambiaria", "mulc"]],
            "evitar": ["pesos"],
            "universo": "BCRA — Compras netas de divisas en el MULC",
            "unidad": "Millones de USD",
            "clasificacion": "Flujo",
            "tipo": "flujo",
        },
        "encajes_usd_bcra": {
            "ids": [],
            "kw": [["cuentas", "corrientes", "moneda", "extranjera", "bcra"], ["encajes", "moneda", "extranjera"]],
            "evitar": ["pesos", "tasa"],
            "universo": "BCRA — Encajes / Cuentas corrientes en moneda extranjera en el BCRA",
            "unidad": "Millones de USD",
            "clasificacion": "Stock",
            "tipo": "stock",
        },
        "titulos_publicos_bancos": {
            "ids": [],
            "kw": [["titulos", "publicos", "entidades"], ["tenencia", "titulos", "publicos"]],
            "evitar": ["dolar", "extranjera", "bcra"],
            "universo": "Sistema Financiero — Cartera de títulos públicos en pesos",
            "unidad": "Millones de $",
            "clasificacion": "Stock",
            "tipo": "stock",
        },
        "titulos_publicos_bcra": {
            "ids": [],
            "kw": [["titulos", "publicos", "bcra"], ["cartera", "titulos", "publicos", "bcra"]],
            "evitar": ["dolar", "extranjera"],
            "universo": "BCRA — Títulos públicos en activo",
            "unidad": "Millones de $",
            "clasificacion": "Stock",
            "tipo": "stock",
        },
    }

    for nombre, cfg in SERIES_BCRA_DIRECTAS.items():
        s_d, vid, desc, ult_d, nota = resolver_variable_bcra(
            catalogo_bcra,
            ids_preferidos=cfg["ids"],
            grupos_kw=cfg["kw"],
            evitar_kw=cfg.get("evitar", []),
            desde=start_date,
            hasta=hoy,
        )
        if not s_d.empty:
            if cfg["tipo"] == "flujo":
                s_mes = s_d.resample("MS").sum(min_count=1)
                series_dict[f"{nombre}_mes"] = s_mes
                ult_v = float(s_mes.dropna().iloc[-1])
                n_obs = int(s_mes.notna().sum())
                p_obs = s_mes.dropna().index.min().strftime("%Y-%m-%d")
                u_obs = s_mes.dropna().index.max().strftime("%Y-%m-%d")
            else:
                s_prom = s_d.resample("MS").mean()
                s_fin = s_d.resample("MS").last()
                series_dict[f"{nombre}_prom"] = s_prom
                series_dict[f"{nombre}_fin"] = s_fin
                ult_v = float(s_fin.dropna().iloc[-1])
                n_obs = int(s_fin.notna().sum())
                p_obs = s_fin.dropna().index.min().strftime("%Y-%m-%d")
                u_obs = s_fin.dropna().index.max().strftime("%Y-%m-%d")

            fuentes_detalle[nombre] = {
                "id": f"BCRA_{vid}",
                "nombre_completo": desc,
                "organismo": "BCRA",
                "fuente": "BCRA API directa",
                "universo": cfg["universo"],
                "unidad": cfg["unidad"],
                "clasificacion": cfg["clasificacion"],
                "estado": "ok",
                "n_obs": n_obs,
                "primera_obs": p_obs,
                "ultima_obs": u_obs,
                "ultima_fecha_diaria": ult_d,
                "ultimo_valor": round(ult_v, 3),
                "nota": f"{nota} · Último dato diario: {ult_d}",
            }
        else:
            # Fallback oficial en Datos Argentina (espejo BCRA)
            s_gob = pd.Series(dtype=float)
            sid_g, tit_g, nota_g = "", "", nota
            if "fallback_gob" in cfg:
                fb_cfg = dict(cfg["fallback_gob"])
                s_gob, sid_g, tit_g, _, nota_g = buscar_y_resolver_datos_gob(nombre, fb_cfg, start_date=start_date)
                if not s_gob.empty and cfg["tipo"] == "stock":
                    fb_mean = dict(fb_cfg, agg="mean")
                    s_gob_mean, _, _, _, _ = buscar_y_resolver_datos_gob(nombre, fb_mean, start_date=start_date)
                    s_gob_prom = s_gob_mean if not s_gob_mean.empty else s_gob
                else:
                    s_gob_prom = s_gob

            if not s_gob.empty:
                if cfg["tipo"] == "flujo":
                    series_dict[f"{nombre}_mes"] = s_gob
                else:
                    series_dict[f"{nombre}_prom"] = s_gob_prom
                    series_dict[f"{nombre}_fin"] = s_gob
                ult_m = s_gob.dropna().index.max().strftime("%Y-%m-%d")
                fuentes_detalle[nombre] = {
                    "id": sid_g,
                    "nombre_completo": tit_g,
                    "organismo": "BCRA / Datos Argentina",
                    "fuente": "Datos Argentina (espejo BCRA)",
                    "universo": cfg["universo"],
                    "unidad": cfg["unidad"],
                    "clasificacion": cfg["clasificacion"],
                    "estado": "ok",
                    "n_obs": int(s_gob.notna().sum()),
                    "primera_obs": s_gob.dropna().index.min().strftime("%Y-%m-%d"),
                    "ultima_obs": ult_m,
                    "ultima_fecha_diaria": ult_m,
                    "ultimo_valor": round(float(s_gob.dropna().iloc[-1]), 3),
                    "nota": f"{nota_g} (fallback oficial Datos Argentina)",
                }
            else:
                fuentes_detalle[nombre] = {
                    "id": "",
                    "nombre_completo": cfg["universo"],
                    "organismo": "BCRA",
                    "fuente": "BCRA API / Datos Argentina",
                    "universo": cfg["universo"],
                    "unidad": cfg["unidad"],
                    "clasificacion": cfg["clasificacion"],
                    "estado": "error" if nombre in SERIES_CRITICAS else "pendiente",
                    "n_obs": 0,
                    "primera_obs": None,
                    "ultima_obs": None,
                    "ultima_fecha_diaria": None,
                    "ultimo_valor": None,
                    "nota": f"Pendiente de fuente: {nota_g}",
                }
        time.sleep(0.08)

    # 3. Instrumentos de Regulación Monetaria (LEBAC, LELIQ, Pases, LEFI) con cierre = 0 tras extinción
    INSTRUMENTOS_REG_CFG = {
        "stock_lebac": {
            "kw_bcra": [["saldo", "lebac"], ["stock", "lebac"]],
            "query_gob": "stock saldo lebac millones pesos",
            "requerir_gob": ["lebac"],
            "fecha_extincion": "2019-01-01",
            "universo": "BCRA — Stock de LEBAC (extinguido dic-2018; 0 desde ene-2019)",
        },
        "stock_leliq": {
            "kw_bcra": [["saldo", "leliq"], ["stock", "leliq"]],
            "query_gob": "saldo leliq millones pesos bcra",
            "requerir_gob": ["leliq"],
            "fecha_extincion": "2024-01-01",
            "universo": "BCRA — Stock de LELIQ (desarmado dic-2023; 0 desde ene-2024)",
        },
        "stock_pases_pasivos": {
            "kw_bcra": [["saldo", "pases", "pasivos"], ["stock", "pases", "pasivos"]],
            "query_gob": "saldo pases pasivos millones pesos bcra",
            "requerir_gob": ["pases", "pasivos"],
            "fecha_extincion": "2024-08-01",
            "universo": "BCRA — Stock de Pases Pasivos (migrado a LEFI jul-2024; 0 desde ago-2024)",
        },
        "stock_lefi": {
            "kw_bcra": [["saldo", "lefi"], ["stock", "lefi"], ["letras", "fiscales", "liquidez"]],
            "query_gob": "lefi letras fiscales liquidez saldo millones",
            "requerir_gob": ["lefi"],
            "fecha_extincion": "2025-08-01",
            "universo": "BCRA / Tesoro — Stock de LEFI (liquidado jul-2025; 0 desde ago-2025)",
        },
    }

    for nombre_inst, cfg_i in INSTRUMENTOS_REG_CFG.items():
        s_inst_d, vid_i, desc_i, _, nota_i = resolver_variable_bcra(
            catalogo_bcra,
            ids_preferidos=[],
            grupos_kw=cfg_i["kw_bcra"],
            evitar_kw=["tasa", "variacion"],
            desde=start_date,
            hasta=hoy,
        )
        s_inst_fin = s_inst_d.resample("MS").last() if not s_inst_d.empty else pd.Series(dtype=float)
        fuente_i = f"BCRA_{vid_i}" if not s_inst_fin.empty else ""

        if s_inst_fin.empty:
            s_gob_i, sid_gi, desc_i, _, nota_i = buscar_y_resolver_datos_gob(
                nombre_inst,
                {
                    "ids_conocidos": [],
                    "query": cfg_i["query_gob"],
                    "requerir": cfg_i["requerir_gob"],
                    "evitar": ["tasa", "variacion", "dolares"],
                    "preferir": cfg_i["requerir_gob"],
                    "frecuencia": "Mensual",
                    "unidad": "Millones de $",
                },
                start_date=start_date,
                min_obs=3,
            )
            s_inst_fin = s_gob_i
            fuente_i = sid_gi

        if not s_inst_fin.empty:
            idx_ext = pd.date_range(s_inst_fin.index.min(), pd.Timestamp.today().to_period("M").to_timestamp(), freq="MS")
            s_inst_fin = s_inst_fin.reindex(idx_ext)
            f_ext_dt = pd.to_datetime(cfg_i["fecha_extincion"])
            s_inst_fin.loc[s_inst_fin.index >= f_ext_dt] = s_inst_fin.loc[s_inst_fin.index >= f_ext_dt].fillna(0.0)
            series_dict[f"{nombre_inst}_fin"] = s_inst_fin
            fuentes_detalle[nombre_inst] = {
                "id": fuente_i,
                "nombre_completo": desc_i,
                "organismo": "BCRA",
                "fuente": "BCRA / Datos Argentina",
                "universo": cfg_i["universo"],
                "unidad": "Millones de $",
                "clasificacion": "Stock (ciclo cerrado)",
                "estado": "ok",
                "instrumento_extinguido": True,
                "n_obs": int(s_inst_fin.notna().sum()),
                "primera_obs": s_inst_fin.dropna().index.min().strftime("%Y-%m-%d"),
                "ultima_obs": s_inst_fin.dropna().index.max().strftime("%Y-%m-%d"),
                "ultima_fecha_diaria": hoy,
                "ultimo_valor": round(float(s_inst_fin.dropna().iloc[-1]), 2),
                "nota": f"Instrumento extinguido desde {cfg_i['fecha_extincion']}: saldo fijado en $0 tras liquidación",
            }
        else:
            fuentes_detalle[nombre_inst] = {
                "id": "",
                "nombre_completo": cfg_i["universo"],
                "organismo": "BCRA",
                "fuente": "BCRA / Datos Argentina",
                "universo": cfg_i["universo"],
                "unidad": "Millones de $",
                "clasificacion": "Stock",
                "estado": "pendiente",
                "instrumento_extinguido": True,
                "n_obs": 0,
                "primera_obs": None,
                "ultima_obs": None,
                "ultima_fecha_diaria": None,
                "ultimo_valor": None,
                "nota": f"Pendiente de fuente: {nota_i}",
            }

    # 4. Series monetarias y fiscales en Datos Argentina
    for nombre, cfg in SERIES_DATOS_GOB_MON_FISCAL.items():
        s_m, sid, titulo, unidad, nota = buscar_y_resolver_datos_gob(nombre, cfg, start_date=start_date)
        col_dest = f"{nombre}_mes" if cfg.get("tipo") == "flujo" else f"{nombre}_prom"
        if not s_m.empty:
            series_dict[col_dest] = s_m
            if cfg.get("tipo") == "stock":
                series_dict[f"{nombre}_fin"] = s_m
            ult_m = s_m.dropna().index.max().strftime("%Y-%m-%d")
            fuentes_detalle[nombre] = {
                "id": sid,
                "nombre_completo": titulo,
                "organismo": cfg["organismo"],
                "fuente": "Datos Argentina",
                "universo": cfg["universo"],
                "unidad": unidad,
                "clasificacion": cfg["clasificacion"],
                "estado": "ok",
                "n_obs": int(s_m.notna().sum()),
                "primera_obs": s_m.dropna().index.min().strftime("%Y-%m-%d"),
                "ultima_obs": ult_m,
                "ultima_fecha_diaria": ult_m,
                "ultimo_valor": round(float(s_m.dropna().iloc[-1]), 2),
                "nota": nota,
            }
        else:
            fuentes_detalle[nombre] = {
                "id": "",
                "nombre_completo": cfg["universo"],
                "organismo": cfg["organismo"],
                "fuente": "Datos Argentina",
                "universo": cfg["universo"],
                "unidad": cfg["unidad"],
                "clasificacion": cfg["clasificacion"],
                "estado": "error" if nombre in SERIES_CRITICAS else "pendiente",
                "n_obs": 0,
                "primera_obs": None,
                "ultima_obs": None,
                "ultima_fecha_diaria": None,
                "ultimo_valor": None,
                "nota": f"Pendiente de fuente: {nota}",
            }
        time.sleep(0.08)

    # 5. REM, ITCRM oficial, IPC EE.UU. (FRED CSV) y Dólares financieros (CCL/MEP)
    s_rem12, s_rem1, meta_rem12, meta_rem1 = obtener_rem_bcra(catalogo_bcra, start_date=start_date, hoy=hoy)
    if not s_rem12.empty:
        series_dict["rem_inflacion_12m_prom"] = s_rem12
    if not s_rem1.empty:
        series_dict["rem_inflacion_1m_prom"] = s_rem1
    fuentes_detalle["rem_inflacion_12m"] = meta_rem12
    fuentes_detalle["rem_inflacion_1m"] = meta_rem1

    s_itcrm_p, s_itcrm_f, meta_itcrm = obtener_itcrm_oficial(catalogo_bcra, start_date=start_date, hoy=hoy)
    if not s_itcrm_p.empty:
        series_dict["itcrm_prom"] = s_itcrm_p
        series_dict["itcrm_fin"] = s_itcrm_f
    fuentes_detalle["itcrm"] = meta_itcrm

    s_ipc_us, meta_ipc_us = obtener_ipc_eeuu_fred(start_date=start_date)
    if not s_ipc_us.empty:
        series_dict["ipc_eeuu"] = s_ipc_us
    fuentes_detalle["ipc_eeuu"] = meta_ipc_us

    series_fx, meta_fx = obtener_dolares_financieros(start_date=start_date)
    series_dict.update(series_fx)
    fuentes_detalle["brecha_cambiaria"] = meta_fx

    # 6. Consolidación en calendario mensual continuo (esquema depurado sin duplicados)
    df_raw = pd.DataFrame(series_dict)
    df_raw.index = pd.to_datetime(df_raw.index)
    df_raw = df_raw.sort_index()
    idx_cont = pd.date_range(df_raw.index.min(), df_raw.index.max(), freq="MS") if not df_raw.empty else pd.DatetimeIndex([])
    df = df_raw.reindex(idx_cont)
    df.index.name = "fecha"

    for col_dup in [
        "m3_privado_fin",
        "prestamos_privado_pesos_fin",
        "depositos_privados_pesos_fin",
        "depositos_vista_privados_fin",
        "depositos_plazo_privados_fin",
    ]:
        df = df.drop(columns=[col_dup], errors="ignore")

    cols_reg = [c for c in ["stock_lebac_fin", "stock_leliq_fin", "stock_pases_pasivos_fin", "stock_lefi_fin"] if c in df.columns]
    df["stock_reg_monetaria_fin"] = df[cols_reg].sum(axis=1, min_count=1) if cols_reg else np.nan

    df = calcular_inflacion_y_expectativas(df)

    # Demanda de dinero real (M2, M3), Velocidad (PIB/M2 trimestral + EMAE/M2 mensual) y Salario real total
    s_ipc_gen = _get_serie_num(df, "ipc_general")
    for col_agg, col_out in [("m2_privado_prom", "m2_priv_real"), ("m3_privado_prom", "m3_priv_real")]:
        s_agg = _get_serie_num(df, col_agg)
        raw_r = s_agg / s_ipc_gen
        df[col_out] = (raw_r / raw_r.dropna().iloc[0]) * 100.0 if raw_r.notna().any() else np.nan

    s_emae_se = _get_serie_num(df, "emae_se")
    if s_emae_se.notna().any() and df["m2_priv_real"].notna().any():
        vel_m = s_emae_se / df["m2_priv_real"]
        df["velocidad_circulacion_m2"] = (vel_m / vel_m.dropna().iloc[0]) * 100.0 if vel_m.notna().any() else np.nan
    else:
        df["velocidad_circulacion_m2"] = np.nan

    s_pib_trim = _get_serie_num(df, "pib_nominal_trimestral")
    s_m2_prom = _get_serie_num(df, "m2_privado_prom")
    if s_pib_trim.notna().any() and s_m2_prom.notna().any():
        pib_q = s_pib_trim.dropna()
        m2_q = s_m2_prom.resample("QS").mean().reindex(pib_q.index)
        df["velocidad_pib_m2"] = ((pib_q * 4.0) / m2_q).reindex(df.index)
    else:
        df["velocidad_pib_m2"] = np.nan

    s_sal_tot = _get_serie_num(df, "indice_salarios_total")
    if s_sal_tot.notna().any() and s_ipc_gen.notna().any():
        sal_r = s_sal_tot / s_ipc_gen
        df["salario_real_total"] = (sal_r / sal_r.dropna().iloc[0]) * 100.0 if sal_r.notna().any() else np.nan
    else:
        df["salario_real_total"] = np.nan

    # Composición de depósitos privados y Ratio Préstamos / Depósitos en períodos comunes
    dep_tot = _get_serie_num(df, "depositos_privados_pesos_prom")
    dep_vis = _get_serie_num(df, "depositos_vista_privados_prom")
    dep_plz = _get_serie_num(df, "depositos_plazo_privados_prom")
    prest_priv = _get_serie_num(df, "prestamos_privado_pesos_prom")

    comunes_comp = dep_tot.notna() & dep_vis.notna() & dep_plz.notna() & (dep_tot > 0)
    df["share_vista_dep_privados"] = np.where(comunes_comp, (dep_vis / dep_tot) * 100.0, np.nan)
    df["share_plazo_dep_privados"] = np.where(comunes_comp, (dep_plz / dep_tot) * 100.0, np.nan)

    comunes_pd = prest_priv.notna() & dep_tot.notna() & (dep_tot > 0)
    df["prestamos_sobre_depositos_privados"] = np.where(comunes_pd, (prest_priv / dep_tot) * 100.0, np.nan)

    # Canal fiscal ampliado
    df = calcular_canal_fiscal_ampliado(df)

    # Tasas reales compuestas (% TEA)
    rem12_s = _get_serie_num(df, "rem_inflacion_12m_prom")
    rem1_s = _get_serie_num(df, "rem_inflacion_1m_prom")

    for pref_t, col_tna in [
        ("badlar", "tasa_badlar_prom"),
        ("tamar", "tasa_tamar_prom"),
        ("adelantos", "tasa_adelantos_prom"),
    ]:
        s_tna = _get_serie_num(df, col_tna)
        if s_tna.notna().any():
            df_r = calcular_tasas_reales_tea(s_tna, s_ipc_gen, pref_t, rem12_s, rem1_s)
            for c_r in df_r.columns:
                df[c_r] = df_r[c_r]

    # Brechas cambiarias CCL y MEP vs TC Mayorista Com. A 3500
    s_ccl = _get_serie_num(df, "tc_ccl_prom")
    s_mep = _get_serie_num(df, "tc_mep_prom")
    s_may = _get_serie_num(df, "tc_mayorista_prom")
    df["brecha_ccl"] = ((s_ccl / s_may) - 1.0) * 100.0
    df["brecha_mep"] = ((s_mep / s_may) - 1.0) * 100.0

    # ITCRM oficial etiquetado solo cuando existe dato
    s_itcrm = _get_serie_num(df, "itcrm_prom")
    df["itcrm_metodo"] = np.where(s_itcrm.notna(), "ITCRM oficial BCRA", None)

    s_ipc_us_col = _get_serie_num(df, "ipc_eeuu")
    if s_ipc_us_col.notna().any() and s_may.notna().any() and s_ipc_gen.notna().any():
        tcr_us = (s_may * s_ipc_us_col) / s_ipc_gen
        df["tcr_bilateral_eeuu"] = (tcr_us / tcr_us.dropna().iloc[0]) * 100.0 if tcr_us.notna().any() else np.nan
    else:
        df["tcr_bilateral_eeuu"] = np.nan

    # Reservas netas de encajes USD
    s_res_br = _get_serie_num(df, "reservas_brutas_fin")
    s_enc_usd = _get_serie_num(df, "encajes_usd_bcra_fin")
    df["reservas_netas_sin_encajes_fin"] = np.where(
        s_res_br.notna() & s_enc_usd.notna(),
        s_res_br - s_enc_usd,
        np.nan,
    )

    df = conciliar_base_monetaria(df, alertas)

    # Mes parcial y fecha de corte diario exacta
    insumos_clave = ["base_monetaria_fin", "m2_privado_fin", "ipc_general", "reservas_brutas_fin"]
    df_insumos = pd.DataFrame({c: _get_serie_num(df, c) for c in insumos_clave}, index=df.index)
    df["mes_parcial"] = df_insumos.isna().any(axis=1)

    ult_diaria_global = max(
        (m.get("ultima_fecha_diaria") for m in fuentes_detalle.values() if m.get("ultima_fecha_diaria")),
        default=hoy,
    )
    df["corte_diario_obs"] = np.where(df["mes_parcial"], ult_diaria_global, None)

    df = df.replace([np.inf, -np.inf], np.nan).dropna(how="all")

    # Alertas de vigencia (excluyendo instrumentos ya extinguidos)
    hoy_dt = pd.Timestamp.today()
    for nombre, meta in fuentes_detalle.items():
        if meta.get("instrumento_extinguido"):
            continue
        ult = meta.get("ultima_obs")
        if ult and meta.get("estado") in ("ok", "advertencia"):
            dias = (hoy_dt - pd.to_datetime(ult)).days
            if dias > 95:
                alertas.append(f"ADVERTENCIA vigencia [{nombre}]: última observación {ult} ({dias} días de rezago).")

    alertas.extend(guardar_vintage_y_auditar_revisiones(df))
    return df, fuentes_detalle, alertas


# ==============================================================================
# 9. EXPORTACIÓN DE ENTREGABLES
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
        print(f"[ABORTADO] Series críticas con error: {', '.join(criticas_rotas)}.")
        sys.exit(1)

    total_series = len(fuentes_detalle)
    activas_series = sum(1 for info in fuentes_detalle.values() if info.get("estado") == "ok")
    pendientes_series = sum(1 for info in fuentes_detalle.values() if info.get("estado") == "pendiente")
    print(f"[COBERTURA REAL] {activas_series}/{total_series} series activas ({pendientes_series} pendientes).")

    completos = panel.index[~panel["mes_parcial"]]
    ultimo_mes_completo = completos.max().strftime("%Y-%m-%d") if len(completos) > 0 else None

    panel.to_parquet("opm_base_maestra.parquet")

    df_stata = panel.select_dtypes(include=[np.number, "bool"]).astype("float64").reset_index()
    cols_unicas, vistos = [], set()
    for c in df_stata.columns:
        base_c = c[:32]
        cand, i = base_c, 1
        while cand in vistos:
            suf = f"_{i}"
            cand = f"{base_c[:32 - len(suf)]}{suf}"
            i += 1
        vistos.add(cand)
        cols_unicas.append(cand)
    df_stata.columns = cols_unicas
    df_stata.to_stata("opm_series_svar.dta", write_index=False, version=118)

    with open("regimenes_monetarios.json", "w", encoding="utf-8") as f_reg:
        json.dump(
            {"version_metodologia": VERSION_METODOLOGIA, "regimenes": REGIMENES_MONETARIOS},
            f_reg,
            ensure_ascii=False,
            indent=2,
        )

    df_web = panel.reset_index()
    df_web["fecha"] = df_web["fecha"].dt.strftime("%Y-%m-%d")
    df_web = df_web.astype(object).where(pd.notnull(df_web), None)

    payload = {
        "version_metodologia": VERSION_METODOLOGIA,
        "updated_at": pd.Timestamp.now(tz="America/Argentina/Buenos_Aires").strftime("%Y-%m-%d %H:%M ART"),
        "ultimo_mes_completo": ultimo_mes_completo,
        "cobertura_resumen": {
            "activas": activas_series,
            "total": total_series,
            "pendientes": pendientes_series,
        },
        "alertas_validacion": alertas,
        "fuentes_detalle": fuentes_detalle,
        "regimenes_monetarios": REGIMENES_MONETARIOS,
        "data": df_web.to_dict(orient="records"),
    }

    with open("opm_tablero.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)

    print(f"[FINALIZADO] Filas: {len(df_web)} | Último mes completo: {ultimo_mes_completo}")
