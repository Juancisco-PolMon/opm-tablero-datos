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

VERSION = "OPM v6.0 · Matriz Fundacional (BCRA API v4.0 + Datos Argentina + Mercado)"
FECHA_INICIO = "2021-01-01"
OUTPUT_JSON = Path("opm_tablero.json")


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
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36",
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "es-AR,es;q=0.9",
        }
    )
    adapter = LegacyTLSAdapter(max_retries=2)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


SESSION = crear_sesion()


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


# ==============================================================================
# 1. CONECTORES OFICIALES (BCRA v4.0, DATOS ARGENTINA, ARGENTINADATOS)
# ==============================================================================

def cargar_catalogo_bcra() -> list[dict]:
    for url in [
        "https://api.bcra.gob.ar/estadisticas/v4.0/Monetarias?Limit=3000",
        "https://api.bcra.gob.ar/estadisticas/v4.0/monetarias?limit=3000",
        "https://api.bcra.gob.ar/estadisticas/v3.0/monetarias",
    ]:
        try:
            r = SESSION.get(url, timeout=15, verify=False)
            if r.status_code == 200:
                payload = r.json()
                res = payload.get("results", payload if isinstance(payload, list) else [])
                if isinstance(res, list) and res:
                    print(f"[BCRA] Catálogo cargado ({len(res)} variables) desde {url}")
                    return res
        except Exception as e:
            print(f"[BCRA] Error catálogo {url}: {e}")
            continue
    return []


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
        # Priorizar dentro del catálogo la serie con fecha más reciente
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
            r = SESSION.get(url, timeout=15, verify=False)
            if r.status_code != 200:
                break
            results = r.json().get("results", [])
            if not results:
                break

            # Formato BCRA v4.0: results[0]["detalle"] = [{"fecha": ..., "valor": ...}, ...]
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
                # Compatibilidad con formato plano v3.0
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

    # Inyectar dato spot oficial del catálogo v4.0 (ultFechaInformado / ultValorInformado)
    if spot_item:
        f_spot = (
            spot_item.get("ultFechaInformado")
            or spot_item.get("fecha")
            or spot_item.get("date")
        )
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
    url = f"https://apis.datos.gob.ar/series/api/series/?ids={sid}&start_date={desde}&limit=5000&format=json"
    try:
        r = SESSION.get(url, timeout=18, verify=False)
        if r.status_code == 200:
            data = r.json().get("data", [])
            fechas = [pd.to_datetime(row[0]) for row in data if row[1] is not None]
            valores = [float(row[1]) for row in data if row[1] is not None]
            if fechas:
                s = pd.Series(valores, index=pd.DatetimeIndex(fechas)).sort_index()
                return s[~s.index.duplicated(keep="last")]
    except Exception:
        pass
    return pd.Series(dtype=float)


def _extraer_meta_hit(hit: dict) -> dict:
    if isinstance(hit.get("field"), dict):
        meta = dict(hit["field"])
        if "id" not in meta and "id" in hit:
            meta["id"] = hit["id"]
        return meta
    return hit


def buscar_series_datos_gob(
    queries: list[str],
    filtro_desc: str | None = None,
    exclude_desc: str | None = None,
    limit_api: int = 100,
) -> list[dict]:
    rx_in = re.compile(filtro_desc, re.IGNORECASE) if filtro_desc else None
    rx_out = re.compile(exclude_desc, re.IGNORECASE) if exclude_desc else None
    encontrados: dict[str, dict] = {}

    for q in queries:
        try:
            rq = SESSION.get(
                f"https://apis.datos.gob.ar/series/api/search/?q={quote(q)}&limit={limit_api}",
                timeout=18,
                verify=False,
            )
            if rq.status_code != 200:
                continue
            raw_list = rq.json().get("data") or rq.json().get("result") or []
            for raw_hit in raw_list:
                meta = _extraer_meta_hit(raw_hit)
                sid = str(meta.get("id") or "").strip()
                if not sid or sid in encontrados:
                    continue
                texto = _norm(
                    f"{sid} {meta.get('title', '')} {meta.get('description', '')} {meta.get('dataset_title', '')}"
                )
                if rx_in and not rx_in.search(texto):
                    continue
                if rx_out and rx_out.search(texto):
                    continue
                encontrados[sid] = meta
        except Exception:
            continue

    lista = list(encontrados.values())
    lista.sort(key=lambda m: str(m.get("time_index_end") or ""), reverse=True)
    return lista


def fetch_datos_gob(
    ids_candidatos: list[str],
    queries: list[str] | None = None,
    filtro_desc: str | None = None,
    exclude_desc: str | None = None,
    solo_fallback_busqueda: bool = False,
    desde: str = FECHA_INICIO,
) -> tuple[pd.Series, str]:
    candidatos_locales: list[tuple[pd.Series, str, str]] = []
    probados: set[str] = set()

    for sid in ids_candidatos:
        probados.add(sid)
        s = fetch_datos_gob_id(sid, desde=desde)
        if not s.empty:
            candidatos_locales.append((s, sid, "Datos Gob"))

    if candidatos_locales and solo_fallback_busqueda:
        s_best, sid_best, _ = combinar_por_frescura(candidatos_locales)
        return s_best, sid_best

    if queries:
        metas = buscar_series_datos_gob(queries, filtro_desc=filtro_desc, exclude_desc=exclude_desc)
        for meta in metas[:8]:
            sid_found = str(meta.get("id") or "").strip()
            if not sid_found or sid_found in probados:
                continue
            probados.add(sid_found)
            s_alt = fetch_datos_gob_id(sid_found, desde=desde)
            if not s_alt.empty:
                candidatos_locales.append((s_alt, sid_found, "Datos Gob"))
                if len(candidatos_locales) >= 2:
                    break

    if candidatos_locales:
        s_best, sid_best, _ = combinar_por_frescura(candidatos_locales)
        return s_best, sid_best

    return pd.Series(dtype=float), (ids_candidatos[0] if ids_candidatos else "N/D")


def _normalizar_escala_rem(s: pd.Series, es_12m: bool) -> pd.Series:
    if s.dropna().empty:
        return s
    ult = float(s.dropna().iloc[-1])
    if es_12m and 0 < ult < 1.5:
        return s * 100.0
    if not es_12m and 0 < ult < 0.25:
        return s * 100.0
    return s


def fetch_rem_datos_gob(desde: str = FECHA_INICIO) -> tuple[pd.Series, str, pd.Series, str]:
    cand_12: list[tuple[pd.Series, str, str]] = []
    cand_1: list[tuple[pd.Series, str, str]] = []

    metas = buscar_series_datos_gob(
        queries=[
            "IPC Nivel General Mediana",
            "Mediana IPC 12 meses",
            "Relevamiento de Expectativas de Mercado Mediana",
            "Expectativas de Mercado IPC",
        ],
        filtro_desc=r"mediana",
        exclude_desc=r"(nucleo|estacional|regulados|tipo de cambio|tasa|badlar|tamar|pib|pbi|desocupacion|respecto|anterior|diferencia|desvio|percentil|maximo|minimo)",
        limit_api=100,
    )

    for meta in metas:
        sid = str(meta.get("id") or "").strip()
        texto = _norm(f"{sid} {meta.get('title', '')} {meta.get('description', '')}")
        if not sid:
            continue

        if ("12 meses" in texto or "12_m" in texto or "interanual" in texto) and len(cand_12) < 3:
            s_try = fetch_datos_gob_id(sid, desde=desde)
            if not s_try.empty:
                s_norm = _normalizar_escala_rem(s_try, True)
                ult = float(s_norm.dropna().iloc[-1])
                if 5.0 <= ult <= 200.0:
                    cand_12.append((s_norm, sid, "REM BCRA"))

        elif ("mensual" in texto or "1 mes" in texto or "1_m" in texto or "prox" in texto) and len(cand_1) < 3:
            s_try = fetch_datos_gob_id(sid, desde=desde)
            if not s_try.empty:
                s_norm = _normalizar_escala_rem(s_try, False)
                ult = float(s_norm.dropna().iloc[-1])
                if 0.3 <= ult <= 30.0:
                    cand_1.append((s_norm, sid, "REM BCRA"))

        if len(cand_12) >= 2 and len(cand_1) >= 2:
            break

    s12, id12, _ = combinar_por_frescura(cand_12)
    s1, id1, _ = combinar_por_frescura(cand_1)
    return s12, id12, s1, id1


def fetch_argentinadatos(path: str, keys: list[str], desde: str = FECHA_INICIO) -> pd.Series:
    try:
        r = SESSION.get(f"https://api.argentinadatos.com/v1/{path}", timeout=18, verify=False)
        if r.status_code != 200:
            return pd.Series(dtype=float)
        fechas, valores = [], []
        for item in r.json():
            f_str = item.get("fecha")
            val = next((item.get(k) for k in keys if item.get(k) is not None), None)
            if f_str and val is not None and f_str >= desde:
                fechas.append(pd.to_datetime(f_str))
                valores.append(float(val))
        if not fechas:
            return pd.Series(dtype=float)
        s = pd.Series(valores, index=pd.DatetimeIndex(fechas)).sort_index()
        return s[~s.index.duplicated(keep="last")]
    except Exception:
        return pd.Series(dtype=float)


def _ultimo_par(s: pd.Series) -> tuple[str | None, float | None]:
    s_clean = s.dropna()
    if s_clean.empty:
        return None, None
    return s_clean.index.max().strftime("%Y-%m-%d"), float(s_clean.iloc[-1])


# ==============================================================================
# 2. CONSTRUCCIÓN DE LOS 9 INDICADORES FUNDAMENTALES
# ==============================================================================

def build_observatorio():
    catalogo = cargar_catalogo_bcra()
    fuentes_detalle: dict[str, dict] = {}
    series_diarias: dict[str, pd.Series] = {}

    specs_bcra = [
        (
            "tasa_pol_monetaria",
            [r"tasa de politica monetaria.*% n\.a", r"tasa de politica monetaria"],
            [6],
            r"variacion",
            ["89.2_TS_POL_MON_0_D_23", "89.1_TIB_0_0_20"],
            ["tasa de politica monetaria"],
            r"politica monetaria",
            r"variacion",
            "Tasa de Política Monetaria (BCRA)",
            "% TNA",
        ),
        (
            "tasa_tamar",
            [r"tamar.*bancos privados.*% n\.a", r"tamar.*bancos privados"],
            [44, 45, 43],
            r"variacion",
            [],
            ["tamar bancos privados"],
            r"tamar",
            r"variacion",
            "Tasa TAMAR Bancos Privados",
            "% TNA",
        ),
        (
            "tasa_badlar",
            [r"badlar.*bancos privados.*% n\.a", r"badlar.*bancos privados"],
            [7],
            r"variacion",
            ["89.2_TS_INTELAR_0_D_20"],
            ["badlar bancos privados"],
            r"badlar",
            r"variacion",
            "Tasa BADLAR Bancos Privados",
            "% TNA",
        ),
        (
            "tasa_adelantos",
            [r"adelantos en cuenta corriente.*% n\.a", r"prestamos personales.*% n\.a"],
            [12, 13, 14],
            r"(saldo|monto|variacion)",
            ["89.2_TS_ADELANT_0_D_24"],
            ["adelantos en cuenta corriente tasa"],
            r"(adelantos|prestamos personales)",
            r"(saldo|monto|variacion)",
            "Tasa Préstamos / Adelantos Cta. Cte.",
            "% TNA",
        ),
        (
            "base_monetaria",
            [r"^base monetaria.*total", r"base monetaria.*millones"],
            [15],
            r"(variacion|factor|porcent|pib|pbi|usd|dolar)",
            [],
            ["base monetaria total", "base monetaria"],
            r"base monetaria",
            r"(variacion|factor|porcent|pib|pbi|usd|dolar)",
            "Base Monetaria Total",
            "Millones de $",
        ),
        (
            "m2_privado",
            [r"m2 privado.*pesos", r"^m2 privado"],
            [28],
            r"(variacion|porcent|pib|pbi|real)",
            [],
            ["m2 privado", "agregados monetarios m2"],
            r"\bm2\b",
            r"(variacion|porcent|pib|pbi|real)",
            "M2 Privado Transaccional",
            "Millones de $",
        ),
        (
            "tc_mayorista",
            [r"tipo de cambio mayorista", r"comunicacion.*3500"],
            [5],
            r"(variacion|real|multilateral)",
            ["168.1_T_CAMBIOR_D_0_0_26"],
            ["tipo de cambio referencia comunicacion 3500"],
            r"(3500|mayorista|referencia)",
            r"(variacion|real|multilateral)",
            "Tipo de Cambio Mayorista (Com. A 3500)",
            "$ / USD",
        ),
        (
            "prestamos_pesos",
            [r"prestamos.*sector privado.*pesos"],
            [24],
            r"(variacion|tasa|porcent|dolares|moneda extranjera|usd)",
            [],
            ["prestamos al sector privado en pesos"],
            r"prestamos.*(privado|pesos)",
            r"(variacion|tasa|porcent|dolares|moneda extranjera|usd)",
            "Préstamos al Sector Privado en Pesos",
            "Millones de $",
        ),
        (
            "prestamos_usd",
            [r"prestamos.*sector privado.*moneda extranjera", r"prestamos.*sector privado.*dolares"],
            [25, 26],
            r"(variacion|tasa|porcent)",
            [],
            ["prestamos al sector privado en dolares"],
            r"prestamos.*(dolares|moneda extranjera)",
            r"(variacion|tasa|porcent)",
            "Préstamos al Sector Privado en USD",
            "Millones de USD",
        ),
        (
            "reservas_brutas",
            [r"reservas internacionales.*bcra", r"^reservas internacionales"],
            [1],
            r"(variacion|oro|divisas|netas)",
            [],
            ["reservas internacionales del bcra"],
            r"reservas internacionales",
            r"(variacion|oro|divisas|netas)",
            "Reservas Internacionales Brutas",
            "Millones de USD",
        ),
        (
            "encajes_usd",
            [r"(cuentas corrientes|efectivo minimo).*moneda extranjera", r"encajes.*moneda extranjera"],
            [18, 108],
            r"(variacion|tasa|pesos)",
            [],
            ["efectivo minimo moneda extranjera", "cuentas corrientes en moneda extranjera"],
            r"(cuentas corrientes|efectivo minimo|encaje).*(moneda extranjera|dolares|usd)",
            r"(variacion|tasa|pesos)",
            "Encajes / Ctas. Ctes. USD en BCRA",
            "Millones de USD",
        ),
    ]

    for clave, patrones, fbacks, excl_bcra, dg_ids, dg_queries, f_in, f_out, nombre, unidad in specs_bcra:
        candidatos: list[tuple[pd.Series, str, str]] = []
        ids_cand, spots_map = resolver_bcra(catalogo, patrones, fbacks, excluir_patron=excl_bcra)

        for bid in ids_cand[:3]:
            s_try = fetch_bcra_serie(bid, spot_item=spots_map.get(bid))
            if not s_try.empty:
                candidatos.append((s_try, f"BCRA v4 id={bid}", "BCRA"))
                break

        # Consultar Datos Gob si BCRA directo no respondió o quedó rezagado
        if not candidatos or candidatos[0][0].index.max().strftime("%Y-%m-%d") < "2026-11-01":
            s_dg, sid_dg = fetch_datos_gob(dg_ids, queries=dg_queries, filtro_desc=f_in, exclude_desc=f_out)
            if not s_dg.empty:
                candidatos.append((s_dg, sid_dg, "BCRA / Datos Gob"))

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

    # Consolidar DataFrame Diario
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

    # --- B. SERIES MENSUALES (INDEC CANÓNICO & REM BCRA) ---
    hoy = datetime.now().strftime("%Y-%m-%d")
    idx_m = pd.date_range(FECHA_INICIO, hoy, freq="MS")
    df_m = pd.DataFrame(index=idx_m)
    df_m.index.name = "fecha"

    specs_mensuales = [
        ("ipc_general", ["148.3_INIVELNAL_DICI_M_26"], ["ipc nivel general nacional diciembre 2016"], "IPC Nacional Nivel General", "INDEC", "Índice Dic-2016=100"),
        ("ipc_nucleo", ["148.3_INUCLEONAL_DICI_M_19"], ["ipc nucleo nacional diciembre 2016"], "IPC Nacional Núcleo", "INDEC", "Índice Dic-2016=100"),
        ("emae", ["143.3_NO_PR_2004_A_21"], ["emae nivel general"], "EMAE Nivel General", "INDEC", "Índice 2004=100"),
        ("emae_desest", ["143.3_NO_PR_2004_A_31"], ["emae desestacionalizado"], "EMAE Desestacionalizado", "INDEC", "Índice 2004=100"),
    ]

    for clave, sids, q_busq, nombre, org, unidad in specs_mensuales:
        s_dg, sid_ok = fetch_datos_gob(sids, queries=q_busq, solo_fallback_busqueda=True)
        if not s_dg.empty:
            s_mes = s_dg.resample("MS").last().reindex(df_m.index)
            df_m[clave] = s_mes
            f_u, v_u = _ultimo_par(s_mes)
            fuentes_detalle[clave] = {
                "nombre": nombre,
                "organismo": org,
                "frecuencia": "Mensual",
                "id": sid_ok,
                "unidad": unidad,
                "ultima_fecha": f_u[:7] if f_u else None,
                "ultimo_valor": v_u,
                "estado": "ok",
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
                "estado": "pendiente",
            }

    # Expectativas REM: primero buscar en catálogo BCRA v4.0, luego Datos Gob
    s_rem12, id_rem12, s_rem1, id_rem1 = pd.Series(dtype=float), "N/D", pd.Series(dtype=float), "N/D"
    if catalogo:
        ids_r12, spots_r12 = resolver_bcra(catalogo, [r"rem.*12 meses", r"expectativas.*inflacion.*12"], [], excluir_patron=r"nucleo")
        for bid in ids_r12[:2]:
            s_try = fetch_bcra_serie(bid, spot_item=spots_r12.get(bid))
            if not s_try.empty:
                s_rem12, id_rem12 = s_try, f"BCRA v4 id={bid}"
                break
        ids_r1, spots_r1 = resolver_bcra(catalogo, [r"rem.*proximo mes", r"rem.*mensual"], [], excluir_patron=r"nucleo")
        for bid in ids_r1[:2]:
            s_try = fetch_bcra_serie(bid, spot_item=spots_r1.get(bid))
            if not s_try.empty:
                s_rem1, id_rem1 = s_try, f"BCRA v4 id={bid}"
                break

    if s_rem12.empty or s_rem1.empty:
        dg_12, dg_id12, dg_1, dg_id1 = fetch_rem_datos_gob()
        if s_rem12.empty and not dg_12.empty:
            s_rem12, id_rem12 = dg_12, dg_id12
        if s_rem1.empty and not dg_1.empty:
            s_rem1, id_rem1 = dg_1, dg_id1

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

    df_m["ipc_mensual"] = df_m["ipc_general"].pct_change(1, fill_method=None) * 100.0
    df_m["ipc_interanual"] = df_m["ipc_general"].pct_change(12, fill_method=None) * 100.0
    df_m["ipc_nucleo_mensual"] = df_m["ipc_nucleo"].pct_change(1, fill_method=None) * 100.0
    df_m["emae_interanual"] = df_m["emae"].pct_change(12, fill_method=None) * 100.0
    df_m["emae_mensual"] = df_m["emae_desest"].pct_change(1, fill_method=None) * 100.0

    # --- C. RESUMEN EJECUTIVO DE LOS 9 INDICADORES CANÓNICOS ---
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

    sec_ref = (
        f"TAMAR ref.: {v_tam:.2f}% TNA"
        if v_tam is not None
        else (f"Tasa testigo BADLAR: {v_bad_ref:.2f}% TNA" if v_bad_ref is not None else "BCRA")
    )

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
            "que_mide": "Activos externos disponibles del Banco Central",
            "uso_pm": "Sostienen la estabilidad cambiaria y la capacidad de absorber choques externos.",
            "frecuencia": "Diaria",
            "fecha": f_res,
            "valor": v_res,
            "unidad": "mill. USD",
            "secundario": f"Netas encajes: US$ {v_res_net:,.0f} mill." if v_res_net is not None else "BCRA",
            "fuente_id": fuentes_detalle["reservas_brutas"]["id"],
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
        "fuentes_detalle": _sanitizar(fuentes_detalle),
        "diario": _sanitizar(df_d_out.to_dict(orient="records")) if not df_d_out.empty else [],
        "mensual": _sanitizar(df_m_out.to_dict(orient="records")),
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    for k, info in fuentes_detalle.items():
        print(f" - {k}: estado={info['estado']} | fecha={info['ultima_fecha']} | valor={info['ultimo_valor']} | fuente={info['id']}")


if __name__ == "__main__":
    build_observatorio()
