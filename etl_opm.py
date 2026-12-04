import json
import math
import os
import re
import ssl
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import urllib3
from requests.adapters import HTTPAdapter

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

VERSION_METODOLOGIA = "OPM v3.2 · Balance Contable BCRA, Reservas Netas FMI & Conciliación BM"
FECHA_INICIO = "2018-01-01"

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
            "User-Agent": "Mozilla/5.0 (compatible; OPM-UNLa-Bot/3.2)",
            "Accept": "application/json, text/plain, */*",
        }
    )
    adapter = LegacyTLSAdapter(max_retries=2)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


SESSION = crear_sesion()


# ==============================================================================
# CONECTORES OFICIALES (BCRA API v3.0 / v2.0, DATOS ARGENTINA, ARGENTINADATOS)
# ==============================================================================

def fetch_bcra_variable(var_id: int, desde: str = FECHA_INICIO) -> pd.Series:
    """Descarga una variable diaria de la API oficial del BCRA (v3.0 con fallback v2.0)."""
    hasta = datetime.now().strftime("%Y-%m-%d")
    urls = [
        f"https://api.bcra.gob.ar/estadisticas/v3.0/monetarias/{var_id}?desde={desde}&hasta={hasta}&limit=3000",
        f"https://api.bcra.gob.ar/estadisticas/v2.0/datosvariable/{var_id}/{desde}/{hasta}",
    ]
    for url in urls:
        try:
            r = SESSION.get(url, timeout=20, verify=False)
            if r.status_code != 200:
                continue
            payload = r.json()
            results = payload.get("results", payload if isinstance(payload, list) else [])
            if not results:
                continue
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
                s = s[~s.index.duplicated(keep="last")]
                return s
        except Exception:
            continue
    return pd.Series(dtype=float)


def fetch_datos_argentina(series_id: str, start_date: str = FECHA_INICIO) -> pd.Series:
    """Descarga una serie de apis.datos.gob.ar."""
    url = (
        f"https://apis.datos.gob.ar/series/api/series/"
        f"?ids={series_id}&start_date={start_date}&limit=5000&format=json"
    )
    try:
        r = SESSION.get(url, timeout=20, verify=False)
        if r.status_code != 200:
            return pd.Series(dtype=float)
        data = r.json().get("data", [])
        if not data:
            return pd.Series(dtype=float)
        fechas = [pd.to_datetime(row[0]) for row in data if row[1] is not None]
        valores = [float(row[1]) for row in data if row[1] is not None]
        if not fechas:
            return pd.Series(dtype=float)
        s = pd.Series(valores, index=pd.DatetimeIndex(fechas)).sort_index()
        s = s[~s.index.duplicated(keep="last")]
        return s
    except Exception:
        return pd.Series(dtype=float)


def fetch_argentinadatos_dolar(casa: str) -> pd.Series:
    """Descarga cotizaciones históricas diarias de dólares financieros (contadoconliqui / bolsa)."""
    url = f"https://api.argentinadatos.com/v1/cotizaciones/dolares/{casa}"
    try:
        r = SESSION.get(url, timeout=20, verify=False)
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
        s = s[~s.index.duplicated(keep="last")]
        return s
    except Exception:
        return pd.Series(dtype=float)


def a_mensual_fin(s: pd.Series) -> pd.Series:
    if s.empty:
        return pd.Series(dtype=float)
    return s.resample("MS").last()


def a_mensual_prom(s: pd.Series) -> pd.Series:
    if s.empty:
        return pd.Series(dtype=float)
    return s.resample("MS").mean()


def a_mensual_suma(s: pd.Series) -> pd.Series:
    if s.empty:
        return pd.Series(dtype=float)
    return s.resample("MS").sum(min_count=1)


def _get_serie_num(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=float)


# ==============================================================================
# CONCILIACIÓN DE BASE MONETARIA Y ESTADO CONTABLE DE RESERVAS
# ==============================================================================

def conciliar_base_monetaria(df: pd.DataFrame, alertas: list[str]) -> pd.DataFrame:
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
    """
    Descompone las Reservas Internacionales Brutas (BCRA id=1) en sus pasivos
    en moneda extranjera de corto plazo para estimar las Reservas Netas (criterio FMI).
    Complementa la API del BCRA con el archivo auxiliar 'balance_bcra_pasivos_usd.csv'.
    """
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

    # 1. Reservas Netas de Encajes (calculable directo desde API BCRA cuando hay encajes USD)
    df["reservas_netas_sin_encajes_fin"] = np.where(
        brutas.notna() & encajes.notna(),
        brutas - encajes.abs(),
        np.nan,
    )

    # 2. Pasivos contables de corto plazo en Balance Semanal BCRA
    tiene_pasivos_bal = brutas.notna() & encajes.notna() & swap.notna()
    pasivos_bal = (
        encajes.abs().fillna(0.0)
        + swap.abs().fillna(0.0)
        + dep_tes_usd.abs().fillna(0.0)
        + otros_cp.abs().fillna(0.0)
    )
    df["pasivos_cp_balance_usd_fin"] = np.where(tiene_pasivos_bal, pasivos_bal, np.nan)

    # Reservas Netas Contables (Brutas - Pasivos de corto plazo del Balance BCRA)
    df["reservas_netas_contables_fin"] = np.where(
        tiene_pasivos_bal,
        brutas - pasivos_bal,
        np.nan,
    )

    # 3. Reservas Netas criterio FMI / Mercado (descuenta además vencimientos a 12m FMI/OOII y BOPREAL)
    oblig_12m = fmi_12m.abs().fillna(0.0) + bopreal_12m.abs().fillna(0.0)
    df["obligaciones_usd_12m_fin"] = np.where(tiene_pasivos_bal, oblig_12m, np.nan)
    df["reservas_netas_fmi_fin"] = np.where(
        tiene_pasivos_bal,
        brutas - pasivos_bal - oblig_12m,
        np.nan,
    )

    # Series negativas para el gráfico de descomposición apilada bajo las Reservas Brutas
    df["comp_neg_encajes_usd"] = np.where(encajes.notna(), -encajes.abs(), np.nan)
    df["comp_neg_swap_usd"] = np.where(swap.notna(), -swap.abs(), np.nan)
    df["comp_neg_otros_pasivos_usd"] = np.where(
        tiene_pasivos_bal,
        -(dep_tes_usd.abs().fillna(0.0) + otros_cp.abs().fillna(0.0) + oblig_12m),
        np.nan,
    )

    if int(tiene_pasivos_bal.sum()) == 0:
        alertas.append(
            "NOTA CONTABLE RESERVAS: Reservas Brutas conectadas en vivo vía API BCRA (id=1). "
            "Para activar la serie histórica de Reservas Netas (descontando Swap PBOC y obligaciones a 12m del Balance Semanal), "
            "completá filas en 'balance_bcra_pasivos_usd.csv' o ejecutá 'python parse_balance_bcra.py'."
        )

    return df


# ==============================================================================
# REGÍMENES MONETARIOS E HITOS INSTITUCIONALES (2018–PRESENTE)
# ==============================================================================

def obtener_regimenes_monetarios() -> list[dict]:
    return [
        {
            "titulo": "1. Metas de Inflación y Crisis Cambiaria (Transición LEBAC)",
            "inicio": "2018-01",
            "fin": "2018-09",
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
            "titulo": "2. Agregados Monetarios (Base Monetaria Cero) y Zonas de No Intervención",
            "inicio": "2018-10",
            "fin": "2019-12",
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
            "titulo": "3. Dominancia Fiscal COVID-19 y Expansión de Pasivos Remunerados",
            "inicio": "2020-01",
            "fin": "2023-11",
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
            "titulo": "4. Saneamiento de Hoja de Balance, Migración Pases → LEFI y Emisión Cero",
            "inicio": "2023-12",
            "fin": "2025-04",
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
            "titulo": "5. Flotación entre Bandas Cambiarias, Extinción de LEFI y Control de Liquidez",
            "inicio": "2025-04",
            "fin": None,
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


def build_observatorio_dataset():
    alertas: list[str] = []
    fuentes_detalle: dict[str, dict] = {}

    hoy = datetime.now().strftime("%Y-%m-%d")
    idx_mensual = pd.date_range(FECHA_INICIO, hoy, freq="MS")
    df = pd.DataFrame(index=idx_mensual)
    df.index.name = "fecha"

    # 1. Descarga de series desde API oficial BCRA (diarias -> mensual)
    bcra_specs = {
        "reservas_brutas": (1, "fin", "Reservas Internacionales Brutas", "Millones de USD"),
        "tc_mayorista": (4, "prom", "Tipo de Cambio Mayorista Com. A 3500", "$ / USD"),
        "tasa_badlar": (7, "prom", "Tasa BADLAR Bancos Privados", "% TNA"),
        "tasa_tamar": (12, "prom", "Tasa TAMAR Bancos Privados", "% TNA"),
        "base_monetaria": (15, "fin", "Base Monetaria Total", "Millones de $"),
        "depositos_privados_pesos": (21, "fin", "Depósitos del Sector Privado en Pesos", "Millones de $"),
        "prestamos_privado_pesos": (24, "fin", "Préstamos al Sector Privado en Pesos", "Millones de $"),
        "m2_privado": (28, "prom", "M2 Privado Transaccional", "Millones de $"),
        "factor_bm_externo": (47, "suma", "Factor BM · Sector Externo", "Millones de $"),
        "factor_bm_adelantos_tesoro": (48, "suma", "Factor BM · Adelantos Transitorios", "Millones de $"),
        "factor_bm_utilidades_tesoro": (49, "suma", "Factor BM · Transferencia Utilidades", "Millones de $"),
        "factor_bm_bcra": (50, "suma", "Factor BM · Operaciones Sistema Financiero", "Millones de $"),
        "encajes_usd_bcra": (108, "fin", "Cuentas Corrientes / Encajes en USD en BCRA", "Millones de USD"),
    }

    ultimas_fechas_diarias: dict[str, str] = {}

    for clave, (var_id, agg, nombre_largo, unidad) in bcra_specs.items():
        s_raw = fetch_bcra_variable(var_id)
        if not s_raw.empty:
            ultimas_fechas_diarias[clave] = s_raw.index.max().strftime("%Y-%m-%d")
            s_m = (
                a_mensual_fin(s_raw)
                if agg == "fin"
                else a_mensual_prom(s_raw)
                if agg == "prom"
                else a_mensual_suma(s_raw)
            )
            col_name = f"{clave}_{agg}" if clave not in {"tasa_badlar", "tasa_tamar", "m2_privado", "depositos_privados_pesos", "prestamos_privado_pesos"} else clave
            if clave in {"tasa_badlar", "tasa_tamar"}:
                col_name = f"{clave}_prom"
            df[col_name] = s_m.reindex(df.index)
            fuentes_detalle[clave] = {
                "nombre_completo": nombre_largo,
                "organismo": "BCRA",
                "id": f"BCRA id={var_id}",
                "unidad": unidad,
                "primera_obs": s_m.dropna().index.min().strftime("%Y-%m-%d") if not s_m.dropna().empty else None,
                "ultima_obs": s_m.dropna().index.max().strftime("%Y-%m-%d") if not s_m.dropna().empty else None,
                "n_obs": int(s_m.dropna().shape[0]),
                "ultima_fecha_diaria": ultimas_fechas_diarias[clave],
                "ultimo_valor": float(s_m.dropna().iloc[-1]) if not s_m.dropna().empty else None,
                "estado": "ok",
                "nota": "Conectado en vivo vía API Estadísticas BCRA.",
            }
        else:
            fuentes_detalle[clave] = {
                "nombre_completo": nombre_largo,
                "organismo": "BCRA",
                "id": f"BCRA id={var_id}",
                "unidad": unidad,
                "primera_obs": None,
                "ultima_obs": None,
                "n_obs": 0,
                "ultima_fecha_diaria": None,
                "ultimo_valor": None,
                "estado": "pendiente",
                "nota": f"Sin respuesta o ID no disponible en API BCRA (id={var_id}).",
            }

    # 2. Descarga de series desde Datos Argentina (INDEC, MECON, BCRA)
    datos_gob_specs = {
        "ipc_general": ("148.3_INIVELNAL_DICI_M_26", "IPC Nacional Nivel General", "INDEC", "Índice Dic-2016=100"),
        "ipc_nucleo": ("148.3_INUCLEONAL_DICI_M_19", "IPC Nacional Núcleo", "INDEC", "Índice Dic-2016=100"),
        "ipc_regulados": ("148.3_IREGULANAL_DICI_M_22", "IPC Nacional Regulados", "INDEC", "Índice Dic-2016=100"),
        "emae": ("143.3_NO_PR_2004_A_21", "EMAE Nivel General", "INDEC", "Índice 2004=100"),
        "salario_total": ("149.1_SOR_2016_0_14", "Índice de Salarios Total Registrado y No Registrado", "INDEC", "Índice Oct-2016=100"),
        "itcrm": ("116.4_ITCRM_2015_D_31", "Índice de Tipo de Cambio Real Multilateral", "BCRA / Datos Gob", "Índice 17-dic-2015=100"),
        "resultado_primario_spn": ("452.3_RESULTADO_RIO_0_M_18", "Resultado Primario SPN Base Caja", "MECON", "Millones de $"),
        "resultado_financiero_spn": ("452.3_RESULTADO_ERO_0_M_20", "Resultado Financiero SPN Base Caja", "MECON", "Millones de $"),
        "pib_nominal_trimestral": ("9.2_PPC_2004_T_23", "PIB a Precios Corrientes (Trimestral)", "INDEC", "Millones de $"),
    }

    for clave, (sid, nombre_largo, org, unidad) in datos_gob_specs.items():
        s_dg = fetch_datos_argentina(sid)
        if not s_dg.empty:
            s_m = s_dg.resample("MS").last().reindex(df.index)
            df[clave] = s_m
            fuentes_detalle[clave] = {
                "nombre_completo": nombre_largo,
                "organismo": org,
                "id": sid,
                "unidad": unidad,
                "primera_obs": s_m.dropna().index.min().strftime("%Y-%m-%d") if not s_m.dropna().empty else None,
                "ultima_obs": s_m.dropna().index.max().strftime("%Y-%m-%d") if not s_m.dropna().empty else None,
                "n_obs": int(s_m.dropna().shape[0]),
                "ultima_fecha_diaria": None,
                "ultimo_valor": float(s_m.dropna().iloc[-1]) if not s_m.dropna().empty else None,
                "estado": "ok",
                "nota": "Conectado en vivo vía API Series de Tiempo Datos Argentina.",
            }
        else:
            df[clave] = np.nan
            fuentes_detalle[clave] = {
                "nombre_completo": nombre_largo,
                "organismo": org,
                "id": sid,
                "unidad": unidad,
                "primera_obs": None,
                "ultima_obs": None,
                "n_obs": 0,
                "ultima_fecha_diaria": None,
                "ultimo_valor": None,
                "estado": "pendiente",
                "nota": f"Serie {sid} sin datos en Datos Argentina.",
            }

    # 3. Cotizaciones financieras CCL y MEP (ArgentinaDatos) -> Brechas Cambiarias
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
        "nota": "Calculado sobre promedios mensuales contra TC Mayorista BCRA.",
    }

    # 4. Cálculos de Inflación (% m/m y % i.a.)
    for pref, col_idx in [("ipc", "ipc_general"), ("ipc_nucleo", "ipc_nucleo"), ("ipc_regulados", "ipc_regulados")]:
        s_i = _get_serie_num(df, col_idx)
        df[f"{pref}_mensual"] = s_i.pct_change(1) * 100.0
        df[f"{pref}_interanual"] = s_i.pct_change(12) * 100.0

    # 5. CSVs opcionales locales (REM, Licitaciones Finanzas)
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

    # 6. Conciliación de Base Monetaria y Estado Contable de Reservas Netas
    df = conciliar_base_monetaria(df, alertas)
    df = calcular_estado_contable_reservas(df, alertas)

    # 7. Agregados reales, velocidad de circulación y tasas reales (% TEA, base 30/365)
    ipc_idx = _get_serie_num(df, "ipc_general")
    m2 = _get_serie_num(df, "m2_privado")
    sal = _get_serie_num(df, "salario_total")
    emae = _get_serie_num(df, "emae")
    pib_q = _get_serie_num(df, "pib_nominal_trimestral")

    df["m2_priv_real"] = np.where(m2.notna() & ipc_idx.notna(), (m2 / ipc_idx) * 100.0, np.nan)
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

    # Tasas reales (% TEA)
    pi_m = _get_serie_num(df, "ipc_mensual") / 100.0
    for tasa_key, out_prefix in [("tasa_badlar_prom", "badlar"), ("tasa_tamar_prom", "tamar")]:
        tna = _get_serie_num(df, tasa_key) / 100.0
        i_30d = tna * (30.0 / 365.0)
        r_mensual_tea = (((1.0 + i_30d) / (1.0 + pi_m)) ** (365.0 / 30.0) - 1.0) * 100.0
        df[f"{out_prefix}_real_ma3_tea"] = r_mensual_tea.rolling(3, min_periods=3).mean()

        tea_nom = ((1.0 + i_30d) ** (365.0 / 30.0)) - 1.0
        pi_ia = _get_serie_num(df, "ipc_interanual") / 100.0
        df[f"{out_prefix}_real_interanual"] = (((1.0 + tea_nom) / (1.0 + pi_ia)) - 1.0) * 100.0

        rem_12m = _get_serie_num(df, "rem_inflacion_12m_prom") / 100.0
        df[f"{out_prefix}_real_exante_12m"] = (((1.0 + tea_nom) / (1.0 + rem_12m)) - 1.0) * 100.0

    # Resultado fiscal acumulado 12m y % PIB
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

    # Ratio Préstamos / Depósitos Privados (%)
    dep_p = _get_serie_num(df, "depositos_privados_pesos")
    prest_p = _get_serie_num(df, "prestamos_privado_pesos")
    df["prestamos_sobre_depositos_privados"] = np.where(
        dep_p.notna() & prest_p.notna() & (dep_p > 0),
        (prest_p / dep_p) * 100.0,
        np.nan,
    )

    df["itcrm_prom"] = _get_serie_num(df, "itcrm")
    df["itcrm_metodo"] = np.where(df["itcrm_prom"].notna(), "BCRA / Datos Gob (Base 17-dic-2015=100)", None)

    # Marcar corte diario observado en el mes corriente
    mes_actual = pd.Timestamp.now().to_period("M").to_timestamp()
    fecha_diaria_max = max(ultimas_fechas_diarias.values()) if ultimas_fechas_diarias else None
    df["corte_diario_obs"] = np.where(df.index == mes_actual, fecha_diaria_max, None)

    # Preparar registros JSON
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

    # Exportación auxiliar para Parquet y Stata (.dta)
    try:
        df_num = df.drop(columns=["itcrm_metodo", "corte_diario_obs"], errors="ignore")
        df_num.to_parquet(OUTPUT_PARQUET)
        df_stata = df_num.copy()
        df_stata.columns = [c[:32] for c in df_stata.columns]
        df_stata.to_stata(OUTPUT_STATA, write_index=True, version=118)
    except Exception:
        pass

    print(f"[OK] Generado {OUTPUT_JSON} ({len(records)} meses, {activas}/{total_f} fuentes activas).")


if __name__ == "__main__":
    build_observatorio_dataset()
