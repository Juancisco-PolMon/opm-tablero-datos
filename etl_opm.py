import os
import sys
import json
import time
import ssl
import unicodedata
import warnings
import numpy as np
import pandas as pd
import requests
import urllib3
from urllib3.util.retry import Retry
from requests.adapters import HTTPAdapter

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

VERSION_METODOLOGIA = "OPM-2.2-AUDITABLE"
SERIES_CRITICAS = ["ipc_general", "base_monetaria", "m2_privado", "tc_mayorista"]

REGIMENES_MONETARIOS = [
    {
        "inicio": "2018-01",
        "fin": "2018-09",
        "titulo": "Metas de Inflación Reformuladas y Crisis Cambiaria",
        "instrumento_principal": "LEBAC y Pases Pasivos",
        "tasa_referencia": "Tasa de Política Monetaria (corredor de pases / LELIQ a 7 días)",
        "encajes": "Subas escalonadas de encajes remunerados en LELIQ/BONTE 2020 (Com. A 6526 / A 6550)",
        "regimen_cambiario": "Flotación con intervenciones discrecionales del BCRA en el MULC",
        "mecanismo_esterilizacion": "Colocación de LEBAC (incluso a no bancos) y migración progresiva hacia LELIQ exclusivas para entidades financieras",
        "fuente_oficial": "BCRA — Informe Monetario Mensual y Comunicaciones A 6526 / A 6550",
    },
    {
        "inicio": "2018-10",
        "fin": "2019-08",
        "titulo": "Agregados Monetarios (Crecimiento Cero de Base Monetaria) y Zonas de No Intervención",
        "instrumento_principal": "LELIQ a 7 días mediante subastas diarias de liquidez",
        "tasa_referencia": "Tasa promedio ponderada de adjudicación de LELIQ (endógena)",
        "encajes": "Integración de encajes con LELIQ y aumento de exigencias sobre depósitos a la vista y plazo",
        "regimen_cambiario": "Bandas cambiarias móviles (ZNI) con compras/ventas acotadas y subastas diarias de USD 60M del Tesoro desde abril 2019",
        "mecanismo_esterilizacion": "Absorción vía LELIQ y desarme completo del stock de LEBAC en manos de no bancos (diciembre 2018)",
        "fuente_oficial": "BCRA — Programa Monetario Octubre 2018 / Comunicaciones A 6576 y A 6666",
    },
    {
        "inicio": "2019-09",
        "fin": "2023-12",
        "titulo": "Control de Cambios (CEPO), Piso de Tasas Pasivas y Financiamiento Monetario al Tesoro",
        "instrumento_principal": "LELIQ a 28 días, NOTALIQ y Pases Pasivos a 1 día",
        "tasa_referencia": "Tasa de Política Monetaria fija por Directorio + tasa mínima regulada para plazos fijos (Com. A 7018)",
        "encajes": "Franquicias y deducciones de efectivo mínimo vinculadas a líneas de crédito productivas y MiPyME",
        "regimen_cambiario": "Control cambiario estricto (DNU 609/2019 y Com. A 6770) con crawling peg administrado y brecha cambiaria elevada",
        "mecanismo_esterilizacion": "Esterilización parcial mediante LELIQ y Pases Pasivos frente a emisión por Adelantos Transitorios, Utilidades y compra de títulos del Tesoro",
        "fuente_oficial": "BCRA — Com. A 6770, Com. A 7018 e Informes Monetarios Mensuales 2019–2023",
    },
    {
        "inicio": "2023-12",
        "fin": "2024-07",
        "titulo": "Saneamiento de Hoja de Balance, Desarme de LELIQ y Transición hacia Pases Pasivos",
        "instrumento_principal": "Pases Pasivos a 1 día (fin de licitaciones de LELIQ) y BOPREAL para deuda comercial",
        "tasa_referencia": "Tasa de Pases Pasivos a 1 día (recortes sucesivos desde 133% hasta 40% TNA)",
        "encajes": "Eliminación de tasas mínimas de plazo fijo (Com. A 7978) y adecuación de integración de encajes",
        "regimen_cambiario": "Devaluación inicial a $800/USD seguida de crawling peg fijo al 2% mensual",
        "mecanismo_esterilizacion": "Cese de adelantos transitorios, absorción vía superávit fiscal, licitaciones del Tesoro y BOPREAL",
        "fuente_oficial": "BCRA — Objetivos y Planes 2024, Com. A 7922 y Com. A 7978",
    },
    {
        "inicio": "2024-07",
        "fin": "2025-04",
        "titulo": "Emisión Cero (Base Monetaria Amplia Fija), Migración a LEFI y Esterilización Cambiaria",
        "instrumento_principal": "Letras Fiscales de Liquidez (LEFI) emitidas por el Tesoro y administradas por el BCRA",
        "tasa_referencia": "Tasa de política monetaria fijada sobre LEFI + referencia de mercado TAMAR",
        "encajes": "Reordenamiento de integración en efectivo y títulos públicos del Tesoro",
        "regimen_cambiario": "Crawling peg al 2% mensual (luego 1% mensual desde febrero 2025) con esquema blend exportador 80/20",
        "mecanismo_esterilizacion": "Reemplazo de pasivos remunerados del BCRA por deuda del Tesoro (LEFI/LECAP) y esterilización de compras de divisas vía ventas en CCL",
        "fuente_oficial": "BCRA — Comunicación A 8060 / Informe Monetario Mensual Julio 2024",
    },
    {
        "inicio": "2025-04",
        "fin": "Vigente",
        "titulo": "Bandas Cambiarias Flotantes, Agregados Monetarios Endógenos y Desarme de LEFI",
        "instrumento_principal": "Operaciones de mercado abierto, pases activos/pasivos y licitaciones directas del Tesoro",
        "tasa_referencia": "Tasas endógenas de mercado (TAMAR / cauciones / curva LECAP)",
        "encajes": "Adecuación de encajes sobre depósitos en pesos y moneda extranjera",
        "regimen_cambiario": "Flotación entre bandas cambiarias divergentes ($1.000–$1.400 ajustables al 1% mensual) y levantamiento de restricciones cambiarias a personas humanas",
        "mecanismo_esterilizacion": "Ancla fiscal sin emisión neta del BCRA y remonetización endógena vía demanda de dinero",
        "fuente_oficial": "BCRA — Comunicado de Política Monetaria Abril 2025 (Fase 3 del Programa Económico)",
    },
]


# ==============================================================================
# 1. UTILIDADES DE RED, NORMALIZACIÓN Y BÚSQUEDA RESILIENTE EN APIS OFICIALES
# ==============================================================================

def normalizar_texto(texto: str) -> str:
    if not texto:
        return ""
    s = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode("ascii").lower()
    for ch in ["-", "_", "/", ".", ",", "(", ")", ":", ";", "%"]:
        s = s.replace(ch, " ")
    return " ".join(s.split())


class BCRATLSAdapter(HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        if hasattr(ctx, "set_ciphers"):
            ctx.set_ciphers("DEFAULT@SECLEVEL=1")
        kwargs["ssl_context"] = ctx
        return super().init_poolmanager(*args, **kwargs)


def get_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=0.6,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = BCRATLSAdapter(max_retries=retry)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update({"User-Agent": "OPM-ObservatorioPoliticaMonetaria/2.2"})
    return s


SESSION = get_session()


def coincide_grupos_tokens(texto_norm: str, grupos: list[list[str]]) -> bool:
    """Verifica que al menos un sinónimo de cada grupo aparezca en el texto normalizado."""
    if not grupos:
        return True
    for grupo in grupos:
        if not any(normalizar_texto(tok) in texto_norm for tok in grupo):
            return False
    return True


def es_serie_stock_en_lugar_de_flujo(s: pd.Series, descripcion: str = "") -> bool:
    """Detecta si una serie de saldo acumulado pretende usarse como flujo mensual."""
    desc_n = normalizar_texto(descripcion)
    if any(k in desc_n for k in ["saldo", "stock", "tenencia", "circulacion"]):
        if not any(k in desc_n for k in ["variacion", "flujo", "compra", "venta", "colocacion", "vencimiento", "resultado"]):
            return True
    s_clean = s.dropna()
    if len(s_clean) >= 12:
        # Un flujo puro suele alternar signos o tener cambios bruscos; un stock creciente monotonicamente >90% es sospechoso
        diffs = s_clean.diff().dropna()
        if (s_clean > 0).all() and (diffs > 0).mean() > 0.92:
            return True
    return False


def buscar_series_datos_gob(query: str, limit: int = 50) -> list[dict]:
    url = "https://apis.datos.gob.ar/series/api/search/"
    try:
        r = SESSION.get(url, params={"q": query, "limit": limit}, timeout=20)
        if r.status_code != 200:
            return []
        payload = r.json()
        return payload.get("data", []) or []
    except Exception:
        return []


def descargar_serie_datos_gob(series_id: str, start_date: str = "2018-01-01") -> pd.Series:
    if not series_id:
        return pd.Series(dtype=float)
    url = "https://apis.datos.gob.ar/series/api/series/"
    params = {
        "ids": series_id,
        "start_date": start_date,
        "limit": 5000,
        "format": "json",
    }
    try:
        r = SESSION.get(url, params=params, timeout=22)
        if r.status_code != 200:
            return pd.Series(dtype=float)
        js = r.json()
        rows = js.get("data", [])
        if not rows:
            return pd.Series(dtype=float)
        fechas = [row[0] for row in rows if len(row) >= 2 and row[1] is not None]
        vals = [row[1] for row in rows if len(row) >= 2 and row[1] is not None]
        if not fechas:
            return pd.Series(dtype=float)
        s = pd.Series(vals, index=pd.to_datetime(fechas), dtype=float).sort_index()
        s = s[~s.index.duplicated(keep="last")]
        return s
    except Exception:
        return pd.Series(dtype=float)


def resolver_datos_gob(
    nombre: str,
    ids_candidatos: list[str] | None = None,
    queries: list[str] | None = None,
    query_busqueda: str = "",
    requerir_grupos: list[list[str]] | None = None,
    requerir: list[str] | None = None,
    evitar: list[str] | None = None,
    preferir: list[str] | None = None,
    requerir_en_id: list[str] | None = None,
    dataset_source_req: str | None = None,
    start_date: str = "2018-01-01",
    min_obs: int = 6,
    validar_flujo: bool = False,
) -> tuple[pd.Series, str, str, str]:
    """
    Resuelve una serie oficial en Datos Argentina probando:
    1) IDs explícitos candidatos.
    2) Búsqueda semántica multi-consulta (limit=50) puntuando coincidencias por grupos de sinónimos.
    """
    ids_candidatos = ids_candidatos or []
    lista_queries = list(queries or [])
    if query_busqueda and query_busqueda not in lista_queries:
        lista_queries.insert(0, query_busqueda)

    grupos = list(requerir_grupos or [])
    if requerir:
        for r_tok in requerir:
            grupos.append([r_tok])
    evitar_norm = [normalizar_texto(e) for e in (evitar or [])]
    preferir_norm = [normalizar_texto(p) for p in (preferir or [])]

    # 1. Probar IDs directos
    for sid in ids_candidatos:
        s = descargar_serie_datos_gob(sid, start_date=start_date)
        if len(s.dropna()) >= min_obs:
            if validar_flujo and es_serie_stock_en_lugar_de_flujo(s, sid):
                continue
            return s, sid, f"Serie oficial Datos Argentina ({sid})", f"ID directo verificado: {sid}"

    # 2. Búsqueda progresiva con ranking
    candidatos_vistos = {}
    for q in lista_queries:
        resultados = buscar_series_datos_gob(q, limit=50)
        for item in resultados:
            field = item.get("field", {})
            dataset = item.get("dataset", {})
            sid = field.get("id", "")
            if not sid or sid in candidatos_vistos:
                continue

            desc = field.get("description", "") or ""
            titulo_ds = dataset.get("title", "") or ""
            fuente_ds = dataset.get("source", "") or ""
            freq = field.get("frequency", "") or ""
            time_end = field.get("time_index_end", "") or ""

            if requerir_en_id and not any(tok in sid for tok in requerir_en_id):
                continue
            if dataset_source_req and normalizar_texto(dataset_source_req) not in normalizar_texto(fuente_ds):
                continue

            texto_completo = normalizar_texto(f"{desc} {titulo_ds}")
            if any(ev in texto_completo for ev in evitar_norm):
                continue
            if not coincide_grupos_tokens(texto_completo, grupos):
                continue

            score = 0
            for pref in preferir_norm:
                if pref in texto_completo:
                    score += 10
            if "mensual" in normalizar_texto(freq) or "diaria" in normalizar_texto(freq):
                score += 6
            if time_end >= "2024":
                score += 12
            elif time_end >= "2022":
                score += 5

            candidatos_vistos[sid] = (score, desc, titulo_ds, time_end)

    ordenados = sorted(candidatos_vistos.items(), key=lambda kv: (kv[1][0], kv[1][3]), reverse=True)

    for sid, (score, desc, titulo_ds, time_end) in ordenados[:6]:
        s = descargar_serie_datos_gob(sid, start_date=start_date)
        if len(s.dropna()) >= min_obs:
            if validar_flujo and es_serie_stock_en_lugar_de_flujo(s, desc):
                continue
            return (
                s,
                sid,
                f"{desc} ({titulo_ds})" if titulo_ds else desc,
                f"Resuelto vía búsqueda Datos Argentina (score={score}, hasta={time_end[:10]})",
            )

    return pd.Series(dtype=float), "", "", f"Sin coincidencia válida en Datos Argentina para: {lista_queries[:2]}"


# ==============================================================================
# 2. CONFIGURACIÓN DE FUENTES OFICIALES (INDEC, MECON, BCRA)
# ==============================================================================

SERIES_INDEC_CONFIG = {
    "ipc_general": {
        "ids": ["148.3_INIVELNAL_DICI_M_26"],
        "queries": ["ipc nivel general nacional", "indice precios consumidor nivel general nacional"],
        "requerir_grupos": [["nivel general"], ["nacional"]],
        "evitar": ["variacion", "interanual", "gba", "pampeana"],
        "preferir": ["indice", "diciembre 2016"],
        "organismo": "INDEC",
        "universo": "Total Nacional — Nivel General",
        "unidad": "Índice (Dic 2016=100)",
        "moneda": "ARS",
        "frecuencia": "Mensual",
        "clasificacion": "Índice",
    },
    "ipc_nucleo": {
        "ids": ["148.3_INUCLEONAL_DICI_M_19"],
        "queries": ["ipc nucleo nacional", "indice precios consumidor nucleo nacional"],
        "requerir_grupos": [["nucleo"], ["nacional"]],
        "evitar": ["variacion", "interanual", "gba"],
        "preferir": ["indice", "nucleo"],
        "organismo": "INDEC",
        "universo": "Total Nacional — Categoría Núcleo",
        "unidad": "Índice (Dic 2016=100)",
        "moneda": "ARS",
        "frecuencia": "Mensual",
        "clasificacion": "Índice",
    },
    "ipc_regulados": {
        "ids": ["148.3_IREGULANAL_DICI_M_22"],
        "queries": ["ipc regulados nacional", "indice precios consumidor regulados nacional"],
        "requerir_grupos": [["regulados"], ["nacional"]],
        "evitar": ["variacion", "interanual", "gba"],
        "preferir": ["indice", "regulados"],
        "organismo": "INDEC",
        "universo": "Total Nacional — Categoría Regulados",
        "unidad": "Índice (Dic 2016=100)",
        "moneda": "ARS",
        "frecuencia": "Mensual",
        "clasificacion": "Índice",
    },
    "ipc_bienes": {
        "ids": ["148.3_IBIENESNAL_DICI_M_19"],
        "queries": ["ipc bienes nacional", "indice precios consumidor bienes nacional"],
        "requerir_grupos": [["bienes"], ["nacional"]],
        "evitar": ["variacion", "interanual", "gba"],
        "preferir": ["indice", "bienes"],
        "organismo": "INDEC",
        "universo": "Total Nacional — Bienes",
        "unidad": "Índice (Dic 2016=100)",
        "moneda": "ARS",
        "frecuencia": "Mensual",
        "clasificacion": "Índice",
    },
    "ipc_servicios": {
        "ids": ["148.3_ISERVICNAL_DICI_M_22"],
        "queries": ["ipc servicios nacional", "indice precios consumidor servicios nacional"],
        "requerir_grupos": [["servicios"], ["nacional"]],
        "evitar": ["variacion", "interanual", "gba"],
        "preferir": ["indice", "servicios"],
        "organismo": "INDEC",
        "universo": "Total Nacional — Servicios",
        "unidad": "Índice (Dic 2016=100)",
        "moneda": "ARS",
        "frecuencia": "Mensual",
        "clasificacion": "Índice",
    },
    "emae_se": {
        "ids": ["143.3_NO_PR_2004_A_31"],
        "queries": ["emae desestacionalizado", "estimador mensual actividad economica desestacionalizado"],
        "requerir_grupos": [["desestacionalizado"], ["emae", "actividad economica"]],
        "evitar": ["variacion", "tendencia"],
        "preferir": ["indice", "2004"],
        "organismo": "INDEC",
        "universo": "Actividad Económica Agregada (Desestacionalizado)",
        "unidad": "Índice (2004=100)",
        "moneda": "ARS constantes",
        "frecuencia": "Mensual",
        "clasificacion": "Índice",
    },
    "emae_original": {
        "ids": ["143.3_NO_PR_2004_A_21"],
        "queries": ["emae indice serie original", "estimador mensual actividad economica original"],
        "requerir_grupos": [["original"], ["emae", "actividad economica"]],
        "evitar": ["variacion", "desestacionalizado"],
        "preferir": ["indice", "2004"],
        "organismo": "INDEC",
        "universo": "Actividad Económica Agregada (Serie Original)",
        "unidad": "Índice (2004=100)",
        "moneda": "ARS constantes",
        "frecuencia": "Mensual",
        "clasificacion": "Índice",
    },
    "pib_nominal_trimestral": {
        "ids": ["9.2_PPC_2004_T_21", "9.1_PPC_2004_T_20"],
        "queries": ["producto interno bruto precios corrientes millones", "pib precios corrientes millones"],
        "requerir_grupos": [["precios corrientes"], ["producto interno bruto", "pib"]],
        "evitar": ["variacion", "dolares", "per capita", "constantes"],
        "preferir": ["millones", "producto interno bruto"],
        "organismo": "INDEC",
        "universo": "Cuentas Nacionales — PIB a precios corrientes (trimestral)",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "frecuencia": "Trimestral",
        "clasificacion": "Flujo trimestral",
    },
}

SERIES_FISCAL_MECON_CONFIG = {
    "resultado_primario_spn": {
        "ids": ["378.9_RESULTADO_0_0_18", "378.2_RESULTADO_0_0_18"],
        "queries": [
            "resultado primario sector publico nacional",
            "resultado primario base caja millones",
            "resultado primario ingresos gastos",
        ],
        "requerir_grupos": [["resultado", "superavit", "deficit"], ["primario"]],
        "evitar": ["acumulado", "pib", "pbi", "porcentaje", "dolares"],
        "preferir": ["sector publico nacional", "millones", "mensual"],
        "organismo": "MECON · Secretaría de Hacienda",
        "universo": "Sector Público Nacional no Financiero (base caja)",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "frecuencia": "Mensual",
        "clasificacion": "Flujo",
        "tipo": "flujo",
    },
    "resultado_financiero_spn": {
        "ids": ["378.9_RESULTADO_0_0_20", "378.2_RESULTADO_0_0_20"],
        "queries": [
            "resultado financiero sector publico nacional",
            "resultado financiero base caja millones",
            "resultado financiero ingresos gastos",
        ],
        "requerir_grupos": [["resultado", "superavit", "deficit"], ["financiero"]],
        "evitar": ["acumulado", "pib", "pbi", "porcentaje", "dolares", "primario"],
        "preferir": ["sector publico nacional", "millones", "mensual"],
        "organismo": "MECON · Secretaría de Hacienda",
        "universo": "Sector Público Nacional no Financiero (base caja)",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "frecuencia": "Mensual",
        "clasificacion": "Flujo",
        "tipo": "flujo",
    },
    "colocaciones_deuda_pesos": {
        "ids": [],
        "queries": [
            "colocaciones deuda tesoro pesos",
            "colocaciones licitaciones deuda publica pesos",
            "financiamiento deuda publica pesos millones",
        ],
        "requerir_grupos": [["colocacion", "colocaciones", "licitacion"], ["deuda", "tesoro", "letras", "bonos"]],
        "evitar": ["dolares", "extranjera", "pib"],
        "preferir": ["pesos", "millones", "efectivo"],
        "organismo": "MECON · Secretaría de Finanzas",
        "universo": "Licitaciones del Tesoro Nacional en moneda local",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "frecuencia": "Mensual",
        "clasificacion": "Flujo",
        "tipo": "flujo",
    },
    "vencimientos_deuda_pesos": {
        "ids": [],
        "queries": [
            "vencimientos deuda publica pesos",
            "amortizaciones deuda tesoro pesos",
            "servicios deuda publica moneda nacional",
        ],
        "requerir_grupos": [["vencimiento", "vencimientos", "amortizacion", "amortizaciones"], ["deuda", "tesoro"]],
        "evitar": ["dolares", "extranjera", "pib"],
        "preferir": ["pesos", "millones"],
        "organismo": "MECON · Secretaría de Finanzas",
        "universo": "Servicios de deuda del Tesoro Nacional en pesos",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "frecuencia": "Mensual",
        "clasificacion": "Flujo",
        "tipo": "flujo",
    },
    "deuda_pesos_tasa_fija": {
        "ids": [],
        "queries": ["deuda publica tasa fija pesos", "deuda bruta tasa fija"],
        "requerir_grupos": [["tasa fija"], ["deuda"]],
        "evitar": ["dolares", "extranjera"],
        "preferir": ["pesos", "millones"],
        "organismo": "MECON · Secretaría de Finanzas",
        "universo": "Deuda Pública Nacional en pesos a tasa fija",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "frecuencia": "Mensual",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "deuda_pesos_cer": {
        "ids": [],
        "queries": ["deuda publica cer pesos", "deuda bruta ajustable cer"],
        "requerir_grupos": [["cer"], ["deuda"]],
        "evitar": ["dolares", "extranjera", "coeficiente"],
        "preferir": ["pesos", "millones"],
        "organismo": "MECON · Secretaría de Finanzas",
        "universo": "Deuda Pública Nacional en pesos ajustable por CER",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "frecuencia": "Mensual",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "deuda_pesos_dollar_linked": {
        "ids": [],
        "queries": ["deuda publica dollar linked", "deuda moneda extranjera pagadera en pesos"],
        "requerir_grupos": [["linked", "pagadera en pesos", "dual"], ["deuda"]],
        "evitar": ["externa", "organismos"],
        "preferir": ["pesos", "millones"],
        "organismo": "MECON · Secretaría de Finanzas",
        "universo": "Deuda Pública Nacional vinculada al dólar (Dollar Linked / Dual)",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "frecuencia": "Mensual",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "deuda_tenedores_privados": {
        "ids": [],
        "queries": ["deuda publica tenedores sector privado", "tenencia deuda publica privado"],
        "requerir_grupos": [["privado"], ["deuda", "tenencia", "tenedores"]],
        "evitar": ["externa", "per capita"],
        "preferir": ["privado", "deuda"],
        "organismo": "MECON · Secretaría de Finanzas",
        "universo": "Tenencias de deuda pública del Sector Privado",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "frecuencia": "Mensual",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "vencimientos_deuda_dolares": {
        "ids": [],
        "queries": [
            "vencimientos deuda moneda extranjera",
            "amortizaciones deuda dolares",
            "servicios deuda moneda extranjera",
        ],
        "requerir_grupos": [["vencimiento", "vencimientos", "amortizacion", "servicios"], ["extranjera", "dolares", "usd"]],
        "evitar": ["pesos", "pib"],
        "preferir": ["dolares", "millones"],
        "organismo": "MECON · Secretaría de Finanzas",
        "universo": "Servicios de deuda pública en moneda extranjera",
        "unidad": "Millones de USD",
        "moneda": "USD",
        "frecuencia": "Mensual",
        "clasificacion": "Flujo",
        "tipo": "flujo",
    },
}

SERIES_BCRA_CONFIG = {
    "base_monetaria": {
        "bcra_kw": [["base", "monetaria"]],
        "bcra_evitar": ["variacion", "factor", "amplia"],
        "gob_ids": ["172.3_B_MONETARI_0_0_15", "89.2_TS_INTEL_0_0_19"],
        "gob_queries": ["base monetaria saldo", "base monetaria millones pesos"],
        "gob_requerir_grupos": [["base monetaria"]],
        "gob_evitar": ["variacion", "factor", "externo", "sector publico"],
        "universo": "BCRA — Pasivos Monetarios",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "circulante_publico": {
        "bcra_kw": [["circulante", "publico"], ["billetes", "monedas", "publico"]],
        "bcra_evitar": ["variacion", "entidades"],
        "gob_ids": ["172.3_C_PUBLICO_0_0_18"],
        "gob_queries": ["billetes monedas poder publico", "circulante poder publico"],
        "gob_requerir_grupos": [["publico"], ["circulante", "billetes"]],
        "gob_evitar": ["entidades", "variacion"],
        "universo": "BCRA — Circulante en poder del público",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "m2_privado": {
        "bcra_kw": [["m2", "privado"]],
        "bcra_evitar": ["variacion", "interanual"],
        "gob_ids": ["172.3_M2_PRIVADO_0_0_11"],
        "gob_queries": ["m2 privado millones pesos", "medios pago sector privado m2"],
        "gob_requerir_grupos": [["m2"], ["privado"]],
        "gob_evitar": ["variacion", "interanual"],
        "universo": "Sector Privado no Financiero — M2 en pesos",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "depositos_privados_pesos_total": {
        "bcra_kw": [["depositos", "privado", "pesos"], ["depositos", "efectivo", "privado"]],
        "bcra_evitar": ["dolar", "extranjera", "plazo", "vista", "variacion"],
        "gob_ids": ["172.3_D_S_PRIVAD_0_0_24", "89.2_TS_INTEL_0_0_25"],
        "gob_queries": [
            "depositos sector privado pesos",
            "depositos efectivos sector privado pesos",
            "total depositos sector privado pesos",
        ],
        "gob_requerir_grupos": [["depositos"], ["privado"], ["pesos", "efectivo"]],
        "gob_evitar": ["extranjera", "dolares", "plazo", "vista", "caja ahorro", "cuenta corriente", "variacion"],
        "universo": "Sector Privado no Financiero — Total depósitos en pesos",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "depositos_vista_privados_pesos": {
        "bcra_kw": [["depositos", "vista", "privado"]],
        "bcra_evitar": ["dolar", "extranjera", "variacion"],
        "gob_ids": [],
        "gob_queries": [
            "depositos vista sector privado pesos",
            "depositos cuenta corriente caja ahorro sector privado",
        ],
        "gob_requerir_grupos": [["depositos"], ["vista"], ["privado"]],
        "gob_evitar": ["extranjera", "dolares", "variacion"],
        "universo": "Sector Privado no Financiero — Depósitos a la vista en pesos",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "depositos_plazo_privados_pesos": {
        "bcra_kw": [["plazo", "fijo", "privado"], ["depositos", "plazo", "privado"]],
        "bcra_evitar": ["dolar", "extranjera", "tasa", "variacion"],
        "gob_ids": ["172.3_D_P_FIJO_S_0_0_28"],
        "gob_queries": [
            "depositos plazo fijo sector privado pesos",
            "plazo fijo sector privado millones pesos",
        ],
        "gob_requerir_grupos": [["plazo", "plazo fijo"], ["privado"], ["depositos", "pesos"]],
        "gob_evitar": ["extranjera", "dolares", "tasa", "badlar", "tamar", "variacion"],
        "universo": "Sector Privado no Financiero — Depósitos a plazo fijo en pesos",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "depositos_sector_publico_pesos": {
        "bcra_kw": [["depositos", "publico", "pesos"]],
        "bcra_evitar": ["dolar", "extranjera", "bcra", "variacion"],
        "gob_ids": [],
        "gob_queries": ["depositos sector publico pesos", "depositos efectivos sector publico"],
        "gob_requerir_grupos": [["depositos"], ["publico"], ["pesos", "efectivo"]],
        "gob_evitar": ["extranjera", "dolares", "variacion"],
        "universo": "Sector Público — Depósitos en pesos en entidades financieras",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "prestamos_privado_pesos": {
        "bcra_kw": [["prestamos", "privado", "pesos"], ["prestamos", "efectivo", "privado"]],
        "bcra_evitar": ["dolar", "extranjera", "variacion", "tasa"],
        "gob_ids": ["172.3_P_S_PRIVAD_0_0_24", "89.2_TS_INTEL_0_0_27"],
        "gob_queries": [
            "prestamos sector privado pesos",
            "prestamos efectivos sector privado pesos",
            "total prestamos sector privado pesos",
        ],
        "gob_requerir_grupos": [["prestamos"], ["privado"], ["pesos", "efectivo"]],
        "gob_evitar": ["extranjera", "dolares", "variacion", "tasa"],
        "universo": "Sector Privado no Financiero — Préstamos en pesos",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "depositos_gob_nac_bcra": {
        "bcra_kw": [["depositos", "gobierno", "nacional"]],
        "bcra_evitar": ["dolar", "extranjera", "variacion"],
        "gob_ids": [],
        "gob_queries": ["depositos gobierno nacional bcra", "depositos gobierno nacional otros"],
        "gob_requerir_grupos": [["depositos"], ["gobierno nacional"]],
        "gob_evitar": ["extranjera", "dolares", "variacion"],
        "universo": "BCRA — Depósitos del Gobierno Nacional y otros en pesos",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "stock_reg_monetaria": {
        "bcra_kw": [["pases", "pasivos"], ["lefi"], ["leliq"]],
        "bcra_evitar": ["tasa", "variacion"],
        "gob_ids": [],
        "gob_queries": ["pases pasivos bcra saldo", "leliq saldos millones", "regulacion monetaria saldo"],
        "gob_requerir_grupos": [["pases", "leliq", "lefi", "regulacion monetaria"]],
        "gob_evitar": ["tasa", "variacion", "factor"],
        "universo": "BCRA — Stock de instrumentos de regulación monetaria (LEFI / Pases / LELIQ)",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "factor_bm_externo": {
        "bcra_kw": [["base", "monetaria", "externo"], ["compra", "divisas", "base"]],
        "bcra_evitar": ["reservas", "stock"],
        "gob_ids": [],
        "gob_queries": [
            "variacion base monetaria sector externo",
            "factores explicacion base monetaria sector externo",
            "compra divisas sector privado base monetaria",
        ],
        "gob_requerir_grupos": [["base monetaria"], ["externo", "divisas"]],
        "gob_evitar": ["reservas internacionales"],
        "universo": "BCRA — Factor de explicación BM: Sector Externo",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "clasificacion": "Flujo",
        "tipo": "flujo",
        "validar_flujo": True,
    },
    "factor_bm_adelantos_tesoro": {
        "bcra_kw": [["adelantos", "transitorios"], ["base", "monetaria", "publico"]],
        "bcra_evitar": ["tasa", "cuenta corriente"],
        "gob_ids": [],
        "gob_queries": [
            "variacion base monetaria sector publico",
            "factores explicacion base monetaria adelantos transitorios",
            "adelantos transitorios tesoro nacional",
        ],
        "gob_requerir_grupos": [["adelantos transitorios", "sector publico"], ["base monetaria", "tesoro"]],
        "gob_evitar": ["tasa", "cuenta corriente"],
        "universo": "BCRA — Factor de explicación BM: Sector Público / Adelantos Transitorios",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "clasificacion": "Flujo",
        "tipo": "flujo",
        "validar_flujo": True,
    },
    "factor_bm_utilidades_tesoro": {
        "bcra_kw": [["transferencia", "utilidades"]],
        "bcra_evitar": [],
        "gob_ids": [],
        "gob_queries": ["transferencia utilidades tesoro bcra", "utilidades bcra sector publico"],
        "gob_requerir_grupos": [["utilidades"], ["tesoro", "bcra", "base monetaria"]],
        "gob_evitar": [],
        "universo": "BCRA — Factor de explicación BM: Transferencias de Utilidades",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "clasificacion": "Flujo",
        "tipo": "flujo",
        "validar_flujo": True,
    },
    "factor_bm_bcra": {
        "bcra_kw": [["base", "monetaria", "pases"], ["operaciones", "sistema", "financiero"]],
        "bcra_evitar": ["saldo", "stock"],
        "gob_ids": [],
        "gob_queries": [
            "variacion base monetaria pases",
            "variacion base monetaria leliq",
            "factores explicacion base monetaria operaciones",
            "otras operaciones sistema financiero base monetaria",
        ],
        "gob_requerir_grupos": [["base monetaria"], ["pases", "leliq", "sistema financiero", "otras"]],
        "gob_evitar": ["saldo", "stock"],
        "universo": "BCRA — Factor de explicación BM: Operaciones con el Sistema Financiero",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "clasificacion": "Flujo",
        "tipo": "flujo",
        "validar_flujo": True,
    },
    "reservas_brutas": {
        "bcra_kw": [["reservas", "internacionales"]],
        "bcra_evitar": ["variacion", "netas"],
        "gob_ids": ["172.3_R_INTERNAC_0_0_21", "89.2_TS_INTEL_0_0_18"],
        "gob_queries": ["reservas internacionales bcra", "reservas internacionales saldo millones dolares"],
        "gob_requerir_grupos": [["reservas internacionales"]],
        "gob_evitar": ["variacion", "netas"],
        "universo": "BCRA — Reservas Internacionales Brutas",
        "unidad": "Millones de USD",
        "moneda": "USD",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "encajes_usd_bcra": {
        "bcra_kw": [["encajes", "extranjera"], ["cuentas", "corrientes", "extranjera"]],
        "bcra_evitar": ["pesos", "variacion"],
        "gob_ids": [],
        "gob_queries": [
            "cuentas corrientes moneda extranjera bcra",
            "efectivo minimo moneda extranjera bcra",
            "depositos entidades financieras moneda extranjera bcra",
        ],
        "gob_requerir_grupos": [["extranjera", "dolares"], ["cuenta corriente", "cuentas corrientes", "efectivo minimo", "encaje"]],
        "gob_evitar": ["pesos", "variacion"],
        "universo": "BCRA — Encajes / Cuentas corrientes en moneda extranjera en BCRA",
        "unidad": "Millones de USD",
        "moneda": "USD",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "swaps_pasivos_externos_usd": {
        "bcra_kw": [["swaps"], ["pasivos", "externos"]],
        "bcra_evitar": ["variacion"],
        "gob_ids": [],
        "gob_queries": ["otros pasivos externos bcra", "swaps monedas bcra", "obligaciones organismos internacionales bcra"],
        "gob_requerir_grupos": [["pasivos externos", "swap", "swaps", "organismos internacionales"]],
        "gob_evitar": ["variacion"],
        "universo": "BCRA — Swaps de monedas y pasivos externos de corto plazo",
        "unidad": "Millones de USD",
        "moneda": "USD",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "compras_divisas_bcra": {
        "bcra_kw": [["compra", "divisas"], ["intervencion", "cambiaria"]],
        "bcra_evitar": ["pesos"],
        "gob_ids": [],
        "gob_queries": [
            "compra neta divisas bcra",
            "compras divisas sector privado mulc",
            "resultado mercado cambios bcra",
        ],
        "gob_requerir_grupos": [["divisas", "mercado cambios"], ["compra", "compras", "intervencion", "resultado"]],
        "gob_evitar": ["pesos"],
        "universo": "BCRA — Compras netas de divisas en el MULC",
        "unidad": "Millones de USD",
        "moneda": "USD",
        "clasificacion": "Flujo",
        "tipo": "flujo",
        "validar_flujo": True,
    },
    "depositos_privados_usd": {
        "bcra_kw": [["depositos", "privado", "dolares"], ["depositos", "privado", "extranjera"]],
        "bcra_evitar": ["pesos", "variacion"],
        "gob_ids": ["172.3_D_S_PRIVAD_0_0_32"],
        "gob_queries": [
            "depositos sector privado moneda extranjera",
            "depositos sector privado dolares millones",
        ],
        "gob_requerir_grupos": [["depositos"], ["privado"], ["extranjera", "dolares"]],
        "gob_evitar": ["pesos", "variacion"],
        "universo": "Sector Privado no Financiero — Depósitos en moneda extranjera",
        "unidad": "Millones de USD",
        "moneda": "USD",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "tc_mayorista": {
        "bcra_kw": [["tipo", "cambio", "mayorista"], ["3500"]],
        "bcra_evitar": ["real", "multilateral"],
        "gob_ids": ["168.1_T_CAMBIOR_D_0_0_26"],
        "gob_queries": ["tipo cambio mayorista 3500", "tipo cambio referencia comunicacion 3500"],
        "gob_requerir_grupos": [["tipo cambio"], ["3500", "mayorista", "referencia"]],
        "gob_evitar": ["real", "multilateral"],
        "universo": "BCRA — Tipo de Cambio Mayorista de Referencia (Com. A 3500)",
        "unidad": "$ por USD",
        "moneda": "ARS/USD",
        "clasificacion": "Precio",
        "tipo": "stock",
    },
    "itcrm": {
        "bcra_kw": [["itcrm"], ["tipo", "cambio", "real", "multilateral"]],
        "bcra_evitar": ["bilateral"],
        "gob_ids": ["116.3_ITCRM_0_0_7"],
        "gob_queries": ["indice tipo cambio real multilateral", "itcrm bcra"],
        "gob_requerir_grupos": [["multilateral", "itcrm"]],
        "gob_evitar": ["bilateral"],
        "universo": "BCRA — Índice de Tipo de Cambio Real Multilateral",
        "unidad": "Índice (17-dic-2015=100)",
        "moneda": "Índice real",
        "clasificacion": "Índice",
        "tipo": "stock",
    },
    "tasa_adelantos": {
        "bcra_kw": [["adelantos", "cuenta", "corriente"]],
        "bcra_evitar": ["transitorios"],
        "gob_ids": ["89.2_TS_INTEL_0_0_32"],
        "gob_queries": ["tasa interes adelantos cuenta corriente", "adelantos cuenta corriente empresas tasa"],
        "gob_requerir_grupos": [["adelantos"], ["cuenta corriente"]],
        "gob_evitar": ["transitorios"],
        "universo": "Sistema Financiero — Tasa activa adelantos en cuenta corriente",
        "unidad": "% TNA",
        "moneda": "Adimensional (%)",
        "clasificacion": "Tasa",
        "tipo": "stock",
    },
    "rem_inflacion_12m": {
        "bcra_kw": [["rem", "12"], ["expectativas", "inflacion", "12"]],
        "bcra_evitar": [],
        "gob_ids": ["430.1_MEDIANA_IP_12_M_0_0_27", "168.1_REM_IPC_12M_0_0_24"],
        "gob_queries": [
            "rem inflacion proximos 12 meses mediana",
            "relevamiento expectativas mercado inflacion 12 meses",
        ],
        "gob_requerir_grupos": [["rem", "expectativas"], ["12 meses", "interanual"], ["inflacion", "ipc"]],
        "gob_evitar": [],
        "universo": "BCRA — REM Mediana Expectativa Inflación 12 meses",
        "unidad": "% i.a.",
        "moneda": "Adimensional (%)",
        "clasificacion": "Expectativa",
        "tipo": "stock",
    },
    "rem_inflacion_1m": {
        "bcra_kw": [["rem", "mensual"], ["expectativas", "inflacion", "proximo"]],
        "bcra_evitar": ["12"],
        "gob_ids": ["430.1_MEDIANA_IP_1_M_0_0_26"],
        "gob_queries": [
            "rem inflacion proximo mes mediana",
            "relevamiento expectativas mercado inflacion mensual",
        ],
        "gob_requerir_grupos": [["rem", "expectativas"], ["mensual", "proximo mes", "1 mes"], ["inflacion", "ipc"]],
        "gob_evitar": ["12 meses", "interanual"],
        "universo": "BCRA — REM Mediana Expectativa Inflación Próximo Mes",
        "unidad": "% mensual",
        "moneda": "Adimensional (%)",
        "clasificacion": "Expectativa",
        "tipo": "stock",
    },
    "titulos_publicos_bancos": {
        "bcra_kw": [["titulos", "publicos", "entidades"]],
        "bcra_evitar": ["extranjera", "dolares"],
        "gob_ids": [],
        "gob_queries": ["titulos publicos entidades financieras pesos", "tenencia titulos publicos bancos pesos"],
        "gob_requerir_grupos": [["titulos publicos"], ["entidades", "bancos"]],
        "gob_evitar": ["extranjera", "dolares"],
        "universo": "Sistema Financiero — Cartera de títulos públicos en pesos",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
    "titulos_publicos_bcra": {
        "bcra_kw": [["titulos", "publicos", "bcra"]],
        "bcra_evitar": ["extranjera", "dolares"],
        "gob_ids": [],
        "gob_queries": ["titulos publicos activo bcra pesos", "tenencia titulos publicos bcra"],
        "gob_requerir_grupos": [["titulos publicos"], ["bcra"]],
        "gob_evitar": ["extranjera", "dolares", "entidades"],
        "universo": "BCRA — Títulos públicos en activo",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "clasificacion": "Stock",
        "tipo": "stock",
    },
}


# ==============================================================================
# 3. EXTRACTORES ESPECIALIZADOS (BCRA V2.0, TAMAR, SALARIOS INDEC, FRED, FX)
# ==============================================================================

def obtener_catalogo_bcra() -> list[dict]:
    urls = [
        "https://api.bcra.gob.ar/estadisticas/v2.0/PrincipalesVariables",
        "https://api.bcra.gob.ar/estadisticas/v2.0/datosvariable",
    ]
    for url in urls:
        try:
            r = SESSION.get(url, timeout=18, verify=False)
            if r.status_code == 200:
                data = r.json().get("results", [])
                if data:
                    return data
        except Exception:
            continue
    return []


def descargar_bcra_directo(
    catalogo: list[dict],
    grupos_palabras: list[list[str]],
    evitar_palabras: list[str] | None = None,
    ids_bloqueados: list[int] | None = None,
    solo_positivos: bool = False,
    min_valor_abs: float | None = None,
    validar_como_flujo: bool = False,
    desde: str = "2018-01-01",
    hasta: str = "2026-12-31",
) -> tuple[pd.Series, str, str, str]:
    if not catalogo:
        return pd.Series(dtype=float), "", "", "Catálogo BCRA v2.0 no accesible"

    evitar_n = [normalizar_texto(e) for e in (evitar_palabras or [])]
    bloqueados = set(ids_bloqueados or [])

    for item in catalogo:
        id_var = item.get("idVariable")
        if id_var in bloqueados:
            continue
        desc = item.get("descripcion", "") or ""
        desc_n = normalizar_texto(desc)
        if any(ev in desc_n for ev in evitar_n):
            continue

        match = False
        for grupo in grupos_palabras:
            if all(normalizar_texto(w) in desc_n for w in grupo):
                match = True
                break
        if not match:
            continue

        url = f"https://api.bcra.gob.ar/estadisticas/v2.0/datosvariable/{id_var}/{desde}/{hasta}"
        try:
            r = SESSION.get(url, timeout=18, verify=False)
            if r.status_code != 200:
                continue
            res = r.json().get("results", [])
            if not res:
                continue
            fechas = [x["fecha"] for x in res if x.get("valor") is not None]
            vals = [float(x["valor"]) for x in res if x.get("valor") is not None]
            if not fechas:
                continue
            s = pd.Series(vals, index=pd.to_datetime(fechas), dtype=float).sort_index()
            s = s[~s.index.duplicated(keep="last")]
            if solo_positivos:
                s = s[s > 0]
            if min_valor_abs is not None and s.abs().median() < min_valor_abs:
                continue
            if validar_como_flujo and es_serie_stock_en_lugar_de_flujo(s, desc):
                continue
            if len(s.dropna()) >= 3:
                return s, str(id_var), desc, f"BCRA API v2.0 (idVariable={id_var})"
        except Exception:
            continue

    return pd.Series(dtype=float), "", "", "Sin coincidencia en catálogo BCRA v2.0"


def verificar_unidad_explicita(s: pd.Series, nombre: str, cfg: dict, alertas: list) -> pd.Series:
    """Verifica escala implícita (miles vs. millones) sin transformaciones silenciosas."""
    if s.empty:
        return s
    unidad = cfg.get("unidad", "")
    med = s.dropna().abs().median()
    if "Millones de $" in unidad and nombre in ("base_monetaria", "m2_privado", "depositos_privados_pesos_total", "prestamos_privado_pesos"):
        # En Argentina 2018-2026 la BM está en millones de $ (> 900.000). Si viene en miles (> 900.000.000), convertir y alertar.
        if med > 5e8:
            alertas.append(f"ADVERTENCIA escala [{nombre}]: mediana {med:,.0f} detectada en miles de $; reescalada a millones de $ (/1000).")
            return s / 1000.0
    return s


def obtener_tasa_tamar_pura(catalogo_bcra: list[dict], start_date: str, hoy: str) -> tuple[pd.Series, pd.Series, dict]:
    """Obtiene tasa pasiva TAMAR (o TM20/BADLAR privada oficial sin mezclar escalas)."""
    s_raw, sid, desc, origen = descargar_bcra_directo(
        catalogo_bcra,
        grupos_palabras=[["tamar", "privados"], ["tamar"], ["tm20", "privados"], ["badlar", "privados"]],
        evitar_palabras=["dolar", "extranjera", "tea"],
        solo_positivos=True,
        desde=start_date,
        hasta=hoy,
    )
    fuente_txt = "BCRA API v2.0"
    if s_raw.empty:
        s_raw, sid, desc, origen = resolver_datos_gob(
            nombre="tasa_plazo_fijo",
            ids_candidatos=["89.2_TS_INTEL_0_0_29", "89.2_TS_INTEL_0_0_30"],
            queries=["tasa interes tamar bancos privados", "tasa badlar bancos privados tna"],
            requerir_grupos=[["tamar", "badlar", "tm20"], ["privados"]],
            evitar=["dolares", "extranjera", "tea"],
            start_date=start_date,
        )
        fuente_txt = "Datos Argentina (BCRA)"

    if not s_raw.empty:
        s_prom = s_raw.resample("MS").mean()
        s_fin = s_raw.resample("MS").last()
        meta = {
            "id": sid,
            "nombre_completo": desc,
            "organismo": "BCRA",
            "fuente": fuente_txt,
            "universo": "Bancos privados — Depósitos a plazo fijo mayoristas (TAMAR / BADLAR)",
            "unidad": "% TNA",
            "moneda": "Adimensional (%)",
            "frecuencia": "Mensual (prom. y fin de mes)",
            "clasificacion": "Tasa",
            "estado": "ok",
            "n_obs": int(s_prom.notna().sum()),
            "primera_obs": s_prom.dropna().index.min().strftime("%Y-%m-%d"),
            "ultima_obs": s_prom.dropna().index.max().strftime("%Y-%m-%d"),
            "ultimo_valor": round(float(s_prom.dropna().iloc[-1]), 2),
            "nota": origen,
        }
        return s_prom, s_fin, meta

    return pd.Series(dtype=float), pd.Series(dtype=float), {
        "id": "",
        "nombre_completo": "Tasa pasiva TAMAR / BADLAR bancos privados",
        "organismo": "BCRA",
        "fuente": fuente_txt,
        "universo": "Bancos privados",
        "unidad": "% TNA",
        "moneda": "Adimensional (%)",
        "frecuencia": "Mensual",
        "clasificacion": "Tasa",
        "estado": "error",
        "n_obs": 0,
        "primera_obs": None,
        "ultima_obs": None,
        "ultimo_valor": None,
        "nota": origen,
    }


def obtener_salarios_privado_registrado_indec(start_date: str) -> tuple[pd.Series, dict]:
    s, sid, desc, origen = resolver_datos_gob(
        nombre="indice_salarios_priv_reg",
        ids_candidatos=["149.1_SOR_PRIV_0_0_21", "149.1_S_PRIV_REG_0_0_24"],
        queries=[
            "indice salarios sector privado registrado indec",
            "indice salarios privado registrado",
        ],
        requerir_grupos=[["salarios"], ["privado"], ["registrado"]],
        evitar=["variacion", "publico", "no registrado"],
        preferir=["indice", "registrado"],
        start_date=start_date,
    )
    if not s.empty:
        s_m = s.resample("MS").last()
        return s_m, {
            "id": sid,
            "nombre_completo": desc,
            "organismo": "INDEC",
            "fuente": "Datos Argentina (INDEC)",
            "universo": "Trabajadores registrados del sector privado",
            "unidad": "Índice (Oct 2016=100)",
            "moneda": "ARS",
            "frecuencia": "Mensual",
            "clasificacion": "Índice",
            "estado": "ok",
            "n_obs": int(s_m.notna().sum()),
            "primera_obs": s_m.dropna().index.min().strftime("%Y-%m-%d"),
            "ultima_obs": s_m.dropna().index.max().strftime("%Y-%m-%d"),
            "ultimo_valor": round(float(s_m.dropna().iloc[-1]), 2),
            "nota": origen,
        }
    return pd.Series(dtype=float), {
        "id": "",
        "nombre_completo": "Índice de salarios sector privado registrado (INDEC)",
        "organismo": "INDEC",
        "fuente": "Datos Argentina (INDEC)",
        "universo": "Trabajadores privados registrados",
        "unidad": "Índice",
        "moneda": "ARS",
        "frecuencia": "Mensual",
        "clasificacion": "Índice",
        "estado": "pendiente",
        "n_obs": 0,
        "primera_obs": None,
        "ultima_obs": None,
        "ultimo_valor": None,
        "nota": origen,
    }


def obtener_ipc_eeuu_fred(start_date: str) -> tuple[pd.Series, dict]:
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL"
    try:
        r = SESSION.get(url, timeout=18)
        if r.status_code == 200 and len(r.text) > 100:
            from io import StringIO
            df_fred = pd.read_csv(StringIO(r.text))
            col_fecha = df_fred.columns[0]
            col_val = df_fred.columns[1]
            df_fred[col_fecha] = pd.to_datetime(df_fred[col_fecha], errors="coerce")
            df_fred[col_val] = pd.to_numeric(df_fred[col_val], errors="coerce")
            df_fred = df_fred.dropna(subset=[col_fecha, col_val]).set_index(col_fecha)
            s = df_fred[col_val].resample("MS").last()
            s = s[s.index >= pd.to_datetime(start_date)]
            if not s.empty:
                return s, {
                    "id": "CPIAUCSL",
                    "nombre_completo": "Consumer Price Index for All Urban Consumers (U.S. BLS / FRED)",
                    "organismo": "U.S. BLS / FRED",
                    "fuente": "FRED St. Louis",
                    "universo": "EE.UU. — Total Urbano",
                    "unidad": "Índice (1982-84=100)",
                    "moneda": "USD",
                    "frecuencia": "Mensual",
                    "clasificacion": "Índice",
                    "estado": "ok",
                    "n_obs": int(s.notna().sum()),
                    "primera_obs": s.index.min().strftime("%Y-%m-%d"),
                    "ultima_obs": s.index.max().strftime("%Y-%m-%d"),
                    "ultimo_valor": round(float(s.iloc[-1]), 3),
                    "nota": "Descarga CSV directa FRED (CPIAUCSL)",
                }
    except Exception as exc:
        err_msg = str(exc)
    else:
        err_msg = "Respuesta vacía FRED"

    return pd.Series(dtype=float), {
        "id": "CPIAUCSL",
        "nombre_completo": "CPI U.S. All Urban Consumers (FRED)",
        "organismo": "U.S. BLS / FRED",
        "fuente": "FRED St. Louis",
        "universo": "EE.UU.",
        "unidad": "Índice",
        "moneda": "USD",
        "frecuencia": "Mensual",
        "clasificacion": "Índice",
        "estado": "pendiente",
        "n_obs": 0,
        "primera_obs": None,
        "ultima_obs": None,
        "ultimo_valor": None,
        "nota": f"No disponible ({err_msg})",
    }


def obtener_dolares_financieros(start_date: str) -> tuple[dict, dict]:
    endpoints = {
        "tc_ccl": "https://api.argentinadatos.com/v1/cotizaciones/dolares/contadoconliqui",
        "tc_mep": "https://api.argentinadatos.com/v1/cotizaciones/dolares/bolsa",
    }
    res_series = {}
    for pref, url in endpoints.items():
        try:
            r = SESSION.get(url, timeout=18)
            if r.status_code == 200:
                data = r.json()
                fechas = []
                vals = []
                for row in data:
                    f = row.get("fecha")
                    v = row.get("venta") if row.get("venta") is not None else row.get("compra")
                    if f and v is not None and float(v) > 0:
                        fechas.append(f)
                        vals.append(float(v))
                if fechas:
                    s_d = pd.Series(vals, index=pd.to_datetime(fechas), dtype=float).sort_index()
                    s_d = s_d[~s_d.index.duplicated(keep="last")]
                    s_d = s_d[s_d.index >= pd.to_datetime(start_date)]
                    res_series[f"{pref}_prom"] = s_d.resample("MS").mean()
                    res_series[f"{pref}_fin"] = s_d.resample("MS").last()
        except Exception:
            continue

    if "tc_ccl_prom" in res_series and not res_series["tc_ccl_prom"].dropna().empty:
        s_ccl = res_series["tc_ccl_prom"].dropna()
        meta = {
            "id": "CCL_MEP_ARGENTINADATOS",
            "nombre_completo": "Cotizaciones implícitas Dólar CCL y Dólar MEP (ArgentinaDatos)",
            "organismo": "Mercado implícito / ArgentinaDatos",
            "fuente": "ArgentinaDatos API v1",
            "universo": "Cotizaciones financieras diarias en pesos por USD",
            "unidad": "$ por USD",
            "moneda": "ARS/USD",
            "frecuencia": "Mensual (prom. y fin de mes)",
            "clasificacion": "Precio",
            "estado": "ok",
            "n_obs": int(s_ccl.notna().sum()),
            "primera_obs": s_ccl.index.min().strftime("%Y-%m-%d"),
            "ultima_obs": s_ccl.index.max().strftime("%Y-%m-%d"),
            "ultimo_valor": round(float(s_ccl.iloc[-1]), 2),
            "nota": "Promedio mensual de cotizaciones diarias de cierre",
        }
        return res_series, meta

    return {}, {
        "id": "CCL_MEP_ARGENTINADATOS",
        "nombre_completo": "Cotizaciones Dólar CCL y MEP",
        "organismo": "ArgentinaDatos",
        "fuente": "ArgentinaDatos API v1",
        "universo": "Cotizaciones financieras",
        "unidad": "$ por USD",
        "moneda": "ARS/USD",
        "frecuencia": "Mensual",
        "clasificacion": "Precio",
        "estado": "pendiente",
        "n_obs": 0,
        "primera_obs": None,
        "ultima_obs": None,
        "ultimo_valor": None,
        "nota": "Sin respuesta de ArgentinaDatos API",
    }


# ==============================================================================
# 4. MÓDULOS ANALÍTICOS (INFLACIÓN, RESERVAS, FISCAL, DEMANDA DINERO, TASAS, BM)
# ==============================================================================

def calcular_inflacion_y_expectativas(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula variaciones mensuales e interanuales del IPC (General, Núcleo, Regulados)
    y alinea las expectativas REM al mes contemporáneo t sin forward/backward fill
    ni mezcla con encuestas posteriores.
    """
    for col_idx, pref in [
        ("ipc_general", "ipc"),
        ("ipc_nucleo", "ipc_nucleo"),
        ("ipc_regulados", "ipc_regulados"),
    ]:
        if col_idx in df.columns:
            s = pd.to_numeric(df[col_idx], errors="coerce")
            df[f"{pref}_mensual"] = s.pct_change(1, fill_method=None) * 100.0
            df[f"{pref}_interanual"] = s.pct_change(12, fill_method=None) * 100.0
        else:
            df[f"{pref}_mensual"] = np.nan
            df[f"{pref}_interanual"] = np.nan

    # Alineación estricta por índice mensual t (nunca bfill/ffill ni shift negativo)
    for col_rem in ["rem_inflacion_1m_prom", "rem_inflacion_12m_prom"]:
        if col_rem in df.columns:
            df[col_rem] = pd.to_numeric(df[col_rem], errors="coerce").reindex(df.index)
        else:
            df[col_rem] = np.nan

    rem_1m_dec = df["rem_inflacion_1m_prom"] / 100.0
    df["rem_inflacion_1m_anualizada_tea"] = np.where(
        rem_1m_dec.notna() & ((1.0 + rem_1m_dec) > 0),
        ((1.0 + rem_1m_dec) ** (365.0 / 30.0) - 1.0) * 100.0,
        np.nan,
    )
    df["rem_inflacion_1m_anualizada_tna"] = df["rem_inflacion_1m_prom"] * (365.0 / 30.0)
    return df


def calcular_reservas_y_sector_externo(df: pd.DataFrame, fuentes_detalle: dict) -> pd.DataFrame:
    """
    Calcula Reservas Brutas menos Encajes USD y Reservas Netas (Brutas - Encajes - Swaps/Pasivos)
    estrictamente cuando los componentes están observados, sin imputación por cero.
    """
    brutas = pd.to_numeric(df.get("reservas_brutas_fin", np.nan), errors="coerce")
    encajes = pd.to_numeric(df.get("encajes_usd_bcra_fin", np.nan), errors="coerce")
    swaps = pd.to_numeric(df.get("swaps_pasivos_externos_usd_fin", np.nan), errors="coerce")

    df["reservas_netas_sin_encajes_fin"] = np.where(
        brutas.notna() & encajes.notna(),
        brutas - encajes,
        np.nan,
    )
    df["reservas_netas_fin"] = np.where(
        brutas.notna() & encajes.notna() & swaps.notna(),
        brutas - encajes - swaps,
        np.nan,
    )

    s_rn = pd.Series(df["reservas_netas_fin"], index=df.index).dropna()
    s_rne = pd.Series(df["reservas_netas_sin_encajes_fin"], index=df.index).dropna()

    if not s_rn.empty:
        fuentes_detalle["reservas_netas"] = {
            "id": "RESERVAS_NETAS_BCRA_OPM",
            "nombre_completo": "Reservas Internacionales Netas (Brutas - Encajes USD - Swaps/Pasivos)",
            "organismo": "BCRA / OPM",
            "fuente": "Derivada contable",
            "universo": "BCRA — Activos externos propios netos",
            "unidad": "Millones de USD",
            "moneda": "USD",
            "frecuencia": "Mensual (fin de mes)",
            "clasificacion": "Stock derivado",
            "estado": "ok",
            "n_obs": int(len(s_rn)),
            "primera_obs": s_rn.index.min().strftime("%Y-%m-%d"),
            "ultima_obs": s_rn.index.max().strftime("%Y-%m-%d"),
            "ultimo_valor": round(float(s_rn.iloc[-1]), 2),
            "nota": "Deducidos encajes USD y swaps/pasivos externos sin imputar ceros.",
        }
    elif not s_rne.empty:
        fuentes_detalle["reservas_netas"] = {
            "id": "RESERVAS_NETAS_SIN_ENCAJES_OPM",
            "nombre_completo": "Reservas Internacionales menos Encajes USD (cota superior netas)",
            "organismo": "BCRA / OPM",
            "fuente": "Derivada parcial",
            "universo": "BCRA — Reservas Brutas menos Encajes en moneda extranjera",
            "unidad": "Millones de USD",
            "moneda": "USD",
            "frecuencia": "Mensual (fin de mes)",
            "clasificacion": "Stock derivado",
            "estado": "advertencia",
            "n_obs": int(len(s_rne)),
            "primera_obs": s_rne.index.min().strftime("%Y-%m-%d"),
            "ultima_obs": s_rne.index.max().strftime("%Y-%m-%d"),
            "ultimo_valor": round(float(s_rne.iloc[-1]), 2),
            "nota": "Swaps/pasivos externos sin serie activa en API; se reporta Brutas - Encajes USD sin imputar cero.",
        }
    else:
        fuentes_detalle["reservas_netas"] = {
            "id": "RESERVAS_NETAS_BCRA_OPM",
            "nombre_completo": "Reservas Internacionales Netas",
            "organismo": "BCRA / OPM",
            "fuente": "Derivada contable",
            "universo": "BCRA",
            "unidad": "Millones de USD",
            "moneda": "USD",
            "frecuencia": "Mensual",
            "clasificacion": "Stock derivado",
            "estado": "pendiente",
            "n_obs": 0,
            "primera_obs": None,
            "ultima_obs": None,
            "ultimo_valor": None,
            "nota": "Faltan series de encajes USD y/o swaps para deducir de Reservas Brutas.",
        }
    return df


def calcular_demanda_dinero_ampliada(df: pd.DataFrame, fuentes_detalle: dict, alertas: list) -> pd.DataFrame:
    """
    Calcula M2 real, M3 privado y total real, velocidad de circulación (PIB Nominal/M2 trimestral
    y proxy mensual EMAE/M2) y composición de depósitos privados en pesos.
    Si falta 'depositos_vista_privados_pesos', la deriva contablemente como Total - Plazo Fijo
    cuando ambos están observados.
    """
    tot_p = pd.to_numeric(df.get("depositos_privados_pesos_total_prom", np.nan), errors="coerce")
    vis_p = pd.to_numeric(df.get("depositos_vista_privados_pesos_prom", np.nan), errors="coerce")
    plz_p = pd.to_numeric(df.get("depositos_plazo_privados_pesos_prom", np.nan), errors="coerce")

    # Derivación contable si falta la serie directa de vista pero existen total y plazo fijo
    if vis_p.notna().sum() == 0 and tot_p.notna().any() and plz_p.notna().any():
        vis_deriv = np.where(tot_p.notna() & plz_p.notna() & (tot_p >= plz_p), tot_p - plz_p, np.nan)
        s_vis_deriv = pd.Series(vis_deriv, index=df.index)
        if s_vis_deriv.notna().any():
            df["depositos_vista_privados_pesos_prom"] = s_vis_deriv
            vis_p = s_vis_deriv
            fuentes_detalle["depositos_vista_privados_pesos"] = {
                "id": "DERIVADA_VISTA_PRIV_ARS",
                "nombre_completo": "Depósitos a la Vista Sector Privado en $ (Total Privado $ - Plazo Fijo Privado $)",
                "organismo": "BCRA / OPM",
                "fuente": "Derivada contable",
                "universo": "Sector Privado no Financiero — Saldos a la vista en pesos",
                "unidad": "Millones de $",
                "moneda": "ARS",
                "frecuencia": "Mensual (promedio)",
                "clasificacion": "Stock derivado",
                "estado": "advertencia",
                "n_obs": int(s_vis_deriv.notna().sum()),
                "primera_obs": s_vis_deriv.dropna().index.min().strftime("%Y-%m-%d"),
                "ultima_obs": s_vis_deriv.dropna().index.max().strftime("%Y-%m-%d"),
                "ultimo_valor": round(float(s_vis_deriv.dropna().iloc[-1]), 2),
                "nota": "Serie directa 'vista' ausente; calculada por diferencia contable (Total Privado $ - Plazo Fijo Privado $).",
            }
            alertas.append(
                "ADVERTENCIA derivada [depositos_vista_privados_pesos]: calculada como Depósitos Privados Totales $ menos Plazo Fijo Privado $."
            )

    # Si falta total pero existen vista y plazo fijo
    if tot_p.notna().sum() == 0 and vis_p.notna().any() and plz_p.notna().any():
        tot_deriv = np.where(vis_p.notna() & plz_p.notna(), vis_p + plz_p, np.nan)
        s_tot_deriv = pd.Series(tot_deriv, index=df.index)
        if s_tot_deriv.notna().any():
            df["depositos_privados_pesos_total_prom"] = s_tot_deriv
            tot_p = s_tot_deriv
            fuentes_detalle["depositos_privados_pesos_total"] = {
                "id": "DERIVADA_TOTAL_DEP_PRIV_ARS",
                "nombre_completo": "Total Depósitos Sector Privado en $ (Vista + Plazo Fijo)",
                "organismo": "BCRA / OPM",
                "fuente": "Derivada contable",
                "universo": "Sector Privado no Financiero — Total depósitos en pesos",
                "unidad": "Millones de $",
                "moneda": "ARS",
                "frecuencia": "Mensual (promedio)",
                "clasificacion": "Stock derivado",
                "estado": "advertencia",
                "n_obs": int(s_tot_deriv.notna().sum()),
                "primera_obs": s_tot_deriv.dropna().index.min().strftime("%Y-%m-%d"),
                "ultima_obs": s_tot_deriv.dropna().index.max().strftime("%Y-%m-%d"),
                "ultimo_valor": round(float(s_tot_deriv.dropna().iloc[-1]), 2),
                "nota": "Calculada por suma contable (Depósitos a la Vista + Plazo Fijo Privado en pesos).",
            }

    # Participaciones en depósitos privados ($)
    denom_dep = np.where(
        tot_p.notna() & (tot_p > 0),
        tot_p,
        np.where(vis_p.notna() & plz_p.notna() & ((vis_p + plz_p) > 0), vis_p + plz_p, np.nan),
    )
    df["share_vista_dep_privados"] = np.where(
        vis_p.notna() & np.isfinite(denom_dep) & (denom_dep > 0),
        (vis_p / denom_dep) * 100.0,
        np.nan,
    )
    df["share_plazo_dep_privados"] = np.where(
        plz_p.notna() & np.isfinite(denom_dep) & (denom_dep > 0),
        (plz_p / denom_dep) * 100.0,
        np.nan,
    )

    # M2 y M3 reales
    ipc = pd.to_numeric(df["ipc_general"], errors="coerce")
    m2_prom = pd.to_numeric(df["m2_privado_prom"], errors="coerce")
    m2_real_raw = np.where(m2_prom.notna() & ipc.notna() & (ipc > 0), m2_prom / ipc, np.nan)
    s_m2_r = pd.Series(m2_real_raw, index=df.index)
    df["m2_priv_real"] = (s_m2_r / s_m2_r.dropna().iloc[0]) * 100.0 if not s_m2_r.dropna().empty else np.nan

    # M3 privado = M2 privado + Plazo fijo privado en pesos
    m3_priv_nom = np.where(m2_prom.notna() & plz_p.notna(), m2_prom + plz_p, np.nan)
    df["m3_privado_pesos_prom"] = m3_priv_nom
    m3_real_raw = np.where(np.isfinite(m3_priv_nom) & ipc.notna() & (ipc > 0), m3_priv_nom / ipc, np.nan)
    s_m3_r = pd.Series(m3_real_raw, index=df.index)
    df["m3_priv_real"] = (s_m3_r / s_m3_r.dropna().iloc[0]) * 100.0 if not s_m3_r.dropna().empty else np.nan

    # M3 total = M3 privado + depósitos sector público en pesos
    dep_pub = pd.to_numeric(df.get("depositos_sector_publico_pesos_prom", np.nan), errors="coerce")
    m3_tot_nom = np.where(np.isfinite(m3_priv_nom) & dep_pub.notna(), m3_priv_nom + dep_pub, np.nan)
    m3_tot_real_raw = np.where(np.isfinite(m3_tot_nom) & ipc.notna() & (ipc > 0), m3_tot_nom / ipc, np.nan)
    s_m3_tr = pd.Series(m3_tot_real_raw, index=df.index)
    df["m3_total_real"] = (s_m3_tr / s_m3_tr.dropna().iloc[0]) * 100.0 if not s_m3_tr.dropna().empty else np.nan

    # Velocidad proxy mensual (EMAE_se / M2_priv_real)
    emae = pd.to_numeric(df["emae_se"], errors="coerce")
    vel_m2_raw = np.where(emae.notna() & df["m2_priv_real"].notna() & (df["m2_priv_real"] > 0), emae / df["m2_priv_real"], np.nan)
    s_vel_m2 = pd.Series(vel_m2_raw, index=df.index)
    df["velocidad_circulacion_m2"] = (s_vel_m2 / s_vel_m2.dropna().iloc[0]) * 100.0 if not s_vel_m2.dropna().empty else np.nan

    vel_m3_raw = np.where(emae.notna() & df["m3_priv_real"].notna() & (df["m3_priv_real"] > 0), emae / df["m3_priv_real"], np.nan)
    s_vel_m3 = pd.Series(vel_m3_raw, index=df.index)
    df["velocidad_circulacion_m3"] = (s_vel_m3 / s_vel_m3.dropna().iloc[0]) * 100.0 if not s_vel_m3.dropna().empty else np.nan

    # Velocidad genuina trimestral (PIB Nominal anualizado / M2 promedio del trimestre)
    if "pib_nominal_trimestral" in df.columns and df["pib_nominal_trimestral"].notna().any():
        pib_q = pd.to_numeric(df["pib_nominal_trimestral"], errors="coerce").dropna()
        m2_q = m2_prom.resample("QS").mean().reindex(pib_q.index)
        m3_q = pd.Series(m3_priv_nom, index=df.index).resample("QS").mean().reindex(pib_q.index)
        df["velocidad_pib_m2"] = ((pib_q * 4.0) / m2_q).reindex(df.index)
        df["velocidad_pib_m3"] = ((pib_q * 4.0) / m3_q).reindex(df.index)
    else:
        df["velocidad_pib_m2"] = np.nan
        df["velocidad_pib_m3"] = np.nan

    return df


def calcular_canal_fiscal_ampliado(df: pd.DataFrame, fuentes_detalle: dict) -> pd.DataFrame:
    """
    Calcula:
    1. Resultado primario y financiero acumulado 12 meses (elimina estacionalidad).
    2. Resultado primario y financiero 12m como % del PIB (cierre trimestral 4Q y trayectoria mensualizada).
    3. Financiamiento neto y tasa de refinanciamiento (Rollover = Colocaciones / Vencimientos * 100).
    4. Composición porcentual de deuda (Tasa Fija, CER, Dollar Linked) y absorción por sector.
    """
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
                        df[col_m] = df[col_m].combine_first(s_man) if col_m in df.columns else s_man
        except Exception as exc:
            print(f"[ADVERTENCIA] No se pudo leer {ruta_csv_fin}: {exc}")

    # 1. Acumulado móvil 12 meses
    for col_f, col_12m in [
        ("resultado_primario_spn_mes", "resultado_primario_spn_12m"),
        ("resultado_financiero_spn_mes", "resultado_financiero_spn_12m"),
    ]:
        s_f = pd.to_numeric(df.get(col_f, np.nan), errors="coerce")
        df[col_12m] = s_f.rolling(window=12, min_periods=12).sum()

    # 2. % del PIB
    df["pib_nominal_12m_trim"] = np.nan
    df["resultado_primario_pib_trim_pct"] = np.nan
    df["resultado_financiero_pib_trim_pct"] = np.nan
    df["resultado_primario_pib_mensual_pct"] = np.nan
    df["resultado_financiero_pib_mensual_pct"] = np.nan

    if "pib_nominal_trimestral" in df.columns and df["pib_nominal_trimestral"].notna().any():
        pib_q = pd.to_numeric(df["pib_nominal_trimestral"], errors="coerce").dropna()
        pib_4q = pib_q.rolling(window=4, min_periods=4).sum()
        df["pib_nominal_12m_trim"] = pib_4q.reindex(df.index)
        df["resultado_primario_pib_trim_pct"] = (df["resultado_primario_spn_12m"] / df["pib_nominal_12m_trim"]) * 100.0
        df["resultado_financiero_pib_trim_pct"] = (df["resultado_financiero_spn_12m"] / df["pib_nominal_12m_trim"]) * 100.0

        emae_col = "emae_original" if "emae_original" in df.columns and df["emae_original"].notna().any() else "emae_se"
        if emae_col in df.columns and "ipc_general" in df.columns:
            idx_nom = pd.to_numeric(df[emae_col], errors="coerce") * pd.to_numeric(df["ipc_general"], errors="coerce")
            if idx_nom.notna().any():
                trimestre_id = df.index.to_period("Q")
                suma_idx_q = idx_nom.groupby(trimestre_id).transform("sum")
                conteo_idx_q = idx_nom.groupby(trimestre_id).transform("count")
                pib_q_por_mes = pib_q.reindex(df.index).groupby(trimestre_id).transform("first")

                pib_mensual_est = np.where(
                    (conteo_idx_q == 3) & (suma_idx_q > 0) & pib_q_por_mes.notna(),
                    pib_q_por_mes * (idx_nom / suma_idx_q),
                    np.nan,
                )
                pib_mensual_12m = pd.Series(pib_mensual_est, index=df.index).rolling(12, min_periods=12).sum()
                df["resultado_primario_pib_mensual_pct"] = (df["resultado_primario_spn_12m"] / pib_mensual_12m) * 100.0
                df["resultado_financiero_pib_mensual_pct"] = (df["resultado_financiero_spn_12m"] / pib_mensual_12m) * 100.0

    # 3. Financiamiento neto y rollover
    coloc = pd.to_numeric(df.get("colocaciones_deuda_pesos_mes", np.nan), errors="coerce")
    venc = pd.to_numeric(df.get("vencimientos_deuda_pesos_mes", np.nan), errors="coerce")

    df["financiamiento_neto_tesoro_mes"] = np.where(coloc.notna() & venc.notna(), coloc - venc, np.nan)
    df["rollover_deuda_pesos_pct"] = np.where(coloc.notna() & venc.notna() & (venc > 0), (coloc / venc) * 100.0, np.nan)

    s_fn = pd.Series(df["financiamiento_neto_tesoro_mes"], index=df.index).dropna()
    fuentes_detalle["financiamiento_neto_tesoro"] = {
        "id": "FIN_NETO_TESORO_ARS",
        "nombre_completo": "Financiamiento Neto Deuda Tesoro en Pesos (Colocaciones - Vencimientos)",
        "organismo": "MECON / OPM",
        "fuente": "Derivada contable",
        "universo": "Deuda Tesoro en pesos",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "frecuencia": "Mensual",
        "clasificacion": "Flujo neto",
        "estado": "ok" if not s_fn.empty else "pendiente",
        "n_obs": int(len(s_fn)),
        "primera_obs": s_fn.index.min().strftime("%Y-%m-%d") if not s_fn.empty else None,
        "ultima_obs": s_fn.index.max().strftime("%Y-%m-%d") if not s_fn.empty else None,
        "ultimo_valor": round(float(s_fn.iloc[-1]), 2) if not s_fn.empty else None,
        "nota": "Calculado únicamente en meses con colocaciones y vencimientos observados.",
    }

    # 4. Composición por instrumento
    for col_inst in [
        "coloc_tasa_fija_mes", "coloc_cer_mes", "coloc_dollar_linked_mes",
        "deuda_pesos_tasa_fija", "deuda_pesos_cer", "deuda_pesos_dollar_linked",
    ]:
        if col_inst not in df.columns:
            df[col_inst] = np.nan
        df[col_inst] = pd.to_numeric(df[col_inst], errors="coerce")

    tiene_coloc_inst = df["coloc_tasa_fija_mes"].notna() & df["coloc_cer_mes"].notna() & df["coloc_dollar_linked_mes"].notna()
    tiene_stock_inst = df["deuda_pesos_tasa_fija"].notna() & df["deuda_pesos_cer"].notna() & df["deuda_pesos_dollar_linked"].notna()

    tf_base = np.where(tiene_coloc_inst, df["coloc_tasa_fija_mes"], np.where(tiene_stock_inst, df["deuda_pesos_tasa_fija"], np.nan))
    cer_base = np.where(tiene_coloc_inst, df["coloc_cer_mes"], np.where(tiene_stock_inst, df["deuda_pesos_cer"], np.nan))
    dl_base = np.where(tiene_coloc_inst, df["coloc_dollar_linked_mes"], np.where(tiene_stock_inst, df["deuda_pesos_dollar_linked"], np.nan))

    total_inst = tf_base + cer_base + dl_base
    valido_inst = np.isfinite(total_inst) & (total_inst > 0)

    df["share_deuda_tasa_fija"] = np.where(valido_inst, (tf_base / total_inst) * 100.0, np.nan)
    df["share_deuda_cer"] = np.where(valido_inst, (cer_base / total_inst) * 100.0, np.nan)
    df["share_deuda_dollar_linked"] = np.where(valido_inst, (dl_base / total_inst) * 100.0, np.nan)

    # 5. Absorción por sector y esterilización fiscal
    for col_ten in [
        "titulos_publicos_bancos_fin", "titulos_publicos_bcra_fin", "deuda_tenedores_privados",
        "absorcion_bancos_mes", "absorcion_bcra_mes", "absorcion_privados_mes",
    ]:
        if col_ten not in df.columns:
            df[col_ten] = np.nan
        df[col_ten] = pd.to_numeric(df[col_ten], errors="coerce")

    df["absorcion_bancos_neta_mes"] = df["absorcion_bancos_mes"].combine_first(df["titulos_publicos_bancos_fin"].diff(1))
    df["absorcion_bcra_neta_mes"] = df["absorcion_bcra_mes"].combine_first(df["titulos_publicos_bcra_fin"].diff(1))
    residuo_priv = np.where(
        df["financiamiento_neto_tesoro_mes"].notna()
        & df["absorcion_bancos_neta_mes"].notna()
        & df["absorcion_bcra_neta_mes"].notna(),
        df["financiamiento_neto_tesoro_mes"] - (df["absorcion_bancos_neta_mes"] + df["absorcion_bcra_neta_mes"]),
        np.nan,
    )
    df["absorcion_privados_neta_mes"] = (
        df["absorcion_privados_mes"]
        .combine_first(df["deuda_tenedores_privados"].diff(1))
        .combine_first(pd.Series(residuo_priv, index=df.index))
    )
    df["esterilizacion_fiscal_bcra_mes"] = df["depositos_gob_nac_bcra_fin"].diff(1)
    return df


def calcular_ratio_prestamos_depositos(df: pd.DataFrame, fuentes_detalle: dict, alertas: list) -> pd.DataFrame:
    """Calcula Préstamos / Depósitos Privados ($) estrictamente en períodos comunes."""
    prest = pd.to_numeric(df.get("prestamos_privado_pesos_prom", np.nan), errors="coerce")
    dep = pd.to_numeric(df.get("depositos_privados_pesos_total_prom", np.nan), errors="coerce")

    comun = prest.notna() & dep.notna() & (dep > 0)
    df["prestamos_sobre_depositos_privados"] = np.where(comun, (prest / dep) * 100.0, np.nan)
    n_comun = int(comun.sum())

    if n_comun > 0:
        s_valid = pd.Series(df["prestamos_sobre_depositos_privados"], index=df.index).dropna()
        fuentes_detalle["prestamos_sobre_depositos_privados"] = {
            "id": "RATIO_PREST_DEP_PRIV",
            "nombre_completo": "Ratio Préstamos / Depósitos del Sector Privado en Pesos (%)",
            "organismo": "BCRA / OPM",
            "fuente": "Derivada en períodos comunes",
            "universo": "Sector Privado no Financiero (promedios mensuales)",
            "unidad": "%",
            "moneda": "Adimensional (%)",
            "frecuencia": "Mensual",
            "clasificacion": "Ratio",
            "estado": "ok",
            "n_obs": n_comun,
            "primera_obs": s_valid.index.min().strftime("%Y-%m-%d"),
            "ultima_obs": s_valid.index.max().strftime("%Y-%m-%d"),
            "ultimo_valor": round(float(s_valid.iloc[-1]), 2),
            "nota": f"Calculado en {n_comun} períodos comunes con datos simultáneos.",
        }
    else:
        fuentes_detalle["prestamos_sobre_depositos_privados"] = {
            "id": "RATIO_PREST_DEP_PRIV",
            "nombre_completo": "Ratio Préstamos / Depósitos del Sector Privado en Pesos (%)",
            "organismo": "BCRA / OPM",
            "fuente": "Derivada en períodos comunes",
            "universo": "Sector Privado no Financiero",
            "unidad": "%",
            "moneda": "Adimensional (%)",
            "frecuencia": "Mensual",
            "clasificacion": "Ratio",
            "estado": "error",
            "n_obs": 0,
            "primera_obs": None,
            "ultima_obs": None,
            "ultimo_valor": None,
            "nota": f"0 períodos comunes (préstamos={int(prest.notna().sum())} obs, depósitos={int(dep.notna().sum())} obs).",
        }
        alertas.append(
            f"ERROR cobertura [prestamos_sobre_depositos_privados]: 0 períodos comunes "
            f"(prestamos_privado_pesos={int(prest.notna().sum())} obs, depositos_privados_pesos_total={int(dep.notna().sum())} obs)."
        )
    return df


def calcular_tasas_reales_completas(
    tna_pct: pd.Series,
    ipc_nivel: pd.Series,
    prefijo: str,
    rem_12m_pct: pd.Series | None = None,
    rem_1m_pct: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Calcula tasas reales ex post y ex ante bajo convenciones homogéneas (30/365):
    - REM alineado estrictamente al mes t de concertación (sin ffill/bfill ni encuestas posteriores).
    - Expectativa REM 1m anualizada con la misma convención 365/30 que la tasa nominal.
    - Ex post interanual (% EA) y ex post mensual anualizada con media móvil trailing de 3 meses.
    """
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
        np.where(i_30d.notna() & pi_m.notna() & ((1.0 + pi_m) > 0), (1.0 + i_30d) / (1.0 + pi_m) - 1.0, np.nan),
        index=idx,
    )
    r_expost_m_tea = pd.Series(
        np.where(r_expost_30d.notna() & ((1.0 + r_expost_30d) > 0), ((1.0 + r_expost_30d) ** (365.0 / 30.0) - 1.0) * 100.0, np.nan),
        index=idx,
    )
    r_expost_m_tna = (r_expost_30d * (365.0 / 30.0)) * 100.0

    r_expost_ma3_tea = r_expost_m_tea.rolling(window=3, min_periods=3, center=False).mean()
    r_expost_ma3_tna = r_expost_m_tna.rolling(window=3, min_periods=3, center=False).mean()

    pi_ia = ipc.pct_change(12, fill_method=None)
    r_expost_ia = np.where(
        tea_nom.notna() & pi_ia.notna() & ((1.0 + pi_ia) > 0),
        ((1.0 + tea_nom) / (1.0 + pi_ia) - 1.0) * 100.0,
        np.nan,
    )

    if rem_1m_pct is not None:
        rem_1m_alineado = pd.to_numeric(rem_1m_pct, errors="coerce").reindex(idx)
        pi_e_1m = rem_1m_alineado / 100.0
        pi_e_1m_tea = pd.Series(
            np.where(pi_e_1m.notna() & ((1.0 + pi_e_1m) > 0), (1.0 + pi_e_1m) ** (365.0 / 30.0) - 1.0, np.nan),
            index=idx,
        )
        r_exante_1m_tea = np.where(
            tea_nom.notna() & pi_e_1m_tea.notna() & ((1.0 + pi_e_1m_tea) > 0),
            ((1.0 + tea_nom) / (1.0 + pi_e_1m_tea) - 1.0) * 100.0,
            np.nan,
        )
        r_exante_1m_tna = np.where(
            i_30d.notna() & pi_e_1m.notna() & ((1.0 + pi_e_1m) > 0),
            (((1.0 + i_30d) / (1.0 + pi_e_1m) - 1.0) * (365.0 / 30.0)) * 100.0,
            np.nan,
        )
    else:
        r_exante_1m_tea = np.full(len(idx), np.nan)
        r_exante_1m_tna = np.full(len(idx), np.nan)

    if rem_12m_pct is not None:
        rem_12m_alineado = pd.to_numeric(rem_12m_pct, errors="coerce").reindex(idx)
        pi_e_12m = rem_12m_alineado / 100.0
        r_exante_12m = np.where(
            tea_nom.notna() & pi_e_12m.notna() & ((1.0 + pi_e_12m) > 0),
            ((1.0 + tea_nom) / (1.0 + pi_e_12m) - 1.0) * 100.0,
            np.nan,
        )
    else:
        r_exante_12m = np.full(len(idx), np.nan)

    return pd.DataFrame(
        {
            f"{prefijo}_tea_nominal": tea_nom * 100.0,
            f"{prefijo}_real_mensual_tna": r_expost_m_tna,
            f"{prefijo}_real_mensual_tea": r_expost_m_tea,
            f"{prefijo}_real_ma3_tna": r_expost_ma3_tna,
            f"{prefijo}_real_ma3_tea": r_expost_ma3_tea,
            f"{prefijo}_real_interanual": r_expost_ia,
            f"{prefijo}_real_exante_1m_tea": r_exante_1m_tea,
            f"{prefijo}_real_exante_1m_tna": r_exante_1m_tna,
            f"{prefijo}_real_exante_12m": r_exante_12m,
        },
        index=idx,
    )


def conciliar_base_monetaria(df: pd.DataFrame, alertas: list) -> pd.DataFrame:
    """
    Concilia la variación mensual de la Base Monetaria (fin vs. fin) sin imputar ceros:
    Otros(t) = ΔBM_fin(t) - Σ Factores_Identificados(t) únicamente cuando los 3 factores
    primarios están observados en el mes t.
    """
    bm_fin = pd.to_numeric(df["base_monetaria_fin"], errors="coerce")
    df["variacion_bm_mes"] = bm_fin.diff(1)

    ext = pd.to_numeric(df.get("factor_bm_externo_mes", np.nan), errors="coerce")
    ade = pd.to_numeric(df.get("factor_bm_adelantos_tesoro_mes", np.nan), errors="coerce")
    uti = pd.to_numeric(df.get("factor_bm_utilidades_tesoro_mes", np.nan), errors="coerce")
    bcra = pd.to_numeric(df.get("factor_bm_bcra_mes", np.nan), errors="coerce")

    primarios_ok = df["variacion_bm_mes"].notna() & ext.notna() & ade.notna() & bcra.notna()
    df["conciliacion_bm_completa"] = primarios_ok
    df["utilidades_incluidas_conciliacion"] = primarios_ok & uti.notna()

    suma_id = ext + ade + bcra + uti.fillna(0.0)
    df["suma_factores_identificados_mes"] = np.where(primarios_ok, suma_id, np.nan)
    df["factor_bm_otros_mes"] = np.where(primarios_ok, df["variacion_bm_mes"] - suma_id, np.nan)

    df["verificacion_suma_bm_mes"] = np.where(
        primarios_ok,
        df["suma_factores_identificados_mes"] + df["factor_bm_otros_mes"],
        np.nan,
    )
    df["error_cierre_bm_mes"] = np.where(
        primarios_ok,
        df["variacion_bm_mes"] - df["verificacion_suma_bm_mes"],
        np.nan,
    )

    n_presentes = (
        ext.notna().astype(int)
        + ade.notna().astype(int)
        + bcra.notna().astype(int)
    )
    df["cobertura_factores_bm"] = (n_presentes / 3.0) * 100.0
    df["estado_conciliacion_bm"] = np.where(primarios_ok, "completa", "incompleta")

    faltantes_lista = []
    for idx_f in df.index:
        f_mes = []
        if pd.isna(df.loc[idx_f, "variacion_bm_mes"]):
            f_mes.append("variacion_bm_mes")
        if pd.isna(ext.loc[idx_f]):
            f_mes.append("factor_bm_externo")
        if pd.isna(ade.loc[idx_f]):
            f_mes.append("factor_bm_adelantos_tesoro")
        if pd.isna(bcra.loc[idx_f]):
            f_mes.append("factor_bm_bcra")
        faltantes_lista.append(", ".join(f_mes) if f_mes else "")
    df["factores_bm_faltantes"] = faltantes_lista

    if int(primarios_ok.sum()) == 0:
        series_0 = [
            col for col, s in [
                ("factor_bm_externo", ext),
                ("factor_bm_adelantos_tesoro", ade),
                ("factor_bm_bcra", bcra),
            ]
            if s.notna().sum() == 0
        ]
        alertas.append(
            f"ADVERTENCIA cobertura [conciliacion_bm]: 0 meses con conciliación completa; "
            f"series primarias sin datos en API: {', '.join(series_0) if series_0 else 'desalineación temporal'}."
        )

    return df


# ==============================================================================
# 5. VALIDACIÓN EXHAUSTIVA DE COBERTURA E IDENTIDADES CONTABLES
# ==============================================================================

def validar_panel(df: pd.DataFrame, fuentes_detalle: dict) -> list[str]:
    alertas = []

    # 1. Auditoría explícita del estado de todas las fuentes (no solo las "ok")
    pendientes = [k for k, m in fuentes_detalle.items() if m.get("estado") == "pendiente"]
    errores = [k for k, m in fuentes_detalle.items() if m.get("estado") == "error"]
    advertencias = [k for k, m in fuentes_detalle.items() if m.get("estado") == "advertencia"]

    if errores:
        alertas.append(f"ERROR fuentes ({len(errores)} series con falla crítica): {', '.join(errores)}.")
    if pendientes:
        alertas.append(
            f"ADVERTENCIA cobertura ({len(pendientes)} series pendientes sin ID/datos en API): {', '.join(pendientes)}."
        )
    if advertencias:
        alertas.append(
            f"ADVERTENCIA metodología ({len(advertencias)} series con cobertura parcial o derivada): {', '.join(advertencias)}."
        )

    # 2. Auditoría de secciones del tablero para detectar paneles vacíos
    chequeos_paneles = [
        ("Sección 1 · Inflación Núcleo/Regulados", ["ipc_nucleo_mensual", "ipc_regulados_mensual"]),
        ("Sección 1 · Expectativas REM", ["rem_inflacion_12m_prom", "rem_inflacion_1m_prom"]),
        ("Sección 2 · Reservas Netas / Encajes USD", ["reservas_netas_sin_encajes_fin", "encajes_usd_bcra_fin"]),
        ("Sección 2 · Compras BCRA MULC y Vencimientos USD", ["compras_divisas_bcra_mes", "vencimientos_deuda_dolares_mes"]),
        ("Sección 4 · Resultado Fiscal SPN", ["resultado_primario_spn_mes", "resultado_financiero_spn_mes"]),
        ("Sección 4 · Deuda Tesoro en Pesos", ["colocaciones_deuda_pesos_mes", "vencimientos_deuda_pesos_mes"]),
        ("Sección 5 · Composición de Depósitos Privados", ["share_vista_dep_privados", "share_plazo_dep_privados"]),
    ]
    for nombre_panel, cols in chequeos_paneles:
        presentes = [c for c in cols if c in df.columns and df[c].notna().sum() > 0]
        if not presentes:
            alertas.append(f"ADVERTENCIA panel vacío [{nombre_panel}]: 0 observaciones disponibles ({', '.join(cols)}).")

    # 3. Continuidad temporal e identidades contables
    if not df.empty:
        esperados = pd.date_range(df.index.min(), df.index.max(), freq="MS")
        if len(esperados) != len(df):
            alertas.append(f"ERROR continuidad calendario: {len(df)} filas vs. {len(esperados)} meses esperados.")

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

    if {"conciliacion_bm_completa", "variacion_bm_mes", "suma_factores_identificados_mes", "factor_bm_otros_mes"}.issubset(
        df.columns
    ):
        m_bm = df["conciliacion_bm_completa"].fillna(False)
        if m_bm.any():
            res_check = df.loc[m_bm, "variacion_bm_mes"] - (
                df.loc[m_bm, "suma_factores_identificados_mes"] + df.loc[m_bm, "factor_bm_otros_mes"]
            )
            if res_check.abs().max() > 1.0:
                alertas.append(f"ERROR identidad conciliacion_bm: desvío contable máx {res_check.abs().max():.2f} mill. $.")

    if {"financiamiento_neto_tesoro_mes", "colocaciones_deuda_pesos_mes", "vencimientos_deuda_pesos_mes"}.issubset(
        df.columns
    ):
        m_deuda = df["financiamiento_neto_tesoro_mes"].notna()
        if m_deuda.any():
            diff_d = (
                df.loc[m_deuda, "financiamiento_neto_tesoro_mes"]
                - (df.loc[m_deuda, "colocaciones_deuda_pesos_mes"] - df.loc[m_deuda, "vencimientos_deuda_pesos_mes"])
            ).abs().max()
            if diff_d > 1.0:
                alertas.append(f"ERROR identidad financiamiento_neto_tesoro: desvío máx {diff_d:.2f} mill. $.")

    if "prestamos_sobre_depositos_privados" in df.columns:
        fuera = df["prestamos_sobre_depositos_privados"].dropna()
        fuera = fuera[(fuera < 0) | (fuera > 150)]
        if not fuera.empty:
            alertas.append(f"ADVERTENCIA rango prestamos_sobre_depositos_privados: {len(fuera)} obs fuera de [0, 150]%.")

    if {"reservas_netas_fin", "reservas_brutas_fin"}.issubset(df.columns):
        m_rn = df["reservas_netas_fin"].notna() & df["reservas_brutas_fin"].notna()
        if m_rn.any() and (df.loc[m_rn, "reservas_netas_fin"] > df.loc[m_rn, "reservas_brutas_fin"]).any():
            alertas.append("ERROR identidad reservas_netas: reservas netas superan a las reservas brutas.")

    for col_stock in ["base_monetaria_fin", "m2_privado_fin", "reservas_brutas_fin", "depositos_gob_nac_bcra_fin"]:
        if col_stock in df.columns:
            var_m = df[col_stock].pct_change(1, fill_method=None).abs()
            saltos = var_m[var_m > 0.80]
            if not saltos.empty:
                fechas_s = ", ".join(d.strftime("%Y-%m") for d in saltos.index[:5])
                alertas.append(f"ADVERTENCIA salto extremo [{col_stock}]: variación mensual >80% en {fechas_s}.")

    hoy = pd.Timestamp.today()
    for nombre, meta in fuentes_detalle.items():
        ult = meta.get("ultima_obs")
        if ult and meta.get("estado") in ("ok", "advertencia"):
            dias_rezago = (hoy - pd.to_datetime(ult)).days
            if dias_rezago > 95:
                alertas.append(f"ADVERTENCIA vigencia [{nombre}]: última observación {ult} ({dias_rezago} días de rezago).")

    return alertas


# ==============================================================================
# 6. ORQUESTACIÓN DEL DATASET MAESTRO
# ==============================================================================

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
            queries=cfg["queries"],
            requerir_grupos=cfg.get("requerir_grupos"),
            evitar=cfg.get("evitar"),
            preferir=cfg.get("preferir"),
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
                "nombre_completo": cfg["queries"][0],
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
        time.sleep(0.12)

    # 1.b Índice de Salarios del Sector Privado Registrado (INDEC)
    s_sal_priv, meta_sal_priv = obtener_salarios_privado_registrado_indec(start_date=start_date)
    if not s_sal_priv.empty:
        series_dict["indice_salarios_priv_reg"] = s_sal_priv
    fuentes_detalle["indice_salarios_priv_reg"] = meta_sal_priv
    print(f"[indice_salarios_priv_reg] -> {meta_sal_priv['estado']} ({meta_sal_priv['ultima_obs']})")
    time.sleep(0.12)

    # 1.c Series Fiscales y de Deuda del Tesoro (MECON / Datos Argentina)
    for nombre, cfg in SERIES_FISCAL_MECON_CONFIG.items():
        s, sid, titulo, origen = resolver_datos_gob(
            nombre=nombre,
            ids_candidatos=cfg["ids"],
            queries=cfg["queries"],
            requerir_grupos=cfg.get("requerir_grupos"),
            evitar=cfg.get("evitar"),
            preferir=cfg.get("preferir"),
            dataset_source_req=cfg.get("dataset_source"),
            start_date=start_date,
            min_obs=8,
            validar_flujo=(cfg.get("tipo") == "flujo"),
        )
        col_dest = f"{nombre}_mes" if cfg.get("tipo") == "flujo" else nombre
        if not s.empty:
            s_mensual = s.resample("MS").sum(min_count=1) if cfg.get("tipo") == "flujo" else s.resample("MS").last()
            series_dict[col_dest] = s_mensual
            fuentes_detalle[nombre] = {
                "id": sid,
                "nombre_completo": titulo,
                "organismo": cfg["organismo"],
                "fuente": "Datos Argentina (MECON)",
                "url": f"https://apis.datos.gob.ar/series/api/series/?ids={sid}",
                "universo": cfg["universo"],
                "unidad": cfg["unidad"],
                "moneda": cfg["moneda"],
                "frecuencia": cfg["frecuencia"],
                "clasificacion": cfg["clasificacion"],
                "estado": "ok",
                "n_obs": int(s_mensual.notna().sum()),
                "primera_obs": s_mensual.dropna().index.min().strftime("%Y-%m-%d"),
                "ultima_obs": s_mensual.dropna().index.max().strftime("%Y-%m-%d"),
                "ultimo_valor": round(float(s_mensual.dropna().iloc[-1]), 2),
                "nota": origen,
            }
        else:
            fuentes_detalle[nombre] = {
                "id": "",
                "nombre_completo": cfg["queries"][0],
                "organismo": cfg["organismo"],
                "fuente": "Datos Argentina (MECON)",
                "universo": cfg["universo"],
                "unidad": cfg["unidad"],
                "moneda": cfg["moneda"],
                "frecuencia": cfg["frecuencia"],
                "clasificacion": cfg["clasificacion"],
                "estado": "pendiente",
                "n_obs": 0,
                "primera_obs": None,
                "ultima_obs": None,
                "ultimo_valor": None,
                "nota": f"{origen}. Se mantiene en NaN sin imputación.",
            }
        print(f"[{nombre}] -> {fuentes_detalle[nombre]['estado']} ({fuentes_detalle[nombre]['ultima_obs']})")
        time.sleep(0.12)

    # 2. Series BCRA (catálogo v2.0 + búsqueda multi-consulta en Datos Argentina)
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
        fuente_usada = "BCRA API v2.0"
        if s_raw.empty and (cfg.get("gob_ids") or cfg.get("gob_queries")):
            s_raw, sid, desc_full, origen = resolver_datos_gob(
                nombre=nombre,
                ids_candidatos=cfg.get("gob_ids", []),
                queries=cfg.get("gob_queries", []),
                requerir_grupos=cfg.get("gob_requerir_grupos"),
                evitar=cfg.get("gob_evitar", []),
                preferir=cfg.get("preferir", []),
                requerir_en_id=cfg.get("requerir_en_id"),
                start_date=start_date,
                min_obs=6,
                validar_flujo=cfg.get("validar_flujo", False),
            )
            if not s_raw.empty:
                fuente_usada = "Datos Argentina (BCRA)"

        if not s_raw.empty:
            s_raw = verificar_unidad_explicita(s_raw, nombre, cfg, alertas_previas)

            estado_serie = "ok"
            nota_extra = origen
            if nombre == "depositos_gob_nac_bcra":
                estado_serie = "advertencia"
                nota_extra = (
                    f"{origen} | Cobertura institucional: el BCRA publica el rubro agregado "
                    "'Depósitos del Gobierno Nacional y otros', que incluye cuentas del Tesoro "
                    "Nacional y de otros organismos públicos nacionales en el BCRA."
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
                    "frecuencia": "Mensual (prom. y fin de mes)",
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
                "nombre_completo": (cfg.get("gob_queries") or [nombre])[0],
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
        time.sleep(0.12)

    # 3. Tasa pasiva TAMAR / BADLAR pura
    pf_prom, pf_fin, meta_pf = obtener_tasa_tamar_pura(catalogo_bcra, start_date=start_date, hoy=hoy)
    if not pf_prom.empty:
        series_dict["tasa_plazo_fijo_prom"] = pf_prom
        series_dict["tasa_plazo_fijo_fin"] = pf_fin
    fuentes_detalle["tasa_plazo_fijo"] = meta_pf
    print(f"[tasa_plazo_fijo] -> {meta_pf['estado']} ({meta_pf['ultima_obs']})")

    # 4. IPC EE.UU. (FRED) y Dólares financieros (CCL / MEP)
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
        + [f"{k}_mes" if cfg.get("tipo") == "flujo" else k for k, cfg in SERIES_FISCAL_MECON_CONFIG.items()]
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

    # Módulos analíticos
    df = calcular_inflacion_y_expectativas(df)
    df = calcular_reservas_y_sector_externo(df, fuentes_detalle)

    bm_real_raw = df["base_monetaria_prom"] / df["ipc_general"]
    df["bm_real"] = (bm_real_raw / bm_real_raw.dropna().iloc[0]) * 100.0 if not bm_real_raw.dropna().empty else np.nan
    df["bm_real_yoy"] = df["bm_real"].pct_change(12, fill_method=None) * 100.0

    cred_real_raw = df["prestamos_privado_pesos_prom"] / df["ipc_general"]
    df["credito_priv_real"] = (cred_real_raw / cred_real_raw.dropna().iloc[0]) * 100.0 if not cred_real_raw.dropna().empty else np.nan
    df["credito_real_yoy"] = df["credito_priv_real"].pct_change(12, fill_method=None) * 100.0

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
    df["salario_real"] = df["salario_real_priv_reg"]

    df = calcular_demanda_dinero_ampliada(df, fuentes_detalle, alertas_previas)

    df["depositos_tesoro_bcra_prom"] = df["depositos_gob_nac_bcra_prom"]
    df["depositos_tesoro_bcra_fin"] = df["depositos_gob_nac_bcra_fin"]
    df["multiplicador_m2"] = df["m2_privado_fin"] / df["base_monetaria_fin"]
    df["colchon_tesoro_bm"] = (df["depositos_gob_nac_bcra_fin"] / df["base_monetaria_fin"]) * 100.0
    df["variacion_depositos_gob_nac_mes"] = df["depositos_gob_nac_bcra_fin"].diff(1)

    df = calcular_canal_fiscal_ampliado(df, fuentes_detalle)
    df = calcular_ratio_prestamos_depositos(df, fuentes_detalle, alertas_previas)
    df["prestamos_sobre_m2"] = (df["prestamos_privado_pesos_prom"] / df["m2_privado_prom"]) * 100.0

    # Tasas reales unificadas
    df["spread_tasas"] = df["tasa_adelantos_prom"] - df["tasa_plazo_fijo_prom"]
    rem_12m_serie = df["rem_inflacion_12m_prom"] if df["rem_inflacion_12m_prom"].notna().any() else None
    rem_1m_serie = df["rem_inflacion_1m_prom"] if df["rem_inflacion_1m_prom"].notna().any() else None

    df_tamar_real = calcular_tasas_reales_completas(
        tna_pct=df["tasa_plazo_fijo_prom"],
        ipc_nivel=df["ipc_general"],
        prefijo="tamar",
        rem_12m_pct=rem_12m_serie,
        rem_1m_pct=rem_1m_serie,
    )
    df_adelantos_real = calcular_tasas_reales_completas(
        tna_pct=df["tasa_adelantos_prom"],
        ipc_nivel=df["ipc_general"],
        prefijo="adelantos",
        rem_12m_pct=rem_12m_serie,
        rem_1m_pct=rem_1m_serie,
    )
    for extra_df in (df_tamar_real, df_adelantos_real):
        for col_r in extra_df.columns:
            df[col_r] = extra_df[col_r]

    df["tasa_real_mensual_tna"] = df["tamar_real_mensual_tna"]
    df["tasa_real_mensual_tea"] = df["tamar_real_mensual_tea"]
    df["tasa_real_mensual_anualizada"] = df["tamar_real_mensual_tea"]
    df["tasa_real_ma3"] = df["tamar_real_ma3_tea"]
    df["tasa_real_interanual"] = df["tamar_real_interanual"]
    df["tasa_real_exante"] = df["tamar_real_exante_12m"]

    # Brecha cambiaria CCL y MEP (%) contra Tipo de Cambio Mayorista Com. A 3500
    for col_fx in ["tc_ccl_prom", "tc_ccl_fin", "tc_mep_prom", "tc_mep_fin"]:
        if col_fx not in df.columns:
            df[col_fx] = np.nan
        df[col_fx] = pd.to_numeric(df[col_fx], errors="coerce")
    df["brecha_ccl"] = ((df["tc_ccl_prom"] / df["tc_mayorista_prom"]) - 1.0) * 100.0
    df["brecha_mep"] = ((df["tc_mep_prom"] / df["tc_mayorista_prom"]) - 1.0) * 100.0

    if "brecha_cambiaria" in fuentes_detalle:
        fuente_fx = fuentes_detalle["brecha_cambiaria"].get("fuente", "ArgentinaDatos API v1")
        fuentes_detalle["brecha_cambiaria"]["formula"] = "((TC_Financiero_prom / TC_Mayorista_A3500_prom) - 1) * 100"
        fuentes_detalle["brecha_cambiaria"]["nota"] = (
            f"Fuente CCL/MEP: {fuente_fx}. Denominador: Tipo de Cambio Mayorista BCRA Com. A 3500 (no minorista)."
        )

    # Tipo de cambio real
    tc_def_local = df["tc_mayorista_prom"] / df["ipc_general"]
    df["tc_mayorista_deflactado_ipc"] = (
        (tc_def_local / tc_def_local.dropna().iloc[0]) * 100.0 if not tc_def_local.dropna().empty else np.nan
    )
    if df["ipc_eeuu"].notna().any():
        tcr_us = (df["tc_mayorista_prom"] * df["ipc_eeuu"]) / df["ipc_general"]
        df["tcr_bilateral_eeuu"] = (tcr_us / tcr_us.dropna().iloc[0]) * 100.0 if not tcr_us.dropna().empty else np.nan
    else:
        df["tcr_bilateral_eeuu"] = np.nan

    if df["itcrm_prom"].notna().any():
        df["itcrm_es_proxy"] = False
        df["itcrm_metodo"] = "ITCRM oficial BCRA (Base 17-dic-2015 = 100)"
    elif df["tcr_bilateral_eeuu"].notna().any():
        df["itcrm_prom"] = df["tcr_bilateral_eeuu"]
        df["itcrm_fin"] = df["tcr_bilateral_eeuu"]
        df["itcrm_es_proxy"] = True
        df["itcrm_metodo"] = "Proxy TCR Bilateral Argentina–EE.UU. (TC mayorista × IPC EE.UU. / IPC Nacional)"
    else:
        df["itcrm_prom"] = df["tc_mayorista_deflactado_ipc"]
        df["itcrm_fin"] = df["tc_mayorista_deflactado_ipc"]
        df["itcrm_es_proxy"] = True
        df["itcrm_metodo"] = "Tipo de cambio mayorista deflactado por IPC argentino"

    df = conciliar_base_monetaria(df, alertas_previas)

    insumos_clave = ["base_monetaria_fin", "m2_privado_fin", "ipc_general", "reservas_brutas_fin"]
    df["mes_parcial"] = df[insumos_clave].isna().any(axis=1)

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(how="all")
    alertas = alertas_previas + validar_panel(df, fuentes_detalle)
    return df, fuentes_detalle, alertas


# ==============================================================================
# 7. EXPORTADORES DE DICCIONARIO Y AUDITORÍA
# ==============================================================================

def exportar_diccionario_variables(
    fuentes_detalle: dict,
    path_csv: str = "diccionario_variables.csv",
    path_json: str = "diccionario_variables.json",
):
    def _rango_obs(clave: str) -> str:
        info = fuentes_detalle.get(clave, {})
        p, u = info.get("primera_obs"), info.get("ultima_obs")
        return f"{p} a {u}" if p and u else "Sin datos disponibles"

    definiciones_derivadas = [
        ("fecha", "Primer día de cada mes (YYYY-MM-DD)", "t", "Fecha", "Calendario", "Fecha", "Calendario mensual", "Panel OPM", "N/A", "2018-01-01 - vigente", "Índice temporal continuo"),
        ("ipc_mensual", "Variación mensual IPC Nacional Nivel General", "(IPC(t)/IPC(t-1)-1)*100", "% mensual", "Adimensional (%)", "Tasa de variación", "Total Nacional", "INDEC", fuentes_detalle.get("ipc_general", {}).get("id", ""), _rango_obs("ipc_general"), "Inflación headline mensual"),
        ("ipc_nucleo_mensual", "Variación mensual IPC Nacional Núcleo", "(IPC_Nuc(t)/IPC_Nuc(t-1)-1)*100", "% mensual", "Adimensional (%)", "Tasa de variación", "Total Nacional", "INDEC", fuentes_detalle.get("ipc_nucleo", {}).get("id", ""), _rango_obs("ipc_nucleo"), "Tendencia subyacente"),
        ("ipc_regulados_mensual", "Variación mensual IPC Nacional Regulados", "(IPC_Reg(t)/IPC_Reg(t-1)-1)*100", "% mensual", "Adimensional (%)", "Tasa de variación", "Total Nacional", "INDEC", fuentes_detalle.get("ipc_regulados", {}).get("id", ""), _rango_obs("ipc_regulados"), "Precios regulados"),
        ("rem_inflacion_12m_prom", "Expectativa inflación REM próximos 12 meses (mediana)", "Serie oficial REM mes t", "% i.a.", "Adimensional (%)", "Expectativa", "Mediana analistas REM", "BCRA", fuentes_detalle.get("rem_inflacion_12m", {}).get("id", ""), _rango_obs("rem_inflacion_12m"), "Alineado al mes t sin relleno"),
        ("rem_inflacion_1m_prom", "Expectativa inflación REM próximo mes (mediana)", "Serie oficial REM mes t", "% mensual", "Adimensional (%)", "Expectativa", "Mediana analistas REM", "BCRA", fuentes_detalle.get("rem_inflacion_1m", {}).get("id", ""), _rango_obs("rem_inflacion_1m"), "Alineado al mes t sin relleno"),
        ("reservas_brutas_fin", "Reservas Internacionales Brutas (fin de mes)", "Saldo fin de mes", "Millones de USD", "USD", "Stock", "BCRA", "BCRA", fuentes_detalle.get("reservas_brutas", {}).get("id", ""), _rango_obs("reservas_brutas"), "Activos externos brutos"),
        ("reservas_netas_fin", "Reservas Internacionales Netas (Brutas - Encajes - Swaps/Pasivos)", "Brutas - Encajes - Swaps", "Millones de USD", "USD", "Stock derivado", "BCRA", "BCRA / OPM", "RESERVAS_NETAS_BCRA_OPM", _rango_obs("reservas_netas"), "Sin imputación por cero"),
        ("brecha_ccl", "Brecha cambiaria Dólar CCL vs. TC Mayorista Com. A 3500", "((CCL/A3500)-1)*100", "%", "Adimensional (%)", "Spread cambiario", "CCL vs. Mayorista", fuentes_detalle.get("brecha_cambiaria", {}).get("fuente", "ArgentinaDatos"), "CCL_MEP_ARGENTINADATOS", _rango_obs("brecha_cambiaria"), "Contra TC Mayorista Com. A 3500 (no minorista)"),
        ("resultado_primario_spn_12m", "Resultado primario SPN acumulado 12 meses", "Suma móvil 12m", "Millones de $", "ARS", "Flujo 12m", "SPN base caja", "MECON · Hacienda", fuentes_detalle.get("resultado_primario_spn", {}).get("id", ""), _rango_obs("resultado_primario_spn"), "Elimina estacionalidad"),
        ("resultado_primario_pib_trim_pct", "Resultado primario SPN 12m (% PIB)", "(Res_Prim_12m / PIB_4Q)*100", "% PIB", "Adimensional (%)", "Ratio macro", "SPN / PIB", "MECON / INDEC", "DERIVADA", _rango_obs("resultado_primario_spn"), "Cierre trimestral oficial 4Q"),
        ("rollover_deuda_pesos_pct", "Ratio de refinanciamiento (Rollover) deuda en pesos", "(Colocaciones / Vencimientos)*100", "%", "Adimensional (%)", "Ratio", "Tesoro Nacional", "MECON · Finanzas", "FIN_NETO_TESORO_ARS", _rango_obs("financiamiento_neto_tesoro"), ">100% implica absorción neta"),
        ("velocidad_pib_m2", "Velocidad de circulación trimestral (PIB Nominal anualizado / M2)", "(PIB_Q * 4) / M2_Q", "Veces/año", "Adimensional", "Ratio", "PIB / M2 privado", "INDEC / BCRA", "DERIVADA", "Trimestral", "Rotación anual de M2"),
        ("prestamos_sobre_depositos_privados", "Préstamos / Depósitos sector privado en pesos", "(Prest_prom / Dep_prom)*100", "%", "Adimensional (%)", "Ratio", "Sector privado", "BCRA / OPM", "RATIO_PREST_DEP_PRIV", _rango_obs("prestamos_sobre_depositos_privados"), "Períodos comunes simultáneos"),
        ("tamar_real_ma3_tea", "TAMAR real ex post mensual anualizada · Media móvil 3m", "prom(t-2..t) de r_m_tea", "% TEA", "ARS constantes", "Tasa real ex post", "TAMAR / IPC", "BCRA / INDEC", "DERIVADA", "Mensual", "Evita rezago interanual en desinflación"),
        ("tamar_real_exante_12m", "TAMAR real ex ante 12m (TEA vs. REM 12m mes t)", "((1+TEA)/(1+REM_12m)-1)*100", "% EA", "ARS constantes", "Tasa real ex ante", "TAMAR / REM", "BCRA", "DERIVADA", _rango_obs("rem_inflacion_12m"), "Alineado al mes t sin relleno"),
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
    cols_aud = [
        "base_monetaria_fin",
        "variacion_bm_mes",
        "factor_bm_externo_mes",
        "factor_bm_adelantos_tesoro_mes",
        "factor_bm_utilidades_tesoro_mes",
        "factor_bm_bcra_mes",
        "suma_factores_identificados_mes",
        "factor_bm_otros_mes",
        "verificacion_suma_bm_mes",
        "error_cierre_bm_mes",
        "cobertura_factores_bm",
        "estado_conciliacion_bm",
        "factores_bm_faltantes",
    ]
    disponibles = [c for c in cols_aud if c in df.columns]
    df[disponibles].reset_index().to_csv(path, index=False, encoding="utf-8")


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

    completos = panel.index[~panel["mes_parcial"]]
    ultimo_mes_completo = completos.max().strftime("%Y-%m-%d") if len(completos) > 0 else None

    panel.to_parquet("opm_base_maestra.parquet")

    df_stata = panel.select_dtypes(include=[np.number, "bool"]).astype("float64").reset_index()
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
        "alertas_validacion": alertas,
        "fuentes_detalle": fuentes_detalle,
        "regimenes_monetarios": REGIMENES_MONETARIOS,
        "data": df_web.to_dict(orient="records"),
    }

    with open("opm_tablero.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)

    print(f"[FINALIZADO] Filas exportadas: {len(df_web)} | Último mes completo: {ultimo_mes_completo}")
