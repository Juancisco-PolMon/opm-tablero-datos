import io
import json
import os
import re
import ssl
import sys
import time
import unicodedata

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.ssl_ import create_urllib3_context

VERSION_METODOLOGIA = "2.2.0-opm"

SERIES_CRITICAS = {
    "emae_se",
    "ipc_general",
    "base_monetaria",
    "m2_privado",
    "reservas_brutas",
    "tc_mayorista",
}


class LegacyTLSAdapter(HTTPAdapter):
    """Adaptador TLS verificado compatible con servidores oficiales que requieren renegociación segura."""

    def init_poolmanager(self, *args, **kwargs):
        ctx = create_urllib3_context()
        ctx.check_hostname = True
        ctx.verify_mode = ssl.CERT_REQUIRED
        if hasattr(ssl, "OP_LEGACY_SERVER_CONNECT"):
            ctx.options |= ssl.OP_LEGACY_SERVER_CONNECT
        kwargs["ssl_context"] = ctx
        return super().init_poolmanager(*args, **kwargs)


session_std = requests.Session()
session_std.headers.update({"User-Agent": "OPM-Observatorio-Politica-Monetaria/2.2"})

session_bcra = requests.Session()
session_bcra.headers.update({"User-Agent": "OPM-Observatorio-Politica-Monetaria/2.2"})
session_bcra.mount("https://api.bcra.gob.ar", LegacyTLSAdapter())


def normalizar_texto(texto: str) -> str:
    """Normaliza cadenas eliminando tildes, signos diacríticos y espacios redundantes."""
    if not texto:
        return ""
    sin_tildes = "".join(
        c for c in unicodedata.normalize("NFKD", str(texto)) if not unicodedata.combining(c)
    )
    limpio = re.sub(r"[^a-zA-Z0-9\s%./-]", " ", sin_tildes).lower()
    return re.sub(r"\s+", " ", limpio).strip()


def contiene_palabra(texto_norm: str, frase_norm: str) -> bool:
    """Verifica coincidencia por límites de palabra para evitar falsos positivos por subcadenas."""
    if not texto_norm or not frase_norm:
        return False
    patron = r"(?<![a-z0-9])" + re.escape(frase_norm) + r"(?![a-z0-9])"
    return re.search(patron, texto_norm) is not None


def es_serie_stock_en_lugar_de_flujo(s: pd.Series, descripcion: str = "") -> bool:
    """
    Detecta si una serie corresponde a un saldo/stock (ej. saldos de LEFI, LELIQ o Pases)
    en lugar de un flujo neto de expansión/absorción de Base Monetaria.
    """
    desc_norm = normalizar_texto(descripcion)
    palabras_stock = [
        "saldo",
        "stock",
        "tenencia",
        "cartera",
        "circulacion",
        "lefi",
        "leliq",
        "notaliq",
    ]
    if any(contiene_palabra(desc_norm, ps) for ps in palabras_stock):
        return True

    s_clean = pd.to_numeric(s, errors="coerce").dropna()
    if len(s_clean) > 30 and (s_clean > 0).all() and s_clean.autocorr(lag=1) > 0.95:
        return True

    return False


# ==============================================================================
# 0. CRONOLOGÍA INSTITUCIONAL DE REGÍMENES MONETARIOS Y CAMBIARIOS
# ==============================================================================

REGIMENES_MONETARIOS = [
    {
        "id": "REG_2018_01_METAS_DESARME_LEBAC",
        "inicio": "2018-01-01",
        "fin": "2018-09-30",
        "titulo": "Metas de inflación recalibradas, crisis cambiaria y desarme de LEBAC",
        "instrumento_principal": "LEBAC (en desarme gradual) y creación de LELIQ exclusivas para entidades financieras (Com. 'A' 6435)",
        "tasa_referencia": "Corredor de Pases a 7 días y tasa de LELIQ (suba desde 27,25% hasta 60% TNA en agosto 2018)",
        "encajes": "Incremento escalonado de encajes en pesos integrables parcialmente con LELIQ y BOTE 2020 (Com. 'A' 6526 y 6569)",
        "regimen_cambiario": "Flotación administrada con intervenciones discrecionales de venta de reservas en el MULC",
        "mecanismo_esterilizacion": "Sustitución de LEBAC en manos no bancarias por LELIQ bancarias, encajes remunerados y letras del Tesoro",
        "fuente_oficial": "BCRA · Com. 'A' 6435, Com. 'A' 6526, Com. 'A' 6569 e Informes Monetarios Mensuales (2018)",
    },
    {
        "id": "REG_2018_10_AGREGADOS_BANDAS",
        "inicio": "2018-10-01",
        "fin": "2019-08-31",
        "titulo": "Esquema de Base Monetaria Cero y zonas de no intervención cambiaria",
        "instrumento_principal": "LELIQ a 7 días mediante subastas diarias de liquidez (Com. 'A' 6575)",
        "tasa_referencia": "Tasa de LELIQ determinada endógenamente por metas cuantitativas de Base Monetaria (pico >73% TNA)",
        "encajes": "Mantenimiento de exigencias elevadas de efectivo mínimo con integración parcial en LELIQ",
        "regimen_cambiario": "Zonas de no intervención cambiaria (bandas iniciales $34–$44 ajustables) y ventas discrecionales habilitadas desde abril 2019",
        "mecanismo_esterilizacion": "Absorción vía licitaciones diarias de LELIQ para cumplir meta estricta de crecimiento nulo de BM",
        "fuente_oficial": "BCRA · Comunicación 'A' 6575 y Comunicado de Política Monetaria (26/09/2018 y 29/04/2019)",
    },
    {
        "id": "REG_2019_09_CONTROL_CAMBIOS",
        "inicio": "2019-09-01",
        "fin": "2019-12-31",
        "titulo": "Restablecimiento de controles cambiarios y reperfilamiento de deuda",
        "instrumento_principal": "LELIQ a 7 días y Pases pasivos a 1 día",
        "tasa_referencia": "Piso de tasa de LELIQ fijado por COPOM (descenso gradual desde 85% hacia 55% TNA)",
        "encajes": "Adecuación de integración de efectivo mínimo tras reperfilamiento de Letras del Tesoro (Dto. 596/2019)",
        "regimen_cambiario": "Control de cambios integral (Dto. 609/2019 y Com. 'A' 6770): cupo mensual USD 200 (Com. 'A' 6815) y conformidad previa para giros financieros",
        "mecanismo_esterilizacion": "Contracción de stock de LELIQ frente a caída de demanda de dinero y asistencia al Tesoro",
        "fuente_oficial": "Poder Ejecutivo · Decreto 609/2019; BCRA · Com. 'A' 6770 y Com. 'A' 6815",
    },
    {
        "id": "REG_2020_01_EMERGENCIA_PISO_TASAS",
        "inicio": "2020-01-01",
        "fin": "2022-07-31",
        "titulo": "Financiamiento monetario COVID-19, pisos de tasa pasiva y esterilización en LELIQ/Pases",
        "instrumento_principal": "LELIQ a 28 días, Pases pasivos a 1 día y tasas mínimas garantizadas para plazos fijos minoristas",
        "tasa_referencia": "Tasa de LELIQ administrada (piso 38% TNA en 2020; subas graduales desde enero 2022 hasta 60% TNA)",
        "encajes": "Franquicias de encajes vinculadas a Líneas de Financiamiento para la Inversión Productiva (LFIP, Com. 'A' 7140)",
        "regimen_cambiario": "Crawling peg administrado con restricciones cruzadas entre MULC y dólares financieros (Com. 'A' 7001, 7030, 7106) + Impuesto PAIS",
        "mecanismo_esterilizacion": "Absorción parcial mediante LELIQ y Pases pasivos frente a emisión por Adelantos Transitorios y Transferencias de Utilidades",
        "fuente_oficial": "BCRA · Com. 'A' 7001, Com. 'A' 7140 e Informes Monetarios Mensuales (2020–2022)",
    },
    {
        "id": "REG_2022_08_INTERVENCION_CURVA_PIE",
        "inicio": "2022-08-01",
        "fin": "2023-12-10",
        "titulo": "Suba de tasas nominales, puts sobre deuda del Tesoro y esquemas diferenciales exportadores",
        "instrumento_principal": "LELIQ a 28 días, Pases pasivos a 1 día, LEDIV y opciones de liquidez (puts) sobre títulos del Tesoro",
        "tasa_referencia": "Escalada de tasa LELIQ hasta 133% TNA (octubre 2023)",
        "encajes": "Integración de encajes con bonos del Tesoro (BOTE/BONTE) habilitada para licitaciones primarias",
        "regimen_cambiario": "Tipos de cambio diferenciales transitorios (PIE I–V / 'Dólar Soja', Dto. 576/2022) y breve congelamiento post-PASO en $350",
        "mecanismo_esterilizacion": "Fuerte expansión endógena por intereses de pasivos remunerados y compras de deuda pública en mercado secundario",
        "fuente_oficial": "BCRA · Comunicados COPOM (11/08/2022 – 12/10/2023) y Decreto 576/2022",
    },
    {
        "id": "REG_2023_12_SANEAMIENTO_PASES",
        "inicio": "2023-12-11",
        "fin": "2024-07-21",
        "titulo": "Saneamiento de balance, desarme de LELIQ hacia Pases Pasivos y baja de tasas reales",
        "instrumento_principal": "Pases pasivos a 1 día como único instrumento de absorción (cierre de licitaciones LELIQ, Com. 'A' 7922)",
        "tasa_referencia": "Recorte de tasa de Pases desde 133% TNA (100% en dic-2023) hasta 40% TNA (mayo 2024); eliminación de tasa mínima de plazo fijo (Com. 'A' 7978)",
        "encajes": "Incremento gradual de encajes sobre fondos comunes de inversión Money Market (Com. 'A' 7988)",
        "regimen_cambiario": "Corrección discreta del TC mayorista a $800 + crawling peg fijo del 2% mensual (Com. 'A' 7917) y esquema exportador 80/20",
        "mecanismo_esterilizacion": "Migración de pasivos remunerados del BCRA hacia letras capitalizables del Tesoro (LECAP) y recompra de puts",
        "fuente_oficial": "BCRA · Com. 'A' 7917, Com. 'A' 7922, Com. 'A' 7978 y Comunicado 18/12/2023",
    },
    {
        "id": "REG_2024_07_BM_AMPLIA_LEFI",
        "inicio": "2024-07-22",
        "fin": "2025-01-31",
        "titulo": "Fase 2: Base Monetaria Amplia Cero, creación de LEFI y esterilización en CCL/MEP",
        "instrumento_principal": "Letra Fiscal de Liquidez (LEFI) emitida por el Tesoro y administrada por BCRA en reemplazo de Pases Pasivos (Com. 'A' 8060)",
        "tasa_referencia": "Tasa de política monetaria fijada sobre LEFI (descenso gradual de 40% a 32% TNA)",
        "encajes": "Adecuación de encajes sobre cuentas remuneradas y fondos Money Market",
        "regimen_cambiario": "Continuidad del crawling peg del 2% mensual con intervención esterilizadora en mercados financieros (CCL/MEP)",
        "mecanismo_esterilizacion": "Esterilización de pesos emitidos por compras en MULC mediante venta de divisas en CCL/MEP y superávit fiscal",
        "fuente_oficial": "BCRA · Com. 'A' 8060 y Comunicado de Política Monetaria (13/07/2024 y 19/07/2024)",
    },
    {
        "id": "REG_2025_02_CRAWLING_1PCT",
        "inicio": "2025-02-01",
        "fin": "2025-04-13",
        "titulo": "Reducción del crawling peg al 1% mensual y transición monetaria",
        "instrumento_principal": "LEFI y operaciones de liquidez de corto plazo",
        "tasa_referencia": "Tasa de política monetaria recortada a 29% TNA (enero/febrero 2025)",
        "encajes": "Mantenimiento de exigencias prudenciales en pesos y moneda extranjera",
        "regimen_cambiario": "Desaceleración de la pauta de ajuste cambiario al 1% mensual (Com. 'A' 8189)",
        "mecanismo_esterilizacion": "Absorción vía depósitos del Tesoro en BCRA y superávit primario",
        "fuente_oficial": "BCRA · Com. 'A' 8189 y Comunicado de Política Monetaria (14/01/2025 y 30/01/2025)",
    },
    {
        "id": "REG_2025_04_BANDAS_CAMBIARIAS",
        "inicio": "2025-04-14",
        "fin": "2026-12-31",
        "titulo": "Fase 3: Flotación entre bandas cambiarias y esquema de agregados",
        "instrumento_principal": "Desarme de LEFI y gestión de liquidez mediante tasas de mercado / licitaciones del Tesoro y OMA BCRA",
        "tasa_referencia": "Determinación endógena de tasas de mercado (TAMAR / curva LECAP) con corredor de liquidez del BCRA",
        "encajes": "Readecuación de encajes bancarios para acompañar expansión del crédito privado en pesos y dólares",
        "regimen_cambiario": "Bandas cambiarias móviles divergentes (piso y techo ajustables mensualmente) y levantamiento del cepo a personas humanas (Com. 'A' 8226)",
        "mecanismo_esterilizacion": "Sin emisión por déficit fiscal; variaciones de BM determinadas por compras/ventas en extremos de banda y demanda de dinero",
        "fuente_oficial": "BCRA · Com. 'A' 8226 y Comunicado Inicio Fase 3 del Programa Económico (11/04/2025)",
    },
]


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
        if validar_como_flujo and es_serie_stock_en_lugar_de_flujo(s, desc_raw):
            print(f"[BLOQUEADO STOCK->FLUJO] id={id_var} ('{desc_raw}') identificado como serie de saldo/stock.")
            continue

        return s, id_var, desc_raw, f"BCRA [id={id_var}: {desc_raw[:55]}]"

    return pd.Series(dtype=float), "", "", "ERROR: series candidatas BCRA sin datos válidos"


def verificar_unidad_explicita(s: pd.Series, nombre: str, cfg: dict, alertas: list) -> pd.Series:
    """Aplica conversión explícita configurada (factor_conversion) y verifica rangos sin inferir unidades por magnitud."""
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

SERIES_FISCAL_MECON_CONFIG = {
    "resultado_primario_spn": {
        "tipo": "flujo",
        "ids": [],
        "query": "resultado primario sector publico nacional",
        "requerir": ["resultado primario"],
        "evitar": ["acumulado", "variacion", "pib", "pbi", "%", "porcentaje"],
        "preferir": ["sector publico nacional", "mensual", "millones"],
        "dataset_source": "Ministerio de Economía",
        "organismo": "MECON · Secretaría de Hacienda",
        "universo": "Sector Público Nacional No Financiero (base caja) — Resultado Primario",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "frecuencia": "Mensual",
        "clasificacion": "Flujo",
    },
    "resultado_financiero_spn": {
        "tipo": "flujo",
        "ids": [],
        "query": "resultado financiero sector publico nacional",
        "requerir": ["resultado financiero"],
        "evitar": ["acumulado", "variacion", "pib", "pbi", "%", "porcentaje"],
        "preferir": ["sector publico nacional", "mensual", "millones"],
        "dataset_source": "Ministerio de Economía",
        "organismo": "MECON · Secretaría de Hacienda",
        "universo": "Sector Público Nacional No Financiero (base caja) — Resultado Financiero",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "frecuencia": "Mensual",
        "clasificacion": "Flujo",
    },
    "colocaciones_deuda_pesos": {
        "tipo": "flujo",
        "ids": [],
        "query": "colocaciones deuda tesoro pesos valor efectivo",
        "requerir": ["colocaciones", "pesos"],
        "evitar": ["dolares", "usd", "stock", "saldo", "variacion", "%"],
        "preferir": ["tesoro", "licitaciones", "efectivo", "millones"],
        "dataset_source": "Ministerio de Economía",
        "organismo": "MECON · Secretaría de Finanzas",
        "universo": "Tesoro Nacional — Colocaciones en licitaciones de deuda en pesos (valor efectivo)",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "frecuencia": "Mensual",
        "clasificacion": "Flujo",
    },
    "vencimientos_deuda_pesos": {
        "tipo": "flujo",
        "ids": [],
        "query": "vencimientos deuda tesoro pesos",
        "requerir": ["vencimientos", "pesos"],
        "evitar": ["dolares", "usd", "stock", "saldo", "variacion", "%"],
        "preferir": ["tesoro", "servicios", "millones"],
        "dataset_source": "Ministerio de Economía",
        "organismo": "MECON · Secretaría de Finanzas",
        "universo": "Tesoro Nacional — Vencimientos de servicios de deuda en pesos",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "frecuencia": "Mensual",
        "clasificacion": "Flujo",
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
    "m3_total_pesos": {
        "tipo": "stock",
        "clasificacion": "Stock",
        "moneda": "ARS",
        "frecuencia_origen": "Diaria / Mensual",
        "factor_conversion": 1.0,
        "solo_positivos": True,
        "min_valor_abs": 10000,
        "rango_min": 0,
        "bcra_kw": [["m3", "pesos"], ["m3"]],
        "bcra_evitar": ["privado", "tasa", "interes", "variacion", "pib", "%", "dolares", "interanual", "mensual"],
        "gob_ids": ["174.1_M3_0_0_8", "331.2_M3_0_M_8"],
        "query": "m3 agregado monetario pesos",
        "requerir": ["m3"],
        "evitar": ["privado", "tasa", "variacion", "pib", "pbi", "dolares"],
        "preferir": ["millones", "pesos"],
        "universo": "Agregado monetario amplio M3 en pesos (incluye sector público y privado)",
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
    "depositos_vista_privados_pesos": {
        "tipo": "stock",
        "clasificacion": "Stock",
        "moneda": "ARS",
        "frecuencia_origen": "Diaria / Mensual",
        "factor_conversion": 1.0,
        "solo_positivos": True,
        "min_valor_abs": 1000,
        "rango_min": 0,
        "bcra_kw": [
            ["depositos a la vista", "sector privado", "pesos"],
            ["depositos a la vista", "privado"],
        ],
        "bcra_evitar": ["publico", "publicos", "dolares", "variacion", "tasa", "%"],
        "gob_ids": ["174.1_DEP_VIS_PR_0_0_24"],
        "query": "depositos a la vista sector privado pesos",
        "requerir": ["deposito", "vista", "privado"],
        "evitar": ["publico", "dolares", "variacion", "tasa"],
        "preferir": ["pesos", "millones"],
        "universo": "Sector Privado No Financiero — Depósitos a la vista en pesos (cuenta corriente + caja de ahorros)",
        "unidad": "Millones de $",
    },
    "depositos_plazo_privados_pesos": {
        "tipo": "stock",
        "clasificacion": "Stock",
        "moneda": "ARS",
        "frecuencia_origen": "Diaria / Mensual",
        "factor_conversion": 1.0,
        "solo_positivos": True,
        "min_valor_abs": 1000,
        "rango_min": 0,
        "bcra_kw": [
            ["depositos a plazo fijo", "sector privado", "pesos"],
            ["plazo fijo", "sector privado", "pesos"],
            ["depositos a plazo", "privado", "pesos"],
        ],
        "bcra_evitar": ["publico", "publicos", "dolares", "variacion", "tasa", "tamar", "badlar", "%"],
        "gob_ids": ["174.1_DEP_PLA_PR_0_0_24"],
        "query": "depositos a plazo fijo sector privado pesos",
        "requerir": ["plazo", "privado", "pesos"],
        "evitar": ["publico", "dolares", "variacion", "tasa", "tamar", "badlar"],
        "preferir": ["sector privado", "millones"],
        "universo": "Sector Privado No Financiero — Depósitos a plazo fijo en pesos",
        "unidad": "Millones de $",
    },
    "stock_reg_monetaria": {
        "tipo": "stock",
        "clasificacion": "Stock",
        "moneda": "ARS",
        "frecuencia_origen": "Diaria",
        "factor_conversion": 1.0,
        "solo_positivos": True,
        "rango_min": 0,
        "bcra_kw": [
            ["lefi", "saldo"],
            ["lefi"],
            ["pases pasivos", "saldo"],
            ["leliq", "saldo"],
        ],
        "bcra_evitar": ["tasa", "interes", "variacion", "factor", "explicacion", "%"],
        "gob_ids": [],
        "query": "saldo lefi pases pasivos bcra",
        "requerir": ["lefi"],
        "evitar": ["tasa", "interes", "variacion", "factor"],
        "preferir": ["saldo", "millones"],
        "universo": "BCRA — Saldo de instrumentos de regulación monetaria / absorción (LEFI / Pases; serie de stock, no flujo de BM)",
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
        "universo": "BCRA — Depósitos del Gobierno Nacional y otros en pesos (incluye Tesoro Nacional y otros entes públicos nacionales)",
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
        "universo": "Factores de explicación de la BM — Adelantos transitorios al Tesoro Nacional (+ expansión)",
        "unidad": "Millones de $",
    },
    "factor_bm_utilidades_tesoro": {
        "tipo": "flujo",
        "clasificacion": "Flujo",
        "moneda": "ARS",
        "frecuencia_origen": "Diaria / Mensual",
        "factor_conversion": 1.0,
        "solo_positivos": False,
        "validar_flujo": True,
        "bcra_kw": [
            ["transferencia de utilidades", "tesoro"],
            ["utilidades", "tesoro nacional"],
        ],
        "bcra_evitar": ["variacion", "%", "saldo", "stock", "reservas"],
        "gob_ids": [],
        "query": "transferencia de utilidades bcra tesoro nacional base monetaria",
        "requerir": ["utilidades", "tesoro"],
        "evitar": ["variacion", "%", "saldo", "stock"],
        "preferir": ["base monetaria", "utilidades"],
        "universo": "Factores de explicación de la BM — Transferencias de utilidades del BCRA al Tesoro Nacional (+ expansión)",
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
        "bcra_kw": [
            ["operaciones con el sistema financiero"],
            ["sector financiero", "base monetaria"],
            ["regulacion monetaria", "base monetaria"],
            ["operaciones de mercado abierto", "base monetaria"],
        ],
        "bcra_evitar": [
            "lefi", "leliq", "notaliq", "pases pasivos", "pases activos",
            "saldo", "stock", "tenencia", "cartera", "circulacion",
            "variacion", "%", "tasa", "interes", "depositos", "prestamos",
        ],
        "gob_ids": ["174.2_SIS_FIN_0_0_15", "331.3_SISTEMA_FINANCIERO_0_M_15"],
        "query": "factores de explicacion de la base monetaria sistema financiero",
        "requerir": ["sistema financiero"],
        "evitar": ["lefi", "leliq", "saldo", "stock", "tenencia", "variacion", "porcentaje"],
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
    "rem_inflacion_1m": {
        "tipo": "stock",
        "clasificacion": "Tasa (expectativa)",
        "moneda": "ARS",
        "frecuencia_origen": "Mensual",
        "factor_conversion": 1.0,
        "solo_positivos": False,
        "rango_min": -5,
        "rango_max": 100,
        "bcra_kw": [
            ["inflacion esperada", "proximo mes"],
            ["rem", "mensual"],
            ["expectativas de inflacion", "mensual"],
        ],
        "bcra_evitar": ["12 meses", "interanual", "nucleo", "acumulada"],
        "gob_ids": ["430.1_MEDIANA_IP_1_M_0_0_26", "430.1_MEDIANA_IP_1_M_0_0_27"],
        "query": "rem inflacion proximo mes mediana",
        "requerir": ["rem", "inflacion"],
        "evitar": ["12 meses", "interanual", "nucleo", "tipo de cambio"],
        "preferir": ["mediana", "mensual", "proximo"],
        "universo": "REM BCRA — Mediana de expectativa de inflación próximo mes (horizonte 1 mes)",
        "unidad": "% mensual",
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
    rem_1m_pct: pd.Series = None,
) -> pd.DataFrame:
    """Calcula tasas reales ex post y ex ante garantizando homogeneidad de horizonte y sin imputación."""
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

    if rem_12m_pct is not None:
        rem_12m = pd.to_numeric(rem_12m_pct, errors="coerce").reindex(idx) / 100.0
        tasa_exante_12m = np.where(
            i_ea.notna() & rem_12m.notna() & ((1.0 + rem_12m) > 0),
            ((1.0 + i_ea) / (1.0 + rem_12m) - 1.0) * 100.0,
            np.nan,
        )
    else:
        tasa_exante_12m = np.full(len(idx), np.nan)

    if rem_1m_pct is not None:
        rem_1m = pd.to_numeric(rem_1m_pct, errors="coerce").reindex(idx) / 100.0
        r_exante_1m = (1.0 + i_m) / (1.0 + rem_1m) - 1.0
        tasa_exante_1m_tea = np.where(
            i_m.notna() & rem_1m.notna() & ((1.0 + rem_1m) > 0),
            ((1.0 + r_exante_1m) ** 12 - 1.0) * 100.0,
            np.nan,
        )
    else:
        tasa_exante_1m_tea = np.full(len(idx), np.nan)

    return pd.DataFrame(
        {
            f"{prefijo}_real_mensual_tna": tasa_mens_tna,
            f"{prefijo}_real_mensual_tea": tasa_mens_tea,
            f"{prefijo}_real_ma3_tna": tasa_ma3_tna,
            f"{prefijo}_real_ma3_tea": tasa_ma3_tea,
            f"{prefijo}_real_interanual": tasa_interanual,
            f"{prefijo}_real_exante_12m": tasa_exante_12m,
            f"{prefijo}_real_exante_1m_tea": tasa_exante_1m_tea,
            f"{prefijo}_real_exante": tasa_exante_12m,
        },
        index=idx,
    )


def conciliar_base_monetaria(df: pd.DataFrame, alertas: list) -> pd.DataFrame:
    """Concilia dBM_fin(t) punto a punto sin imputar ceros para factores faltantes."""
    factores_primarios = [
        "factor_bm_externo_mes",
        "factor_bm_adelantos_tesoro_mes",
        "factor_bm_bcra_mes",
    ]
    for col in factores_primarios:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "factor_bm_utilidades_tesoro_mes" not in df.columns:
        df["factor_bm_utilidades_tesoro_mes"] = np.nan
    df["factor_bm_utilidades_tesoro_mes"] = pd.to_numeric(df["factor_bm_utilidades_tesoro_mes"], errors="coerce")

    df["factor_bm_tesoro_mes"] = df["factor_bm_adelantos_tesoro_mes"]
    df["variacion_bm_mes"] = df["base_monetaria_fin"].diff(1)

    df["cobertura_factores_bm"] = df[factores_primarios].notna().sum(axis=1)
    df["conciliacion_bm_completa"] = df["variacion_bm_mes"].notna() & (
        df["cobertura_factores_bm"] == len(factores_primarios)
    )

    utilidades_observadas = df["factor_bm_utilidades_tesoro_mes"].notna()
    df["utilidades_incluidas_conciliacion"] = df["conciliacion_bm_completa"] & utilidades_observadas
    utilidades_termino = np.where(utilidades_observadas, df["factor_bm_utilidades_tesoro_mes"], 0.0)

    df["suma_factores_identificados_mes"] = np.where(
        df["conciliacion_bm_completa"],
        df["factor_bm_externo_mes"]
        + df["factor_bm_adelantos_tesoro_mes"]
        + utilidades_termino
        + df["factor_bm_bcra_mes"],
        np.nan,
    )
    df["factor_bm_otros_mes"] = np.where(
        df["conciliacion_bm_completa"],
        df["variacion_bm_mes"] - df["suma_factores_identificados_mes"],
        np.nan,
    )

    def _listar_faltantes(row) -> str:
        if pd.isna(row["variacion_bm_mes"]):
            return "variacion_bm_mes"
        falt = [c for c in factores_primarios if pd.isna(row[c])]
        return "ninguno" if not falt else ",".join(falt)

    df["factores_bm_faltantes"] = df.apply(_listar_faltantes, axis=1)
    df["estado_conciliacion_bm"] = np.where(
        df["conciliacion_bm_completa"],
        "completa",
        np.where(df["variacion_bm_mes"].isna(), "sin_datos_bm", "incompleta"),
    )

    if int(df["conciliacion_bm_completa"].sum()) == 0:
        alertas.append(
            "ADVERTENCIA conciliación BM: 0 meses con los factores primarios completos; "
            "factor_bm_otros_mes se mantiene en NaN para no imputar ceros ni distorsionar el residual."
        )
    return df


def calcular_ratio_prestamos_depositos(df: pd.DataFrame, fuentes_detalle: dict, alertas: list) -> pd.DataFrame:
    """Calcula Préstamos / Depósitos del Sector Privado en pesos exclusivamente en períodos comunes."""
    mask_prom = (
        df["prestamos_privado_pesos_prom"].notna()
        & df["depositos_privados_pesos_total_prom"].notna()
        & (df["depositos_privados_pesos_total_prom"] > 0)
    )
    df["prestamos_sobre_depositos_privados"] = np.where(
        mask_prom,
        (df["prestamos_privado_pesos_prom"] / df["depositos_privados_pesos_total_prom"]) * 100.0,
        np.nan,
    )
    df["prestamos_sobre_depositos"] = df["prestamos_sobre_depositos_privados"]

    if {"prestamos_privado_pesos_fin", "depositos_privados_pesos_total_fin"}.issubset(df.columns):
        mask_fin = (
            df["prestamos_privado_pesos_fin"].notna()
            & df["depositos_privados_pesos_total_fin"].notna()
            & (df["depositos_privados_pesos_total_fin"] > 0)
        )
        df["prestamos_sobre_depositos_priv_fin"] = np.where(
            mask_fin,
            (df["prestamos_privado_pesos_fin"] / df["depositos_privados_pesos_total_fin"]) * 100.0,
            np.nan,
        )
    else:
        df["prestamos_sobre_depositos_priv_fin"] = np.nan

    s_p = df["prestamos_privado_pesos_prom"].dropna()
    s_d = df["depositos_privados_pesos_total_prom"].dropna()
    s_r = df["prestamos_sobre_depositos_privados"].dropna()

    ult_p = s_p.index.max() if not s_p.empty else None
    ult_d = s_d.index.max() if not s_d.empty else None
    pri_c = s_r.index.min() if not s_r.empty else None
    ult_c = s_r.index.max() if not s_r.empty else None

    meses_no_comunes = int(
        (df["prestamos_privado_pesos_prom"].notna() ^ df["depositos_privados_pesos_total_prom"].notna()).sum()
    )
    desfase = (ult_p != ult_d) or (meses_no_comunes > 0)

    if desfase and ult_p is not None and ult_d is not None:
        alertas.append(
            f"ADVERTENCIA cobertura préstamos/depósitos privados: préstamos hasta {ult_p.strftime('%Y-%m')} "
            f"vs depósitos hasta {ult_d.strftime('%Y-%m')} ({meses_no_comunes} meses sin par común excluidos)."
        )

    fuentes_detalle["prestamos_sobre_depositos_privados"] = {
        "id": "RATIO_PREST_DEP_PRIV",
        "nombre_completo": "Ratio Préstamos / Depósitos del Sector Privado No Financiero en pesos",
        "organismo": "BCRA / OPM",
        "fuente": "BCRA API (cálculo OPM sobre períodos comunes)",
        "universo": "Sector Privado No Financiero — Préstamos en $ / Depósitos en $ (misma convención temporal)",
        "unidad": "%",
        "moneda": "Adimensional (%)",
        "frecuencia": "Mensual",
        "clasificacion": "Ratio",
        "estado": "advertencia" if desfase else "ok",
        "n_obs": int(s_r.notna().sum()),
        "primera_obs": pri_c.strftime("%Y-%m-%d") if pri_c is not None else None,
        "ultima_obs": ult_c.strftime("%Y-%m-%d") if ult_c is not None else None,
        "ultimo_valor": round(float(s_r.iloc[-1]), 2) if not s_r.empty else None,
        "ultima_obs_prestamos": ult_p.strftime("%Y-%m-%d") if ult_p is not None else None,
        "ultima_obs_depositos": ult_d.strftime("%Y-%m-%d") if ult_d is not None else None,
        "meses_excluidos_por_desfase": meses_no_comunes,
        "nota": f"Calculado exclusivamente en {int(s_r.notna().sum())} períodos comunes. Meses excluidos: {meses_no_comunes}.",
    }
    return df


def calcular_canal_fiscal_ampliado(df: pd.DataFrame, fuentes_detalle: dict) -> pd.DataFrame:
    """Construye indicadores fiscales y de financiamiento del Tesoro sin imputaciones por cero."""
    cols_req = [
        "colocaciones_deuda_pesos_mes",
        "vencimientos_deuda_pesos_mes",
        "factor_bm_adelantos_tesoro_mes",
        "factor_bm_utilidades_tesoro_mes",
    ]
    for c in cols_req:
        if c not in df.columns:
            df[c] = np.nan

    if "variacion_depositos_gob_nac_mes" not in df.columns:
        if "depositos_gob_nac_bcra_fin" in df.columns:
            df["variacion_depositos_gob_nac_mes"] = df["depositos_gob_nac_bcra_fin"].diff(1)
        else:
            df["variacion_depositos_gob_nac_mes"] = np.nan

    mask_deuda = df["colocaciones_deuda_pesos_mes"].notna() & df["vencimientos_deuda_pesos_mes"].notna()
    df["financiamiento_neto_tesoro_mes"] = np.where(
        mask_deuda,
        df["colocaciones_deuda_pesos_mes"] - df["vencimientos_deuda_pesos_mes"],
        np.nan,
    )
    df["rollover_deuda_pesos_pct"] = np.where(
        mask_deuda & (df["vencimientos_deuda_pesos_mes"] > 0),
        (df["colocaciones_deuda_pesos_mes"] / df["vencimientos_deuda_pesos_mes"]) * 100.0,
        np.nan,
    )

    mask_asist = df["factor_bm_adelantos_tesoro_mes"].notna() & df["factor_bm_utilidades_tesoro_mes"].notna()
    df["asistencia_monetaria_directa_mes"] = np.where(
        mask_asist,
        df["factor_bm_adelantos_tesoro_mes"] + df["factor_bm_utilidades_tesoro_mes"],
        np.nan,
    )

    # Convención de efecto sobre BM: caída de depósitos públicos (+ expansión BM), suba (- absorción BM)
    df["efecto_bm_depositos_gob_nac_mes"] = -df["variacion_depositos_gob_nac_mes"]

    s_fn = df["financiamiento_neto_tesoro_mes"].dropna()
    fuentes_detalle["financiamiento_neto_tesoro"] = {
        "id": "FIN_NETO_TESORO_ARS",
        "nombre_completo": "Financiamiento Neto de Deuda del Tesoro en Pesos (Colocaciones - Vencimientos)",
        "organismo": "MECON · Secretaría de Finanzas",
        "fuente": "Datos Argentina (MECON) / cálculo OPM",
        "universo": "Licitaciones primarias y vencimientos de deuda del Tesoro en pesos",
        "unidad": "Millones de $",
        "moneda": "ARS",
        "frecuencia": "Mensual",
        "clasificacion": "Flujo neto",
        "estado": "ok" if not s_fn.empty else "pendiente",
        "n_obs": int(s_fn.notna().sum()),
        "primera_obs": s_fn.index.min().strftime("%Y-%m-%d") if not s_fn.empty else None,
        "ultima_obs": s_fn.index.max().strftime("%Y-%m-%d") if not s_fn.empty else None,
        "ultimo_valor": round(float(s_fn.iloc[-1]), 2) if not s_fn.empty else None,
        "nota": "Calculado únicamente en meses con colocaciones y vencimientos observados simultáneamente.",
    }
    return df


def calcular_demanda_dinero_ampliada(df: pd.DataFrame, alertas: list) -> pd.DataFrame:
    """Construye M2 real, M3 privado/total real, velocidad de circulación y composición de depósitos."""
    m2_real_raw = df["m2_privado_prom"] / df["ipc_general"]
    df["m2_priv_real"] = (m2_real_raw / m2_real_raw.dropna().iloc[0]) * 100.0 if not m2_real_raw.dropna().empty else np.nan
    df["m2_real_yoy"] = df["m2_priv_real"].pct_change(12, fill_method=None) * 100.0

    # M3 privado en pesos = M2 privado en pesos + Depósitos a plazo fijo privado en pesos (períodos comunes)
    mask_m3_priv = df["m2_privado_prom"].notna() & df["depositos_plazo_privados_pesos_prom"].notna()
    df["m3_privado_pesos_prom"] = np.where(
        mask_m3_priv,
        df["m2_privado_prom"] + df["depositos_plazo_privados_pesos_prom"],
        np.nan,
    )
    m3_priv_real_raw = df["m3_privado_pesos_prom"] / df["ipc_general"]
    df["m3_priv_real"] = (
        (m3_priv_real_raw / m3_priv_real_raw.dropna().iloc[0]) * 100.0 if not m3_priv_real_raw.dropna().empty else np.nan
    )
    df["m3_priv_real_yoy"] = df["m3_priv_real"].pct_change(12, fill_method=None) * 100.0

    m3_tot_real_raw = df["m3_total_pesos_prom"] / df["ipc_general"]
    df["m3_total_real"] = (
        (m3_tot_real_raw / m3_tot_real_raw.dropna().iloc[0]) * 100.0 if not m3_tot_real_raw.dropna().empty else np.nan
    )
    df["m3_total_real_yoy"] = df["m3_total_real"].pct_change(12, fill_method=None) * 100.0

    mask_comp = (
        df["depositos_vista_privados_pesos_prom"].notna()
        & df["depositos_plazo_privados_pesos_prom"].notna()
        & df["depositos_privados_pesos_total_prom"].notna()
        & (df["depositos_privados_pesos_total_prom"] > 0)
    )
    df["share_vista_dep_privados"] = np.where(
        mask_comp,
        (df["depositos_vista_privados_pesos_prom"] / df["depositos_privados_pesos_total_prom"]) * 100.0,
        np.nan,
    )
    df["share_plazo_dep_privados"] = np.where(
        mask_comp,
        (df["depositos_plazo_privados_pesos_prom"] / df["depositos_privados_pesos_total_prom"]) * 100.0,
        np.nan,
    )
    df["ratio_plazo_sobre_vista_priv"] = np.where(
        df["depositos_plazo_privados_pesos_prom"].notna()
        & df["depositos_vista_privados_pesos_prom"].notna()
        & (df["depositos_vista_privados_pesos_prom"] > 0),
        (df["depositos_plazo_privados_pesos_prom"] / df["depositos_vista_privados_pesos_prom"]) * 100.0,
        np.nan,
    )

    if mask_comp.any():
        suma_shares = df.loc[mask_comp, "share_vista_dep_privados"] + df.loc[mask_comp, "share_plazo_dep_privados"]
        fuera_comp = suma_shares[(suma_shares < 90.0) | (suma_shares > 110.0)]
        if not fuera_comp.empty:
            alertas.append(
                f"ADVERTENCIA composición depósitos privados: vista + plazo suma fuera de [90%, 110%] en {len(fuera_comp)} meses."
            )

    vel_m2_raw = df["emae_se"] / df["m2_priv_real"]
    df["velocidad_circulacion_m2"] = (
        (vel_m2_raw / vel_m2_raw.dropna().iloc[0]) * 100.0 if not vel_m2_raw.dropna().empty else np.nan
    )
    df["velocidad_circulacion_proxy"] = df["velocidad_circulacion_m2"]

    vel_m3_raw = df["emae_se"] / df["m3_priv_real"]
    df["velocidad_circulacion_m3"] = (
        (vel_m3_raw / vel_m3_raw.dropna().iloc[0]) * 100.0 if not vel_m3_raw.dropna().empty else np.nan
    )

    m2_emae_raw = df["m2_priv_real"] / df["emae_se"]
    df["m2_sobre_emae"] = (m2_emae_raw / m2_emae_raw.dropna().iloc[0]) * 100.0 if not m2_emae_raw.dropna().empty else np.nan

    m3_emae_raw = df["m3_priv_real"] / df["emae_se"]
    df["m3_sobre_emae"] = (m3_emae_raw / m3_emae_raw.dropna().iloc[0]) * 100.0 if not m3_emae_raw.dropna().empty else np.nan

    emae_yoy = df["emae_se"].pct_change(12, fill_method=None) * 100.0
    df["brecha_remonetizacion_ia"] = df["m2_real_yoy"] - emae_yoy
    df["brecha_remonetizacion_m3_ia"] = df["m3_priv_real_yoy"] - emae_yoy

    return df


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

    # 1.b Índice de Salarios del Sector Privado Registrado (INDEC)
    s_sal_priv, meta_sal_priv = obtener_salarios_privado_registrado_indec(start_date=start_date)
    if not s_sal_priv.empty:
        series_dict["indice_salarios_priv_reg"] = s_sal_priv
    fuentes_detalle["indice_salarios_priv_reg"] = meta_sal_priv
    print(f"[indice_salarios_priv_reg] -> {meta_sal_priv['estado']} ({meta_sal_priv['ultima_obs']})")
    time.sleep(0.15)

    # 1.c Series Fiscales y de Deuda del Tesoro (MECON / Datos Argentina)
    for nombre, cfg in SERIES_FISCAL_MECON_CONFIG.items():
        s, sid, titulo, origen = resolver_datos_gob(
            nombre=nombre,
            ids_candidatos=cfg["ids"],
            query_busqueda=cfg["query"],
            requerir=cfg["requerir"],
            evitar=cfg["evitar"],
            preferir=cfg["preferir"],
            dataset_source_req=cfg.get("dataset_source"),
            start_date=start_date,
            min_obs=12,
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
                "nombre_completo": cfg["query"],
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
            if not s_raw.empty and cfg.get("validar_flujo", False) and es_serie_stock_en_lugar_de_flujo(s_raw, desc_full):
                s_raw = pd.Series(dtype=float)
                origen = f"BLOQUEADO STOCK->FLUJO en fallback DatosGob: '{desc_full}'"
            elif not s_raw.empty:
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
        + [f"{k}_mes" for k in SERIES_FISCAL_MECON_CONFIG.keys()]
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

    # Saldos reales BM y Crédito
    bm_real_raw = df["base_monetaria_prom"] / df["ipc_general"]
    df["bm_real"] = (bm_real_raw / bm_real_raw.dropna().iloc[0]) * 100.0 if not bm_real_raw.dropna().empty else np.nan
    df["bm_real_yoy"] = df["bm_real"].pct_change(12, fill_method=None) * 100.0

    cred_real_raw = df["prestamos_privado_pesos_prom"] / df["ipc_general"]
    df["credito_priv_real"] = (cred_real_raw / cred_real_raw.dropna().iloc[0]) * 100.0 if not cred_real_raw.dropna().empty else np.nan
    df["credito_real_yoy"] = df["credito_priv_real"].pct_change(12, fill_method=None) * 100.0

    # Salario real del sector privado registrado (sin imputación)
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
    df["indice_salarios_registrado"] = df["indice_salarios_priv_reg"]
    df["salario_real_registrado"] = df["salario_real_priv_reg"]
    df["salario_real_registrado_yoy"] = df["salario_real_priv_reg_yoy"]
    df["salario_real"] = df["salario_real_priv_reg"]

    # Ampliación de demanda de dinero (M2 real, M3 privado/total real, velocidad y composición de depósitos)
    df = calcular_demanda_dinero_ampliada(df, alertas_previas)

    # Depósitos del Gobierno Nacional y otros en BCRA + canal fiscal ampliado
    df["depositos_tesoro_bcra_prom"] = df["depositos_gob_nac_bcra_prom"]
    df["depositos_tesoro_bcra_fin"] = df["depositos_gob_nac_bcra_fin"]
    df["multiplicador_m2"] = df["m2_privado_fin"] / df["base_monetaria_fin"]
    df["colchon_tesoro_bm"] = (df["depositos_gob_nac_bcra_fin"] / df["base_monetaria_fin"]) * 100.0
    df["variacion_depositos_gob_nac_mes"] = df["depositos_gob_nac_bcra_fin"].diff(1)
    df["variacion_depositos_tesoro_mes"] = df["variacion_depositos_gob_nac_mes"]
    df = calcular_canal_fiscal_ampliado(df, fuentes_detalle)

    # Ratio préstamos / depósitos privados en períodos comunes
    df = calcular_ratio_prestamos_depositos(df, fuentes_detalle, alertas_previas)
    df["prestamos_sobre_m2"] = (df["prestamos_privado_pesos_prom"] / df["m2_privado_prom"]) * 100.0

    # Tasas reales unificadas por instrumento y horizonte REM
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
    df["tasa_real_mensual_anualizada"] = df["tamar_real_mensual_tna"]
    df["tasa_real_ma3"] = df["tamar_real_ma3_tna"]
    df["tasa_real_interanual"] = df["tamar_real_interanual"]
    df["tasa_real_exante"] = df["tamar_real_exante_12m"]

    # Brecha cambiaria CCL y MEP (%)
    for col_fx in ["tc_ccl_prom", "tc_ccl_fin", "tc_mep_prom", "tc_mep_fin"]:
        if col_fx not in df.columns:
            df[col_fx] = np.nan
        df[col_fx] = pd.to_numeric(df[col_fx], errors="coerce")
    df["brecha_ccl"] = ((df["tc_ccl_prom"] / df["tc_mayorista_prom"]) - 1.0) * 100.0
    df["brecha_mep"] = ((df["tc_mep_prom"] / df["tc_mayorista_prom"]) - 1.0) * 100.0

    # Tipo de cambio real: ITCRM oficial vs. TCR bilateral EE.UU. vs. TC deflactado por IPC local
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

    # Precios relativos Bienes / Servicios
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

    # Conciliación estricta de Base Monetaria sin imputación por cero
    df = conciliar_base_monetaria(df, alertas_previas)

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
        ("stock_reg_monetaria_fin", "Saldo fin de mes de instrumentos de regulación monetaria (LEFI / Pases)", "Stock fin de mes", "Millones de $", "ARS", "Stock", "BCRA", "BCRA", fuentes_detalle.get("stock_reg_monetaria", {}).get("id", ""), _rango_obs("stock_reg_monetaria"), "Variable de stock; nunca se suma como flujo de BM"),
        ("indice_salarios_priv_reg", "Índice de salarios del sector privado registrado", "Serie oficial INDEC", "Índice (Oct 2016=100)", "ARS", "Índice", "Trabajadores privados registrados (SIPA)", "INDEC", fuentes_detalle.get("indice_salarios_priv_reg", {}).get("id", ""), _rango_obs("indice_salarios_priv_reg"), "Excluye sector público y no registrado"),
        ("salario_real_priv_reg", "Salario real del sector privado registrado", "(Sal_priv_reg / IPC) base 100", "Índice (Inicio=100)", "ARS constantes", "Índice", "Trabajadores privados registrados (SIPA)", "INDEC", fuentes_detalle.get("indice_salarios_priv_reg", {}).get("id", ""), _rango_obs("indice_salarios_priv_reg"), "Calculado solo en meses con ambos datos sin imputación"),
        ("resultado_primario_spn_mes", "Resultado fiscal primario del Sector Público Nacional (base caja)", "Ingresos - Gastos primarios", "Millones de $", "ARS", "Flujo", "SPN base caja", "MECON · Hacienda", fuentes_detalle.get("resultado_primario_spn", {}).get("id", ""), _rango_obs("resultado_primario_spn"), "+ superávit / - déficit primario"),
        ("resultado_financiero_spn_mes", "Resultado fiscal financiero del Sector Público Nacional (base caja)", "Resultado primario - Intereses netos", "Millones de $", "ARS", "Flujo", "SPN base caja", "MECON · Hacienda", fuentes_detalle.get("resultado_financiero_spn", {}).get("id", ""), _rango_obs("resultado_financiero_spn"), "+ superávit / - déficit financiero"),
        ("colocaciones_deuda_pesos_mes", "Colocaciones de deuda del Tesoro en pesos (valor efectivo)", "Suma mensual adjudicada", "Millones de $", "ARS", "Flujo", "Licitaciones Tesoro en pesos", "MECON · Finanzas", fuentes_detalle.get("colocaciones_deuda_pesos", {}).get("id", ""), _rango_obs("colocaciones_deuda_pesos"), "Valor efectivo colocado"),
        ("vencimientos_deuda_pesos_mes", "Vencimientos de deuda del Tesoro en pesos", "Suma mensual de servicios", "Millones de $", "ARS", "Flujo", "Servicios deuda Tesoro en pesos", "MECON · Finanzas", fuentes_detalle.get("vencimientos_deuda_pesos", {}).get("id", ""), _rango_obs("vencimientos_deuda_pesos"), "Capital + intereses vencidos en pesos"),
        ("financiamiento_neto_tesoro_mes", "Financiamiento neto del Tesoro en pesos", "Colocaciones - Vencimientos", "Millones de $", "ARS", "Flujo neto", "Deuda Tesoro en pesos", "MECON / OPM", "FIN_NETO_TESORO_ARS", _rango_obs("financiamiento_neto_tesoro"), "Calculado solo si colocaciones y vencimientos están observados"),
        ("rollover_deuda_pesos_pct", "Tasa de refinanciamiento (rollover) de deuda en pesos", "(Colocaciones / Vencimientos) * 100", "%", "Adimensional (%)", "Ratio", "Deuda Tesoro en pesos", "MECON / OPM", "FIN_NETO_TESORO_ARS", _rango_obs("financiamiento_neto_tesoro"), "100% indica refinanciamiento exacto de vencimientos"),
        ("depositos_gob_nac_bcra_fin", "Depósitos del Gobierno Nacional y otros en BCRA (fin de mes)", "Saldo fin de mes en pesos", "Millones de $", "ARS", "Stock", "BCRA — Gobierno Nacional y otros entes públicos nacionales", "BCRA", fuentes_detalle.get("depositos_gob_nac_bcra", {}).get("id", ""), _rango_obs("depositos_gob_nac_bcra"), "Incluye Tesoro y otros organismos públicos nacionales"),
        ("colchon_tesoro_bm", "Depósitos Gobierno Nacional y otros en BCRA / Base Monetaria", "Dep_Gob_Nac_fin / BM_fin * 100", "%", "Adimensional (%)", "Ratio", "Stocks fin de mes", "BCRA", fuentes_detalle.get("depositos_gob_nac_bcra", {}).get("id", ""), _rango_obs("depositos_gob_nac_bcra"), "Proporción de saldos públicos en pesos respecto de la BM"),
        ("variacion_depositos_gob_nac_mes", "Variación mensual de depósitos del Gobierno Nacional y otros en BCRA", "Dep_Gob_Nac_fin(t) - Dep_Gob_Nac_fin(t-1)", "Millones de $", "ARS", "Flujo derivado", "Stock fin de mes", "BCRA", fuentes_detalle.get("depositos_gob_nac_bcra", {}).get("id", ""), _rango_obs("depositos_gob_nac_bcra"), "+ aumento de depósitos (absorción BM) / - caída (expansión BM)"),
        ("m2_priv_real", "M2 Privado deflactado por IPC Nacional", "(M2_priv_prom / IPC) base 100", "Índice (Inicio=100)", "ARS constantes", "Índice", "Sector privado no financiero", "BCRA / INDEC", "DERIVADA", "2018-01-01 - vigente", "Promedio mensual deflactado"),
        ("m3_privado_pesos_prom", "Agregado monetario M3 privado en pesos", "M2_privado_prom + Dep_plazo_priv_prom", "Millones de $", "ARS", "Stock", "Sector privado no financiero", "BCRA / OPM", "DERIVADA", "2018-01-01 - vigente", "Circulante público + total depósitos privados en pesos"),
        ("m3_priv_real", "M3 Privado en pesos deflactado por IPC Nacional", "(M3_priv_prom / IPC) base 100", "Índice (Inicio=100)", "ARS constantes", "Índice", "Sector privado no financiero", "BCRA / INDEC", "DERIVADA", "2018-01-01 - vigente", "Promedio mensual deflactado"),
        ("m3_total_real", "M3 Total en pesos deflactado por IPC Nacional", "(M3_total_prom / IPC) base 100", "Índice (Inicio=100)", "ARS constantes", "Índice", "Total economía (público + privado)", "BCRA / INDEC", fuentes_detalle.get("m3_total_pesos", {}).get("id", ""), _rango_obs("m3_total_pesos"), "Promedio mensual deflactado"),
        ("share_vista_dep_privados", "Participación de depósitos a la vista en total depósitos privados en pesos", "(Dep_vista_priv / Dep_total_priv) * 100", "%", "Adimensional (%)", "Ratio", "Sector privado no financiero", "BCRA / OPM", "DERIVADA", "2018-01-01 - vigente", "Componente transaccional de los depósitos privados"),
        ("share_plazo_dep_privados", "Participación de depósitos a plazo fijo en total depósitos privados en pesos", "(Dep_plazo_priv / Dep_total_priv) * 100", "%", "Adimensional (%)", "Ratio", "Sector privado no financiero", "BCRA / OPM", "DERIVADA", "2018-01-01 - vigente", "Componente de ahorro remunerado de los depósitos privados"),
        ("velocidad_circulacion_m2", "Velocidad de circulación proxy de M2 privado real", "(EMAE_se / M2_priv_real) base 100", "Índice (Inicio=100)", "Adimensional", "Ratio", "Actividad física / saldos reales", "BCRA / INDEC", "DERIVADA", "2018-01-01 - vigente", "Indicador descriptivo de rotación de saldos transaccionales"),
        ("velocidad_circulacion_m3", "Velocidad de circulación proxy de M3 privado real", "(EMAE_se / M3_priv_real) base 100", "Índice (Inicio=100)", "Adimensional", "Ratio", "Actividad física / saldos amplios reales", "BCRA / INDEC", "DERIVADA", "2018-01-01 - vigente", "Indicador descriptivo de rotación de liquidez amplia"),
        ("prestamos_sobre_depositos_privados", "Préstamos sector privado en $ / Depósitos sector privado en $", "Prestamos_priv_prom / Dep_priv_prom * 100", "%", "Adimensional (%)", "Ratio", "Sector privado no financiero", "BCRA", "RATIO_PREST_DEP_PRIV", _rango_obs("prestamos_sobre_depositos_privados"), fuentes_detalle.get("prestamos_sobre_depositos_privados", {}).get("nota", "")),
        ("tamar_real_exante_12m", "Tasa efectiva anual TAMAR vs. REM 12m (NaN sin REM)", "((1+i_ea)/(1+rem_12m)-1)*100", "% EA", "ARS constantes", "Tasa real ex ante", "TAMAR / REM 12m", "BCRA", "DERIVADA", "Según REM", "Horizonte homogéneo de 12 meses sin sustitución por inflación pasada"),
        ("tamar_real_exante_1m_tea", "Tasa efectiva mensual TAMAR vs. REM 1m anualizada como TEA", "(((1+i_m)/(1+rem_1m))^12 - 1)*100", "% TEA", "ARS constantes", "Tasa real ex ante", "TAMAR / REM 1m", "BCRA", "DERIVADA", "Según REM", "Horizonte homogéneo de 1 mes sin sustitución por inflación pasada"),
        ("factor_bm_externo_mes", "Variación mensual de BM explicada por sector externo (+ expansión / - absorción)", "Suma flujos mensuales", "Millones de $", "ARS", "Flujo", "BCRA", "BCRA", fuentes_detalle.get("factor_bm_externo", {}).get("id", ""), _rango_obs("factor_bm_externo"), "Convención: + expansión / - absorción"),
        ("factor_bm_adelantos_tesoro_mes", "Variación mensual de BM por adelantos transitorios al Tesoro (+ expansión)", "Suma flujos mensuales", "Millones de $", "ARS", "Flujo", "BCRA / Tesoro", "BCRA", fuentes_detalle.get("factor_bm_adelantos_tesoro", {}).get("id", ""), _rango_obs("factor_bm_adelantos_tesoro"), "Solo adelantos transitorios"),
        ("factor_bm_utilidades_tesoro_mes", "Variación mensual de BM por transferencias de utilidades al Tesoro (+ expansión)", "Suma flujos mensuales", "Millones de $", "ARS", "Flujo", "BCRA / Tesoro", "BCRA", fuentes_detalle.get("factor_bm_utilidades_tesoro", {}).get("id", ""), _rango_obs("factor_bm_utilidades_tesoro"), "Transferencias de utilidades"),
        ("factor_bm_bcra_mes", "Variación mensual de BM por operaciones con el sistema financiero (+ expansión / - absorción)", "Suma flujos mensuales", "Millones de $", "ARS", "Flujo", "BCRA", "BCRA", fuentes_detalle.get("factor_bm_bcra", {}).get("id", ""), _rango_obs("factor_bm_bcra"), "Excluye saldos/stocks de LEFI"),
        ("factor_bm_otros_mes", "Residual de conciliación de BM (solo si conciliacion_bm_completa=True)", "dBM - (Ext + Tesoro + BCRA)", "Millones de $", "ARS", "Flujo residual", "BCRA", "ETL OPM", "N/A", "Según disponibilidad", "NaN cuando falta algún factor primario"),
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
        "factor_bm_utilidades_tesoro_mes",
        "factor_bm_bcra_mes",
        "suma_factores_identificados_mes",
        "factor_bm_otros_mes",
        "cobertura_factores_bm",
        "utilidades_incluidas_conciliacion",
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
            {
                "version_metodologia": VERSION_METODOLOGIA,
                "regimenes": REGIMENES_MONETARIOS,
            },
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
