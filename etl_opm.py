import io
import ssl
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
        ctx.options |= getattr(ssl, "OP_LEGACY_SERVER_CONNECT", 0x4)
        kwargs["ssl_context"] = ctx
        return super().init_poolmanager(*args, **kwargs)

session = requests.Session()
session.mount("https://", LegacySSLAdapter())
session.headers.update(HEADERS)

# ==============================================================================
# 1. EXTRACCIÓN ROBUSTA (EXTRACT)
# ==============================================================================

def fetch_datos_gob_individual(nombre: str, series_id: str, start_date: str = "2018-01-01") -> pd.Series:
    url = (
        f"https://apis.datos.gob.ar/series/api/series/"
        f"?ids={series_id}&start_date={start_date}&limit=1000&format=csv"
    )
    resp = session.get(url, timeout=25)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), parse_dates=["indice_tiempo"], index_col="indice_tiempo")
    df.index = df.index.to_period("M").to_timestamp()
    serie = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    serie.name = nombre
    print(f"[OK] INDEC/DatosGob - {nombre}: {serie.dropna().shape[0]} obs (último: {serie.last_valid_index()})")
    return serie

def fetch_bcra_variable(nombre: str, id_variable: int, desde: str, hasta: str) -> pd.Series:
    last_resp = None
    for version in ("v3.0", "v4.0"):
        url = f"https://api.bcra.gob.ar/estadisticas/{version}/monetarias/{id_variable}"
        params = {"desde": desde, "hasta": hasta, "limit": 3000}
        resp = session.get(url, params=params, timeout=25)
        last_resp = resp
        if resp.status_code == 200:
            data = resp.json().get("results", [])
            if not data:
                return pd.Series(dtype=float)
            df = pd.DataFrame(data)
            df["fecha"] = pd.to_datetime(df["fecha"])
            df = df.set_index("fecha").sort_index()
            serie = pd.to_numeric(df["valor"], errors="coerce")
            print(f"[OK] BCRA ({version}) - {nombre}: {serie.dropna().shape[0]} días (último: {serie.last_valid_index()})")
            return serie
    if last_resp is not None:
        last_resp.raise_for_status()
    return pd.Series(dtype=float)

IDS_DATOS_GOB = {
    "emae_se": "143.3_NO_PR_2004_A_31",
    "ipc_general": "148.3_INIVELNAL_DICI_M_26",
    "ipc_bienes": "148.3_IBIENESNAL_DICI_M_24",
    "ipc_servicios": "148.3_ISERVICNAL_DICI_M_27",
    "indice_salarios": "149.1_TL_INDICI_0_M_26"
}

IDS_BCRA_DIARIAS = {
    "base_monetaria": 15,
    "reservas_brutas": 1,
    "m2_privado": 109,
    "tasa_adelantos": 13,
    "tasa_plazo_fijo": 12,
    "tc_mayorista": 5,
    "itcrm": 162
}

# ==============================================================================
# 2. TRANSFORMACIÓN Y CÁLCULO DE INDICADORES PUENTE (TRANSFORM)
# ==============================================================================

def build_observatorio_dataset(start_date: str = "2018-01-01") -> pd.DataFrame:
    hoy = pd.Timestamp.today().strftime("%Y-%m-%d")

    indec_series = []
    for nombre, sid in IDS_DATOS_GOB.items():
        try:
            indec_series.append(fetch_datos_gob_individual(nombre, sid, start_date=start_date))
        except Exception as e:
            print(f"[ERROR] INDEC {nombre} ({sid}): {e}")

    df_indec = pd.concat(indec_series, axis=1) if indec_series else pd.DataFrame()

    bcra_mensual = {}
    for nombre, var_id in IDS_BCRA_DIARIAS.items():
        try:
            serie_diaria = fetch_bcra_variable(nombre, var_id, desde=start_date, hasta=hoy)
            if not serie_diaria.empty:
                bcra_mensual[f"{nombre}_prom"] = serie_diaria.resample("MS").mean()
                bcra_mensual[f"{nombre}_fin"] = serie_diaria.resample("MS").last()
        except Exception as e:
            print(f"[ERROR] BCRA {nombre} (ID {var_id}): {e}")

    df_bcra = pd.DataFrame(bcra_mensual)

    if df_indec.empty and df_bcra.empty:
        raise RuntimeError("No se pudo descargar ninguna serie de INDEC ni del BCRA.")

    df = df_indec.join(df_bcra, how="outer") if not df_indec.empty else df_bcra
    df.index.name = "fecha"

    columnas_base = list(IDS_DATOS_GOB.keys()) + [
        f"{k}_{s}" for k in IDS_BCRA_DIARIAS for s in ("prom", "fin")
    ]
    for col in columnas_base:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    ipc_validos = df["ipc_general"].dropna()
    if not ipc_validos.empty:
        ipc_base = df["ipc_general"] / ipc_validos.iloc[0] * 100
        df["m2_priv_real"] = (df["m2_privado_prom"] / ipc_base) * 100
        df["bm_real"] = (df["base_monetaria_prom"] / ipc_base) * 100
    else:
        df["m2_priv_real"] = np.nan
        df["bm_real"] = np.nan

    df["brecha_remonetizacion_ia"] = (
        df["m2_priv_real"].pct_change(12, fill_method=None)
        - df["emae_se"].pct_change(12, fill_method=None)
    ) * 100

    df["multiplicador_m2"] = df["m2_privado_fin"] / df["base_monetaria_fin"]
    df["spread_tasas"] = df["tasa_adelantos_prom"] - df["tasa_plazo_fijo_prom"]

    pi_ia = df["ipc_general"].pct_change(12, fill_method=None)
    df["tasa_activa_real_expost"] = (
        ((1 + df["tasa_adelantos_prom"] / 100) / (1 + pi_ia)) - 1
    ) * 100

    df["salario_real"] = (df["indice_salarios"] / df["ipc_general"]) * 100
    df["ratio_bienes_servicios"] = df["ipc_bienes"] / df["ipc_servicios"]

    var_tc_6m = df["tc_mayorista_prom"].pct_change(6, fill_method=None)
    df["passthrough_bienes_6m"] = df["ipc_bienes"].pct_change(6, fill_method=None) / var_tc_6m
    df["passthrough_servicios_6m"] = df["ipc_servicios"].pct_change(6, fill_method=None) / var_tc_6m

    df = df.replace([np.inf, -np.inf], np.nan)
    return df

# ==============================================================================
# 3. EXPORTACIÓN (LOAD)
# ==============================================================================

if __name__ == "__main__":
    panel = build_observatorio_dataset(start_date="2018-01-01")

    # Exportar Parquet y Stata (asegurando float64 para evitar fallos por columnas vacías)
    panel.to_parquet("opm_base_maestra.parquet")
    df_stata = panel.astype("float64").reset_index()
    df_stata.to_stata("opm_series_svar.dta", write_index=False, version=118)

    # Exportar JSON limpio para tablero web (convierte NaN en null estricto)
    df_web = panel.reset_index()
    df_web["fecha"] = df_web["fecha"].dt.strftime("%Y-%m-%d")
    df_web = df_web.astype(object).where(pd.notnull(df_web), None)

    payload = {
        "updated_at": pd.Timestamp.now(tz="America/Argentina/Buenos_Aires").strftime("%Y-%m-%d %H:%M ART"),
        "data": df_web.to_dict(orient="records")
    }

    with open("opm_tablero.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)

    print(f"[FINALIZADO] Filas exportadas: {len(df_web)}")
    with open("opm_tablero.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
