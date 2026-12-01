import json
import requests
import pandas as pd
import numpy as np
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ==============================================================================
# 1. EXTRACCIÓN (EXTRACT)
# ==============================================================================

def fetch_datos_gob(series_ids: list, start_date: str = "2018-01-01") -> pd.DataFrame:
    ids_str = ",".join(series_ids)
    url = (
        f"https://apis.datos.gob.ar/series/api/series/"
        f"?ids={ids_str}&start_date={start_date}&limit=1000&format=csv"
    )
    df = pd.read_csv(url, parse_dates=["indice_tiempo"], index_col="indice_tiempo")
    df.index = df.index.to_period("M").to_timestamp()
    return df

def fetch_bcra_variable(id_variable: int, desde: str, hasta: str) -> pd.Series:
    url = f"https://api.bcra.gob.ar/estadisticas/v3.0/monetarias/{id_variable}"
    params = {"desde": desde, "hasta": hasta, "limit": 3000}
    resp = requests.get(url, params=params, verify=False, timeout=20)
    resp.raise_for_status()
    
    data = resp.json().get("results", [])
    if not data:
        return pd.Series(dtype=float)
    df = pd.DataFrame(data)
    df["fecha"] = pd.to_datetime(df["fecha"])
    df = df.set_index("fecha").sort_index()
    return df["valor"].astype(float)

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
    
    df_indec = fetch_datos_gob(list(IDS_DATOS_GOB.values()), start_date=start_date)
    df_indec = df_indec.rename(columns={v: k for k, v in IDS_DATOS_GOB.items()})
    
    bcra_mensual = {}
    for nombre, var_id in IDS_BCRA_DIARIAS.items():
        try:
            serie_diaria = fetch_bcra_variable(var_id, desde=start_date, hasta=hoy)
            if not serie_diaria.empty:
                bcra_mensual[f"{nombre}_prom"] = serie_diaria.resample("MS").mean()
                bcra_mensual[f"{nombre}_fin"] = serie_diaria.resample("MS").last()
        except Exception as e:
            print(f"Advertencia en variable BCRA {nombre} (ID {var_id}): {e}")
            
    df_bcra = pd.DataFrame(bcra_mensual)
    df = df_indec.join(df_bcra, how="outer")
    
    # Saldos reales (Base 100 al inicio de la serie)
    ipc_base = df["ipc_general"] / df["ipc_general"].dropna().iloc[0] * 100
    df["m2_priv_real"] = (df["m2_privado_prom"] / ipc_base) * 100
    df["bm_real"] = (df["base_monetaria_prom"] / ipc_base) * 100
    
    # Brecha remonetización vs. actividad (p.p. interanuales)
    df["brecha_remonetizacion_ia"] = (
        df["m2_priv_real"].pct_change(12) - df["emae_se"].pct_change(12)
    ) * 100
    
    # Multiplicador monetario y tasas
    df["multiplicador_m2"] = df["m2_privado_fin"] / df["base_monetaria_fin"]
    df["spread_tasas"] = df["tasa_adelantos_prom"] - df["tasa_plazo_fijo_prom"]
    
    pi_ia = df["ipc_general"].pct_change(12)
    df["tasa_activa_real_expost"] = (
        ((1 + df["tasa_adelantos_prom"] / 100) / (1 + pi_ia)) - 1
    ) * 100
    
    # Salarios, precios relativos y pass-through móvil a 6 meses
    df["salario_real"] = (df["indice_salarios"] / df["ipc_general"]) * 100
    df["ratio_bienes_servicios"] = df["ipc_bienes"] / df["ipc_servicios"]
    
    var_tc_6m = df["tc_mayorista_prom"].pct_change(6)
    df["passthrough_bienes_6m"] = df["ipc_bienes"].pct_change(6) / var_tc_6m
    df["passthrough_servicios_6m"] = df["ipc_servicios"].pct_change(6) / var_tc_6m
    
    return df

# ==============================================================================
# 3. EXPORTACIÓN (LOAD)
# ==============================================================================

if __name__ == "__main__":
    panel = build_observatorio_dataset(start_date="2018-01-01")
    
    # Archivos para investigación en Python / Stata
    panel.to_parquet("opm_base_maestra.parquet")
    panel.reset_index().rename(columns={"index": "fecha"}).to_stata(
        "opm_series_svar.dta", write_index=False, version=118
    )
    
    # Archivo JSON para consumo directo del tablero web
    df_web = panel.reset_index().rename(columns={"index": "fecha"})
    df_web["fecha"] = df_web["fecha"].dt.strftime("%Y-%m-%d")
    df_web = df_web.replace({np.nan: None})
    
    payload = {
        "updated_at": pd.Timestamp.now(tz="America/Argentina/Buenos_Aires").strftime("%Y-%m-%d %H:%M ART"),
        "data": df_web.to_dict(orient="records")
    }
    
    with open("opm_tablero.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
