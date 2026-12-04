import numpy as np
import pandas as pd

from etl_opm import (
    REGIMENES_MONETARIOS,
    calcular_canal_fiscal_ampliado,
    calcular_demanda_dinero_ampliada,
    calcular_ratio_prestamos_depositos,
    calcular_tasas_reales_completas,
    conciliar_base_monetaria,
    es_serie_stock_en_lugar_de_flujo,
    validar_panel,
)


def test_factor_bcra_rechaza_stock_lefi_por_estadistica_y_descriptor():
    idx = pd.date_range("2025-01-01", periods=60, freq="D")
    saldo_lefi = pd.Series(np.linspace(10_000_000, 12_500_000, 60), index=idx)

    assert es_serie_stock_en_lugar_de_flujo(saldo_lefi, "Operaciones con el sistema financiero")
    assert es_serie_stock_en_lugar_de_flujo(pd.Series([10.0, -5.0, 2.0]), "Saldo LEFI en cartera")

    flujo_genuino = pd.Series(np.sin(np.linspace(0, 12, 60)) * 500_000, index=idx)
    assert not es_serie_stock_en_lugar_de_flujo(
        flujo_genuino, "Factores de explicación de la BM - Operaciones con el sistema financiero"
    )


def test_conciliacion_bm_no_imputa_cero_ni_distorsiona_residual():
    idx = pd.date_range("2026-01-01", periods=3, freq="MS")
    df = pd.DataFrame(
        {
            "base_monetaria_fin": [1000.0, 1200.0, 1500.0],
            "factor_bm_externo_mes": [np.nan, 150.0, 200.0],
            "factor_bm_adelantos_tesoro_mes": [np.nan, 0.0, np.nan],  # Faltante en marzo
            "factor_bm_bcra_mes": [np.nan, -30.0, 50.0],
        },
        index=idx,
    )
    alertas = []
    res = conciliar_base_monetaria(df, alertas)

    assert np.isclose(res.loc["2026-02-01", "variacion_bm_mes"], 200.0)
    assert np.isclose(res.loc["2026-02-01", "factor_bm_otros_mes"], 80.0)
    assert res.loc["2026-02-01", "estado_conciliacion_bm"] == "completa"

    assert pd.isna(res.loc["2026-03-01", "factor_bm_otros_mes"])
    assert res.loc["2026-03-01", "estado_conciliacion_bm"] == "incompleta"
    assert res.loc["2026-03-01", "factores_bm_faltantes"] == "factor_bm_adelantos_tesoro_mes"


def test_ratio_prestamos_depositos_solo_periodos_comunes():
    idx = pd.date_range("2026-06-01", periods=4, freq="MS")
    df = pd.DataFrame(
        {
            "prestamos_privado_pesos_prom": [400.0, 440.0, 480.0, 520.0],
            "depositos_privados_pesos_total_prom": [1000.0, 1100.0, np.nan, np.nan],
            "prestamos_privado_pesos_fin": [410.0, 450.0, 490.0, 530.0],
            "depositos_privados_pesos_total_fin": [1025.0, 1125.0, np.nan, np.nan],
        },
        index=idx,
    )
    fuentes = {}
    alertas = []
    res = calcular_ratio_prestamos_depositos(df, fuentes, alertas)

    assert np.isclose(res.loc["2026-06-01", "prestamos_sobre_depositos_privados"], 40.0)
    assert np.isclose(res.loc["2026-07-01", "prestamos_sobre_depositos_privados"], 40.0)
    assert pd.isna(res.loc["2026-08-01", "prestamos_sobre_depositos_privados"])
    assert pd.isna(res.loc["2026-09-01", "prestamos_sobre_depositos_privados"])
    assert fuentes["prestamos_sobre_depositos_privados"]["meses_excluidos_por_desfase"] == 2


def test_rem_horizonte_homogeneo_y_sin_sustitucion():
    idx = pd.date_range("2026-01-01", periods=2, freq="MS")
    tna = pd.Series([36.0, 36.0], index=idx)  # i_m = 3%
    ipc = pd.Series([100.0, 102.0], index=idx)
    rem_12m = pd.Series([30.0, np.nan], index=idx)
    rem_1m = pd.Series([2.5, np.nan], index=idx)

    res = calcular_tasas_reales_completas(tna, ipc, "tamar", rem_12m_pct=rem_12m, rem_1m_pct=rem_1m)

    esperado_12m = ((1.03**12) / 1.30 - 1.0) * 100.0
    esperado_1m_tea = (((1.03 / 1.025) ** 12) - 1.0) * 100.0

    assert np.isclose(res.loc["2026-01-01", "tamar_real_exante_12m"], esperado_12m)
    assert np.isclose(res.loc["2026-01-01", "tamar_real_exante_1m_tea"], esperado_1m_tea)
    assert pd.isna(res.loc["2026-02-01", "tamar_real_exante_12m"])
    assert pd.isna(res.loc["2026-02-01", "tamar_real_exante_1m_tea"])


def test_regimenes_monetarios_estructura_y_fuentes():
    campos_requeridos = {
        "id",
        "inicio",
        "fin",
        "titulo",
        "instrumento_principal",
        "tasa_referencia",
        "encajes",
        "regimen_cambiario",
        "mecanismo_esterilizacion",
        "fuente_oficial",
    }
    assert len(REGIMENES_MONETARIOS) >= 9
    for reg in REGIMENES_MONETARIOS:
        assert campos_requeridos.issubset(reg.keys())
        assert reg["inicio"] <= reg["fin"]
        assert len(reg["fuente_oficial"].strip()) > 5


def test_canal_fiscal_sin_imputacion_por_cero():
    idx = pd.date_range("2026-01-01", periods=3, freq="MS")
    df = pd.DataFrame(
        {
            "colocaciones_deuda_pesos_mes": [1000.0, 1200.0, 1500.0],
            "vencimientos_deuda_pesos_mes": [800.0, np.nan, 1000.0],
            "factor_bm_adelantos_tesoro_mes": [0.0, 100.0, np.nan],
            "factor_bm_utilidades_tesoro_mes": [0.0, np.nan, 50.0],
            "variacion_depositos_gob_nac_mes": [200.0, -150.0, np.nan],
        },
        index=idx,
    )
    fuentes = {}
    res = calcular_canal_fiscal_ampliado(df, fuentes)

    assert np.isclose(res.loc["2026-01-01", "financiamiento_neto_tesoro_mes"], 200.0)
    assert np.isclose(res.loc["2026-01-01", "rollover_deuda_pesos_pct"], 125.0)
    assert pd.isna(res.loc["2026-02-01", "financiamiento_neto_tesoro_mes"])
    assert pd.isna(res.loc["2026-02-01", "rollover_deuda_pesos_pct"])
    assert np.isclose(res.loc["2026-01-01", "efecto_bm_depositos_gob_nac_mes"], -200.0)


def test_demanda_dinero_m3_velocidad_y_composicion():
    idx = pd.date_range("2026-01-01", periods=2, freq="MS")
    df = pd.DataFrame(
        {
            "m2_privado_prom": [1000.0, 1200.0],
            "m3_total_pesos_prom": [1800.0, 2100.0],
            "depositos_vista_privados_pesos_prom": [600.0, 720.0],
            "depositos_plazo_privados_pesos_prom": [400.0, 480.0],
            "depositos_privados_pesos_total_prom": [1000.0, 1200.0],
            "ipc_general": [100.0, 120.0],
            "emae_se": [150.0, 150.0],
        },
        index=idx,
    )
    alertas = []
    res = calcular_demanda_dinero_ampliada(df, alertas)

    assert np.isclose(res.loc["2026-01-01", "m3_privado_pesos_prom"], 1400.0)
    assert np.isclose(res.loc["2026-02-01", "m3_privado_pesos_prom"], 1680.0)
    assert np.isclose(res.loc["2026-01-01", "share_vista_dep_privados"], 60.0)
    assert np.isclose(res.loc["2026-01-01", "share_plazo_dep_privados"], 40.0)
    assert np.isclose(res.loc["2026-01-01", "velocidad_circulacion_m2"], 100.0)
    assert np.isclose(res.loc["2026-02-01", "velocidad_circulacion_m2"], 100.0)
    assert len(alertas) == 0


def test_validar_panel_detecta_desvio_identidad_bm():
    idx = pd.date_range("2026-01-01", periods=2, freq="MS")
    df = pd.DataFrame(
        {
            "conciliacion_bm_completa": [False, True],
            "variacion_bm_mes": [np.nan, 500.0],
            "suma_factores_identificados_mes": [np.nan, 300.0],
            "factor_bm_otros_mes": [np.nan, 100.0],  # Desvío intencional de 100
        },
        index=idx,
    )
    alertas = validar_panel(df, {})
    assert any("ERROR identidad conciliacion_bm" in a for a in alertas)
