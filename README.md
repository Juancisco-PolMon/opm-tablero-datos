# opm-tablero-datos
Indicadores de  política monetaria.
# Observatorio de Política Monetaria (OPM)

Sistema automatizado de extracción, validación, procesamiento y visualización de series monetarias, cambiarias, financieras y de precios de la República Argentina (2018–presente).

- **Tablero publicado:** https://juancisco-polmon.github.io/opm-tablero-datos/
- **Versión metodológica:** `3.0.0`
- **Frecuencia de actualización:** Lunes a viernes vía GitHub Actions (`actualizar_opm.yml`).

---

## 1. Propósito y principios metodológicos

El OPM organiza el seguimiento de la política monetaria argentina en cuatro ejes analíticos:
1. **Tesoro y Liquidez:** creación y absorción de Base Monetaria, colchón de depósitos del Gobierno Nacional en el BCRA y evolución real de los agregados monetarios ($M_2$ privado y Base Monetaria).
2. **Tasas y Canal del Crédito:** tasas nominales de referencia (TAMAR pura sin empalme artificial, adelantos en cuenta corriente), tasas reales ex-post (distinguiendo anualización lineal TNA equivalente vs. capitalización efectiva anual TEA) y ratio préstamos/depósitos del sector privado no financiero.
3. **Reservas y Sector Externo:** reservas internacionales brutas, reservas netas auditadas (criterio balance BCRA vs. criterio operativo FMI), tipo de cambio mayorista (Com. A 3500), brechas financieras (CCL / MEP), ITCRM y tipo de cambio real bilateral Argentina–EE.UU.
4. **Precios y Actividad:** IPC Nacional (Nivel General, Bienes y Servicios), precios relativos bienes/servicios, salarios reales del sector privado registrado y actividad económica (EMAE desestacionalizado).

El observatorio distingue explícitamente entre:
- **Hecho observado:** serie primaria descargada de organismo oficial con identificador y fecha de corte.
- **Indicador construido:** cociente, deflactación o tasa real calculada con fórmula documentada.
- **Interpretación económica:** lectura analítica sujeta a supuestos explícitos.

---

## 2. Fuentes de datos

- **Banco Central de la República Argentina (BCRA):** API pública de Estadísticas Monetarias (`v4.0` / `v3.0`) para Base Monetaria, M2 privado, depósitos y préstamos del sector privado no financiero en pesos, depósitos del Gobierno Nacional, reservas internacionales, TAMAR, adelantos en cuenta corriente, tipo de cambio Com. A 3500, ITCRM y factores de explicación de la Base Monetaria.
- **INDEC / Portal Datos Argentina (`apis.datos.gob.ar`):** EMAE desestacionalizado, IPC Nacional (Nivel General, Bienes y Servicios) e Índice de Salarios del Sector Privado Registrado.
- **Federal Reserve Economic Data (FRED / BLS):** Índice de Precios al Consumidor de Estados Unidos (`CPIAUCSL`) para el cálculo del tipo de cambio real bilateral Argentina–EE.UU.
- **Mercado financiero (`ArgentinaDatos`):** cotizaciones históricas de cierre vendedor de Dólar Contado con Liquidación (CCL) y Dólar MEP.

---

## 3. Estructura del repositorio

```text
├── .github/workflows/
│   └── actualizar_opm.yml       # Pipeline CI/CD de actualización automática
├── etl_opm.py                   # Extracción TLS verificada, validación y exportación
├── index.html                   # Interfaz web del tablero y glosario metodológico
├── opm_tablero.json             # Dataset consolidado y metadatos de auditoría para la web
├── opm_base_maestra.parquet     # Panel mensual completo en formato Apache Parquet
├── opm_series_svar.dta          # Panel numérico exportado para Stata (versión 118)
├── diccionario_variables.csv    # Catálogo con definición, fórmula, unidad y universo
└── README.md                    # Documentación técnica y guía de reproducción
