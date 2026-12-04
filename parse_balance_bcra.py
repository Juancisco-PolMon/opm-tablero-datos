import io
import os
import re
import ssl
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import urllib3
from requests.adapters import HTTPAdapter

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

OUTPUT_CSV = Path("balance_bcra_pasivos_usd.csv")
DOWNLOAD_DIR = Path("balances_bcra_raw")

# Patrones flexibles para identificar rubros en el Balance Semanal del BCRA
PATRONES_RUBROS = {
    "encajes_usd_bcra_fin": [
        r"cuentas\s+corrientes.*moneda\s+extranjera",
        r"encajes.*moneda\s+extranjera",
        r"dep[oó]sitos.*moneda\s+extranjera.*entidades",
    ],
    "swap_china_usd_fin": [
        r"swap.*monedas",
        r"convenio.*cr[eé]dito\s+rec[ií]proco|aladi",
        r"pasivos.*moneda\s+extranjera.*banco\s+central",
    ],
    "depositos_tesoro_usd_fin": [
        r"dep[oó]sitos.*gobierno\s+nacional.*moneda\s+extranjera",
        r"dep[oó]sitos.*sector\s+p[uú]blico.*moneda\s+extranjera",
    ],
    "otros_pasivos_usd_cp_fin": [
        r"otros\s+pasivos.*moneda\s+extranjera",
        r"organismos\s+internacionales.*moneda\s+extranjera",
        r"t[ií]tulos\s+emitidos.*moneda\s+extranjera",
    ],
}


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
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
            "Accept": "*/*",
        }
    )
    adapter = LegacyTLSAdapter(max_retries=2)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


SESSION = crear_sesion()


def _limpiar_num(val) -> float | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    txt = str(val).strip()
    if not txt or txt in {"-", "—", "n/d", "N/D"}:
        return None
    negativo = False
    if txt.startswith("(") and txt.endswith(")"):
        negativo = True
        txt = txt[1:-1].strip()
    # Formato argentino: 1.234.567,89 -> 1234567.89
    if "," in txt and "." in txt:
        txt = txt.replace(".", "").replace(",", ".")
    elif "," in txt:
        txt = txt.replace(",", ".")
    txt = re.sub(r"[^0-9.\-]", "", txt)
    try:
        num = float(txt)
        return -abs(num) if negativo else num
    except ValueError:
        return None


def _extraer_fecha_y_tc(texto_o_df: str) -> tuple[str | None, float | None]:
    fecha_iso = None
    m_date = re.search(r"(\d{1,2})[/-](\d{1,2})[/-](20\d{2})", texto_o_df)
    if m_date:
        d, m, y = int(m_date.group(1)), int(m_date.group(2)), int(m_date.group(3))
        try:
            fecha_iso = datetime(y, m, d).strftime("%Y-%m-%d")
        except ValueError:
            pass

    tc = None
    m_tc = re.search(r"(?:tipo\s+de\s+cambio|tc\s+referencia|a\s*3500)[^\d]{0,25}(\d+[.,]\d+)", texto_o_df, re.IGNORECASE)
    if m_tc:
        tc = _limpiar_num(m_tc.group(1))
    return fecha_iso, tc


def _buscar_en_lineas(lineas: list[str], tc: float | None, escala_a_millones_usd: float = 1.0) -> dict:
    hallazgos = {k: None for k in PATRONES_RUBROS}
    for linea in lineas:
        l_norm = re.sub(r"\s+", " ", linea.lower()).strip()
        for campo, patrones in PATRONES_RUBROS.items():
            if hallazgos[campo] is not None:
                continue
            if any(re.search(pat, l_norm) for pat in patrones):
                nums = [_limpiar_num(tok) for tok in re.findall(r"\(?-?\d[\d.,]*\)?", linea)]
                nums = [n for n in nums if n is not None and abs(n) > 10]
                if nums:
                    val_raw = nums[-1]
                    # Si el balance viene expresado en pesos y no en millones de USD, dividimos por TC
                    val_usd = (val_raw / tc) if (tc and tc > 0 and escala_a_millones_usd == 1.0 and abs(val_raw) > 500_000) else val_raw
                    hallazgos[campo] = round(abs(val_usd) * escala_a_millones_usd, 2)
    return hallazgos


def parsear_archivo_excel(path: Path) -> dict | None:
    try:
        xls = pd.ExcelFile(path)
    except Exception:
        return None

    lineas = []
    meta_texto = []
    for hoja in xls.sheet_names:
        try:
            df_h = xls.parse(hoja, header=None)
        except Exception:
            continue
        for _, row in df_h.iterrows():
            vals = [str(x).strip() for x in row.tolist() if pd.notna(x) and str(x).strip()]
            if not vals:
                continue
            linea = " | ".join(vals)
            lineas.append(linea)
            meta_texto.append(linea)

    fecha_iso, tc = _extraer_fecha_y_tc("\n".join(meta_texto[:40]))
    if not fecha_iso:
        return None

    datos = _buscar_en_lineas(lineas, tc=tc)
    datos["fecha"] = pd.to_datetime(fecha_iso).to_period("M").to_timestamp().strftime("%Y-%m-%d")
    return datos


def parsear_archivo_pdf(path: Path) -> dict | None:
    try:
        import pypdf  # opcional si está instalado
    except ImportError:
        return None

    try:
        reader = pypdf.PdfReader(str(path))
        texto_total = "\n".join((p.extract_text() or "") for p in reader.pages)
    except Exception:
        return None

    fecha_iso, tc = _extraer_fecha_y_tc(texto_total[:3000])
    if not fecha_iso:
        return None

    lineas = [ln for ln in texto_total.splitlines() if ln.strip()]
    datos = _buscar_en_lineas(lineas, tc=tc)
    datos["fecha"] = pd.to_datetime(fecha_iso).to_period("M").to_timestamp().strftime("%Y-%m-%d")
    return datos


def descubrir_y_descargar_balances(max_archivos: int = 8) -> list[Path]:
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    descargados = []
    urls_indice = [
        "https://www.bcra.gob.ar/PublicacionesEstadisticas/Estado_contable_semanal.asp",
        "https://www.bcra.gob.ar/PublicacionesEstadisticas/Balances_semanales.asp",
    ]
    enlaces = []
    for u_idx in urls_indice:
        try:
            r = SESSION.get(u_idx, timeout=20, verify=False)
            if r.status_code == 200:
                found = re.findall(r'href=["\']([^"\']+\.(?:xls|xlsx|pdf))["\']', r.text, re.IGNORECASE)
                for href in found:
                    full = href if href.startswith("http") else f"https://www.bcra.gob.ar{href if href.startswith('/') else '/' + href}"
                    if full not in enlaces:
                        enlaces.append(full)
        except Exception:
            continue

    for url_f in enlaces[:max_archivos]:
        fname = os.path.basename(url_f.split("?")[0])
        dest = DOWNLOAD_DIR / fname
        try:
            if not dest.exists():
                rf = SESSION.get(url_f, timeout=25, verify=False)
                if rf.status_code == 200 and len(rf.content) > 1000:
                    dest.write_bytes(rf.content)
            if dest.exists():
                descargados.append(dest)
        except Exception:
            continue

    # También incluir archivos locales que el usuario haya dejado en balances_bcra_raw/
    for local_f in sorted(DOWNLOAD_DIR.glob("*")):
        if local_f.suffix.lower() in {".xls", ".xlsx", ".pdf"} and local_f not in descargados:
            descargados.append(local_f)

    return descargados


def main():
    rutas = [Path(arg) for arg in sys.argv[1:] if Path(arg).exists()]
    if not rutas:
        rutas = descubrir_y_descargar_balances()

    nuevas_filas = []
    for p in rutas:
        ext = p.suffix.lower()
        parsed = parsear_archivo_excel(p) if ext in {".xls", ".xlsx"} else parsear_archivo_pdf(p) if ext == ".pdf" else None
        if parsed and any(v is not None for k, v in parsed.items() if k != "fecha"):
            nuevas_filas.append(parsed)

    columnas = [
        "fecha",
        "encajes_usd_bcra_fin",
        "swap_china_usd_fin",
        "depositos_tesoro_usd_fin",
        "otros_pasivos_usd_cp_fin",
        "obligaciones_fmi_oos_12m_fin",
        "bopreal_servicios_12m_fin",
    ]

    if OUTPUT_CSV.exists():
        df_hist = pd.read_csv(OUTPUT_CSV)
    else:
        df_hist = pd.DataFrame(columns=columnas)

    for col in columnas:
        if col not in df_hist.columns:
            df_hist[col] = np.nan

    if nuevas_filas:
        df_new = pd.DataFrame(nuevas_filas)
        for col in columnas:
            if col not in df_new.columns:
                df_new[col] = np.nan
        df_new = df_new[columnas]
        df_comb = pd.concat([df_hist, df_new], ignore_index=True)
        df_comb["fecha"] = pd.to_datetime(df_comb["fecha"]).dt.to_period("M").dt.to_timestamp()
        df_comb = df_comb.sort_values("fecha")
        df_comb = df_comb.groupby("fecha", as_index=False).last()
        df_comb["fecha"] = df_comb["fecha"].dt.strftime("%Y-%m-%d")
        df_comb[columnas].to_csv(OUTPUT_CSV, index=False)
        print(f"[OK] Actualizado {OUTPUT_CSV} con {len(nuevas_filas)} archivo(s) parseado(s). Total filas: {len(df_comb)}")
    else:
        df_hist[columnas].to_csv(OUTPUT_CSV, index=False)
        print(
            f"[AVISO] No se detectaron nuevos balances parseables automáticamente. "
            f"Asegurate de tener 'xlrd'/'openpyxl' (para XLS/XLSX) o 'pypdf' (para PDF), "
            f"o colocá archivos en '{DOWNLOAD_DIR}/' y ejecutá: python parse_balance_bcra.py"
        )


if __name__ == "__main__":
    main()
