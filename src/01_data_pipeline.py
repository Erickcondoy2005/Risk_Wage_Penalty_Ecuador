"""
=============================================================================
SCRIPT  : 01_data_pipeline.py
OBJETIVO: ETL (Extracción, Transformación y Carga) - Réplica Stata
=============================================================================
"""
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Configuración de Rutas
BASE_DIR = Path(__file__).resolve().parents[3]
RAW_DIR = BASE_DIR / "01_Data" / "Raw" / "PJ_Risk_Wage_Penalty"
PROC_DIR = BASE_DIR / "01_Data" / "Processed" / "PJ_Risk_Wage_Penalty"
PROC_DIR.mkdir(parents=True, exist_ok=True)

def run_etl():
    print(f"🚀 [ETL] Iniciando procesamiento de datos...")
    
    # 1. Carga (Busca en carpeta del proyecto o fallback a raíz)
    input_file = RAW_DIR / "BDDenemdu_personas_2024_anual.dta"
    if not input_file.exists():
        input_file = BASE_DIR / "01_Data" / "Raw" / "BDDenemdu_personas_2024_anual.dta"
        
    df = pd.read_stata(input_file, convert_categoricals=False)
    df.columns = df.columns.str.lower()
    
    # 2. Filtros Stata
    df = df[df['condact'] == 1].copy() # Solo ocupados
    if 'p03' in df.columns: df.rename(columns={'p03': 'edad'}, inplace=True)
    df = df[(df['edad'] >= 18) & (df['edad'] <= 65)]

    # 3. Ingeniería de Variables
    # Tratamiento (1=Calle, 0=Oficina)
    conds = [df['p46'].isin([3,4,5]), df['p46'].isin([1,6,9])]
    df['trabajo_expuesto'] = np.select(conds, [1, 0], default=np.nan)

    # Outcome (Log Wage)
    df['ing_laboral'] = df['ingrl']
    mask_valid = (df['ing_laboral'] > 0) & (df['ing_laboral'].notna())
    df.loc[~mask_valid, 'ing_laboral'] = np.nan
    df['ln_wage'] = np.log(df['ing_laboral'])

    # Controles
    df['mujer'] = (df['p02'] == 2).astype(int)
    df['educ_sup'] = (df['p10a'] >= 8).astype(int)
    df['pareja'] = df['p06'].isin([1, 5]).astype(int)
    df['edad_sq'] = df['edad'] ** 2
    df['urbano'] = (df['area'] == 1).astype(int)

    # 4. Limpieza Final (Listwise Deletion para consistencia con Stata)
    vars_model = ['ln_wage', 'trabajo_expuesto', 'mujer', 'edad', 'edad_sq', 'educ_sup', 'pareja', 'urbano']
    df_clean = df.dropna(subset=vars_model).copy()

    # 5. Exportar
    output_file = PROC_DIR / "BDD_Final_Model_Py.parquet"
    df_clean[vars_model].to_parquet(output_file, index=False)
    print(f"✅ ETL Completo. Dataset ({len(df_clean)} obs) guardado en: {output_file.name}")

if __name__ == "__main__":
    run_etl()