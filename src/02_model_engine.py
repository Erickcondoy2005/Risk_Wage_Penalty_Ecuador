"""
=============================================================================
SCRIPT  : 02_model_engine.py
OBJETIVO: Estimación Econométrica (ROBUST ENGINE)
NOTA    : Migración a SKLEARN para corregir 'Perfect Separation' usando 
          Regularización L2 (Ridge).
=============================================================================
"""
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from pathlib import Path
import pickle

BASE_DIR = Path(__file__).resolve().parents[3]
PROC_DIR = BASE_DIR / "01_Data" / "Processed" / "PJ_Risk_Wage_Penalty"
OUTPUT_DIR = BASE_DIR / "04_Outputs" / "PJ_Risk_Wage_Penalty"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_model():
    print("⚙️ [ENGINE] Iniciando motor econométrico (Modo: Sklearn Robust)...")
    
    # 1. Carga
    df = pd.read_parquet(PROC_DIR / "BDD_Final_Model_Py.parquet")
    
    # 2. OLS (Benchmarks - Statsmodels sigue siendo rey aquí)
    print("   -> Estimando OLS Benchmarks...")
    m_ols_simple = smf.ols("ln_wage ~ trabajo_expuesto", data=df).fit(cov_type='HC1')
    
    # Definimos fórmula de controles para OLS
    formula_controls = "ln_wage ~ trabajo_expuesto + mujer + edad + edad_sq + educ_sup + pareja + urbano"
    m_ols_control = smf.ols(formula_controls, data=df).fit(cov_type='HC1')

    # 3. PSM (Causal Inference - Sklearn Implementation)
    print("   -> Estimando PSM (Logit L2 Regularized + Shuffle)...")
    
    # Preparar Matrices X e y para Sklearn
    # Nota: Sklearn no acepta fórmulas tipo string, pasamos las columnas directas
    X_cols = ['mujer', 'edad', 'edad_sq', 'educ_sup', 'pareja', 'urbano']
    X = df[X_cols]
    y = df['trabajo_expuesto']

    # ESTIMACIÓN ROBUSTA: LogisticRegression con penalidad L2
    # C=1e5: Regularización suave (simula Stata pero evita explosión numérica)
    # solver='lbfgs': Algoritmo estándar, rápido y robusto.
    logit_model = LogisticRegression(penalty='l2', C=1e5, solver='lbfgs', max_iter=2000, random_state=42)
    logit_model.fit(X, y)
    
    # Generar Scores
    # decision_function = Linear Predictor (XB) -> Ideal para matching
    # predict_proba = Probabilidad (0-1) -> Ideal para gráficos
    df['pscore_linear'] = logit_model.decision_function(X)
    df['pscore_prob'] = logit_model.predict_proba(X)[:, 1]

    # Matching con Shuffle (Tie-breaking)
    treat_df = df[df['trabajo_expuesto'] == 1].copy().reset_index(drop=True)
    control_df = df[df['trabajo_expuesto'] == 0].copy().sample(frac=1, random_state=42).reset_index(drop=True)

    # Nearest Neighbor sobre Linear Score
    nbrs = NearestNeighbors(n_neighbors=1, algorithm='ball_tree').fit(control_df[['pscore_linear']])
    distances, indices = nbrs.kneighbors(treat_df[['pscore_linear']])

    # C. Calcular ATT
    matched_y = control_df.iloc[indices.flatten()]['ln_wage'].values
    att_val = np.mean(treat_df['ln_wage'].values - matched_y)

    # 4. Serializar
    results = {
        "ols_simple": m_ols_simple.params['trabajo_expuesto'],
        "ols_control": m_ols_control.params['trabajo_expuesto'],
        "psm_att": att_val,
        "n_obs": len(df),
        "data_viz": df[['trabajo_expuesto', 'pscore_prob']]
    }
    
    with open(OUTPUT_DIR / "model_results.pkl", "wb") as f:
        pickle.dump(results, f)
        
    print(f"✅ Modelado finalizado. ATT Causal: {att_val:.4f}")
    
    # Verificación de cordura en consola
    if att_val > 0:
        print("⚠️ ALERTA: El ATT sigue positivo. Revisa la codificación del tratamiento.")
    else:
        print("✅ VALIDACIÓN: Signo negativo consistente con teoría (-).")

if __name__ == "__main__":
    run_model()