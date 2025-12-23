"""
=============================================================================
SCRIPT  : 03_reporting.py
OBJETIVO: Generación de Entregables (Tablas y Gráficos Quant Standard)
=============================================================================
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]
OUTPUT_DIR = BASE_DIR / "04_Outputs" / "PJ_Risk_Wage_Penalty"

# Paleta Estándar Quant
COLOR_CONTROL = "#000080" # Navy
COLOR_TRATADO = "#800000" # Maroon
sns.set_style("whitegrid")

def generate_report():
    print("📊 [REPORTING] Generando artefactos visuales...")
    
    # 1. Cargar Cerebro
    pkl_path = OUTPUT_DIR / "model_results.pkl"
    if not pkl_path.exists():
        print("❌ Ejecuta el engine primero.")
        return
    with open(pkl_path, "rb") as f:
        res = pickle.load(f)

    # 2. Renderizar Tabla 4 (Consola)
    print("\n" + "="*65)
    print(f"TABLA 4: EFECTO CAUSAL DE LA INSEGURIDAD (Replicación Python)")
    print("="*65)
    print(f"{'Modelo':<25} | {'Coeficiente':<12} | {'Interpretación'}")
    print("-" * 65)
    print(f"{'(1) OLS Naive':<25} | {res['ols_simple']:.4f}       | {res['ols_simple']*100:.1f}% Penalización Bruta")
    print(f"{'(2) OLS Controlado':<25} | {res['ols_control']:.4f}       | {res['ols_control']*100:.1f}% Con Observables")
    print(f"{'(3) PSM (ATT Causal)':<25} | {res['psm_att']:.4f}       | {res['psm_att']*100:.1f}% Efecto Neto")
    print("-" * 65)
    print(f"Observaciones: {res['n_obs']:,}")
    print("="*65 + "\n")

    # 3. Renderizar Figura 3 (Soporte Común)
    df_viz = res['data_viz']
    plt.figure(figsize=(10, 6))
    
    # Curvas de Densidad
    sns.kdeplot(data=df_viz[df_viz['trabajo_expuesto']==0], x='pscore_prob', 
                fill=True, color=COLOR_CONTROL, alpha=0.3, label='Protegido (Control)', linewidth=2)
    sns.kdeplot(data=df_viz[df_viz['trabajo_expuesto']==1], x='pscore_prob', 
                fill=True, color=COLOR_TRATADO, alpha=0.3, label='Expuesto (Tratamiento)', linewidth=2)
    
    plt.title('Zona de Soporte Común (Common Support)', fontsize=14, fontweight='bold')
    plt.xlabel('Probabilidad Estimada (Propensity Score)', fontsize=12)
    plt.ylabel('Densidad', fontsize=12)
    plt.legend(loc='upper right')
    
    # Guardar
    out_img = OUTPUT_DIR / "Fig3_Common_Support.png"
    plt.savefig(out_img, dpi=300, bbox_inches='tight')
    print(f"🖼️ Gráfico guardado: {out_img.name}")

if __name__ == "__main__":
    generate_report()