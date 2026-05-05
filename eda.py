import pandas as pd
import numpy as np

data_path= "dataset_prueba_adherencia.csv"


def load_and_clean(path: str) -> pd.DataFrame:
    
    df = pd.read_csv(path, sep=";")
    
    # Convertir a numérico
    for col in ["dosis_actual", "imc_actual", "hba1c_ultimo"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        
    # Convertir fechas
    for col in ["fecha_recepcion", "fecha_inicio_tratamiento"]:
        df[col] = pd.to_datetime(df[col], format="%d.%m.%Y", errors="coerce")
        
    print("Data set cargado")
    
    return df

#ANALISIS EXPLORATORIO#

import pandas as pd
import numpy as np

def run_eda(df: pd.DataFrame) -> None:
    print("Estadísticas descriptivas\n")
   
    # Resumen general
    num_cols = df.select_dtypes(include=np.number).columns.drop(
        [col for col in ["id_paciente", "abandono_30d"] if col in df.columns],
        errors="ignore"
    )
    print(df[num_cols].describe().round(2).to_string(), "\n")
    
    # Valores nulos
    null_pct = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
    print("Valores nulos (%)\n")
    print(null_pct[null_pct > 0].round(1).to_string(), "\n")
    
    # Target
    print("Distribución del target (abandono_30d)\n")
    print(df["abandono_30d"].value_counts().to_string(), "\n")
    
    # Abandono por categorías
    cat_cols = ["unidad_negocio", "perfil_paciente", "barrera",
                "estado_tratamiento", "genero", "canal"]
    
    print("Tasa de abandono por categoría\n")
    
    for col in cat_cols:
        if col in df.columns:
            stats = (
                df.groupby(col)["abandono_30d"]
                .agg(tasa="mean", n="count")
                .sort_values("tasa", ascending=False)
                .round(3)
            )
            print(f"\n--- {col} ---")
            print(stats.to_string())
    
    # ================================
    # Correlaciones lineales con target
    # ================================
    print("\nCorrelaciones con abandono_30d\n")
    
    corr = df.select_dtypes(include=np.number).corr(numeric_only=True)
    
    if "abandono_30d" in corr.columns:
        corr_target = corr["abandono_30d"].drop("abandono_30d").sort_values(ascending=False)
        print(corr_target.round(3).to_string())
    else:
        print("No se encontró la variable abandono_30d en columnas numéricas")
    
    # =======================================
    # Abandono por semana de tratamiento
    # =======================================
    if "semana_tratamiento" in df.columns:
        print("\nAbandono por semana de tratamiento\n")
        
        abandono_semana = (
            df.groupby("semana_tratamiento")["abandono_30d"]
            .agg(tasa="mean", n="count")
            .sort_index()
            .round(3)
        )
        
        print(abandono_semana.to_string())
        
    else:
        print("\nNo existe la columna 'semana_tratamiento'")
        

#visualizaciones#

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas import DataFrame

def _plot_eda(df: DataFrame) -> None:
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("EDA análisis de paciente", fontsize=16)
    
    # =========================
    # 1. Distribución del target
    # =========================
    ax = axes[0, 0]
    counts = df["abandono_30d"].value_counts().sort_index()
    labels = ["No Abandona (0)", "Abandona (1)"]
    
    bars = ax.bar(labels, counts.values)
    ax.set_title("Distribución del target")
    
    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 3,
                str(v),
                ha='center')
    
    # =========================
    # 2. Abandono por unidad de negocio
    # =========================
    ax = axes[0, 1]
    if "unidad_negocio" in df.columns:
        stats = (
            df.groupby("unidad_negocio")["abandono_30d"]
            .mean()
            .sort_values(ascending=False)
        )
        stats.plot(kind="bar", ax=ax)
        ax.set_title("Tasa de abandono por unidad")
        ax.set_ylabel("Tasa")
    
    # =========================
    # 3. Perfil del paciente
    # =========================
    ax = axes[0, 2]
    if "perfil_paciente" in df.columns:
        stats = (
            df.groupby("perfil_paciente")["abandono_30d"]
            .mean()
            .sort_values(ascending=False)
        )
        stats.plot(kind="bar", ax=ax)
        ax.set_title("Tasa de abandono por perfil")
    
    # =========================
    # 4. Correlaciones con el target
    # =========================
    ax = axes[1, 0]
    
    num_cols = df.select_dtypes(include=np.number).columns.drop(
        [col for col in ["id_paciente", "abandono_30d"] if col in df.columns],
        errors="ignore"
    )
    
    if "abandono_30d" in df.columns:
        corrs = df[num_cols.tolist() + ["abandono_30d"]].corr()["abandono_30d"] \
            .drop("abandono_30d") \
            .sort_values(ascending=False)
        
        corrs.plot(kind="bar", ax=ax)
        ax.set_title("Correlación con abandono")
    
    # =========================
    # 5. Abandono por semana de tratamiento
    # =========================
    ax = axes[1, 1]
    if "semana_tratamiento" in df.columns:
        stats = (
            df.groupby("semana_tratamiento")["abandono_30d"]
            .mean()
        )
        stats.plot(ax=ax)
        ax.set_title("Abandono por semana")
        ax.set_ylabel("Tasa")
    
    # =========================
    # 6. IMC vs abandono (ejemplo numérico)
    # =========================
    ax = axes[1, 2]
    if "imc_actual" in df.columns:
        ax.scatter(df["imc_actual"], df["abandono_30d"], alpha=0.3)
        ax.set_title("IMC vs abandono")
        ax.set_xlabel("IMC")
    
    plt.tight_layout()
    plt.savefig("eda_graficas.png")
    plt.show()