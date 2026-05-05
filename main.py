
from eda import load_and_clean, run_eda, _plot_eda
from modelacion import run_clustering, run_predictive_model
data_path= "dataset_prueba_adherencia.csv"
def main():
    print("Adherencia a tratamientos")
    
    # Carga y limpieza
    df = load_and_clean(data_path)
    
    # EDA
    run_eda(df)
    _plot_eda(df)
    
    df = run_clustering(df)
    
    run_predictive_model(df)
    
    print("Ejecución completa")


if __name__ == "__main__":
    main()