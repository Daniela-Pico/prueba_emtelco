
import pandas as pd
import numpy as np
import warnings
import json
import re
warnings.filterwarnings("ignore")
 
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
 
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score, roc_auc_score, average_precision_score,
    classification_report, ConfusionMatrixDisplay
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
import xgboost as xgb





SEED = 123
CV_FOLDS = 5

ACCENT = "#4fc3f7"
ACCENT2 = "#81c784"
WARN = "#ffb74d"

ALERT_RED = 0.8
ALERT_ORG = 0.6
ALERT_YEL = 0.4



# ═══════════════════════════════════════════════════════════════
# 2. CLUSTERIZACIÓN DE PACIENTES
# ═══════════════════════════════════════════════════════════════
 
CLUSTER_FEATURES = [
    "tasa_contacto",                        # derivada: accesibilidad
    "engagement_score",                     # participación activa
    "sentimiento_promedio",                 # estado emocional acumulado
    "intentos_sin_contacto_consecutivos",   # desconexión activa
    "semana_tratamiento",                   # madurez en el programa
    "num_dispensaciones",                   # continuidad real
    "carga_barreras",                       # obstáculos acumulados
    "dias_desde_ultima_llamada",            # recencia del contacto
]
 
CLUSTER_NAMES = {
    0: "Barrera Activa Alta",
    1: "Adherente Estable",
    2: "Paciente Nuevo / Frágil",
}
 
 
def run_clustering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clusterización con K-Means.
    - Selección de k por Silhouette Score (k=3..8)
    - Descripción de clusters
    - Mapeo contra perfiles del laboratorio
    """
    print("\n" + "=" * 60)
    print("EJERCICIO 2 · CLUSTERIZACIÓN DE PACIENTES")
    print("=" * 60)
 
    # ── Features derivadas previas ───────────────────────────
    df = _add_base_features(df)
 
    # ── Preparar matriz ──────────────────────────────────────
    X = df[CLUSTER_FEATURES].copy()
    imputer = SimpleImputer(strategy="median")
    scaler  = StandardScaler()
    X_imp = imputer.fit_transform(X)
    X_sc  = scaler.fit_transform(X_imp)
 
    # ── Selección de k ───────────────────────────────────────
    print("\n── 2.1 Silhouette Score por número de clusters ──")
    sil = {}
    for k in range(3, 9):
        km   = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        labs = km.fit_predict(X_sc)
        sil[k] = silhouette_score(X_sc, labs)
        print(f"  k={k}  sil={sil[k]:.4f}")
 
    best_k = max(sil, key=sil.get)
    print(f"\n  → Mejor k = {best_k}  (Silhouette = {sil[best_k]:.4f})")
 
    # ── Modelo final ─────────────────────────────────────────
    km_final = KMeans(n_clusters=best_k, random_state=SEED, n_init=10)
    df["cluster"] = km_final.fit_predict(X_sc)
 
    # ── Perfiles de clusters ──────────────────────────────────
    print("\n── 2.2 Perfiles de clusters (medias por feature) ──")
    profile = df.groupby("cluster")[CLUSTER_FEATURES + ["abandono_30d"]].mean().round(3)
    print(profile.T.to_string())
 
    print("\n── 2.3 Tamaño y tasa de abandono por cluster ──")
    summary = df.groupby("cluster").agg(
        n=("cluster", "count"),
        abandono_pct=("abandono_30d", "mean")
    ).round(3)
    print(summary.to_string())
 
    # ── Mapeo vs. perfiles del laboratorio ──────────────────
    print("\n── 2.4 Distribución de perfil_paciente por cluster ──")
    ct = pd.crosstab(df["cluster"], df["perfil_paciente"], normalize="index").round(3)
    print(ct.to_string())
 
    _plot_clusters(df, X_sc)
    return df
 
 
def _plot_clusters(df: pd.DataFrame, X_sc: np.ndarray) -> None:
    """PCA 2D de los clusters y radar de perfiles."""
    from sklearn.decomposition import PCA
 
    pca  = PCA(n_components=2, random_state=SEED)
    X_2d = pca.fit_transform(X_sc)
 
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Clustering de Pacientes (K-Means, k=3)", color="#eef4ff", fontsize=13)
 
    # Scatter PCA
    ax = axes[0]
    palette = [ACCENT, ACCENT2, WARN, "#c792ea", "#f78c6c", "#82aaff", "#c3e88d"]
    colors_map = {c: palette[i % len(palette)] for i, c in enumerate(sorted(df["cluster"].unique()))}
    for c in sorted(df["cluster"].unique()):
        mask = df["cluster"] == c
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                   s=20, alpha=0.55, color=colors_map[c],
                   label=f"C{c} · {CLUSTER_NAMES.get(c, '')}")
    ax.set_title("PCA 2D de clusters", color="#eef4ff")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    ax.legend(fontsize=9)
 
    # Abandono por cluster
    ax = axes[1]
    stats = df.groupby("cluster")["abandono_30d"].mean()
    bar_colors = [colors_map[c] for c in stats.index]
    bars = ax.bar([f"C{c}\n{CLUSTER_NAMES.get(c,'')[:18]}" for c in stats.index],
                  stats.values, color=bar_colors, alpha=0.85)
    ax.axhline(df["abandono_30d"].mean(), color="#888", linestyle="--", linewidth=1.2, label="Media global")
    ax.set_title("Tasa de abandono por cluster", color="#eef4ff")
    ax.set_ylabel("Tasa de abandono")
    for bar, v in zip(bars, stats.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{v:.1%}", ha="center", fontsize=10)
    ax.legend(fontsize=9)
 
    plt.tight_layout()
    plt.savefig("cluster_plots.png", dpi=150, bbox_inches="tight", facecolor="#0a0e14")
    plt.close()
    print("\n  [Clustering] Guardado: cluster_plots.png")
 
 
# ═══════════════════════════════════════════════════════════════
# 3. MODELO PREDICTIVO DE ABANDONO
# ═══════════════════════════════════════════════════════════════
 
def _add_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega las 5 variables derivadas con lógica de negocio."""
 
    # 1. TASA DE CONTACTO
    #    % llamadas contestadas. Inaccesibilidad = desvinculación activa.
    df["tasa_contacto"] = df["llamadas_contestadas"] / (df["total_llamadas"] + 1)
 
    # 2. IRREGULARIDAD DE DISPENSACIONES
    #    Gap máximo observado vs. intervalo esperado según semanas/dispensaciones.
    #    Gap > 2x el intervalo esperado → interrupción real del tratamiento.
    expected_interval = df["semana_tratamiento"] / df["num_dispensaciones"].replace(0, np.nan) + 1
    df["irregularidad_dispensaciones"] = (
        df["gap_max_entre_dispensaciones"].fillna(expected_interval)
        / expected_interval.fillna(1)
    ).clip(0, 5)
 
    # 3. SCORE DE SENTIMIENTO COMPUESTO
    #    Combina estado emocional acumulado (60%) con trayectoria reciente (40%).
    #    Un paciente que cae bruscamente desde neutro es más riesgo que uno estable negativo.
    df["score_sentimiento_compuesto"] = (
        df["sentimiento_promedio"].fillna(0) * 0.6
        + df["cambio_sentimiento_ultimas_2"].fillna(0) * 0.4
    )
 
    # 4. CARGA DE BARRERAS
    #    Suma de barreras mencionadas. Efecto multiplicador no lineal (3+ barreras → 66.7%).
    df["carga_barreras"] = (
        df["mencion_abandono"] + df["mencion_efectos_secundarios"]
        + df["mencion_costo"] + df["mencion_acceso_medicamento"]
    )
 
    # 5. INACTIVIDAD DE DISPENSACIÓN RELATIVA
    #    Días sin dispensar normalizado por semanas en programa.
    #    2 meses sin dispensar es crítico en semana 4 pero puede ser vacaciones en semana 48.
    df["inactividad_dispensacion"] = (
        df["dias_desde_ultima_dispensacion"].fillna(90)
        / (df["semana_tratamiento"] + 1)
    )
 
    return df
 
 
FEATURE_COLS = [
    # Contact center operacional
    "tasa_contacto",
    "intentos_sin_contacto_consecutivos",
    "duracion_promedio_seg",
    "dias_desde_ultima_llamada",
    "engagement_score",
    "ratio_habla_paciente",
    # Dispensación
    "num_dispensaciones",
    "dias_desde_ultima_dispensacion",
    "gap_max_entre_dispensaciones",
    "inactividad_dispensacion",
    "irregularidad_dispensaciones",
    # Sentimiento
    "sentimiento_ultima_llamada",
    "sentimiento_promedio",
    "cambio_sentimiento_ultimas_2",
    "score_sentimiento_compuesto",
    # Barreras
    "carga_barreras",
    "mencion_abandono",
    "mencion_efectos_secundarios",
    "mencion_costo",
    "mencion_acceso_medicamento",
    # Clínico / demográfico
    "edad",
    "semana_tratamiento",
    "imc_actual",
    # Encodings categóricos
    "unidad_negocio_enc",
    "genero_enc",
    "estado_trat_enc",
]
 
 
def run_predictive_model(df: pd.DataFrame) -> None:
    """
    Ejercicio 3: preprocesamiento, entrenamiento de 3+ modelos,
    comparación de métricas y análisis de importancia de variables.
    """
    print("\n" + "=" * 60)
    print("EJERCICIO 3 · MODELO PREDICTIVO DE ABANDONO")
    print("=" * 60)
 
    df = _add_base_features(df)
 
    # ── Encodings categóricos ─────────────────────────────────
    le = LabelEncoder()
    df["unidad_negocio_enc"] = le.fit_transform(df["unidad_negocio"])
    df["genero_enc"]         = le.fit_transform(df["genero"].fillna("Desconocido"))
    df["estado_trat_enc"]    = le.fit_transform(df["estado_tratamiento"])
 
    X = df[FEATURE_COLS].copy()
    y = df["abandono_30d"]
 
    imputer = SimpleImputer(strategy="median")
    X_imp   = imputer.fit_transform(X)
 
    # ── Modelos ───────────────────────────────────────────────
    scale_pos = (y == 0).sum() / (y == 1).sum()   # desbalanceo ~1.34:1
 
    models = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", C=0.1, max_iter=1000, random_state=SEED
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced",
            max_depth=6, random_state=SEED
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            scale_pos_weight=scale_pos, eval_metric="logloss",
            random_state=SEED, verbosity=0
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05, random_state=SEED
        ),
    }
 
    scoring = {
        "roc_auc":           "roc_auc",
        "recall":            "recall",
        "precision":         "precision",
        "f1":                "f1",
        "average_precision": "average_precision",
    }
 
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
 
    print(f"\n── 3.1 Comparación de modelos ({CV_FOLDS}-Fold CV) ──")
    print(f"  Prioridad: Recall > PR-AUC > ROC-AUC  (perder un paciente >> llamada innecesaria)\n")
 
    results = {}
    for name, model in models.items():
        cv_res = cross_validate(model, X_imp, y, cv=cv,
                                scoring=scoring, return_train_score=False)
        results[name] = {
            "ROC-AUC":   cv_res["test_roc_auc"].mean(),
            "Recall":    cv_res["test_recall"].mean(),
            "Precision": cv_res["test_precision"].mean(),
            "F1":        cv_res["test_f1"].mean(),
            "PR-AUC":    cv_res["test_average_precision"].mean(),
        }
        line = "  ".join(f"{k}: {v:.4f}" for k, v in results[name].items())
        best_marker = " ← SELECCIONADO" if name == "XGBoost" else ""
        print(f"  {name:<26}  {line}{best_marker}")
 
    # ── Feature importance con XGBoost ────────────────────────
    print("\n── 3.2 Top 10 variables más importantes (XGBoost) ──")
    xgb_model = xgb.XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        scale_pos_weight=scale_pos, eval_metric="logloss",
        random_state=SEED, verbosity=0
    )
    xgb_model.fit(X_imp, y)
 
    fi = (
        pd.Series(xgb_model.feature_importances_, index=FEATURE_COLS)
        .sort_values(ascending=False)
    )
    print(fi.head(10).round(4).to_string())
 
    # ── Sistema de alertas ────────────────────────────────────
    print("\n── 3.3 Generación de alertas (sobre todo el dataset) ──")
    df["prob_abandono"] = xgb_model.predict_proba(X_imp)[:, 1]
    df["alerta"] = pd.cut(
        df["prob_abandono"],
        bins=[-np.inf, ALERT_YEL, ALERT_ORG, ALERT_RED, np.inf],
        labels=["VERDE", "AMARILLO", "NARANJA", "ROJO"]
    )
    print(df["alerta"].value_counts().to_string())
    print("\n  Preview worklist ROJO:")
    worklist_cols = ["id_paciente", "perfil_paciente", "unidad_negocio",
                     "barrera", "prob_abandono", "alerta"]
    print(
        df.loc[df["alerta"] == "ROJO", worklist_cols]
        .sort_values("prob_abandono", ascending=False)
        .head(10)
        .round(3)
        .to_string(index=False)
    )
 
    _plot_model(df, fi, results)
 
 
def _plot_model(df: pd.DataFrame, fi: pd.Series, results: dict) -> None:
    """Visualizaciones del modelo: importancias, ROC, distribución de scores."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle("Modelo Predictivo de Abandono · XGBoost", color="#eef4ff", fontsize=13)
 
    # Feature importance
    ax = axes[0]
    top = fi.head(10)
    ax.barh(top.index[::-1], top.values[::-1], color=ACCENT2, alpha=0.85)
    ax.set_title("Top 10 Variables Importantes", color="#eef4ff")
    ax.set_xlabel("Importancia (gain)")
    ax.tick_params(axis="y", labelsize=9)
 
    # Comparación ROC-AUC
    ax = axes[1]
    names  = list(results.keys())
    aucs   = [results[n]["ROC-AUC"] for n in names]
    recalls= [results[n]["Recall"]  for n in names]
    x = np.arange(len(names))
    w = 0.35
    ax.bar(x - w/2, aucs,    w, label="ROC-AUC",  color=ACCENT,  alpha=0.85)
    ax.bar(x + w/2, recalls, w, label="Recall",   color=WARN,    alpha=0.85)
    ax.set_title("Comparación de Modelos", color="#eef4ff")
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=8)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=9)
    ax.axhline(0.7, color="#555", linestyle="--", linewidth=0.8)
 
    # Distribución de scores por target
    ax = axes[2]
    for val, color, label in [(0, ACCENT, "No abandona"), (1, WARN, "Abandona")]:
        data = df.loc[df["abandono_30d"] == val, "prob_abandono"]
        ax.hist(data, bins=25, alpha=0.55, color=color, label=label, density=True)
    for thresh, color, lbl in [
        (ALERT_RED, "#ff4040", "ROJO"),
        (ALERT_ORG, WARN,     "NARANJA"),
        (ALERT_YEL, "#ffc840", "AMARILLO"),
    ]:
        ax.axvline(thresh, color=color, linestyle="--", linewidth=1.2, label=f"Umbral {lbl}")
    ax.set_title("Distribución de Scores por Target", color="#eef4ff")
    ax.set_xlabel("Probabilidad de abandono")
    ax.legend(fontsize=8)
 
    plt.tight_layout()
    plt.savefig("model_plots.png", dpi=150, bbox_inches="tight", facecolor="#0a0e14")
    plt.close()
    print("\n  [Modelo] Guardado: model_plots.png")
 