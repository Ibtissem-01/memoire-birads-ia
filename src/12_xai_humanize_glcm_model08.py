from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

INPUT_DIR = Path("results/xai_shap_family_model08")
OUTPUT_DIR = INPUT_DIR / "humanized_glcm"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GLCM_HUMAN = {
    "glcm_contrast_mean": ("Contraste moyen", "texture plus ou moins contrastée"),
    "glcm_contrast_std": ("Variabilité du contraste", "irrégularité du contraste"),
    "glcm_dissimilarity_mean": ("Dissimilarité moyenne", "irrégularité locale de texture"),
    "glcm_dissimilarity_std": ("Variabilité de la dissimilarité", "texture localement variable"),
    "glcm_homogeneity_mean": ("Homogénéité moyenne", "texture uniforme ou régulière"),
    "glcm_homogeneity_std": ("Variabilité de l'homogénéité", "alternance zones homogènes/hétérogènes"),
    "glcm_energy_mean": ("Énergie moyenne", "répétition ou stabilité des motifs"),
    "glcm_energy_std": ("Variabilité de l'énergie", "variation de la régularité"),
    "glcm_ASM_mean": ("ASM moyen", "texture plus ou moins organisée"),
    "glcm_ASM_std": ("Variabilité de l'ASM", "variation de l'organisation texturale"),
    "glcm_correlation_mean": ("Corrélation moyenne", "organisation spatiale des pixels voisins"),
    "glcm_correlation_std": ("Variabilité de la corrélation", "variation de l'organisation locale"),
}


def human_label(feature_name):
    return GLCM_HUMAN.get(feature_name, (feature_name, ""))[0]


def human_reading(feature_name):
    return GLCM_HUMAN.get(feature_name, ("", feature_name))[1]


def shap_direction(value):
    return "classe 1" if value > 0 else "classe 0"


def main():
    df = pd.read_csv(INPUT_DIR / "shap_glcm_detail_by_case.csv")

    df["human_label"] = df["glcm_feature"].apply(human_label)
    df["human_reading"] = df["glcm_feature"].apply(human_reading)
    df["direction"] = df["shap_value"].apply(shap_direction)
    df.to_csv(OUTPUT_DIR / "glcm_humanized_by_case.csv", index=False)

    summary = (
        df.groupby(["glcm_feature", "human_label", "human_reading"])
        .agg(mean_abs_shap=("abs_shap_value", "mean"), mean_shap=("shap_value", "mean"))
        .reset_index()
        .sort_values("mean_abs_shap", ascending=False)
    )
    summary["global_direction"] = summary["mean_shap"].apply(shap_direction)
    summary.to_csv(OUTPUT_DIR / "glcm_humanized_global_summary.csv", index=False)

    plot_df = summary[summary["mean_abs_shap"] > 0].sort_values("mean_abs_shap")
    plt.figure(figsize=(9, 4))
    plt.barh(plot_df["human_label"], plot_df["mean_abs_shap"])
    plt.xlabel("Importance moyenne |SHAP|")
    plt.title("Caractéristiques GLCM humanisées")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "glcm_humanized_global_importance.png", dpi=150)
    plt.close()

    print("Top GLCM humanisées :")
    print(summary[["human_label", "human_reading", "mean_abs_shap", "global_direction"]].head(10))


if __name__ == "__main__":
    main()
