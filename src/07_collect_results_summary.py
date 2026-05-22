from pathlib import Path
import pandas as pd

RESULTS_ROOT = Path("results")

EXPERIMENTS = [
    ("image_multiclass_svm", "Image / features ResNet50", "multiclasse"),
    ("image_binary_svm", "Image / features ResNet50", "binaire"),
    ("binary_ml_resnet50_glcm", "Image / ResNet50 + GLCM", "binaire"),
    ("dl_binary_resnet50_image_only", "Image directe", "binaire"),
]


def main():
    all_results = []

    for experiment_name, data_type, task in EXPERIMENTS:
        result_file = RESULTS_ROOT / experiment_name / "results.csv"

        if not result_file.exists():
            print(f"Résultat manquant : {result_file}")
            continue

        df = pd.read_csv(result_file)
        df.insert(0, "experiment", experiment_name)
        df.insert(1, "data_type", data_type)
        df.insert(2, "task", task)

        all_results.append(df)

    if not all_results:
        print("Aucun résultat trouvé.")
        return

    summary = pd.concat(all_results, ignore_index=True)

    output_file = RESULTS_ROOT / "summary_main_experiments.csv"
    summary.to_csv(output_file, index=False)

    print(f"Fichier de synthèse créé : {output_file}")
    print()
    print("Résultats sur l'ensemble de test :")

    columns_to_show = [
        "experiment",
        "data_type",
        "task",
        "model",
        "split",
        "accuracy",
        "f1_macro",
        "auc_roc",
        "auc_roc_macro_ovr",
        "recall_class_1",
        "specificity_class_0",
    ]

    columns_to_show = [col for col in columns_to_show if col in summary.columns]

    test_results = summary[summary["split"] == "test"]

    if test_results.empty:
        print("Aucun résultat de test trouvé dans les fichiers chargés.")
    else:
        print(test_results[columns_to_show].to_string(index=False))


if __name__ == "__main__":
    main()