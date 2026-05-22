# Classification BI-RADS en mammographie par IA

Ce dépôt contient les scripts utilisés dans le cadre de mon mémoire de Master 2 MIAGE portant sur la classification de lésions mammaires à partir d'images mammographiques et l'analyse explicable du modèle retenu.

## Données

Les données utilisées proviennent d'une version allégée du dataset CBIS-DDSM. Les images ne sont pas incluses dans ce dépôt. Elles doivent être téléchargées séparément depuis la source d'origine.

## Organisation

- `src/` : scripts Python utilisés pour la préparation des données, l'entraînement des modèles et l'analyse explicable.
- `outputs/` : résultats agrégés utilisés dans le mémoire.

## Pipeline expérimental

Le pipeline suit les étapes suivantes :

1. Construction des métadonnées
2. Nettoyage et filtrage des catégories BI-RADS 2 à 5
3. Découpage train / validation / test au niveau patient
4. Prétraitement des images
5. Extraction des caractéristiques GLCM et ResNet50
6. Entraînement des modèles PCA + SVM et ResNet50
7. Analyse explicable avec SHAP

## Remarque

Ce travail est expérimental et ne constitue pas un outil de diagnostic médical.