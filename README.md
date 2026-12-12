# PROJET-DATAMINING

Application Streamlit pédagogique pour l'importation, l'exploration, le prétraitement et la classification (KNN, Naïve Bayes, C4.5 et CART).

## Lancement

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Workflow

1. Importer un fichier CSV, Excel (première feuille) ou ARFF.
2. Explorer : aperçu des cinq premières lignes, statistiques, types, valeurs manquantes et lignes dupliquées.
3. Prétraiter : configurer les conversions de types par attribut, supprimer les attributs inutiles/redondants, traiter les doublons, fusionner des modalités catégorielles, choisir une méthode par attribut pour les valeurs manquantes, encoder, normaliser et traiter les outliers.
4. Choisir une proportion de test de 10 à 30 % (le train représente le reste).
5. Entraîner et évaluer les modèles sur cette séparation ; les quatre algorithmes utilisent la proportion configurée.
6. Prédire une nouvelle observation avec le prétraitement appris par le modèle.

## Prévention du data leakage

Les conversions de types, suppressions d'attributs, suppression des doublons et regroupements catégoriels sont des opérations déterministes sur le dataset. Les paramètres appris à partir des données (imputation, encodage, bornes IQR et normalisation) sont ajustés sur le jeu d'entraînement et réutilisés sans réajustement sur le test. La recherche automatique de K utilise une validation croisée sur l'entraînement.
