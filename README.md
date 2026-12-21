# Prédiction du Churn Client — Workflow Hybride KNIME 5.12 & Python

🎯 **Objectif :** Classification binaire supervisée (Churn).

![Auteur](https://img.shields.io/badge/Auteur-%40TON_PSEUDO-0A66C2?style=flat-square&logo=github)
![Date](https://img.shields.io/badge/Cr%C3%A9ation-D%C3%A9cembre%202026-2ea44f?style=flat-square)
![KNIME](https://img.shields.io/badge/KNIME-5.12-FBC02D?style=flat-square&logoColor=black)
![Python](https://img.shields.io/badge/Python-ML%20Pipeline-3776AB?style=flat-square&logo=python)

> [!NOTE]
> **Contexte du projet** — Pipeline hybride démonstratif sur données commerciales synthétiques (`2 000` clients), combinant nœuds natifs KNIME et scripts Python (`GridSearchCV`).

## Architecture du pipeline

```mermaid
flowchart LR
    A["[GEN] Python Script<br/>Dataset Churn"] --> B["[EDA] Natif KNIME + Python<br/>Stats & Corrélations"]
    B --> C["[FE] Ratios Métier<br/>Python / Math Formula"]
    C --> D["[SPLIT] Partitioning 80/20<br/>Stratifié (seed=42)"]
    D --> E["[ML] GridSearchCV<br/>LogReg, RF, XGBoost"]
    E --> F["[EXPORT] Métriques & Prédictions<br/>CSV / Excel"]
```
## Modèles & métriques comparées
🕹️ **Métrique de sélection** : `ROC-AUC` (validation croisée `cv=5` sur le train).

💻 **Modèles** : `Régression Logistique`, `Random Forest`, `XGBoost`.

🥇 **Résultats détaillés** : dans `outputs/` (voir `docs/screenshots/metrics_table.png`).

## Prérequis
KNIME Analytics Platform : 5.12

Python : environnement configuré dans Preferences > KNIME > Python avec requirements.txt.

> [!WARNING]

> **Limites** — Jeu de données simulé pour démonstration de pipeline ; le seuil de décision (0.5 par défaut) doit être ajusté selon le coût métier de rétention.

