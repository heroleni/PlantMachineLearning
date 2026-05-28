# Proyecto Machine Learning — Clasificación Supervisada con Iris

## Descripción
Sistema de Machine Learning que compara 3 modelos de clasificación supervisada usando el dataset Iris.

## Modelos implementados
- **Logistic Regression** — 93.33% accuracy
- **Random Forest** — 90.0% accuracy  
- **SVM (RBF kernel)** — 96.67% accuracy ← Mejor modelo

## Dataset
- **Iris Dataset** (sklearn): 150 muestras, 4 features, 3 clases
- Clases: setosa, versicolor, virginica
- Split: 80% entrenamiento / 20% prueba
- Preprocesamiento: StandardScaler

## Cómo ejecutar
```bash
pip install -r requirements.txt
python ml_iris.py
```

## Outputs generados
- `bar_accuracy.png` — Comparación de accuracy entre modelos
- `confusion_matrix.png` — Matriz de confusión del mejor modelo (SVM)
- `pca_2d.png` — Visualización PCA del dataset en 2D
- `feature_importance.png` — Importancia de features (Random Forest)

## Tipos de aprendizaje
Este proyecto aplica **Aprendizaje Supervisado** (clasificación multiclase).
