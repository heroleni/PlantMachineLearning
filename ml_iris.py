import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.decomposition import PCA

# ── 1. Dataset ──────────────────────────────────────────────────────────────
iris = load_iris()
X, y = iris.data, iris.target
names = iris.target_names
feat  = iris.feature_names

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler    = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── 2. Modelos ───────────────────────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=200, random_state=42),
    "Random Forest":        RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM":                  SVC(kernel="rbf", probability=True, random_state=42),
}
results = {}
for name, model in models.items():
    model.fit(X_train_s, y_train)
    pred = model.predict(X_test_s)
    acc  = accuracy_score(y_test, pred)
    results[name] = {"accuracy": round(acc*100, 2), "pred": pred}
    print(f"{name:25s} Accuracy: {acc*100:.2f}%")

best_name  = max(results, key=lambda k: results[k]["accuracy"])
best_model = models[best_name]
print(f"\nMejor modelo: {best_name} ({results[best_name]['accuracy']}%)")

print("\n--- Reporte del mejor modelo ---")
print(classification_report(y_test, best_model.predict(X_test_s), target_names=names))

# ── Estilos ───────────────────────────────────────────────────────────────────
BG, CARD = "#0d1117", "#161b22"
ACC, GRN, YEL = "#58a6ff", "#3fb950", "#e3b341"
COLS = [ACC, GRN, YEL]
plt.rcParams.update({"font.family":"monospace","text.color":"white",
                     "axes.labelcolor":"white","xtick.color":"#8b949e","ytick.color":"#8b949e"})

# ── Plot 1: Accuracy bar ──────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7,3.5), facecolor=CARD)
ax.set_facecolor(CARD)
bars = ax.bar(list(results.keys()), [v["accuracy"] for v in results.values()],
              color=COLS, width=0.5, edgecolor="none", zorder=3)
for bar, v in zip(bars, results.values()):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
            f"{v['accuracy']}%", ha="center", va="bottom", fontsize=12, color="white", fontweight="bold")
ax.set_ylim(80, 105)
ax.set_title("Model Accuracy Comparison", color="white", fontsize=14, pad=10)
ax.spines[:].set_visible(False)
ax.grid(axis="y", color="#30363d", zorder=0)
fig.tight_layout()
fig.savefig("bar_accuracy.png", dpi=110, bbox_inches="tight", facecolor=CARD)
plt.close(fig)

# ── Plot 2: Confusion matrix ──────────────────────────────────────────────────
cm = confusion_matrix(y_test, best_model.predict(X_test_s))
fig, ax = plt.subplots(figsize=(5,4), facecolor=CARD)
ax.set_facecolor(CARD)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=names, yticklabels=names,
            ax=ax, linewidths=1, linecolor="#30363d", cbar=False,
            annot_kws={"size":14,"color":"white","weight":"bold"})
ax.set_title(f"Confusion Matrix — {best_name}", color="white", fontsize=12, pad=10)
ax.set_xlabel("Predicted", color="#8b949e"); ax.set_ylabel("Actual", color="#8b949e")
fig.tight_layout()
fig.savefig("confusion_matrix.png", dpi=110, bbox_inches="tight", facecolor=CARD)
plt.close(fig)

# ── Plot 3: PCA 2D ────────────────────────────────────────────────────────────
pca   = PCA(n_components=2)
X_pca = pca.fit_transform(scaler.transform(X))
fig, ax = plt.subplots(figsize=(6,4), facecolor=CARD)
ax.set_facecolor(CARD)
for i, (cls, col) in enumerate(zip(names, COLS)):
    mask = y == i
    ax.scatter(X_pca[mask,0], X_pca[mask,1], c=col, label=cls, s=60, alpha=0.85, edgecolors="none")
ax.set_title("PCA — Dataset en 2D", color="white", fontsize=12, pad=10)
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)", color="#8b949e")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)", color="#8b949e")
ax.legend(facecolor=CARD, edgecolor="#30363d", labelcolor="white")
ax.spines[:].set_color("#30363d")
fig.tight_layout()
fig.savefig("pca_2d.png", dpi=110, bbox_inches="tight", facecolor=CARD)
plt.close(fig)

# ── Plot 4: Feature importance ────────────────────────────────────────────────
rf  = models["Random Forest"]
imp = rf.feature_importances_
idx = np.argsort(imp)[::-1]
fig, ax = plt.subplots(figsize=(6,3.5), facecolor=CARD)
ax.set_facecolor(CARD)
ax.barh([feat[i].replace(" (cm)","") for i in idx], imp[idx], color=ACC, edgecolor="none")
ax.set_title("Feature Importance — Random Forest", color="white", fontsize=12, pad=10)
ax.spines[:].set_visible(False)
ax.grid(axis="x", color="#30363d")
ax.invert_yaxis()
fig.tight_layout()
fig.savefig("feature_importance.png", dpi=110, bbox_inches="tight", facecolor=CARD)
plt.close(fig)

print("\nGráficas guardadas: bar_accuracy.png, confusion_matrix.png, pca_2d.png, feature_importance.png")
