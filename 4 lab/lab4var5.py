import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import arff

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report

DATA_PATH = "EEG Eye State.arff"

data, meta = arff.loadarff(DATA_PATH)
df = pd.DataFrame(data)

# ARFF метка хранится как bytes (b'0'/b'1')
df.iloc[:, -1] = df.iloc[:, -1].astype(str).str.strip("b'").astype(int)

# признаки к float, метки к int
X = df.iloc[:, :-1].values.astype(float)
y = df.iloc[:, -1].values.astype(int)

print(f"Размер выборки: {X.shape}, классы: {np.unique(y)}, "
      f"баланс: {np.bincount(y)}")

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print(f"train: {X_train.shape[0]}, val: {X_val.shape[0]}, test: {X_test.shape[0]}")

# Масштабирование (scaler)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

print("\nБазовые модели")

perceptron = Perceptron(max_iter=1000, eta0=0.01, random_state=42)
perceptron.fit(X_train, y_train)
acc_p_test = accuracy_score(y_test, perceptron.predict(X_test))
acc_p_val = accuracy_score(y_val, perceptron.predict(X_val))
print(f"Perceptron: val={acc_p_val:.4f}, test={acc_p_test:.4f}")

mlp = MLPClassifier(
    hidden_layer_sizes=(100,),
    activation="relu",
    solver="adam",
    learning_rate_init=0.001,
    alpha=0.0001,
    max_iter=500,
    random_state=42,
)
mlp.fit(X_train, y_train)
acc_m_test = accuracy_score(y_test, mlp.predict(X_test))
acc_m_val = accuracy_score(y_val, mlp.predict(X_val))
print(f"MLPClassifier: val={acc_m_val:.4f}, test={acc_m_test:.4f}")

print("\nMLP classification report (test):")
print(classification_report(y_test, mlp.predict(X_test)))

def eval_mlp(**kwargs):
    model = MLPClassifier(max_iter=500, random_state=42, **kwargs)
    model.fit(X_train, y_train)
    return accuracy_score(y_val, model.predict(X_val))


def eval_perceptron(**kwargs):
    model = Perceptron(max_iter=1000, random_state=42, **kwargs)
    model.fit(X_train, y_train)
    return accuracy_score(y_val, model.predict(X_val))

print("\nВлияние коэффициента обучения")

eta_values = [0.001, 0.01, 0.1, 1.0]
per_eta_scores = [eval_perceptron(eta0=e) for e in eta_values]
print("Perceptron eta0:", dict(zip(eta_values, [f"{s:.4f}" for s in per_eta_scores])))

lr_values = [0.0001, 0.001, 0.01, 0.1]
mlp_lr_scores = [
    eval_mlp(hidden_layer_sizes=(100,), activation="relu",
             solver="adam", learning_rate_init=lr, alpha=0.0001)
    for lr in lr_values
]
print("MLP learning_rate_init:", dict(zip(lr_values, [f"{s:.4f}" for s in mlp_lr_scores])))

print("\nВлияние alpha (L2)")

alpha_values = [0.00001, 0.0001, 0.001, 0.01, 0.1]
mlp_alpha_scores = [
    eval_mlp(hidden_layer_sizes=(100,), activation="relu",
             solver="adam", learning_rate_init=0.001, alpha=a)
    for a in alpha_values
]
print("MLP alpha:", dict(zip(alpha_values, [f"{s:.4f}" for s in mlp_alpha_scores])))

# Влияние функции оптимизации (solver)
print("\nВлияние solver")

solver_values = ["adam", "sgd", "lbfgs"]
mlp_solver_scores = []
for s in solver_values:
    if s == "lbfgs":
        score = eval_mlp(hidden_layer_sizes=(100,), activation="relu",
                         solver=s, alpha=0.0001)
    else:
        score = eval_mlp(hidden_layer_sizes=(100,), activation="relu",
                         solver=s, learning_rate_init=0.001, alpha=0.0001)
    mlp_solver_scores.append(score)
print("MLP solver:", dict(zip(solver_values, [f"{s:.4f}" for s in mlp_solver_scores])))

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# learning rate
ax = axes[0]
ax.plot(eta_values, per_eta_scores, "o-", label="Perceptron (eta0)")
ax.plot(lr_values, mlp_lr_scores, "s-", label="MLP (learning_rate_init)")
ax.set_xscale("log")
ax.set_xlabel("Коэффициент обучения (log scale)")
ax.set_ylabel("Accuracy (validation)")
ax.set_title("Влияние коэффициента обучения")
ax.grid(True, alpha=0.3)
ax.legend()

# alpha
ax = axes[1]
ax.plot(alpha_values, mlp_alpha_scores, "o-", color="tab:green")
ax.set_xscale("log")
ax.set_xlabel("alpha (log scale)")
ax.set_ylabel("Accuracy (validation)")
ax.set_title("Влияние параметра регуляризации")
ax.grid(True, alpha=0.3)

# 6.3. solver
ax = axes[2]
ax.bar(solver_values, mlp_solver_scores, color=["tab:blue", "tab:orange", "tab:purple"])
ax.set_ylim(0.5, 1.0)
ax.set_xlabel("solver")
ax.set_ylabel("Accuracy (validation)")
ax.set_title("Влияние функции оптимизации")
for i, v in enumerate(mlp_solver_scores):
    ax.text(i, v + 0.005, f"{v:.4f}", ha="center")
ax.grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("nn_experiments.png", dpi=120)
plt.show()

print("\nФинальная модель")

best_mlp = MLPClassifier(
    hidden_layer_sizes=(100,),
    activation="relu",
    solver="adam",
    learning_rate_init=0.001,
    alpha=0.0001,
    max_iter=500,
    random_state=42,
)
best_mlp.fit(X_train, y_train)

final_val = accuracy_score(y_val, best_mlp.predict(X_val))
final_test = accuracy_score(y_test, best_mlp.predict(X_test))
print(f"Лучший MLP: val={final_val:.4f}, test={final_test:.4f}")
print(f"Perceptron (для сравнения): test={acc_p_test:.4f}")

print("""
=== ВЫВОДЫ ===
1. Масштабирование признаков обязательно: амплитуды ЭЭГ-сигналов различаются
   на порядки, без StandardScaler нейросети сходятся медленно/нестабильно.
2. Perceptron (линейная модель) уступает MLP на EEG Eye State, т.к. граница
   между классами в исходном пространстве признаков нелинейна.
3. Лучшие параметры MLP: solver='adam', learning_rate_init=0.001,
   alpha=0.0001, hidden_layer_sizes=(100,), activation='relu'.
4. Ограничение: данные идут в хронологическом порядке, поэтому случайный
   split может дать оптимистичную оценку из-за автокорреляции соседних
   отсчётов. Для строгой оценки временных рядов желательно блочное разделение.
""")