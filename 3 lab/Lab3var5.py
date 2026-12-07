import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score

data = pd.read_csv('forestfires.csv')

print("Размер данных:", data.shape)
print("Первые 5 строк:")
print(data.head())
print("\nПропуски по столбцам:")
print(data.isna().sum())

data['month'] = pd.factorize(data['month'])[0]
data['day']   = pd.factorize(data['day'])[0]

data['area'] = np.log1p(data['area'])   # np.log1p(x) = ln(1 + x)
X = data.drop(columns=['area']).values
y = data['area'].values

imputer = SimpleImputer(strategy='median')
X = imputer.fit_transform(X)

np.random.seed(42)                       # для воспроизводимости
indices = np.arange(len(X))
np.random.shuffle(indices)               # перемешиваем индексы

split = int(0.7 * len(X))
train_idx = indices[:split]
test_idx  = indices[split:]

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

print(f"\nРазмер обучающей выборки: {X_train.shape}")
print(f"Размер тестовой выборки:  {X_test.shape}")

# Масштабируем признаки
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

lin_model = LinearRegression()
lin_model.fit(X_train_scaled, y_train)

y_pred_lin = lin_model.predict(X_test_scaled)

print("\n=== Линейная регрессия ===")
print(f"MSE (тест): {mean_squared_error(y_test, y_pred_lin):.4f}")
print(f"R²  (тест): {r2_score(y_test, y_pred_lin):.4f}")
print(f"R²  (train): {r2_score(y_train, lin_model.predict(X_train_scaled)):.4f}")

degrees = range(1, 6)
train_scores_poly, test_scores_poly = [], []

for d in degrees:
    # make_pipeline масштабирование -> полином -> линейная регрессия
    model = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=d, include_bias=False),
        LinearRegression()
    )
    model.fit(X_train, y_train)

    train_scores_poly.append(r2_score(y_train, model.predict(X_train)))
    test_scores_poly.append(r2_score(y_test,  model.predict(X_test)))

print("\n=== Полиномиальная регрессия ===")
for d, tr, te in zip(degrees, train_scores_poly, test_scores_poly):
    print(f"degree={d}: train R²={tr:.4f}, test R²={te:.4f}")

# График зависимости точности от степени полинома
plt.figure(figsize=(9, 6))
plt.plot(degrees, train_scores_poly, 'o-', label='train')
plt.plot(degrees, test_scores_poly,  's-', label='test')
plt.xlabel('Степень полинома')
plt.ylabel('R²')
plt.title('Зависимость точности от степени полинома')
plt.grid(True)
plt.legend()
plt.show()

# 5. РЕГУЛЯРИЗАЦИЯ (Ridge и Lasso)

alphas = np.logspace(-4, 4, 30)

ridge_train, ridge_test = [], []
lasso_train, lasso_test = [], []

for a in alphas:
    # ----- Ridge -----
    ridge = make_pipeline(
        StandardScaler(),
        Ridge(alpha=a, max_iter=10000)
    )
    ridge.fit(X_train, y_train)
    ridge_train.append(r2_score(y_train, ridge.predict(X_train)))
    ridge_test.append(r2_score(y_test,  ridge.predict(X_test)))

    # ----- Lasso -----
    lasso = make_pipeline(
        StandardScaler(),
        Lasso(alpha=a, max_iter=10000)
    )
    lasso.fit(X_train, y_train)
    lasso_train.append(r2_score(y_train, lasso.predict(X_train)))
    lasso_test.append(r2_score(y_test,  lasso.predict(X_test)))

# Лучшие значения alpha (по R² на тесте)
best_ridge = alphas[np.argmax(ridge_test)]
best_lasso = alphas[np.argmax(lasso_test)]
print(f"\n=== Регуляризация ===")
print(f"Лучший alpha для Ridge: {best_ridge:.5f} (test R²={max(ridge_test):.4f})")
print(f"Лучший alpha для Lasso: {best_lasso:.5f} (test R²={max(lasso_test):.4f})")

# Графики
plt.figure(figsize=(10, 6))
plt.semilogx(alphas, ridge_train, 'o-', label='Ridge train')
plt.semilogx(alphas, ridge_test,  's-', label='Ridge test')
plt.semilogx(alphas, lasso_train, '^--', label='Lasso train')
plt.semilogx(alphas, lasso_test,  'v--', label='Lasso test')
plt.xlabel('Коэффициент регуляризации alpha (log scale)')
plt.ylabel('R²')
plt.title('Зависимость точности от коэффициента регуляризации')
plt.grid(True)
plt.legend()
plt.show()

print("\nГотово.")