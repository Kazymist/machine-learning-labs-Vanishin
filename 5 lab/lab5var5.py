import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA
import warnings
import os

warnings.filterwarnings('ignore')

print("Загрузка локальных данных...")
file_path = "plants.data"

if not os.path.exists(file_path):
    raise FileNotFoundError(f"Файл {file_path} не найден! Убедитесь, что он лежит в папке со скриптом.")

# Чтение файла: каждая строка — "название_растения,штат1,штат2,..."
with open(file_path, 'r', encoding='latin-1') as f:
    lines = [line.strip().split(',') for line in f if line.strip()]

# Формируем список списков штатов для каждого растения
states_list = [line[1:] for line in lines]
plant_names = [line[0] for line in lines]

print(f"Загружено записей: {len(states_list)}")
print(f"Пример названия растения: {plant_names[0]}")
print(f"Пример списка штатов: {states_list[0]}")

# One-Hot Encoding: каждый штат становится бинарным признаком
mlb = MultiLabelBinarizer()
X_binary = mlb.fit_transform(states_list)
print(f"Размерность после кодирования: {X_binary.shape}")
print(f"Уникальных штатов/регионов: {len(mlb.classes_)}")

# Масштабирование признаков (по заданию)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_binary)

print("\n--- K-Means ---")
inertias = []
silhouettes_km = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    inertias.append(kmeans.inertia_)
    sil = silhouette_score(X_scaled, labels)
    silhouettes_km.append(sil)
    print(f"  k={k}: inertia={kmeans.inertia_:.2f}, silhouette={sil:.4f}")

# Выбор лучшего k по силуэту
best_k_km = K_range[np.argmax(silhouettes_km)]
print(f"Лучшее k для K-Means (по силуэту): {best_k_km}")

# Финальная модель K-Means
kmeans_best = KMeans(n_clusters=best_k_km, random_state=42, n_init=10)
labels_km = kmeans_best.fit_predict(X_scaled)
sil_km = silhouette_score(X_scaled, labels_km)
dbi_km = davies_bouldin_score(X_scaled, labels_km)

print("\n--- Agglomerative Clustering ---")
best_agg_score = -1
best_agg_params = {}

# Перебор параметров
for linkage in ['ward', 'average', 'complete']:
    for k in range(2, 11):
        try:
            agg = AgglomerativeClustering(n_clusters=k, linkage=linkage)
            labels = agg.fit_predict(X_scaled)
            if len(set(labels)) > 1:
                sil = silhouette_score(X_scaled, labels)
                if sil > best_agg_score:
                    best_agg_score = sil
                    best_agg_params = {'linkage': linkage, 'n_clusters': k}
                    print(f"  linkage={linkage}, k={k}: silhouette={sil:.4f} (новый лучший)")
        except Exception:
            pass  # некоторые комбинации linkage и метрик могут не работать

print(f"Лучшие параметры Agglomerative: {best_agg_params}")
agg_best = AgglomerativeClustering(**best_agg_params)
labels_agg = agg_best.fit_predict(X_scaled)
sil_agg = silhouette_score(X_scaled, labels_agg)
dbi_agg = davies_bouldin_score(X_scaled, labels_agg)

print("\n--- DBSCAN ---")
# Подбор eps и min_samples
eps_values = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
min_samples_values = [3, 5, 10]

best_db_score = -1
best_db_params = {}

for eps in eps_values:
    for min_samples in min_samples_values:
        db = DBSCAN(eps=eps, min_samples=min_samples)
        labels = db.fit_predict(X_scaled)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)

        # Ищем решения, где есть хотя бы 2 кластера и шума меньше 90%
        if n_clusters > 1 and n_noise < len(labels) * 0.9:
            sil = silhouette_score(X_scaled, labels)
            if sil > best_db_score:
                best_db_score = sil
                best_db_params = {'eps': eps, 'min_samples': min_samples}
                print(
                    f"  eps={eps}, min_samples={min_samples}: clusters={n_clusters}, noise={n_noise}, silhouette={sil:.4f} (новый лучший)")

if best_db_params:
    db_best = DBSCAN(**best_db_params)
    labels_db = db_best.fit_predict(X_scaled)
    sil_db = silhouette_score(X_scaled, labels_db)
    dbi_db = davies_bouldin_score(X_scaled, labels_db)
    n_clusters_db = len(set(labels_db)) - (1 if -1 in labels_db else 0)
    n_noise_db = list(labels_db).count(-1)
else:
    print("DBSCAN не нашёл подходящих параметров (все точки — шум или один кластер).")
    labels_db = None
    sil_db = None
    dbi_db = None

print("\n" + "=" * 70)
print("СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ")
print("=" * 70)
print(f"{'Алгоритм':<25} {'Silhouette':<15} {'Davies-Bouldin':<15} {'Кластеров':<10}")
print("-" * 70)
print(f"{'K-Means (k=' + str(best_k_km) + ')':<25} {sil_km:<15.4f} {dbi_km:<15.4f} {best_k_km:<10}")
print(f"{'Agglomerative':<25} {sil_agg:<15.4f} {dbi_agg:<15.4f} {best_agg_params['n_clusters']:<10}")
if labels_db is not None:
    print(f"{'DBSCAN':<25} {sil_db:<15.4f} {dbi_db:<15.4f} {n_clusters_db:<10} (шум: {n_noise_db})")
else:
    print(f"{'DBSCAN':<25} {'N/A':<15} {'N/A':<15} {'N/A':<10}")
print("=" * 70)

print("\nПостроение графиков (PCA)...")
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# K-Means
axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=labels_km, cmap='tab10', s=5, alpha=0.6)
axes[0].set_title(f'K-Means (k={best_k_km})\nSilhouette={sil_km:.3f}')
axes[0].set_xlabel('PC1')
axes[0].set_ylabel('PC2')

# Agglomerative
axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=labels_agg, cmap='tab10', s=5, alpha=0.6)
axes[1].set_title(
    f'Agglomerative (k={best_agg_params["n_clusters"]}, {best_agg_params["linkage"]})\nSilhouette={sil_agg:.3f}')
axes[1].set_xlabel('PC1')
axes[1].set_ylabel('PC2')

# DBSCAN
if labels_db is not None:
    axes[2].scatter(X_pca[:, 0], X_pca[:, 1], c=labels_db, cmap='tab10', s=5, alpha=0.6)
    axes[2].set_title(
        f'DBSCAN (eps={best_db_params["eps"]}, min_samples={best_db_params["min_samples"]})\nSilhouette={sil_db:.3f}')
else:
    axes[2].text(0.5, 0.5, 'DBSCAN\nне дал результатов', ha='center', va='center', transform=axes[2].transAxes)
axes[2].set_xlabel('PC1')
axes[2].set_ylabel('PC2')

plt.tight_layout()
plt.savefig('clustering_results.png', dpi=150)
plt.show()

fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(list(K_range), inertias, 'bo-')
ax1.set_xlabel('Число кластеров (k)')
ax1.set_ylabel('Inertia')
ax1.set_title('Метод локтя (K-Means)')
ax1.grid(True, alpha=0.3)

ax2.plot(list(K_range), silhouettes_km, 'ro-')
ax2.set_xlabel('Число кластеров (k)')
ax2.set_ylabel('Silhouette Score')
ax2.set_title('Коэффициент силуэта (K-Means)')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('kmeans_elbow.png', dpi=150)
plt.show()

print("\nГотово. Графики сохранены в файлы 'clustering_results.png' и 'kmeans_elbow.png'.")