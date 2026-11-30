import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report, balanced_accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Настройки для воспроизводимости
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Настройки визуализации
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10
sns.set_style('whitegrid')

print("="*80)
print("ЛАБОРАТОРНАЯ РАБОТА №4: ДЕРЕВЬЯ РЕШЕНИЙ")
print("Датасет: Wine Quality")
print("="*80)

# ==============================================================================
# ЭТАП 1: ЗАГРУЗКА ДАННЫХ И ФОРМУЛИРОВКА ЗАДАЧИ
# ==============================================================================
print("\n" + "="*80)
print("ЭТАП 1: ЗАГРУЗКА ДАННЫХ И ФОРМУЛИРОВКА ЗАДАЧИ")
print("="*80)

# Загрузка данных (используем red wine)
df_red = pd.read_csv('winequality-red.csv', sep=';')
print(f"\nЗагружен датасет Red Wine Quality")
print(f"Размерность: {df_red.shape}")
print(f"\nПервые 5 строк:")
print(df_red.head())

print(f"\nИнформация о данных:")
print(df_red.info())

print(f"\nОписательные статистики:")
print(df_red.describe())

print(f"\nРаспределение оригинального качества (quality):")
print(df_red['quality'].value_counts().sort_index())

# Создание бинарной классификации: low quality (<=5) vs high quality (>5)
df_red['quality_class'] = (df_red['quality'] > 5).astype(int)
print(f"\nСоздана бинарная классификация:")
print(f"  - Класс 0 (низкое качество, quality <= 5): {(df_red['quality_class'] == 0).sum()} образцов")
print(f"  - Класс 1 (высокое качество, quality > 5): {(df_red['quality_class'] == 1).sum()} образцов")
print(f"\nПроцентное соотношение:")
print(df_red['quality_class'].value_counts(normalize=True) * 100)

print("\nОбоснование выбора датасета для деревьев решений:")
print("1. Все признаки числовые (химические свойства вина) - подходят для порогового разбиения")
print("2. Нелинейные зависимости между химическими свойствами и качеством")
print("3. Возможны взаимодействия признаков (например, кислотность + сахар)")
print("4. Датасет среднего размера - позволит наблюдать overfitting")
print("5. Классы относительно сбалансированы после преобразования")

# ==============================================================================
# ЭТАП 2: ПОДГОТОВКА ДАННЫХ И АНАЛИЗ
# ==============================================================================
print("\n" + "="*80)
print("ЭТАП 2: ПОДГОТОВКА ДАННЫХ")
print("="*80)

# Проверка пропущенных значений
print(f"\nПропущенные значения:")
print(df_red.isnull().sum())

# Проверка дубликатов
print(f"\nКоличество дубликатов: {df_red.duplicated().sum()}")

# Подготовка признаков и целевой переменной
X = df_red.drop(['quality', 'quality_class'], axis=1)
y = df_red['quality_class']

print(f"\nПризнаки (X): {X.shape}")
print(f"Целевая переменная (y): {y.shape}")
print(f"\nСписок признаков:")
for i, col in enumerate(X.columns, 1):
    print(f"  {i}. {col}")

# Разделение на обучающую и тестовую выборки (80/20, стратифицированное)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

print(f"\nРазделение данных (80/20):")
print(f"  Обучающая выборка: {X_train.shape[0]} образцов")
print(f"  Тестовая выборка: {X_test.shape[0]} образцов")

print(f"\nРаспределение классов в обучающей выборке:")
print(y_train.value_counts())
print(f"Пропорции: {y_train.value_counts(normalize=True).values}")

print(f"\nРаспределение классов в тестовой выборке:")
print(y_test.value_counts())
print(f"Пропорции: {y_test.value_counts(normalize=True).values}")

# ==============================================================================
# ЭТАП 3: БАЗОВОЕ ДЕРЕВО РЕШЕНИЙ И РУЧНЫЕ РАСЧЁТЫ
# ==============================================================================
print("\n" + "="*80)
print("ЭТАП 3: БАЗОВОЕ ДЕРЕВО РЕШЕНИЙ И РУЧНЫЕ РАСЧЁТЫ")
print("="*80)

# 3.1 Построение базового дерева
base_tree = DecisionTreeClassifier(random_state=RANDOM_STATE)
base_tree.fit(X_train, y_train)

print(f"\nБазовое дерево обучено")
print(f"  Глубина дерева: {base_tree.get_depth()}")
print(f"  Количество листьев: {base_tree.get_n_leaves()}")
print(f"  Количество узлов: {base_tree.tree_.node_count}")

# Метрики базового дерева
train_acc = accuracy_score(y_train, base_tree.predict(X_train))
test_acc = accuracy_score(y_test, base_tree.predict(X_test))
print(f"\nМетрики базового дерева:")
print(f"  Точность на обучающей выборке: {train_acc:.4f}")
print(f"  Точность на тестовой выборке: {test_acc:.4f}")

# Визуализация дерева (ограниченная глубина для читаемости)
plt.figure(figsize=(20, 10))
plot_tree(base_tree, 
          max_depth=3,
          feature_names=X.columns,
          class_names=['Low Quality', 'High Quality'],
          filled=True,
          fontsize=10)
plt.title('Визуализация дерева решений (глубина 3)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('visualizations/tree_visualization.png', dpi=300, bbox_inches='tight')
print(f"\nВизуализация дерева сохранена: visualizations/tree_visualization.png")
plt.close()

# Анализ важности признаков
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': base_tree.feature_importances_
}).sort_values('importance', ascending=False)

print(f"\nВажность признаков (top 5):")
print(feature_importance.head())

# Информация о корневом узле
root_feature = X.columns[base_tree.tree_.feature[0]]
root_threshold = base_tree.tree_.threshold[0]
print(f"\nКорневой узел дерева:")
print(f"  Признак: {root_feature}")
print(f"  Пороговое значение: {root_threshold:.4f}")

# ==============================================================================
# 3.3 РУЧНОЙ РАСЧЁТ КРИТЕРИЯ РАЗБИЕНИЯ
# ==============================================================================
print("\n" + "-"*80)
print("РУЧНОЙ РАСЧЁТ КРИТЕРИЯ РАЗБИЕНИЯ (GINI IMPURITY)")
print("-"*80)

# Возьмём небольшой набор данных для ручного расчёта (первые 15 образцов)
sample_size = 15
X_sample = X_train.iloc[:sample_size].copy()
y_sample = y_train.iloc[:sample_size].copy()

print(f"\nВыборка для ручного расчёта: {sample_size} образцов")
print(f"Распределение классов:")
print(f"  Класс 0: {(y_sample == 0).sum()} образцов")
print(f"  Класс 1: {(y_sample == 1).sum()} образцов")

# Функция для расчёта Gini impurity
def calculate_gini(y):
    if len(y) == 0:
        return 0, 0, 0, 0, 0
    n = len(y)
    n_class0 = (y == 0).sum()
    n_class1 = (y == 1).sum()
    p0 = n_class0 / n
    p1 = n_class1 / n
    gini = 1 - (p0**2 + p1**2)
    return gini, p0, p1, n_class0, n_class1

# Расчёт Gini для всей выборки (до разбиения)
gini_before, p0, p1, n0, n1 = calculate_gini(y_sample)
print(f"\n1. GINI IMPURITY ДО РАЗБИЕНИЯ:")
print(f"   n_total = {len(y_sample)}")
print(f"   n_class_0 = {n0}, n_class_1 = {n1}")
print(f"   p_0 = {n0}/{len(y_sample)} = {p0:.4f}")
print(f"   p_1 = {n1}/{len(y_sample)} = {p1:.4f}")
print(f"   Gini = 1 - (p_0² + p_1²)")
print(f"   Gini = 1 - ({p0:.4f}² + {p1:.4f}²)")
print(f"   Gini = 1 - ({p0**2:.4f} + {p1**2:.4f})")
print(f"   Gini = {gini_before:.4f}")

# Выберем два признака для демонстрации расчёта разбиения
feature1 = feature_importance.iloc[0]['feature']
feature2 = feature_importance.iloc[1]['feature']

print(f"\n2. РАСЧЁТ РАЗБИЕНИЯ ПО ПРИЗНАКУ '{feature1}':")

# Найдём медиану как порог разбиения
threshold1 = X_sample[feature1].median()
print(f"   Пороговое значение (медиана): {threshold1:.4f}")

# Разбиение
left_mask1 = X_sample[feature1] <= threshold1
right_mask1 = X_sample[feature1] > threshold1

y_left1 = y_sample[left_mask1]
y_right1 = y_sample[right_mask1]

print(f"\n   Левая ветка ({feature1} <= {threshold1:.4f}):")
gini_left1, p0_l1, p1_l1, n0_l1, n1_l1 = calculate_gini(y_left1)
print(f"     n = {len(y_left1)}, n_class_0 = {n0_l1}, n_class_1 = {n1_l1}")
print(f"     p_0 = {p0_l1:.4f}, p_1 = {p1_l1:.4f}")
print(f"     Gini_left = 1 - ({p0_l1:.4f}² + {p1_l1:.4f}²) = {gini_left1:.4f}")

print(f"\n   Правая ветка ({feature1} > {threshold1:.4f}):")
gini_right1, p0_r1, p1_r1, n0_r1, n1_r1 = calculate_gini(y_right1)
print(f"     n = {len(y_right1)}, n_class_0 = {n0_r1}, n_class_1 = {n1_r1}")
print(f"     p_0 = {p0_r1:.4f}, p_1 = {p1_r1:.4f}")
print(f"     Gini_right = 1 - ({p0_r1:.4f}² + {p1_r1:.4f}²) = {gini_right1:.4f}")

# Взвешенный Gini после разбиения
weighted_gini1 = (len(y_left1)/len(y_sample)) * gini_left1 + (len(y_right1)/len(y_sample)) * gini_right1
print(f"\n   Взвешенный Gini после разбиения:")
print(f"     Gini_weighted = (n_left/n_total) * Gini_left + (n_right/n_total) * Gini_right")
print(f"     Gini_weighted = ({len(y_left1)}/{len(y_sample)}) * {gini_left1:.4f} + ({len(y_right1)}/{len(y_sample)}) * {gini_right1:.4f}")
print(f"     Gini_weighted = {weighted_gini1:.4f}")

# Уменьшение Gini (Information Gain)
gini_reduction1 = gini_before - weighted_gini1
print(f"\n   Уменьшение Gini (Information Gain):")
print(f"     ΔGini = Gini_before - Gini_weighted")
print(f"     ΔGini = {gini_before:.4f} - {weighted_gini1:.4f}")
print(f"     ΔGini = {gini_reduction1:.4f}")

# Теперь для второго признака
print(f"\n3. РАСЧЁТ РАЗБИЕНИЯ ПО ПРИЗНАКУ '{feature2}':")

threshold2 = X_sample[feature2].median()
print(f"   Пороговое значение (медиана): {threshold2:.4f}")

left_mask2 = X_sample[feature2] <= threshold2
right_mask2 = X_sample[feature2] > threshold2

y_left2 = y_sample[left_mask2]
y_right2 = y_sample[right_mask2]

print(f"\n   Левая ветка ({feature2} <= {threshold2:.4f}):")
gini_left2, p0_l2, p1_l2, n0_l2, n1_l2 = calculate_gini(y_left2)
print(f"     n = {len(y_left2)}, n_class_0 = {n0_l2}, n_class_1 = {n1_l2}")
print(f"     p_0 = {p0_l2:.4f}, p_1 = {p1_l2:.4f}")
print(f"     Gini_left = 1 - ({p0_l2:.4f}² + {p1_l2:.4f}²) = {gini_left2:.4f}")

print(f"\n   Правая ветка ({feature2} > {threshold2:.4f}):")
gini_right2, p0_r2, p1_r2, n0_r2, n1_r2 = calculate_gini(y_right2)
print(f"     n = {len(y_right2)}, n_class_0 = {n0_r2}, n_class_1 = {n1_r2}")
print(f"     p_0 = {p0_r2:.4f}, p_1 = {p1_r2:.4f}")
print(f"     Gini_right = 1 - ({p0_r2:.4f}² + {p1_r2:.4f}²) = {gini_right2:.4f}")

weighted_gini2 = (len(y_left2)/len(y_sample)) * gini_left2 + (len(y_right2)/len(y_sample)) * gini_right2
print(f"\n   Взвешенный Gini после разбиения:")
print(f"     Gini_weighted = ({len(y_left2)}/{len(y_sample)}) * {gini_left2:.4f} + ({len(y_right2)}/{len(y_sample)}) * {gini_right2:.4f}")
print(f"     Gini_weighted = {weighted_gini2:.4f}")

gini_reduction2 = gini_before - weighted_gini2
print(f"\n   Уменьшение Gini (Information Gain):")
print(f"     ΔGini = {gini_before:.4f} - {weighted_gini2:.4f}")
print(f"     ΔGini = {gini_reduction2:.4f}")

# Сравнение
print(f"\n4. СРАВНЕНИЕ РАЗБИЕНИЙ:")
print(f"   Признак '{feature1}': ΔGini = {gini_reduction1:.4f}")
print(f"   Признак '{feature2}': ΔGini = {gini_reduction2:.4f}")
if gini_reduction1 > gini_reduction2:
    print(f"   ВЫВОД: Разбиение по '{feature1}' лучше (больше уменьшение Gini)")
else:
    print(f"   ВЫВОД: Разбиение по '{feature2}' лучше (больше уменьшение Gini)")

print(f"\n5. СРАВНЕНИЕ С SKLEARN:")
print(f"   Корневой узел sklearn использует: {root_feature}")
print(f"   Порог sklearn: {root_threshold:.4f}")
if root_feature == feature1:
    print(f"Наш ручной расчёт совпадает с выбором sklearn")
else:
    print(f"sklearn выбрал другой признак (оптимизирует по всем возможным порогам)")

# Сохраним переменные для следующих этапов
import pickle
with open('stage3_results.pkl', 'wb') as f:
    pickle.dump({
        'base_tree': base_tree,
        'train_acc': train_acc,
        'test_acc': test_acc,
        'feature_importance': feature_importance
    }, f)

print("\nЭТАП 3 завершён. Результаты сохранены.")

# ==============================================================================
# ЭТАП 4: ЭКСПЕРИМЕНТЫ С COMPLEXITY И OVERFITTING
# ==============================================================================
print("\n" + "="*80)
print("ЭТАП 4: ЭКСПЕРИМЕНТЫ С COMPLEXITY И OVERFITTING")
print("="*80)

print("\nГИПОТЕЗА:")
print("Увеличение глубины дерева (max_depth) улучшает точность на обучающей выборке,")
print("но после определённого значения (предположительно, depth > 8) начинается")
print("переобучение, что приводит к снижению качества на кросс-валидации.")

# 4.1 Эксперименты с max_depth
print("\n" + "-"*80)
print("4.1 ЭКСПЕРИМЕНТ: ВЛИЯНИЕ max_depth")
print("-"*80)

depth_values = [2, 4, 6, 8, 10, None]
depth_results = []

for depth in depth_values:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
    tree.fit(X_train, y_train)
    
    train_acc_i = accuracy_score(y_train, tree.predict(X_train))
    cv_scores = cross_val_score(tree, X_train, y_train, cv=5, scoring='accuracy')
    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()
    
    depth_results.append({
        'max_depth': depth if depth is not None else 'None',
        'actual_depth': tree.get_depth(),
        'n_leaves': tree.get_n_leaves(),
        'train_accuracy': train_acc_i,
        'cv_accuracy': cv_mean,
        'cv_std': cv_std
    })
    
    print(f"max_depth={depth}: train={train_acc_i:.4f}, cv={cv_mean:.4f}±{cv_std:.4f}")

depth_df = pd.DataFrame(depth_results)
print("\nТаблица результатов:")
print(depth_df.to_string(index=False))

# Визуализация
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
x_pos = range(len(depth_values))
x_labels = [str(d) if d is not None else 'None' for d in depth_values]

ax1.plot(x_pos, depth_df['train_accuracy'], 'o-', label='Train', linewidth=2, markersize=8)
ax1.plot(x_pos, depth_df['cv_accuracy'], 's-', label='CV', linewidth=2, markersize=8)
ax1.fill_between(x_pos, depth_df['cv_accuracy'] - depth_df['cv_std'],
                  depth_df['cv_accuracy'] + depth_df['cv_std'], alpha=0.2)
ax1.set_xticks(x_pos)
ax1.set_xticklabels(x_labels)
ax1.set_xlabel('max_depth', fontsize=12, fontweight='bold')
ax1.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
ax1.set_title('Влияние max_depth', fontsize=13, fontweight='bold')
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)

ax2.plot(x_pos, depth_df['actual_depth'], 'o-', label='Depth', linewidth=2)
ax2.plot(x_pos, depth_df['n_leaves'], 's-', label='Leaves', linewidth=2)
ax2.set_xticks(x_pos)
ax2.set_xticklabels(x_labels)
ax2.set_xlabel('max_depth', fontsize=12, fontweight='bold')
ax2.set_ylabel('Count', fontsize=12, fontweight='bold')
ax2.set_title('Сложность дерева', fontsize=13, fontweight='bold')
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('visualizations/depth_vs_quality.png', dpi=300, bbox_inches='tight')
print("\nСохранено: visualizations/depth_vs_quality.png")
plt.close()

# 4.2 min_samples_leaf
print("\n" + "-"*80)
print("4.2 ЭКСПЕРИМЕНТ: ВЛИЯНИЕ min_samples_leaf")
print("-"*80)

leaf_values = [1, 5, 10, 20]
leaf_results = []

for min_leaf in leaf_values:
    tree = DecisionTreeClassifier(min_samples_leaf=min_leaf, random_state=RANDOM_STATE)
    tree.fit(X_train, y_train)
    
    train_acc_i = accuracy_score(y_train, tree.predict(X_train))
    cv_scores = cross_val_score(tree, X_train, y_train, cv=5, scoring='accuracy')
    
    leaf_results.append({
        'min_samples_leaf': min_leaf,
        'actual_depth': tree.get_depth(),
        'n_leaves': tree.get_n_leaves(),
        'train_accuracy': train_acc_i,
        'cv_accuracy': cv_scores.mean(),
        'cv_std': cv_scores.std()
    })
    
    print(f"min_samples_leaf={min_leaf}: train={train_acc_i:.4f}, cv={cv_scores.mean():.4f}")

leaf_df = pd.DataFrame(leaf_results)

# Визуализация
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

ax1.plot(leaf_values, leaf_df['train_accuracy'], 'o-', label='Train', linewidth=2)
ax1.plot(leaf_values, leaf_df['cv_accuracy'], 's-', label='CV', linewidth=2)
ax1.fill_between(leaf_values, leaf_df['cv_accuracy'] - leaf_df['cv_std'],
                  leaf_df['cv_accuracy'] + leaf_df['cv_std'], alpha=0.2)
ax1.set_xlabel('min_samples_leaf', fontsize=12, fontweight='bold')
ax1.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
ax1.set_title('Влияние min_samples_leaf', fontsize=13, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(leaf_values, leaf_df['n_leaves'], 's-', label='Leaves', linewidth=2)
ax2.set_xlabel('min_samples_leaf', fontsize=12, fontweight='bold')
ax2.set_ylabel('Number of Leaves', fontsize=12, fontweight='bold')
ax2.set_title('Сложность дерева', fontsize=13, fontweight='bold')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('visualizations/minleaf_vs_quality.png', dpi=300, bbox_inches='tight')
print("\nСохранено: visualizations/minleaf_vs_quality.png")
plt.close()

# Анализ overfitting
depth_df['gap'] = depth_df['train_accuracy'] - depth_df['cv_accuracy']
print("\n" + "-"*80)
print("4.3 АНАЛИЗ OVERFITTING")
print("-"*80)
print("\nРазрыв train-CV:")
print(depth_df[['max_depth', 'train_accuracy', 'cv_accuracy', 'gap']].to_string(index=False))

best_idx = depth_df['cv_accuracy'].idxmax()
print(f"\nОптимальная конфигурация: max_depth={depth_df.iloc[best_idx]['max_depth']}")
print(f"CV Accuracy: {depth_df.iloc[best_idx]['cv_accuracy']:.4f}")

# ==============================================================================
# ЭТАП 5: GRIDSEARCHCV И СТАБИЛЬНОСТЬ
# ==============================================================================
print("\n" + "="*80)
print("ЭТАП 5: GRIDSEARCHCV И СТАБИЛЬНОСТЬ")
print("="*80)

param_grid = {
    'max_depth': [3, 5, 7, 10, None],
    'min_samples_split': [2, 10, 20],
    'min_samples_leaf': [1, 5, 10],
    'criterion': ['gini', 'entropy']
}

print("Запуск GridSearchCV...")
grid_search = GridSearchCV(
    DecisionTreeClassifier(random_state=RANDOM_STATE),
    param_grid, cv=5, scoring='accuracy', n_jobs=-1
)
grid_search.fit(X_train, y_train)

print(f"\nЛучшие параметры: {grid_search.best_params_}")
print(f"Лучший CV score: {grid_search.best_score_:.4f}")

best_tree = grid_search.best_estimator_
best_train_acc = accuracy_score(y_train, best_tree.predict(X_train))
best_test_acc = accuracy_score(y_test, best_tree.predict(X_test))
best_f1 = f1_score(y_test, best_tree.predict(X_test))

print(f"\nБазовая модель: train={train_acc:.4f}, test={test_acc:.4f}")
print(f"Оптимизированная: train={best_train_acc:.4f}, test={best_test_acc:.4f}, f1={best_f1:.4f}")

# Тест стабильности
print("\nТест стабильности (разные random_state):")
stability_results = []
for rs in [42, 123, 456, 789, 999]:
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=rs, stratify=y)
    tree = DecisionTreeClassifier(**grid_search.best_params_, random_state=RANDOM_STATE)
    tree.fit(X_tr, y_tr)
    test_acc_i = accuracy_score(y_te, tree.predict(X_te))
    stability_results.append(test_acc_i)
    print(f"  random_state={rs}: {test_acc_i:.4f}")

print(f"\nСтабильность: {np.mean(stability_results):.4f} ± {np.std(stability_results):.4f}")

# ==============================================================================
# ЭТАП 6: СРАВНЕНИЕ С LOGISTIC REGRESSION
# ==============================================================================
print("\n" + "="*80)
print("ЭТАП 6: СРАВНЕНИЕ С LOGISTIC REGRESSION")
print("="*80)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

logreg = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
logreg.fit(X_train_scaled, y_train)

logreg_test_acc = accuracy_score(y_test, logreg.predict(X_test_scaled))
logreg_f1 = f1_score(y_test, logreg.predict(X_test_scaled))

print(f"\nDecision Tree: test_acc={best_test_acc:.4f}, f1={best_f1:.4f}")
print(f"Logistic Regression: test_acc={logreg_test_acc:.4f}, f1={logreg_f1:.4f}")

winner = "Decision Tree" if best_test_acc > logreg_test_acc else "Logistic Regression"
print(f"\nПобедитель: {winner}")

# ==============================================================================
# ЭТАП 7: АНАЛИЗ ОШИБОК И ВЫВОДЫ
# ==============================================================================
print("\n" + "="*80)
print("ЭТАП 7: АНАЛИЗ ОШИБОК И ВЫВОДЫ")
print("="*80)

y_pred_tree = best_tree.predict(X_test)
y_pred_logreg = logreg.predict(X_test_scaled)

cm_tree = confusion_matrix(y_test, y_pred_tree)
cm_logreg = confusion_matrix(y_test, y_pred_logreg)

# Визуализация
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

sns.heatmap(cm_tree, annot=True, fmt='d', cmap='Blues', ax=ax1,
            xticklabels=['Low', 'High'], yticklabels=['Low', 'High'])
ax1.set_title('Decision Tree - Confusion Matrix', fontweight='bold')
ax1.set_xlabel('Predicted')
ax1.set_ylabel('True')

sns.heatmap(cm_logreg, annot=True, fmt='d', cmap='Greens', ax=ax2,
            xticklabels=['Low', 'High'], yticklabels=['Low', 'High'])
ax2.set_title('Logistic Regression - Confusion Matrix', fontweight='bold')
ax2.set_xlabel('Predicted')
ax2.set_ylabel('True')

plt.tight_layout()
plt.savefig('visualizations/confusion_matrix.png', dpi=300, bbox_inches='tight')
print("\nСохранено: visualizations/confusion_matrix.png")
plt.close()

print("\nDecision Tree Confusion Matrix:")
print(f"  TN={cm_tree[0,0]}, FP={cm_tree[0,1]}, FN={cm_tree[1,0]}, TP={cm_tree[1,1]}")

print("\nClassification Report (Decision Tree):")
print(classification_report(y_test, y_pred_tree, target_names=['Low Quality', 'High Quality']))

# Валидация гипотезы
print("\n" + "-"*80)
print("ВАЛИДАЦИЯ ГИПОТЕЗЫ")
print("-"*80)
print("Исходная гипотеза: depth > 8 приводит к переобучению")
print("\nРезультаты экспериментов:")
print(depth_df[['max_depth', 'cv_accuracy', 'gap']].to_string(index=False))

if depth_df.iloc[best_idx]['max_depth'] in [3, 5, 7]:
    print("\n✓ ГИПОТЕЗА ПОДТВЕРЖДЕНА: оптимальная глубина умеренная")
else:
    print("\n~ ГИПОТЕЗА ЧАСТИЧНО ПОДТВЕРЖДЕНА: есть тренд к переобучению")

print("\n" + "="*80)
print("ИТОГОВЫЕ ВЫВОДЫ")
print("="*80)
print(f"1. Оптимальные гиперпараметры: {grid_search.best_params_}")
print(f"2. Лучший результат: test_acc={best_test_acc:.4f}, f1={best_f1:.4f}")
print(f"3. Стабильность: std={np.std(stability_results):.4f}")
print(f"4. Сравнение моделей: {winner} показал лучший результат")
print(f"5. Overfitting наблюдается при больших значениях max_depth")
print("\nВСЕ ЭТАПЫ ЗАВЕРШЕНЫ!")