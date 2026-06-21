# -*- coding: utf-8 -*-
"""
Анализ эффективности рекламных кампаний
Датасет: marketing_campaign_dataset.xlsx

Скрипт выполняет:
1. Загрузку данных
2. Предобработку (очистка, типы данных, дубликаты, пропуски)
3. Анализ данных (сводные таблицы, графики, сохранение .png)
4. Построение модели линейной регрессии для прогнозирования ROI
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

INPUT_FILE = "marketing_campaign_dataset.xlsx"

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)


# ============================================================
# 1. ЗАГРУЗКА ДАННЫХ
# ============================================================
df = pd.read_excel(INPUT_FILE)
print(f"Исходный размер датасета: {df.shape[0]} строк, {df.shape[1]} столбцов")
print(df.head())


# ============================================================
# 2. ЧТЕНИЕ И ПРЕДОБРАБОТКА ДАННЫХ
# ============================================================

# 2.1. Убираем лишние столбцы
df = df.drop(columns=["Language", "Date"], errors="ignore")


# 2.2. Приводим числовые столбцы к числовому типу
def clean_numeric(series: pd.Series) -> pd.Series:
    """Удаляет из строки $, %, запятые и прочие символы, оставляя число."""
    if not pd.api.types.is_numeric_dtype(series):
        series = series.astype(str).str.replace(r"[^\d.\-]", "", regex=True)
        series = series.replace("", np.nan)
    return pd.to_numeric(series, errors="coerce")


def parse_duration_to_days(value):
    """Duration хранится как '30 days' / '4 weeks' -> переводим всё в дни."""
    if pd.isna(value):
        return np.nan
    s = str(value).lower()
    digits = "".join(c for c in s if c.isdigit() or c == ".")
    if digits == "":
        return np.nan
    num = float(digits)
    return num * 7 if "week" in s else num


df["Duration"] = (
    df["Duration"].apply(parse_duration_to_days)
    if not pd.api.types.is_numeric_dtype(df["Duration"])
    else pd.to_numeric(df["Duration"], errors="coerce")
)

numeric_cols = ["ROI", "Acquisition_Cost", "Conversion_Rate",
                "Impressions", "Clicks", "Engagement_Score"]
for col in numeric_cols:
    df[col] = clean_numeric(df[col])

# 2.3. Удаляем дубликаты и пропуски
rows_before = len(df)
df = df.drop_duplicates()
df = df.dropna()
rows_after = len(df)
print(f"\nУдалено строк (дубликаты + пропуски): {rows_before - rows_after}")
print(f"Итоговый размер датасета: {rows_after} строк")


# ============================================================
# 3. АНАЛИЗ ДАННЫХ И МОДЕЛИРОВАНИЕ
# ============================================================

# 3.1. Новый столбец: среднее число кликов за день
df["Click_for_day"] = df["Clicks"] / df["Duration"]

# ---------- 3.2. Сводная таблица по каналам ----------
channel_pivot = (
    df.groupby("Channel_Used")
    .agg(
        Impressions_sum=("Impressions", "sum"),
        Click_for_day_mean=("Click_for_day", "mean"),
        Conversion_Rate_mean=("Conversion_Rate", "mean"),
        Acquisition_Cost_mean=("Acquisition_Cost", "mean"),
        ROI_mean=("ROI", "mean"),
    )
    .round(2)
    .sort_values("ROI_mean", ascending=False)
)
print("\n=== Сводная таблица по каналам (Channel_Used) ===")
print(channel_pivot)

# Эффективность = высокая конверсия при низкой стоимости
channel_pivot["Conversion_per_Cost"] = (
    channel_pivot["Conversion_Rate_mean"] / channel_pivot["Acquisition_Cost_mean"]
)

print(f"\nКанал с наибольшим числом кликов в день: "
      f"{channel_pivot['Click_for_day_mean'].idxmax()}")
print(f"Канал с наибольшим суммарным охватом (Impressions): "
      f"{channel_pivot['Impressions_sum'].idxmax()}")
print(f"Канал с наибольшим средним ROI: "
      f"{channel_pivot['ROI_mean'].idxmax()}")
print(f"Канал с лучшим соотношением конверсия/стоимость: "
      f"{channel_pivot['Conversion_per_Cost'].idxmax()}")

# ---------- 3.3. Сводная таблица по компаниям ----------
company_pivot = (
    df.groupby("Company")
    .agg(
        Conversion_Rate_mean=("Conversion_Rate", "mean"),
        Acquisition_Cost_mean=("Acquisition_Cost", "mean"),
        ROI_mean=("ROI", "mean"),
    )
    .round(2)
    .sort_values("ROI_mean", ascending=False)
)
print("\n=== Сводная таблица по компаниям (Company) ===")
print(company_pivot)

company_pivot["Conversion_per_Cost"] = (
    company_pivot["Conversion_Rate_mean"] / company_pivot["Acquisition_Cost_mean"]
)
print(f"\nКомпания с наибольшим средним ROI: "
      f"{company_pivot['ROI_mean'].idxmax()}")
print(f"Компания с лучшим соотношением конверсия/стоимость: "
      f"{company_pivot['Conversion_per_Cost'].idxmax()}")

# ---------- 3.4. Топ каналов: ROI и Click_for_day ----------
print("\n=== Топ каналов по среднему ROI ===")
print(channel_pivot["ROI_mean"].sort_values(ascending=False))

print("\n=== Топ каналов по среднему Click_for_day ===")
print(channel_pivot["Click_for_day_mean"].sort_values(ascending=False))

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

channel_pivot["ROI_mean"].sort_values(ascending=False).plot(
    kind="bar", ax=axes[0], color="steelblue")
axes[0].set_title("Топ каналов по среднему ROI")
axes[0].set_ylabel("Средний ROI")
axes[0].set_xlabel("Канал")
axes[0].tick_params(axis="x", rotation=45)

channel_pivot["Click_for_day_mean"].sort_values(ascending=False).plot(
    kind="bar", ax=axes[1], color="darkorange")
axes[1].set_title("Топ каналов по среднему Click_for_day")
axes[1].set_ylabel("Среднее число кликов в день")
axes[1].set_xlabel("Канал")
axes[1].tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.savefig("top_channels_roi_clicks.png", dpi=150)
plt.show()
plt.close()

# ---------- 3.5. Топ Target_Audience по ROI ----------
audience_roi = df.groupby("Target_Audience")["ROI"].mean().sort_values(ascending=False)
print("\n=== Эффективность целевых аудиторий по среднему ROI (топ) ===")
print(audience_roi.round(2))

plt.figure(figsize=(10, 6))
audience_roi.plot(kind="bar", color="mediumseagreen")
plt.title("Топ эффективных целевых аудиторий по ROI")
plt.ylabel("Средний ROI")
plt.xlabel("Целевая аудитория")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("top_audience_roi.png", dpi=150)
plt.show()
plt.close()

# ---------- 3.6. Топ Customer_Segment по ROI ----------
segment_roi = df.groupby("Customer_Segment")["ROI"].mean().sort_values(ascending=False)
print("\n=== Эффективность сегментов клиентов по среднему ROI (топ) ===")
print(segment_roi.round(2))

plt.figure(figsize=(10, 6))
segment_roi.plot(kind="bar", color="mediumpurple")
plt.title("Топ эффективных сегментов клиентов по ROI")
plt.ylabel("Средний ROI")
plt.xlabel("Сегмент клиентов")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("top_segment_roi.png", dpi=150)
plt.show()
plt.close()

# ---------- 3.7. Пузырьковая диаграмма ----------
# При большом числе кампаний (десятки/сотни тысяч строк) график со всеми
# точками превращается в нечитаемое пятно, поэтому для отрисовки берём
# случайную выборку (поиск лучшей/худшей кампании ниже выполняется по ВСЕМ данным).
BUBBLE_SAMPLE_SIZE = 3000
bubble_df = (
    df.sample(n=BUBBLE_SAMPLE_SIZE, random_state=42)
    if len(df) > BUBBLE_SAMPLE_SIZE
    else df
)

plt.figure(figsize=(12, 8))
channels_list = bubble_df["Channel_Used"].unique()
colors = plt.cm.tab10(np.linspace(0, 1, len(channels_list)))
color_map = dict(zip(channels_list, colors))

for ch in channels_list:
    subset = bubble_df[bubble_df["Channel_Used"] == ch]
    plt.scatter(
        subset["Acquisition_Cost"],
        subset["Conversion_Rate"],
        s=subset["ROI"] * 15,        # размер пузыря = ROI
        alpha=0.4,
        color=color_map[ch],
        label=ch,
        edgecolors="white",
        linewidths=0.4,
    )

plt.xlabel("Acquisition_Cost (стоимость привлечения)")
plt.ylabel("Conversion_Rate (конверсия)")
title_suffix = f" (выборка {BUBBLE_SAMPLE_SIZE} из {len(df)})" if len(df) > BUBBLE_SAMPLE_SIZE else ""
plt.title(f"Кампании: стоимость / конверсия / ROI (размер) / канал (цвет){title_suffix}")
plt.legend(title="Channel_Used", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig("bubble_chart_campaigns.png", dpi=150)
plt.show()
plt.close()

# ---------- 3.8. Поиск лучшей и худшей кампании по соотношению ----------
# стоимость (Acquisition_Cost) / конверсия (Conversion_Rate) / ROI
# Лучшая: низкая стоимость + высокая конверсия (верхний левый угол диаграммы).
# Худшая: высокая стоимость + низкая конверсия (нижний правый угол).
cost_norm = (df["Acquisition_Cost"] - df["Acquisition_Cost"].min()) / (
    df["Acquisition_Cost"].max() - df["Acquisition_Cost"].min()
)
conv_norm = (df["Conversion_Rate"] - df["Conversion_Rate"].min()) / (
    df["Conversion_Rate"].max() - df["Conversion_Rate"].min()
)

best_idx = (conv_norm - cost_norm).idxmax()    # дешёвая + конверсионная
worst_idx = (cost_norm - conv_norm).idxmax()   # дорогая + неконверсионная

cols_to_show = ["Campaign_ID", "Company", "Channel_Used",
                 "Acquisition_Cost", "Conversion_Rate", "ROI"]

print("\n=== Лучшая кампания (низкая стоимость, высокая конверсия) ===")
print(df.loc[best_idx, cols_to_show])

print("\n=== Худшая кампания (высокая стоимость, низкая конверсия) ===")
print(df.loc[worst_idx, cols_to_show])


# ============================================================
# 4. КОРРЕЛЯЦИОННЫЙ АНАЛИЗ И МОДЕЛЬ ЛИНЕЙНОЙ РЕГРЕССИИ
# ============================================================

# 4.1. Корреляция Engagement_Score и Conversion_Rate
correlation = df["Engagement_Score"].corr(df["Conversion_Rate"])
print(f"\nКорреляция Engagement_Score и Conversion_Rate: {correlation:.3f}")

# 4.2. Модель: ROI = f(Acquisition_Cost, Clicks)
X = df[["Acquisition_Cost", "Clicks"]]
y = df["ROI"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("\n=== Модель линейной регрессии: прогноз ROI ===")
print(f"Acquisition_Cost coef: {model.coef_[0]:.6f}")
print(f"Clicks coef:           {model.coef_[1]:.6f}")
print(f"Intercept:             {model.intercept_:.4f}")
print(f"R^2 (тестовая выборка): {r2:.3f}")
print(f"MAE (тестовая выборка): {mae:.3f}")

# Пример прогноза
example = pd.DataFrame({"Acquisition_Cost": [10000], "Clicks": [500]})
predicted_roi = model.predict(example)[0]
print(f"\nПример прогноза: Acquisition_Cost=10000, Clicks=500 -> "
      f"прогнозируемый ROI = {predicted_roi:.3f}")

print("\nГрафики сохранены в текущей папке:")
print(" - top_channels_roi_clicks.png")
print(" - top_audience_roi.png")
print(" - top_segment_roi.png")
print(" - bubble_chart_campaigns.png")