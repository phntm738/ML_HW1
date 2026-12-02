import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib


from pipeline import DropCategorical, ApplyExistingScaler


st.set_page_config(
    page_title="Car selling_price Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_pipeline():
    return joblib.load("model_pipeline.joblib")


@st.cache_data
def load_train_data():
    url = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"
    return pd.read_csv(url)


def clean_units(df):
    df = df.copy()
    for col in ['mileage', 'engine', 'max_power']:
        df[col] = (df[col]
                   .astype(str)
                   .str.extract(r'(\d+(?:\.\d+)?)', expand=False)
                   .astype(float))
    return df


@st.cache_data
def preprocess_data(df):
    target = 'selling_price'
    feature_cols = [c for c in df.columns if c != target]
    df = df.drop_duplicates(subset=feature_cols, keep='first')

    df = clean_units(df).drop(columns=['torque'])

    medians = df.median(numeric_only=True)
    df = df.fillna(medians)
    return df


pipeline = load_pipeline()
df_train = load_train_data()
df_train = preprocess_data(df_train)


st.title("Предсказание цены автомобиля")


section = st.sidebar.radio(
    "Раздел",
    ["EDA", "Предсказание", "Веса модели"],
)


if section == "EDA":
    st.header("Разведочный анализ данных (EDA)")

    col1, col2 = st.columns(2)
    col1.metric("Объектов в train", f"{len(df_train):,}")
    col2.metric("Признаков", df_train.shape[1])


    st.subheader("Корреляционная матрица (числовые признаки)")
    num_cols = df_train.select_dtypes(include="number").columns.tolist()
    corr = df_train[num_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                square=True, linewidths=0.5, ax=ax)
    st.pyplot(fig)
    plt.close(fig)
    st.caption("`max_power`, `engine`, `year` сильнее всего коррелируют с ценой; `engine` и `max_power` коррелируют между собой.")

    st.subheader("Pairplot: попарные распределения числовых признаков")
    g = sns.pairplot(
        df_train[num_cols],
        diag_kind='kde',
        corner=True,
        plot_kws={'alpha': 0.4, 's': 15, 'edgecolor': 'none'},
        diag_kws={'fill': True, 'alpha': 0.5},
        height=2.2,
    )
    st.pyplot(g.figure)
    plt.close(g.figure)

    st.subheader("Боксплоты: цена по категориям")
    cat_cols = [c for c in ["fuel", "transmission", "seller_type"] if c in df_train.columns]
    if cat_cols:
        fig, axes = plt.subplots(1, len(cat_cols), figsize=(5 * len(cat_cols), 4))
        if len(cat_cols) == 1:
            axes = [axes]
        for ax, col in zip(axes, cat_cols):
            sns.boxplot(data=df_train, x=col, y="selling_price", ax=ax)
            ax.set_title(f"price по {col}")
            ax.tick_params(axis="x", rotation=30)
        st.pyplot(fig)
        plt.close(fig)


elif section == "Предсказание":
    st.header("Предсказание цены")
    st.markdown("Загрузите CSV с признаками")

    uploaded = st.file_uploader("CSV с признаками (столбцы 'year', 'km_driven', 'mileage', 'engine', 'max_power', 'seats' должны быть преобразованы к числам)", type=["csv"])
    if uploaded is not None:
        try:
            df_input = pd.read_csv(uploaded)
            st.write("Загружено строк:", len(df_input))
            st.dataframe(df_input.head())

            with st.spinner("Считаем предсказания..."):
                preds = pipeline.predict(df_input)

            result = df_input.copy()
            result["predicted_selling_price"] = preds
            st.success("Готово!")
            st.dataframe(result)

            csv_out = result.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Скачать результат (CSV)",
                data=csv_out,
                file_name="predictions.csv",
                mime="text/csv",
            )
        except Exception as e:
            st.error(f"Ошибка при обработке CSV: {e}")
            st.info("Проверьте, что колонки имеют правильный формат")


elif section == "Веса модели":
    st.header("Коэффициенты (веса) модели")

    try:
        if hasattr(pipeline, "named_steps"):
            estimator = pipeline.named_steps[list(pipeline.named_steps)[-1]]
        else:
            estimator = pipeline
        coefs = estimator.coef_
    except AttributeError:
        st.error("Модель не содержит коэффициентов (не линейная?)")
        coefs = None

    if coefs is not None:
        feature_names = pipeline.named_steps["drop_cat"].numeric_cols

        coef_df = pd.DataFrame({
            "feature": feature_names[:len(coefs)],
            "coef": coefs,
        }).assign(abs_coef=lambda d: d["coef"].abs()).sort_values("abs_coef", ascending=True)

        fig, ax = plt.subplots(figsize=(10, max(4, len(coef_df) * 0.35)))
        colors = ["#d62728" if c < 0 else "#2ca02c" for c in coef_df["coef"]]
        ax.barh(coef_df["feature"], coef_df["coef"], color=colors, edgecolor="black", linewidth=0.5)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Коэффициент (стандартизованные признаки)")
        ax.set_title("Веса модели: зелёный — увеличивает цену, красный — уменьшает")
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Таблица коэффициентов")
        st.dataframe(coef_df.sort_values("abs_coef", ascending=False))
