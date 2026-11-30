from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Car Price Prediction', layout='wide')

@st.cache_resource
def load_model():
    with (ROOT / 'models/ridge_model.pickle').open('rb') as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    return pd.read_csv(ROOT / 'data/cars_train.csv')

st.title('Car Price Prediction')
st.caption('Оценка стоимости автомобилей с помощью Ridge Regression')
try:
    artifact = load_model()
    df = load_data()
except Exception as exc:
    st.error(f'Не удалось загрузить файлы проекта: {exc}')
    st.stop()

model = artifact['model']
features = artifact['feature_names']
num_cols = artifact['numeric_features']
cat_cols = artifact['categorical_features']
medians = artifact['medians']
encoder = model.named_steps['preprocessor'].named_transformers_['ohe']
categories = dict(zip(cat_cols, encoder.categories_))

def prepare_input(raw):
    missing = [c for c in features if c not in raw.columns]
    if missing:
        raise ValueError('Отсутствуют столбцы: ' + ', '.join(missing))
    X = raw[features].copy()
    for c in num_cols + ['seats']:
        values = X[c]
        if c in ['mileage', 'engine', 'max_power']:
            values = values.astype(str).str.extract(r'(\d+\.?\d*)')[0]
        parsed = pd.to_numeric(values, errors='coerce')
        if (parsed.isna() & X[c].notna()).any():
            raise ValueError(f'Некорректное числовое значение: {c}')
        X[c] = parsed.fillna(medians[c])
        if not np.isfinite(X[c]).all() or (X[c] < 0).any():
            raise ValueError(f'Недопустимое значение: {c}')
        if c in ['engine', 'seats']:
            X[c] = X[c].astype(int)
    for c in cat_cols:
        if c != 'seats':
            X[c] = X[c].astype('string').str.strip()
        if X[c].isna().any():
            raise ValueError(f'Пропущены категории: {c}')
        if not X[c].isin(categories[c]).all():
            st.warning(f'В {c} есть неизвестные категории. Они будут закодированы нулями.')
    return X

def predict(raw):
    return model.predict(prepare_input(raw))

eda, inference, analysis = st.tabs(['Анализ данных', 'Предсказание стоимости', 'Анализ модели'])
with eda:
    a,b,c = st.columns(3)
    a.metric('Автомобилей', f'{len(df):,}')
    b.metric('Медианная цена', f"{df.selling_price.median():,.0f}")
    c.metric('Средняя цена', f"{df.selling_price.mean():,.0f}")
    st.subheader('Распределение стоимости')
    log_scale = st.checkbox('Логарифмическая шкала цены')
    fig, ax = plt.subplots(figsize=(9,4))
    sns.histplot(data=df[df.selling_price > 0] if log_scale else df, x='selling_price', bins=50, log_scale=log_scale, ax=ax)
    st.pyplot(fig); plt.close(fig)
    st.subheader('Корреляции числовых признаков')
    fig, ax = plt.subplots(figsize=(9,6))
    sns.heatmap(df.corr(numeric_only=True), annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, ax=ax)
    st.pyplot(fig); plt.close(fig)
    st.subheader('Зависимость цены от характеристик')
    feature = st.selectbox('Признак', num_cols)
    fig, ax = plt.subplots(figsize=(9,4))
    sns.scatterplot(data=df, x=feature, y='selling_price', alpha=.35, ax=ax)
    st.pyplot(fig); plt.close(fig)
    st.subheader('Цена по типу топлива')
    fig, ax = plt.subplots(figsize=(9,4))
    sns.boxplot(data=df, x='fuel', y='selling_price', ax=ax)
    st.pyplot(fig); plt.close(fig)
    st.caption('Графики построены по очищенной тренировочной выборке.')

with inference:
    manual, batch = st.tabs(['Один автомобиль', 'CSV-файл'])
    with manual:
        with st.form('car_form'):
            left,right = st.columns(2)
            with left:
                year = st.number_input('Год выпуска', min_value=1900, max_value=2100, value=2018)
                km = st.number_input('Пробег, км', min_value=0, value=60000, step=1000)
                mileage = st.number_input('Mileage (km/l или km/kg)', min_value=0.0, value=19.5)
                engine = st.number_input('Объём двигателя, cc', min_value=1, value=1197)
                power = st.number_input('Мощность, bhp', min_value=0.0, value=82.0)
            with right:
                chosen = {c: st.selectbox(label, categories[c].tolist()) for c,label in [('fuel','Топливо'),('seller_type','Тип продавца'),('transmission','Коробка передач'),('owner','Владелец'),('seats','Количество мест')]}
            submitted = st.form_submit_button('Предсказать стоимость', type='primary')
        if submitted:
            try:
                row = dict(year=year, km_driven=km, mileage=mileage, engine=engine, max_power=power, **chosen)
                price = predict(pd.DataFrame([row]))[0]
                st.metric('Предсказанная стоимость', f'{price:,.0f}')
                if price < 0: st.warning('Модель вернула отрицательную цену. Такой прогноз непригоден для практического использования.')
            except Exception as exc: st.error(str(exc))
        st.caption('Цена выражена в единицах исходного датасета.')
    with batch:
        template = df[features].head(1).to_csv(index=False)
        st.download_button('Скачать пример CSV', template, 'example.csv', 'text/csv')
        uploaded = st.file_uploader('Загрузите CSV с характеристиками автомобилей', type=['csv'])
        if uploaded is not None:
            try:
                raw = pd.read_csv(uploaded)
                st.dataframe(raw.head())
                if st.button('Рассчитать стоимость автомобилей'):
                    result = raw.copy()
                    result['predicted_price'] = predict(raw)
                    st.dataframe(result)
                    if (result.predicted_price < 0).any(): st.warning('Некоторые прогнозы отрицательны.')
                    st.download_button('Скачать результаты', result.to_csv(index=False), 'predictions.csv', 'text/csv')
            except Exception as exc: st.error(f'Ошибка обработки CSV: {exc}')

with analysis:
    st.subheader('Ridge Regression + OneHotEncoding')
    metrics = artifact.get('metrics', {})
    if metrics:
        a,b,c = st.columns(3)
        a.metric('R² (test)', f"{metrics['r2']:.4f}")
        b.metric('RMSE (test)', f"{metrics['rmse']:,.0f}")
        c.metric('Business metric (test)', f"{metrics['business_metric']:.1%}")
    ridge = model.named_steps['model']
    st.write(f'Alpha: {ridge.alpha:.6g}')
    weights = pd.DataFrame({'feature': model.named_steps['preprocessor'].get_feature_names_out(), 'coefficient': ridge.coef_.ravel()})
    weights = weights.sort_values('coefficient', key=lambda s: s.abs(), ascending=False)
    fig, ax = plt.subplots(figsize=(10, max(4, len(weights)*.35)))
    ax.barh(weights.feature, weights.coefficient, color=['#287eac' if w >= 0 else '#c65c47' for w in weights.coefficient])
    ax.invert_yaxis(); ax.axvline(0, color='gray', linewidth=1)
    ax.set_xlabel('Коэффициент Ridge'); fig.tight_layout()
    st.pyplot(fig); plt.close(fig)
    st.dataframe(weights, hide_index=True)
    st.caption('Числовые признаки стандартизованы, а OHE-признаки бинарны. Их коэффициенты не полностью сопоставимы по масштабу.')
    st.write('Ограничения: модель линейная, не учитывает марку автомобиля и различия единиц mileage. Возможны большие ошибки и отрицательные прогнозы.')
