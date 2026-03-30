import streamlit as st
import joblib
import pandas as pd
import numpy as np

# ------------------ Настройка страницы ------------------
st.set_page_config(page_title="Калькулятор риска ВМД", layout="centered")
st.title("🩺 Калькулятор индивидуального риска возрастной макулярной дегенерации (ВМД)")
st.markdown("""
Данный калькулятор основан на модели машинного обучения (XGBoost), обученной на данных о 12 генетических маркерах, возрасте и поле.  
Модель позволяет оценить вероятность наличия ВМД у пациента.
""")

# ------------------ Загрузка модели и признаков ------------------
@st.cache_resource
def load_model_and_features():
    try:
        model = joblib.load("best_model_xgboost.pkl")
        feature_names = joblib.load("feature_names.pkl")
        return model, feature_names
    except FileNotFoundError:
        st.error("Файлы модели не найдены. Убедитесь, что `best_model_xgboost.pkl` и `feature_names.pkl` находятся в текущей папке.")
        return None, None

model, feature_names = load_model_and_features()
if model is None:
    st.stop()

# ------------------ Определение SNP и риск-аллелей ------------------
snp_info = {
    "CFH_rs800292": {"risk_allele": "G", "genotypes": ["G/G", "G/A", "A/A"]},
    "CFH_rs1061170": {"risk_allele": "C", "genotypes": ["C/C", "C/T", "T/T"]},
    "ARMS2_rs10490924": {"risk_allele": "T", "genotypes": ["T/T", "T/G", "G/G"]},
    "C3_rs2230199": {"risk_allele": "G", "genotypes": ["G/G", "G/C", "C/C"]},
    "VEGF_rs699947": {"risk_allele": "A", "genotypes": ["A/A", "A/C", "C/C"]},
    "VEGF_rs833061": {"risk_allele": "C", "genotypes": ["C/C", "C/T", "T/T"]},
    "VEGF_rs699946": {"risk_allele": "G", "genotypes": ["G/G", "G/A", "A/A"]},
    "VEGF_rs3025039": {"risk_allele": "C", "genotypes": ["C/C", "C/T", "T/T"]},
    "KDR_rs2305945": {"risk_allele": "T", "genotypes": ["T/T", "T/G", "G/G"]},
    "KDR_rs1870377": {"risk_allele": "A", "genotypes": ["A/A", "A/T", "T/T"]},
    "KDR_rs4576072": {"risk_allele": "T", "genotypes": ["T/T", "T/C", "C/C"]},
    "KDR_rs2071559": {"risk_allele": "A", "genotypes": ["A/A", "A/G", "G/G"]}
}

# ------------------ Функция кодирования генотипа ------------------
def encode_genotype(genotype, risk_allele):
    """
    Преобразует строку генотипа (например, 'C/T') в число риск-аллелей (0,1,2).
    """
    if pd.isna(genotype):
        return np.nan
    gt = genotype.replace(" ", "")
    if "/" in gt:
        alleles = gt.split("/")
    else:
        alleles = list(gt)
    count = sum(1 for a in alleles if a == risk_allele)
    return count

# ------------------ Интерфейс ввода данных ------------------
st.header("Введите данные пациента")

# Возраст – теперь обычное число
age = st.number_input("Возраст (лет)", min_value=40, max_value=100, value=70, step=1, format="%d")

# Пол
sex = st.radio("Пол", ["Мужской", "Женский"])
sex_encoded = 1 if sex == "Мужской" else 0

st.subheader("Генетические маркеры")
st.caption("Выберите генотип для каждого SNP. Порядок важен!")

user_genotypes = {}
# Используем два столбца для компактности
cols = st.columns(2)
for i, (snp_name, info) in enumerate(snp_info.items()):
    with cols[i % 2]:
        # Отображаем название для пользователя (без подчёркиваний)
        display_name = snp_name.replace("_", " ")
        selected = st.selectbox(
            display_name,
            options=info["genotypes"],
            index=0,
            key=f"snp_{i}"
        )
        user_genotypes[snp_name] = selected

# ------------------ Прогнозирование ------------------
if st.button("Рассчитать риск"):
    # Собираем признаки в том порядке, который ожидает модель
    input_data = {}
    for name in feature_names:
        if name == "возраст":
            input_data[name] = age
        elif name == "Пол":
            input_data[name] = sex_encoded
        elif name.endswith("_encoded"):
            # Извлекаем базовое имя (например, "CFH_rs800292")
            base_name = name.replace("_encoded", "")
            if base_name in user_genotypes:
                gt = user_genotypes[base_name]
                risk = snp_info[base_name]["risk_allele"]
                encoded = encode_genotype(gt, risk)
                input_data[name] = encoded
            else:
                # Если не нашли в словаре, выводим предупреждение
                st.warning(f"Неизвестный SNP: {base_name}")
                input_data[name] = np.nan
        else:
            # На всякий случай (маловероятно)
            input_data[name] = np.nan

    # Проверяем, все ли признаки заполнены
    df_input = pd.DataFrame([input_data])
    missing = df_input.columns[df_input.isnull().any()].tolist()
    if missing:
        st.error(f"Не удалось заполнить следующие признаки: {missing}")
        st.write("Проверьте, все ли генотипы выбраны, и что файл модели соответствует этому коду.")
    else:
        # Предсказание вероятности (класс 1 – ВМД)
        proba = model.predict_proba(df_input)[0, 1]
        st.success(f"**Вероятность наличия ВМД: {proba:.1%}**")
        if proba > 0.5:
            st.warning("Высокий риск. Рекомендуется консультация офтальмолога.")
        else:
            st.info("Низкий риск. Однако регулярные профилактические осмотры сохраняются.")

# ------------------ Пояснения ------------------
st.markdown("---")
st.markdown("""
**Как интерпретировать результат:**  
Вероятность > 50% указывает на высокий риск развития ВМД. Модель обучена на данных пациентов европейской популяции и учитывает 12 SNP в генах CFH, ARMS2, C3, VEGF, KDR, а также возраст и пол.  
*Модель предназначена для научных и образовательных целей, не заменяет врачебную консультацию.*
""")