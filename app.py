from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from tensorflow import keras

st.set_page_config(page_title="심장신호등", page_icon="🚦", layout="wide")


@st.cache_resource
def load_models():
    folder = Path(__file__).parent  # app.py와 같은 폴더에서 파일을 찾음
    model = keras.models.load_model(folder / "model.keras")
    scaler = joblib.load(folder / "scaler.pkl")
    return model, scaler


# 숫자 입력칸: (이름, 최솟값, 최댓값, 기본값, 간격) - 범위는 학습 데이터(Cleveland 297명) 범위
NUM_FIELDS = {
    "age": ("나이 (세)", 29, 77, 54, 1),
    "trestbps": ("안정 시 혈압 (mmHg)", 94, 200, 130, 1),
    "chol": ("콜레스테롤 (mg/dL)", 126, 564, 240, 1),
    "thalach": ("최대 심박수 (회/분)", 71, 202, 150, 1),
    "oldpeak": ("ST 하강 (mm)", 0.0, 6.2, 1.0, 0.1),
}

# 선택 입력칸: 화면에 보이는 이름 -> 데이터에 들어 있는 번호
SELECT_FIELDS = {
    "sex": ("성별", {"여성": 0, "남성": 1}),
    "cp": ("가슴 통증 유형", {"전형적 협심증": 1, "비전형적 협심증": 2, "협심증이 아닌 통증": 3, "증상 없음": 4}),
    "fbs": ("공복 혈당 120 초과", {"아니오": 0, "예": 1}),
    "restecg": ("안정 시 심전도", {"정상": 0, "ST-T 이상": 1, "좌심실 비대": 2}),
    "exang": ("운동 유발 협심증", {"아니오": 0, "예": 1}),
    "slope": ("ST 기울기", {"올라감": 1, "평평함": 2, "내려감": 3}),
    "ca": ("주요 혈관 수", {"0개": 0, "1개": 1, "2개": 2, "3개": 3}),
    "thal": ("탈륨 검사 결과", {"정상": 3, "고정 결손": 6, "가역 결손": 7}),
}

# 모델에 넣는 순서 (학습 때와 같아야 함)
ORDER = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
         "thalach", "exang", "oldpeak", "slope", "ca", "thal"]


def predict(values):
    """입력 13개(dict) -> 심장질환 가능성(0~100%)"""
    model, scaler = load_models()
    x = np.array([[values[k] for k in ORDER]], dtype="float32")
    prob = float(model.predict(scaler.transform(x), verbose=0)[0][0])
    return prob * 100


def get_stage(percent):
    if percent < 40:
        return "낮음"
    if percent <= 60:
        return "보통"
    return "높음"


def hr_warning(age, thalach):
    """최대 심박수가 '220 - 나이'보다 20회 넘게 높으면 True"""
    return thalach > (220 - age) + 20


# ---------------- 화면 ----------------
st.title("🚦 심장신호등")
st.info("이 결과는 진단이 아닌 참고용입니다. 최종 판단은 반드시 의사가 합니다.")
st.caption("가슴 통증 환자의 검사 수치 13개로 심장질환 가능성을 보여 주는 참고용 앱 · 의료인공지능실무 수업 시연용 · 투정 팀")

with st.sidebar:
    st.header("검사 수치 입력 (13개)")
    values = {}
    for key in ORDER:
        if key in NUM_FIELDS:
            label, lo, hi, default, step = NUM_FIELDS[key]
            values[key] = st.number_input(label, min_value=lo, max_value=hi, value=default, step=step)
        else:
            label, options = SELECT_FIELDS[key]
            choice = st.selectbox(label, list(options.keys()))
            values[key] = options[choice]
    run = st.button("결과 보기", type="primary", use_container_width=True)

tab1, tab2, tab3 = st.tabs(["결과", "입력값 확인", "앱 설명"])

with tab1:
    if not run:
        st.write("왼쪽에 검사 수치를 넣고 **결과 보기**를 누르세요.")
    else:
        percent = predict(values)
        stage = get_stage(percent)

        col1, col2 = st.columns([1, 2])
        with col1:
            st.metric("심장질환 가능성", f"{percent:.1f}%")
            st.write(f"단계: **{stage}**")
        with col2:
            st.progress(min(int(round(percent)), 100))
            if stage == "낮음":
                st.success("🟢 낮음: 심장질환 가능성이 낮습니다. 정기 검진을 유지하세요.")
            elif stage == "보통":
                st.warning("🟡 보통: 판단이 애매한 구간입니다. 다른 검사 결과와 함께 의사에게 확인하고 재검사를 권장합니다.")
            else:
                st.error("🔴 높음: 심장질환 가능성이 높습니다. 의사에게 먼저 알리고 심장내과 진료를 권합니다.")
                st.error("가슴 통증이 심하면 바로 응급실이나 119에 연락하세요.")

        if hr_warning(values["age"], values["thalach"]):
            st.warning(f"⚠️ 입력값을 다시 확인하세요. 최대 심박수({values['thalach']}회/분)가 "
                       f"나이로 예상한 값(220 − {values['age']} = {220 - values['age']}회/분)보다 20회 넘게 높습니다.")

with tab2:
    rows = []
    for key in ORDER:
        if key in NUM_FIELDS:
            rows.append({"항목": NUM_FIELDS[key][0], "입력값": str(values[key])})
        else:
            label, options = SELECT_FIELDS[key]
            name = [k for k, v in options.items() if v == values[key]][0]
            rows.append({"항목": label, "입력값": name})
    st.table(rows)
    st.caption("입력값은 저장하지 않습니다.")

with tab3:
    st.markdown(
        """
- **용도**: 수업 과제로 만든 시연용 앱이며 실제 진료에 쓰지 않습니다.
- **데이터**: UCI 심장질환 데이터 중 Cleveland 병원 자료 303명 (빈 값 있는 6명 제외 297명), CC BY 4.0
- **모델**: Dense 신경망 (13 → 16 → 8 → 1), 평가용 60명 기준 정확도 86.7%
- **단계**: 40% 미만 낮음 · 40~60% 보통(재검사 권장) · 60% 초과 높음
- **입력 범위**: 학습 데이터에 있는 범위만 넣을 수 있습니다 (예: 나이 29~77세).
- **한계**: 1980년대 미국 한 병원의 환자 303명 자료로 학습해 우리나라 환자에게 그대로 맞지 않을 수 있습니다.
"""
    )
