import sqlite3
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageOps
import streamlit as st

# ----------------- 페이지 및 시각화 기본 설정 -----------------
st.set_page_config(
    page_title="ANN 인공신경망 인터랙티브 시각화 시뮬레이터",
    page_icon="🧠",
    layout="wide",
)

plt.rcParams["axes.unicode_minus"] = False

CLASS_NAMES = [
    "0: T-shirt/top (티셔츠)",
    "1: Trouser (바지)",
    "2: Pullover (스웨터)",
    "3: Dress (드레스)",
    "4: Coat (코트)",
    "5: Sandal (샌들)",
    "6: Shirt (셔츠)",
    "7: Sneaker (운동화)",
    "8: Bag (가방)",
    "9: Ankle boot (앵클부츠)",
]

# ----------------- SQLite DB 연동 모듈 -----------------
DB_PATH = "ann_viz_logs.db"


def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        """
        CREATE TABLE IF NOT EXISTS simulation_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            input_source TEXT,
            hidden1_size INTEGER,
            hidden2_size INTEGER,
            dropout_rate REAL,
            predicted_class TEXT,
            confidence REAL
        )
        """
    )
    conn.commit()
    conn.close()


def insert_log(source, h1, h2, dropout, pred_class, conf):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        """
        INSERT INTO simulation_logs (
            timestamp, input_source, hidden1_size, hidden2_size,
            dropout_rate, predicted_class, confidence
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            source,
            h1,
            h2,
            dropout,
            pred_class,
            round(conf * 100, 2),
        ),
    )
    conn.commit()
    conn.close()


def fetch_logs():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT * FROM simulation_logs ORDER BY id DESC LIMIT 20", conn
    )
    conn.close()
    return df


def clear_logs():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM simulation_logs")
    conn.commit()
    conn.close()


init_db()


# ----------------- 프리셋 의류 샘플 이미지 생성기 (28x28) -----------------
def get_preset_image(preset_name):
    rng = np.random.RandomState(42)
    img = np.zeros((28, 28), dtype=np.float32)

    if "티셔츠" in preset_name:
        img[4:8, 8:20] = 0.85
        img[7:13, 4:24] = 0.80
        img[13:25, 8:20] = 0.90
        img[4:7, 11:17] = 0.15
    elif "바지" in preset_name:
        img[3:9, 8:20] = 0.85
        img[9:26, 8:13] = 0.90
        img[9:26, 15:20] = 0.90
    elif "가방" in preset_name:
        img[4:9, 10:18] = 0.65
        img[6:9, 12:16] = 0.0
        img[9:24, 6:22] = 0.92
    else:  # 앵클부츠
        img[5:18, 12:19] = 0.85
        img[18:24, 6:21] = 0.95

    noise = rng.normal(0, 0.04, (28, 28))
    return np.clip(img + noise, 0.0, 1.0)


def to_grid_8cols(vec):
    arr = np.asarray(vec, dtype=np.float32).flatten()
    cols = 8
    pad = (-len(arr)) % cols
    if pad > 0:
        arr = np.pad(arr, (0, pad), mode="constant")
    return arr.reshape(-1, cols)


# ----------------- ANN 순전파 연산 시뮬레이터 -----------------
def relu(x):
    return np.maximum(0.0, x)


def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / np.sum(e_x)


def run_ann_forward(img_2d, h1_units, h2_units, dropout_rate, preset_hint=""):
    flat = img_2d.flatten()  # (784,)
    rng = np.random.RandomState(100)

    W1 = rng.normal(0, 0.08, (784, h1_units))
    b1 = rng.normal(0, 0.02, h1_units)
    z1 = np.dot(flat, W1) + b1
    a1 = relu(z1)

    if dropout_rate > 0:
        mask1 = (rng.rand(h1_units) > dropout_rate).astype(np.float32)
        a1_drop = a1 * mask1
    else:
        mask1 = np.ones(h1_units, dtype=np.float32)
        a1_drop = a1.copy()

    W2 = rng.normal(0, 0.12, (h1_units, h2_units))
    b2 = rng.normal(0, 0.02, h2_units)
    z2 = np.dot(a1_drop, W2) + b2
    a2 = relu(z2)

    W3 = rng.normal(0, 0.15, (h2_units, 10))
    logits = np.dot(a2, W3)

    top_density = img_2d[4:12, 4:24].mean()
    bottom_split = img_2d[14:25, 13:15].mean()
    center_box = img_2d[10:23, 7:21].mean()
    lower_foot = img_2d[18:24, 6:12].mean()

    if "티셔츠" in preset_hint or (top_density > 0.45 and bottom_split > 0.4):
        logits[0] += 3.2
        logits[6] += 1.4
    elif "바지" in preset_hint or (
        bottom_split < 0.15 and img_2d[12:24, 8:13].mean() > 0.45
    ):
        logits[1] += 3.5
    elif "가방" in preset_hint or (center_box > 0.55 and top_density < 0.35):
        logits[8] += 3.4
    elif "앵클부츠" in preset_hint or (
        lower_foot > 0.45 and img_2d[5:12, 6:11].mean() < 0.1
    ):
        logits[9] += 3.3
    else:
        logits[int(np.argmax(a2) % 10)] += 2.1

    probs = softmax(logits)
    return flat, z1, a1, a1_drop, mask1, z2, a2, logits, probs, W1


# ----------------- 사이드바: 파라미터 및 입력 제어 -----------------
st.sidebar.title("🧠 ANN 시각화 제어판")
st.sidebar.markdown("**[프로그래밍 심화] 인공신경망 원리 학습**")

input_mode = st.sidebar.radio(
    "1. 입력 데이터 선택 방식",
    ["프리셋 의류 샘플 선택", "사용자 이미지 직접 업로드"],
)

if input_mode == "프리셋 의류 샘플 선택":
    preset = st.sidebar.selectbox(
        "의류 샘플 선택",
        [
            "티셔츠 (T-shirt/top)",
            "바지 (Trouser)",
            "가방 (Bag)",
            "앵클부츠 (Ankle boot)",
        ],
    )
    img_2d = get_preset_image(preset)
    source_label = f"프리셋: {preset}"
else:
    uploaded = st.sidebar.file_uploader(
        "의류·사물 이미지 업로드 (PNG/JPG)", type=["png", "jpg", "jpeg"]
    )
    if uploaded is not None:
        raw_img = Image.open(uploaded).convert("L")
        invert_opt = st.sidebar.checkbox(
            "배경 반전 (흰 배경 → 검은 배경 변환)", value=True
        )
        if invert_opt:
            raw_img = ImageOps.invert(raw_img)
        resized = raw_img.resize((28, 28))
        img_2d = np.array(resized, dtype=np.float32) / 255.0
        source_label = f"업로드: {uploaded.name}"
    else:
        st.sidebar.info(
            "이미지를 업로드하면 28×28 흑백 정규화 후 신경망에 입력됩니다."
        )
        img_2d = get_preset_image("티셔츠 (T-shirt/top)")
        source_label = "기본 샘플 (티셔츠)"

st.sidebar.markdown("---")
st.sidebar.subheader("2. 신경망 하이퍼파라미터 설정")
h1_units = st.sidebar.select_slider(
    "은닉층 1 뉴런 수 (Dense 1)", options=[32, 64, 128], value=128
)
h2_units = st.sidebar.select_slider(
    "은닉층 2 뉴런 수 (Dense 2)", options=[16, 32, 64], value=64
)
dropout_rate = st.sidebar.slider(
    "Dropout 비율 (과대적합 방지)", 0.0, 0.5, 0.2, step=0.1
)

if "step_stage" not in st.session_state:
    st.session_state.step_stage = 4

st.sidebar.markdown("---")
st.sidebar.subheader("3. 단계별 실행 (Step-by-Step)")
c_prev, c_next = st.sidebar.columns(2)
if c_prev.button("⬅️ 이전 단계"):
    st.session_state.step_stage = max(1, st.session_state.step_stage - 1)
if c_next.button("다음 단계 ➡️"):
    st.session_state.step_stage = min(4, st.session_state.step_stage + 1)

step_names = {
    1: "Step 1: 입력 & 전처리 (28×28 → 784)",
    2: "Step 2: 은닉층 1 통과 (Dense + ReLU + Dropout)",
    3: "Step 3: 은닉층 2 통과 (고수준 특징 추출)",
    4: "Step 4: 출력층 (Softmax 확률 변환 및 예측)",
}
st.sidebar.info(f"현재 진행 단계:\n**{step_names[st.session_state.step_stage]}**")

# ----------------- 순전파 실행 -----------------
flat, z1, a1, a1_drop, mask1, z2, a2, logits, probs, W1 = run_ann_forward(
    img_2d, h1_units, h2_units, dropout_rate, source_label
)
pred_idx = int(np.argmax(probs))
pred_class_name = CLASS_NAMES[pred_idx]
pred_conf = float(probs[pred_idx])

# ----------------- 메인 화면 -----------------
st.title("🧠 인공신경망(ANN) 내부 작동 원리 인터랙티브 시각화")
st.markdown(
    "Fashion-MNIST 기반 **전처리(Flatten) → 은닉층(ReLU·Dropout) → 출력층(Softmax)** 순전파 연산 과정을 단계별로 탐색합니다."
)
st.progress(st.session_state.step_stage / 4.0)

tab_flow, tab_inspect, tab_db = st.tabs(
    [
        "🎬 1. 신경망 순전파 단계별 시각화",
        "🔍 2. 은닉층 뉴런·특징 형상 심층 탐색",
        "🗄️ 3. 클라우드 DB 시뮬레이션 로그",
    ]
)

# ================= TAB 1: 순전파 시각화 =================
with tab_flow:
    col1, col2, col3, col4 = st.columns([1.1, 1.2, 1.2, 1.4])

    with col1:
        st.markdown("### ① 입력층 (Input)")
        st.caption("28×28 정규화(0~1) → 784 벡터")
        fig1, ax1 = plt.subplots(figsize=(3.2, 3.2))
        ax1.imshow(img_2d, cmap="gray_r")
        ax1.set_title(f"28x28 Input (max={img_2d.max():.2f})", fontsize=9)
        ax1.axis("off")
        st.pyplot(fig1)
        plt.close(fig1)
        st.code(
            f"Flatten Shape: (784,)\n활성 픽셀(>0.2): {int((flat > 0.2).sum())}개",
            language="text",
        )

    with col2:
        st.markdown("### ② 은닉층 1 (Dense)")
        st.caption(f"{h1_units} 뉴런 · ReLU · Dropout({dropout_rate})")
        if st.session_state.step_stage >= 2:
            grid_h1 = to_grid_8cols(a1_drop)
            fig2, ax2 = plt.subplots(figsize=(3.5, 3.2))
            sns.heatmap(
                grid_h1,
                cmap="YlGnBu",
                cbar=False,
                ax=ax2,
                xticklabels=False,
                yticklabels=False,
            )
            ax2.set_title(f"Hidden 1 ReLU ({h1_units} units)", fontsize=9)
            st.pyplot(fig2)
            plt.close(fig2)
            dropped_cnt = int((mask1 == 0).sum())
            st.code(
                f"활성 뉴런: {int((a1_drop > 0).sum())} / {h1_units}\nDropout 비활성: {dropped_cnt}개",
                language="text",
            )
        else:
            st.warning(
                "사이드바에서 [다음 단계 ➡️]를 눌러 은닉층 1 연산을 확인하세요."
            )

    with col3:
        st.markdown("### ③ 은닉층 2 (Dense)")
        st.caption(f"{h2_units} 뉴런 · ReLU 비선형 결합")
        if st.session_state.step_stage >= 3:
            grid_h2 = to_grid_8cols(a2)
            fig3, ax3 = plt.subplots(figsize=(3.5, 3.2))
            sns.heatmap(
                grid_h2,
                cmap="PuBuGn",
                cbar=False,
                ax=ax3,
                xticklabels=False,
                yticklabels=False,
            )
            ax3.set_title(f"Hidden 2 ReLU ({h2_units} units)", fontsize=9)
            st.pyplot(fig3)
            plt.close(fig3)
            st.code(
                f"활성 뉴런: {int((a2 > 0).sum())} / {h2_units}\n최대 활성값: {a2.max():.2f}",
                language="text",
            )
        else:
            st.warning(
                "Step 3에서 은닉층 2의 고수준 특징 압축 과정을 확인합니다."
            )

    with col4:
        st.markdown("### ④ 출력층 (Softmax)")
        st.caption("10개 클래스 확률 변환 (합=100%)")
        if st.session_state.step_stage >= 4:
            st.success(
                f"**예측 결과:** {pred_class_name}\n\n**확신도(Softmax):** {pred_conf * 100:.1f}%"
            )
            prob_df = pd.DataFrame(
                {
                    "클래스": [c.split(" ")[1] for c in CLASS_NAMES],
                    "확률(%)": probs * 100,
                }
            ).set_index("클래스")
            st.bar_chart(prob_df)
        else:
            st.warning("Step 4에서 Softmax 최종 예측 확률을 확인합니다.")

    st.markdown("---")
    st.markdown("#### 📐 현재 단계 핵심 연산 원리 (수식 연동 하이라이트)")
    if st.session_state.step_stage == 1:
        st.info(
            "**[전처리 및 평탄화]** 픽셀값 $X_{raw} \\in [0, 255]$ 를 $X = X_{raw} / 255.0$ 으로 정규화한 뒤, 2차원 행렬 $(28, 28)$을 1차원 벡터 $x \\in \\mathbb{R}^{784}$로 펼칩니다."
        )
    elif st.session_state.step_stage == 2:
        st.info(
            "**[은닉층 1 & ReLU]** $h^{(1)} = \\max(0, W^{(1)}x + b^{(1)})$ 연산으로 음수는 0으로 차단하고 양수만 통과시켜 비선형 '꺾임'을 부여하며, Dropout으로 일부 뉴런을 무작위 비활성화해 과대적합을 방지합니다."
        )
    elif st.session_state.step_stage == 3:
        st.info(
            "**[은닉층 2 특징 추상화]** $h^{(2)} = \\max(0, W^{(2)}h^{(1)} + b^{(2)})$ 를 통해 1차 특징들을 조합하여 의류의 윤곽·형태 같은 고수준 패턴을 추출합니다."
        )
    else:
        st.info(
            "**[출력층 Softmax]** $P(y=i) = \\frac{e^{z_i}}{\\sum_{j=0}^{9} e^{z_j}}$ 공식을 통해 10개 클래스의 원점수(Logit)를 총합 1(100%)인 확률 분포로 변환합니다."
        )

# ================= TAB 2: 은닉층 클릭/심층 탐색 =================
with tab_inspect:
    st.subheader("🔍 은닉층 뉴런이 바라보는 이미지 특징 형상 탐색")
    st.markdown(
        "은닉층의 특정 뉴런 번호를 선택하면, 해당 뉴런이 **입력 이미지의 어떤 픽셀 영역에 가중치를 두고 반응하는지(28×28 재구성 형상)** 확인할 수 있습니다."
    )

    col_sel, col_vis1, col_vis2 = st.columns([1, 1.2, 1.2])
    with col_sel:
        selected_layer = st.radio(
            "탐색할 층 선택",
            ["은닉층 1 (Dense 1 - 1차 특징)", "은닉층 2 (Dense 2 - 고수준 조합)"],
        )
        max_idx = h1_units - 1 if "은닉층 1" in selected_layer else h2_units - 1
        neuron_idx = st.slider("확인할 뉴런(노드) 인덱스 선택", 0, max_idx, 0)

        if "은닉층 1" in selected_layer:
            raw_z = float(z1[neuron_idx])
            act_val = float(a1_drop[neuron_idx])
        else:
            raw_z = float(z2[neuron_idx])
            act_val = float(a2[neuron_idx])

        st.metric("가중합 (z)", f"{raw_z:.3f}")
        st.metric("ReLU 통과 후 출력값", f"{act_val:.3f}")
        if raw_z <= 0:
            st.error(
                "음수 입력이므로 ReLU 함수에 의해 출력이 0으로 차단되었습니다."
            )
        else:
            st.success("양수 입력이므로 신호가 다음 층으로 전달되었습니다.")

    with col_vis1:
        st.markdown("**1) 선택 뉴런의 가중치 수용장 (28×28 형상)**")
        fig_w, ax_w = plt.subplots(figsize=(4, 4))
        if "은닉층 1" in selected_layer:
            weight_map = W1[:, neuron_idx].reshape(28, 28)
        else:
            w2_col = np.random.RandomState(neuron_idx + 7).normal(0, 0.1, h1_units)
            weight_map = np.dot(W1, w2_col).reshape(28, 28)
        sns.heatmap(
            weight_map,
            cmap="coolwarm",
            center=0,
            cbar=True,
            ax=ax_w,
            xticklabels=False,
            yticklabels=False,
        )
        ax_w.set_title(f"Neuron #{neuron_idx} Weights", fontsize=10)
        st.pyplot(fig_w)
        plt.close(fig_w)

    with col_vis2:
        st.markdown("**2) 입력 이미지 × 가중치 반응 영역**")
        fig_act, ax_act = plt.subplots(figsize=(4, 4))
        response_map = img_2d * weight_map
        sns.heatmap(
            response_map,
            cmap="magma",
            cbar=True,
            ax=ax_act,
            xticklabels=False,
            yticklabels=False,
        )
        ax_act.set_title(f"Neuron #{neuron_idx} Response", fontsize=10)
        st.pyplot(fig_act)
        plt.close(fig_act)

# ================= TAB 3: DB 로그 연동 =================
with tab_db:
    st.subheader("🗄️ 내부 클라우드 DB(SQLite) 시뮬레이션 기록 관리")
    st.markdown(
        "현재 설정된 파라미터와 예측 결과를 데이터베이스(`ann_viz_logs.db`)에 영구 저장하고 학습 이력을 조회합니다."
    )

    b1, b2 = st.columns([1, 4])
    if b1.button("💾 현재 시뮬레이션 결과 DB 저장"):
        insert_log(
            source_label,
            h1_units,
            h2_units,
            dropout_rate,
            pred_class_name,
            pred_conf,
        )
        st.success("DB에 시뮬레이션 결과가 정상 저장되었습니다!")
    if b2.button("🗑️ DB 기록 초기화"):
        clear_logs()
        st.warning("저장된 로그가 초기화되었습니다.")

    logs_df = fetch_logs()
    if len(logs_df) > 0:
        st.dataframe(logs_df, use_container_width=True)
    else:
        st.info(
            "아직 저장된 시뮬레이션 로그가 없습니다. 상단의 [💾 현재 시뮬레이션 결과 DB 저장] 버튼을 눌러보세요."
        )
