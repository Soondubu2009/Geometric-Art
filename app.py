
import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt

# 프로그램 제목
st.title("Geometric Art Generator")
st.write("사진을 기하학적인 그림으로 변환해 보세요!")

# 사진 업로드
uploaded_file = st.file_uploader(
    "분석할 사진을 업로드하세요.",
    type=["jpg", "jpeg", "png"]
)

# 사진 출력
if uploaded_file is not None:
    image_bytes = np.asarray(
        bytearray(uploaded_file.read()),
        dtype=np.uint8
    )

    image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    st.image(image, caption="업로드한 원본 사진")
    # 윤곽선 추출
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blurred, 50, 150)

    st.subheader("사진의 윤곽선 분석")
    st.image(edges, caption="추출된 윤곽선")
        # 연필 스케치 변환
    inverted = 255 - gray
    sketch_blur = cv2.GaussianBlur(inverted, (21, 21), 0)
    pencil_sketch = cv2.divide(
        gray, 255 - sketch_blur, scale=256
    )

    st.subheader("음영 효과 편집")

    effect = st.selectbox(
        "효과 선택",
        ["연필 음영", "입체 그림자"]
    )

    # 1. 연필 음영 효과
    if effect == "연필 음영":

        st.write("연필 음영 설정")

        density = st.slider(
            "음영 농도", 0, 100, 50
        )

        spread = st.slider(
            "음영 범위", 1, 51, 15, step=2
        )

        softness = st.slider(
            "음영 부드러움", 1, 51, 21, step=2
        )

        edges = cv2.Canny(gray, 50, 150)

        shadow = cv2.GaussianBlur(
            edges, (spread, spread), 0
        )

        shadow = cv2.GaussianBlur(
            shadow, (softness, softness), 0
        )

        shadow = (
            shadow.astype(np.float32) * density / 100
        )

        result = np.clip(
            pencil_sketch.astype(np.float32) - shadow,
            0, 255
        ).astype(np.uint8)

    # 2. 입체 그림자 효과
    else:

        st.write("입체 그림자 설정")

        density = st.slider(
            "그림자 농도", 0, 100, 50
        )

        distance = st.slider(
            "그림자 거리", 0, 30, 10
        )

        direction = st.selectbox(
            "그림자 방향",
            ["오른쪽 아래", "왼쪽 아래", "오른쪽 위", "왼쪽 위"]
        )

        softness = st.slider(
            "그림자 부드러움", 1, 51, 21, step=2
        )

        edges = cv2.Canny(gray, 50, 150)

        if direction == "오른쪽 아래":
            dx, dy = distance, distance
        elif direction == "왼쪽 아래":
            dx, dy = -distance, distance
        elif direction == "오른쪽 위":
            dx, dy = distance, -distance
        else:
            dx, dy = -distance, -distance

        matrix = np.float32([
            [1, 0, dx],
            [0, 1, dy]
        ])

        shifted = cv2.warpAffine(
            edges, matrix,
            (edges.shape[1], edges.shape[0])
        )

        shadow = cv2.GaussianBlur(
            shifted, (softness, softness), 0
        )

        shadow = (
            shadow.astype(np.float32) * density / 100
        )

        result = np.clip(
            pencil_sketch.astype(np.float32) - shadow,
            0, 255
        ).astype(np.uint8)

    # 결과 출력
    st.subheader("음영 적용 결과")
    st.image(result, caption="최종 스케치")

    st.subheader("원본 스케치와 비교")

    col1, col2 = st.columns(2)

    with col1:
        st.image(pencil_sketch, caption="기본 스케치")

    with col2:
        st.image(result, caption="음영 적용 스케치")