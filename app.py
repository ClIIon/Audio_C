# app.py
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import librosa
import librosa.display
import matplotlib.pyplot as plt
import tempfile
import os
import pandas as pd
import numpy as np
from math import pi
from utils import extract_mel_windows

# -------------------------------
# 配置
# -------------------------------
GENRES = [
    "blues","classical","country","disco","hiphop",
    "jazz","metal","pop","reggae","rock"
]

MODEL_PATH = "savings/best_model.pth"

st.set_page_config(page_title="音乐风格识别平台", layout="centered")
st.title("🎵 音乐风格识别系统 (CNN 模型)")


# 纯CNN模型
class AudioCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        def conv_block(in_c, out_c, drop):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),

                nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),

                nn.MaxPool2d(2),
                nn.Dropout(drop)
            )

        # -------------------------------
        # 通道数增加，Dropout 调整
        # -------------------------------
        self.block1 = conv_block(1, 32, 0.2)     # [B,32,64,64]
        self.block2 = conv_block(32, 64, 0.3)    # [B,64,32,32]
        self.block3 = conv_block(64, 128, 0.3)   # [B,128,16,16]
        self.block4 = conv_block(128, 128, 0.4)  # [B,128,8,8]

        # 全局平均池化
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # 分类器
        self.classifier = nn.Linear(128, num_classes)
        
    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        x = self.global_pool(x)      # [B,128,1,1]
        x = x.view(x.size(0), -1)    # [B,128]
        x = self.classifier(x)       # [B,num_classes]
        return x

# -------------------------------
# 模型加载
# -------------------------------
@st.cache_resource
def load_model():
    model = AudioCNN(num_classes=len(GENRES))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model

model = load_model()

# -------------------------------
# 预测函数
# -------------------------------
def predict_cnn(audio_path):
    mel_windows = extract_mel_windows(audio_path, window_sec=30, hop_sec=2)
    probs_list = []
    with torch.no_grad():
        for mel in mel_windows:
            prob = F.softmax(model(mel), dim=1)
            probs_list.append(prob)
    # 平均所有窗口概率
    probs = torch.stack(probs_list).mean(dim=0).squeeze()
    return probs

# -------------------------------
# 雷达图绘制函数
# -------------------------------
def plot_radar_chart(probabilities, labels, title):
    N = len(labels)
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]  # 闭合
    probs = list(probabilities[:N])
    probs += probs[:1]
    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw=dict(polar=True))
    ax.plot(angles, probs, linewidth=2, linestyle='solid', label=title)
    ax.fill(angles, probs, alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels([])
    ax.set_title(title, size=12, pad=20)
    ax.grid(True)
    return fig

# -------------------------------
# 文件上传
# -------------------------------
uploaded_file = st.file_uploader("📂 拖拽或选择音频文件 (wav / mp3)", type=["wav","mp3"])

if uploaded_file is not None:
    st.audio(uploaded_file)

    if st.button("开始识别"):
        with st.spinner("模型推理中，请稍候..."):
            # 临时保存上传文件
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                tmp.write(uploaded_file.read())
                audio_path = tmp.name

            # CNN 预测
            cnn_probs = predict_cnn(audio_path)
            cnn_top3 = torch.topk(cnn_probs, 3)

        st.success("识别完成！")

        # -------------------------------
        # Top-3 表格
        # -------------------------------
        st.subheader("Top-3 预测结果表格")
        rows = []
        for i in range(3):
            rows.append({
                "排名": i + 1,
                "CNN 预测风格": GENRES[cnn_top3.indices[i]],
                "CNN 分数": f"{cnn_top3.values[i].item()*100:.1f}"
            })
        st.table(pd.DataFrame(rows))

        # -------------------------------
        # 十类概率柱状图
        # -------------------------------
        st.subheader("十种风格概率柱状图")
        df_prob = pd.DataFrame({
            "CNN": cnn_probs.numpy() * 100
        }, index=GENRES)
        st.bar_chart(df_prob)

        # -------------------------------
        # 雷达图
        # -------------------------------
        st.subheader("预测类型雷达图")
        fig = plot_radar_chart(cnn_probs.numpy(), GENRES, "CNN")
        st.pyplot(fig)

        # -------------------------------
        # Mel-Spectrogram 可视化
        # -------------------------------
        st.subheader("Mel-Spectrogram 可视化")
        y, sr = librosa.load(audio_path, sr=22050)
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        mel_db = librosa.power_to_db(mel)

        fig, ax = plt.subplots(figsize=(8, 4))
        img = librosa.display.specshow(mel_db, x_axis="time", y_axis="mel", sr=sr, ax=ax)
        fig.colorbar(img, ax=ax, format="%+2.0f dB")
        ax.set_title("Mel-Spectrogram")
        st.pyplot(fig)

        # -------------------------------
        # 说明
        # -------------------------------
        st.subheader("说明")
        st.markdown(
            """
            - Mel-Spectrogram 是将音频信号转换为时间-频率表示的方法。
            - 横轴表示 **时间**，纵轴表示 **梅尔频率（Mel）**，接近人耳的听觉感知。
            - 颜色表示该时间点各频率的 **能量大小（分贝 dB）**。
            - 高亮区域表示该频率在该时刻声音较强，可以帮助理解音乐的节奏、音色和旋律。
            - 对于深度学习模型，Mel-Spectrogram 是常用的输入特征，可以让 CNN 更好地捕捉音频的纹理信息。
            """
        )

        os.remove(audio_path)
