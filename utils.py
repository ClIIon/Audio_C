import librosa
import numpy as np
import torch

SAMPLE_RATE = 22050
N_MELS = 128
MAX_LEN = 128  # 时间帧固定长度

def extract_mel(path, print_info=False):
    """
    提取 30s Mel-spectrogram
    输出 shape: [1,128,128]，训练用 CNN 输入通道
    """
    y, sr = librosa.load(path, sr=SAMPLE_RATE, duration=30)
    if print_info:
        print(f"[extract_mel] 原始音频 shape: {y.shape}, sr: {sr}")

    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel)

    # 时间帧固定长度
    if mel_db.shape[1] < MAX_LEN:
        mel_db = np.pad(mel_db, ((0,0),(0,MAX_LEN-mel_db.shape[1])))
    else:
        mel_db = mel_db[:, :MAX_LEN]

    if print_info:
        print(f"[extract_mel] Mel频谱图 shape: {mel_db.shape} | min={mel_db.min():.2f} max={mel_db.max():.2f}")

    return torch.tensor(mel_db).unsqueeze(0).float()  # [1,128,128]

def extract_mel_windows(path, window_sec=30, hop_sec=15, print_info=False):
    """
    对任意长度音频切成滑动窗口，每段生成固定大小 Mel-spectrogram
    返回列表，每个元素 [1,1,128,128]，用于预测阶段
    """
    y, sr = librosa.load(path, sr=SAMPLE_RATE)
    if print_info:
        print(f"[extract_mel_windows] 原始音频长度: {len(y)}, sr: {sr}")

    window_len = int(window_sec * sr)
    hop_len = int(hop_sec * sr)

    mel_list = []
    for start in range(0, len(y), hop_len):
        end = start + window_len
        y_win = y[start:end]

        if len(y_win) < window_len:
            y_win = np.pad(y_win, (0, window_len - len(y_win)))

        mel = librosa.feature.melspectrogram(y=y_win, sr=sr, n_mels=N_MELS)
        mel_db = librosa.power_to_db(mel)

        # 时间帧固定
        if mel_db.shape[1] < MAX_LEN:
            mel_db = np.pad(mel_db, ((0,0),(0,MAX_LEN - mel_db.shape[1])))
        else:
            mel_db = mel_db[:, :MAX_LEN]

        mel_tensor = torch.tensor(mel_db).unsqueeze(0).unsqueeze(0).float()  # [1,1,128,128]
        mel_list.append(mel_tensor)

        if print_info:
            print(f"[extract_mel_windows] window {len(mel_list)} | start={start} end={end} | mel_tensor shape={mel_tensor.shape}")

        if end >= len(y):
            break

    if print_info:
        print(f"[extract_mel_windows] 总共生成 {len(mel_list)} 个 Mel-spectrogram 窗口")

    return mel_list
