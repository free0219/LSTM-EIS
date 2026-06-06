import os, re
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, TimeDistributed, Conv1D, Flatten, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, Callback
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

# ============================================================
# 0) 路径与基础设置（按你原始配置风格）
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = str(PROJECT_ROOT / "data")
MANIFEST_PATH = str(PROJECT_ROOT / "data" / "full_eis_manifest.csv")
FIGURE_DIR = str(PROJECT_ROOT / "codex_run_outputs" / "dataset_default")
os.makedirs(FIGURE_DIR, exist_ok=True)

LOOKBACK = 5
TEST_SAMPLE = "7.2"

INIT_LR = 8e-4
BATCH_SIZE = 32
DROPOUT = 0.2
EPOCHS = 200
SEED = 42
MODEL_INPUT_CHANNELS = 4
SAVE_OUTPUTS = True

np.random.seed(SEED)
tf.random.set_seed(SEED)

# 频率权重（温和）：低频×2.0
LF_MULT = 2.0
HF_MULT = 1.0

# 低频额外项（可选）
LAMBDA_LF = 0.0          # 0 表示关闭
PHASE_W_LF = 1.0

# 预测稳定性：把归一化空间预测裁剪到 [0,1]
CLIP_PRED_TO_01 = True

# 可视化：每条序列挑几个时间步画 Nyquist/Bode
PLOT_STEPS_MODE = "auto"  # "auto" or "all"
MAX_PLOT_STEPS = 3

# -----------------------------
# 核心新增：滚动稳定性训练/推断参数
# -----------------------------
# Multi-step rollout 训练步数（建议 3~5）
ROLLOUT_K = 3

# Scheduled Sampling：teacher forcing 概率 p 的调度
SS_START_EPOCH = 0        # 从第几轮开始做 scheduled sampling（一般 0 就行）
SS_END_EPOCH = 120        # 线性退火到最小 p 的 epoch
SS_P_MIN = 0.2            # 最小 teacher forcing 比例（越小越“贴近推断”但训练更难）

# Rolling 推断：残差阻尼系数 alpha（0.6~1.0）
ROLL_ALPHA = 0.85
# 是否让 alpha 随时间衰减（越往后越保守）
ROLL_ALPHA_DECAY = True
ROLL_ALPHA_DECAY_RATE = 0.03  # alpha_t = alpha * exp(-rate * (t-lookback))

# ============================================================
# 1) 小工具
# ============================================================
def smape_value(y_true, y_pred):
    y_true = np.array(y_true); y_pred = np.array(y_pred)
    num = np.abs(y_true - y_pred)
    den = (np.abs(y_true) + np.abs(y_pred)) / 2
    den = np.where(den == 0, 1e-10, den)
    return np.mean(num / den) * 100

def evaluate_model(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    smape = smape_value(y_true, y_pred)
    return mse, rmse, mae, smape

def reconstruct_rect_from_log(log_mag, phase_rad):
    mag = 10 ** log_mag
    Zr = mag * np.cos(phase_rad)
    Zi = mag * np.sin(phase_rad)
    return Zr, Zi

def pick_steps(T):
    if PLOT_STEPS_MODE == "all":
        return list(range(T))
    if T >= 3:
        return [0, T // 2, T - 1][:MAX_PLOT_STEPS]
    if T == 2:
        return [0, 1]
    if T == 1:
        return [0]
    return []

def safe_clip01_np(x):
    if not CLIP_PRED_TO_01:
        return x
    return np.clip(x, 0.0, 1.0)

def safe_clip01_tf(x):
    if not CLIP_PRED_TO_01:
        return x
    return tf.clip_by_value(x, 0.0, 1.0)

# 环形相位误差：angle_diff = atan2(sinΔ, cosΔ)
def phase_circular_mse_tf(y_true_phase, y_pred_phase):
    d = y_true_phase - y_pred_phase
    d = tf.atan2(tf.sin(d), tf.cos(d))
    return tf.square(d)

# ============================================================
# 2) Load 5.18data from manifest
# ============================================================
EIS_NAME_RE = re.compile(r"^(?P<sample_no>[3-7])\.(?P<replicate_no>[123])day(?P<day>\d+)-eis\.csv$", re.I)


def build_manifest_from_data_root(data_root):
    rows = []
    for group_id in ("#1", "#2", "#3"):
        folder = Path(data_root) / group_id
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing EIS group folder: {folder}")
        for path in folder.iterdir():
            if not path.is_file():
                continue
            match = EIS_NAME_RE.match(path.name)
            if not match:
                continue
            sample_no = match.group("sample_no")
            replicate_no = match.group("replicate_no")
            rows.append({
                "file_path": str(path.resolve()),
                "sample_label": f"{sample_no}.{replicate_no}",
                "day": int(match.group("day")),
                "group_id": group_id,
            })
    return pd.DataFrame(rows)


def _find_eis_header_row(file_path):
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if line.strip().startswith("Freq/Hz"):
                return i
    raise ValueError(f"Cannot find EIS header in {file_path}")


def read_chi_eis_csv(file_path):
    header_idx = _find_eis_header_row(file_path)
    df = pd.read_csv(file_path, skiprows=header_idx, skip_blank_lines=True)
    df.columns = [str(c).strip() for c in df.columns]

    if "Z/ohm" in df.columns and "Phase/deg" in df.columns:
        mag = pd.to_numeric(df["Z/ohm"], errors="coerce").to_numpy(dtype=np.float32)
        phase_deg = pd.to_numeric(df["Phase/deg"], errors="coerce").to_numpy(dtype=np.float32)
    elif df.shape[1] >= 5:
        mag = pd.to_numeric(df.iloc[:, 3], errors="coerce").to_numpy(dtype=np.float32)
        phase_deg = pd.to_numeric(df.iloc[:, 4], errors="coerce").to_numpy(dtype=np.float32)
    else:
        raise ValueError(f"Missing EIS columns in {file_path}")

    valid = np.isfinite(mag) & np.isfinite(phase_deg)
    mag = np.maximum(mag[valid], 1e-8)
    phase_deg = phase_deg[valid]
    if len(mag) == 0:
        raise ValueError(f"No numeric EIS rows in {file_path}")

    log_mag = np.log10(mag)
    phase = np.radians(phase_deg)
    return np.stack([log_mag, phase], axis=-1)


def read_chi_freqs(file_path):
    header_idx = _find_eis_header_row(file_path)
    df = pd.read_csv(file_path, skiprows=header_idx, skip_blank_lines=True)
    df.columns = [str(c).strip() for c in df.columns]

    if "Freq/Hz" in df.columns:
        freqs = pd.to_numeric(df["Freq/Hz"], errors="coerce").to_numpy(dtype=np.float32)
    else:
        freqs = (10 ** pd.to_numeric(df.iloc[:, 0], errors="coerce")).to_numpy(dtype=np.float32)
    return freqs[np.isfinite(freqs)]


if os.path.isfile(MANIFEST_PATH):
    manifest = pd.read_csv(MANIFEST_PATH, encoding="utf-8-sig")
    print(f"Reading EIS manifest: {MANIFEST_PATH}")
else:
    manifest = build_manifest_from_data_root(BASE_DIR)
    print(f"Manifest not found; built an in-memory manifest from: {BASE_DIR}")
required_cols = {"file_path", "sample_label", "day"}
missing_cols = required_cols.difference(manifest.columns)
if missing_cols:
    raise ValueError(f"Manifest missing columns: {sorted(missing_cols)}")

manifest["sample_label"] = manifest["sample_label"].astype(str)
manifest["day"] = pd.to_numeric(manifest["day"], errors="raise").astype(int)
manifest = manifest.sort_values(["sample_label", "day"]).reset_index(drop=True)

all_series = []
for sample_label, group in manifest.groupby("sample_label", sort=True):
    group = group.sort_values("day")
    if len(group) < LOOKBACK + ROLLOUT_K:
        continue

    seq = []
    source_files = []
    for _, row in group.iterrows():
        file_path = str(row["file_path"])
        try:
            seq.append(read_chi_eis_csv(file_path))
            source_files.append(file_path)
        except Exception as exc:
            print(f"Skip invalid EIS CSV: {file_path} ({exc})")

    if len(seq) >= LOOKBACK + ROLLOUT_K:
        all_series.append({
            "sample_id": sample_label,
            "eis_matrix": np.stack(seq, axis=0),  # [T, F, 2]
            "source_files": source_files,
        })

if not all_series:
    raise ValueError("No valid EIS series loaded!")

n_freq = all_series[0]["eis_matrix"].shape[1]
print(f"Loaded {len(manifest)} manifest rows and {len(all_series)} EIS time series (freq points: {n_freq}).")

train_series = [s for s in all_series if s["sample_id"] != TEST_SAMPLE]
test_series  = [s for s in all_series if s["sample_id"] == TEST_SAMPLE]
if not test_series:
    test_series = [all_series[-1]]
    print(f"TEST_SAMPLE='{TEST_SAMPLE}' not found; using '{test_series[0]['sample_id']}' as test sample.")

if not train_series:
    raise ValueError("No training series left after TEST_SAMPLE split.")

freqs_loaded = read_chi_freqs(test_series[0]["source_files"][0])
freq_sort_idx = np.argsort(freqs_loaded)
freqs_sorted = freqs_loaded[freq_sort_idx]

low_freq_mask = freqs_loaded < 1.0
low_freq_indices = np.where(low_freq_mask)[0].astype(np.int32) if np.any(low_freq_mask) else np.arange(n_freq, dtype=np.int32)
# ============================================================
# 3) 频率权重 + 每频点 scaler（与你原始一致）
# ============================================================
all_log_mag_perfreq = np.concatenate([s['eis_matrix'][:, :, 0] for s in train_series], axis=0)
log_std = np.std(all_log_mag_perfreq, axis=0)
freq_weights = 1.0 / (log_std + 1e-8)
freq_weights = freq_weights / np.mean(freq_weights)

if np.any(low_freq_mask):
    freq_weights[low_freq_mask] *= LF_MULT
    freq_weights[~low_freq_mask] *= HF_MULT

freq_weights = freq_weights / np.mean(freq_weights)
freq_weights_tf = tf.constant(freq_weights, dtype=tf.float32)

scalers_log = [MinMaxScaler() for _ in range(n_freq)]
scalers_phase  = [MinMaxScaler() for _ in range(n_freq)]

for i in range(n_freq):
    scalers_log[i].fit(all_log_mag_perfreq[:, i].reshape(-1, 1))

all_phase_perfreq = np.concatenate([s['eis_matrix'][:, :, 1] for s in train_series], axis=0)
for i in range(n_freq):
    scalers_phase[i].fit(all_phase_perfreq[:, i].reshape(-1, 1))

def scale_series(eis_matrix):
    T, F, _ = eis_matrix.shape
    out = np.zeros_like(eis_matrix, dtype=np.float32)
    for i in range(F):
        out[:, i, 0] = scalers_log[i].transform(eis_matrix[:, i, 0].reshape(-1, 1)).ravel()
        out[:, i, 1] = scalers_phase[i].transform(eis_matrix[:, i, 1].reshape(-1, 1)).ravel()
    return out

def inverse_transform_series(arr):
    T, F, _ = arr.shape
    out = np.zeros_like(arr, dtype=np.float32)
    for i in range(F):
        out[:, i, 0] = scalers_log[i].inverse_transform(arr[:, i, 0].reshape(-1, 1)).ravel()
        out[:, i, 1] = scalers_phase[i].inverse_transform(arr[:, i, 1].reshape(-1, 1)).ravel()
    return out

def make_input_features_np(abs_windows):
    deltas = np.zeros_like(abs_windows, dtype=np.float32)
    deltas[:, 1:, :, :] = abs_windows[:, 1:, :, :] - abs_windows[:, :-1, :, :]
    return np.concatenate([abs_windows, deltas], axis=-1).astype(np.float32)

def make_input_features_tf(abs_windows):
    first_delta = tf.zeros_like(abs_windows[:, :1, :, :])
    deltas = tf.concat([first_delta, abs_windows[:, 1:, :, :] - abs_windows[:, :-1, :, :]], axis=1)
    return tf.concat([abs_windows, deltas], axis=-1)

# ============================================================
# 4) 训练数据：窗口 X + 未来 K 步绝对值 y_future_abs
# ============================================================
def create_rollout_dataset(series_list, lookback, rollout_k):
    X_list, yk_list = [], []
    for s in series_list:
        mat = scale_series(s["eis_matrix"])  # [T,F,2]
        T = mat.shape[0]
        for i in range(0, T - lookback - rollout_k + 1):
            X = mat[i:i+lookback]
            yk = mat[i+lookback:i+lookback+rollout_k]  # [K,F,2]
            X_list.append(X)
            yk_list.append(yk)
    X_arr = np.asarray(X_list, dtype=np.float32)
    yk_arr = np.asarray(yk_list, dtype=np.float32)
    return X_arr, yk_arr

X_train, y_train_k_abs = create_rollout_dataset(train_series, LOOKBACK, ROLLOUT_K)
print(f"Train windows: {X_train.shape}, futureK: {y_train_k_abs.shape}")

# ============================================================
# 5) Base network: input window -> next-step residual
# ============================================================
def build_residual_model(lookback, n_freq, dropout):
    input_eis = Input(shape=(lookback, n_freq, MODEL_INPUT_CHANNELS), name="input_eis")

    x = TimeDistributed(Conv1D(32, 3, padding="same", activation="relu"))(input_eis)
    x = TimeDistributed(Conv1D(16, 3, padding="same", activation="relu"))(x)
    x = TimeDistributed(Flatten())(x)
    x = LSTM(128, return_sequences=False)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(dropout)(x)
    out = Dense(n_freq * 2)(x)
    return Model(input_eis, out, name="EISResidualNet")
base_net = build_residual_model(LOOKBACK, n_freq, DROPOUT)

# ============================================================
# 6) Rollout 训练包装：Scheduled Sampling + Multi-step Loss
# ============================================================
class RolloutForecaster(tf.keras.Model):
    def __init__(self, base_net, n_freq, rollout_k, freq_weights, low_freq_indices,
                 lambda_lf=0.0, phase_weight_lf=1.0):
        super().__init__()
        self.base_net = base_net
        self.n_freq = n_freq
        self.rollout_k = rollout_k
        self.freq_weights = tf.constant(freq_weights, dtype=tf.float32)
        self.low_freq_indices = tf.constant(low_freq_indices, dtype=tf.int32)
        self.lambda_lf = float(lambda_lf)
        self.phase_weight_lf = float(phase_weight_lf)

        # scheduled sampling: teacher forcing 概率 p（会被 callback 动态更新）
        self.sampling_p = tf.Variable(1.0, trainable=False, dtype=tf.float32)

        # rollout loss 的步权重（越往后权重越小，避免训练过难）
        # 例如 K=3 -> [1.0, 0.7, 0.5]
        alphas = []
        a = 1.0
        for _ in range(rollout_k):
            alphas.append(a)
            a *= 0.7
        alphas = np.array(alphas, dtype=np.float32)
        alphas = alphas / np.sum(alphas)
        self.step_alphas = tf.constant(alphas, dtype=tf.float32)
        self.loss_tracker = tf.keras.metrics.Mean(name="loss")

    @property
    def metrics(self):
        return [self.loss_tracker]

    def call(self, inputs, training=False):
        return self.base_net(make_input_features_tf(inputs), training=training)

    def _per_step_loss(self, y_true_abs, y_pred_abs):
        """
        y_*: [B, F, 2] in normalized space
        0: log|Z| (scaled), 1: phase (scaled)
        """
        true_log = y_true_abs[..., 0]
        pred_log = y_pred_abs[..., 0]
        true_phase  = y_true_abs[..., 1]
        pred_phase  = y_pred_abs[..., 1]

        log_mse = tf.square(true_log - pred_log)  # [B,F]
        phase_mse  = phase_circular_mse_tf(true_phase, pred_phase)  # [B,F]

        base_per_freq = 0.5 * (log_mse + phase_mse)  # [B,F]
        base = tf.reduce_mean(base_per_freq * self.freq_weights[None, :])

        # optional low-f extra
        if self.lambda_lf > 0.0:
            idx = self.low_freq_indices
            true_log_lf = tf.gather(true_log, idx, axis=1)
            pred_log_lf = tf.gather(pred_log, idx, axis=1)
            true_phase_lf  = tf.gather(true_phase,  idx, axis=1)
            pred_phase_lf  = tf.gather(pred_phase,  idx, axis=1)

            log_lf = tf.square(true_log_lf - pred_log_lf)
            phase_lf  = phase_circular_mse_tf(true_phase_lf, pred_phase_lf) * self.phase_weight_lf
            lf = tf.reduce_mean(0.5 * (log_lf + phase_lf))
            return base + self.lambda_lf * lf

        return base

    def train_step(self, data):
        X_abs, y_future_abs = data
        B = tf.shape(X_abs)[0]

        with tf.GradientTape() as tape:
            x_win = X_abs
            prev_abs = x_win[:, -1, :, :]
            total_loss = 0.0

            for k in range(self.rollout_k):
                y_res = self.base_net(make_input_features_tf(x_win), training=True)
                y_res = tf.reshape(y_res, [B, self.n_freq, 2])

                pred_abs = safe_clip01_tf(prev_abs + y_res)

                true_abs_k = y_future_abs[:, k, :, :]
                loss_k = self._per_step_loss(true_abs_k, pred_abs)
                total_loss += self.step_alphas[k] * loss_k

                u = tf.random.uniform([B, 1, 1], 0.0, 1.0)
                use_true = tf.cast(u < self.sampling_p, tf.float32)
                next_abs_input = use_true * true_abs_k + (1.0 - use_true) * pred_abs

                x_win = tf.concat([x_win[:, 1:, :, :], next_abs_input[:, None, :, :]], axis=1)
                prev_abs = next_abs_input

        grads = tape.gradient(total_loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        self.loss_tracker.update_state(total_loss)
        return {"loss": self.loss_tracker.result(), "sampling_p": self.sampling_p}

    def test_step(self, data):
        X_abs, y_future_abs = data
        B = tf.shape(X_abs)[0]

        x_win = X_abs
        prev_abs = x_win[:, -1, :, :]
        total_loss = 0.0

        for k in range(self.rollout_k):
            y_res = self.base_net(make_input_features_tf(x_win), training=False)
            y_res = tf.reshape(y_res, [B, self.n_freq, 2])

            pred_abs = safe_clip01_tf(prev_abs + y_res)

            true_abs_k = y_future_abs[:, k, :, :]
            loss_k = self._per_step_loss(true_abs_k, pred_abs)
            total_loss += self.step_alphas[k] * loss_k

            x_win = tf.concat([x_win[:, 1:, :, :], true_abs_k[:, None, :, :]], axis=1)
            prev_abs = true_abs_k

        self.loss_tracker.update_state(total_loss)
        return {"loss": self.loss_tracker.result()}


roll_model = RolloutForecaster(
    base_net=base_net,
    n_freq=n_freq,
    rollout_k=ROLLOUT_K,
    freq_weights=freq_weights,
    low_freq_indices=low_freq_indices,
    lambda_lf=LAMBDA_LF,
    phase_weight_lf=PHASE_W_LF
)

roll_model.compile(optimizer=tf.keras.optimizers.Adam(INIT_LR))

# ============================================================
# 7) Scheduled Sampling 概率调度 callback
# ============================================================
class ScheduledSamplingCallback(Callback):
    def __init__(self, model_wrapper, start_epoch, end_epoch, p_min):
        super().__init__()
        self.m = model_wrapper
        self.start = int(start_epoch)
        self.end = int(end_epoch)
        self.p_min = float(p_min)

    def on_epoch_begin(self, epoch, logs=None):
        if epoch < self.start:
            p = 1.0
        elif epoch >= self.end:
            p = self.p_min
        else:
            # 线性退火：1.0 -> p_min
            ratio = (epoch - self.start) / max(1, (self.end - self.start))
            p = 1.0 * (1.0 - ratio) + self.p_min * ratio

        self.m.sampling_p.assign(p)

# ============================================================
# 8) 构造 tf.data（可加 shuffle / prefetch）
# ============================================================
# 简单划分训练/验证（10% 验证）
N = X_train.shape[0]
idx = np.arange(N)
np.random.shuffle(idx)
split = int(N * 0.9)
tr_idx, va_idx = idx[:split], idx[split:]

X_tr, yk_tr = X_train[tr_idx], y_train_k_abs[tr_idx]
X_va, yk_va = X_train[va_idx], y_train_k_abs[va_idx]

train_ds = tf.data.Dataset.from_tensor_slices((X_tr, yk_tr)).shuffle(4096).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
val_ds   = tf.data.Dataset.from_tensor_slices((X_va, yk_va)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

callbacks = [
    ScheduledSamplingCallback(roll_model, SS_START_EPOCH, SS_END_EPOCH, SS_P_MIN),
    EarlyStopping(patience=20, restore_best_weights=True),
    ReduceLROnPlateau(factor=0.7, patience=8, min_lr=1e-6),
]

print("Training with: multi-step rollout loss + scheduled sampling ...")
history = roll_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# ============================================================
# 9) 推断：Teacher-Forcing 1-step & Rolling free-run
# ============================================================
def predict_one_step_tf(base_net, X_abs, n_freq):
    """
    X_abs: [N,L,F,2] true windows
    return: predicted abs values in normalized space [N,F,2]
    """
    y_res = base_net.predict(make_input_features_np(X_abs), verbose=0).reshape(-1, n_freq, 2)
    y_abs = X_abs[:, -1, :, :] + y_res
    return safe_clip01_np(y_abs)

def rolling_forecast_abs_scaled(base_net, series_scaled, lookback, n_freq,
                                alpha=1.0, decay=False, decay_rate=0.0):
    """
    Rolling prediction in normalized space:
      - first lookback frames use the true seed
      - later frames feed predictions back into the window
      - residual damping: y_abs = prev + alpha_t * y_res
    """
    T = series_scaled.shape[0]
    pred_scaled_full = series_scaled.copy()

    if T <= lookback:
        return pred_scaled_full

    for t in range(lookback, T):
        X_win = pred_scaled_full[t - lookback:t][None, ...]  # [1,L,F,2]
        y_res = base_net.predict(make_input_features_np(X_win), verbose=0).reshape(1, n_freq, 2)[0]

        alpha_t = alpha
        if decay:
            alpha_t = alpha * float(np.exp(-decay_rate * (t - lookback)))

        y_abs = pred_scaled_full[t - 1] + alpha_t * y_res
        pred_scaled_full[t] = safe_clip01_np(y_abs)

    return pred_scaled_full


# ============================================================
# 10) 测试评估 & 可视化保存（保留你原来的风格）
# ============================================================
all_tf_true_inv, all_tf_pred_inv = [], []
all_roll_true_inv, all_roll_pred_inv = [], []

per_series_results = []

for s in test_series:
    mat_scaled = scale_series(s['eis_matrix'])  # [T,F,2]
    T = mat_scaled.shape[0]

    # ---- A) teacher-forcing 一步预测 ----
    # 构造窗口 X_abs 与真实下一步 y_abs
    X_abs = []
    y_abs = []
    for i in range(T - LOOKBACK):
        X_abs.append(mat_scaled[i:i+LOOKBACK])
        y_abs.append(mat_scaled[i+LOOKBACK])
    X_abs = np.asarray(X_abs, dtype=np.float32)
    y_abs = np.asarray(y_abs, dtype=np.float32)

    if len(X_abs) > 0:
        y_pred_abs_scaled = predict_one_step_tf(base_net, X_abs, n_freq)
        tf_pred_inv = inverse_transform_series(y_pred_abs_scaled)
        tf_true_inv = inverse_transform_series(y_abs)
        all_tf_true_inv.append(tf_true_inv)
        all_tf_pred_inv.append(tf_pred_inv)
    else:
        tf_pred_inv, tf_true_inv = None, None

    # ---- B) rolling/free-run ----
    roll_pred_full_scaled = rolling_forecast_abs_scaled(
        base_net, mat_scaled, LOOKBACK, n_freq,
        alpha=ROLL_ALPHA, decay=ROLL_ALPHA_DECAY, decay_rate=ROLL_ALPHA_DECAY_RATE
    )
    roll_true_full_scaled = mat_scaled

    if T > LOOKBACK:
        roll_pred_eval_scaled = roll_pred_full_scaled[LOOKBACK:]
        roll_true_eval_scaled = roll_true_full_scaled[LOOKBACK:]
        roll_pred_inv = inverse_transform_series(roll_pred_eval_scaled)
        roll_true_inv = inverse_transform_series(roll_true_eval_scaled)
        all_roll_true_inv.append(roll_true_inv)
        all_roll_pred_inv.append(roll_pred_inv)
    else:
        roll_pred_inv, roll_true_inv = None, None

    roll_pred_full_inv = inverse_transform_series(roll_pred_full_scaled)
    roll_true_full_inv = inverse_transform_series(roll_true_full_scaled)

    per_series_results.append({
        "sample_id": s["sample_id"],
        "freqs_loaded": freqs_loaded.copy(),
        "freq_sort_idx": freq_sort_idx.copy(),
        "low_freq_mask": low_freq_mask.copy(),
        "tf_true_inv": tf_true_inv,
        "tf_pred_inv": tf_pred_inv,
        "roll_true_eval_inv": roll_true_inv,
        "roll_pred_eval_inv": roll_pred_inv,
        "roll_true_full_inv": roll_true_full_inv,
        "roll_pred_full_inv": roll_pred_full_inv,
    })

def print_metrics_block(name, true_list, pred_list, low_freq_mask_):
    if not true_list:
        print(f"\n{name}: no valid predictions.")
        return None

    y_true_all = np.vstack(true_list).reshape(-1, 2)
    y_pred_all = np.vstack(pred_list).reshape(-1, 2)
    mse, rmse, mae, smape_all = evaluate_model(y_true_all, y_pred_all)

    print(f"\n{name} (log|Z|, phase): MSE={mse:.6f}, RMSE={rmse:.6f}, MAE={mae:.6f}, SMAPE={smape_all:.2f}%")

    if np.any(low_freq_mask_):
        y_true_lf = np.vstack([a[:, low_freq_mask_, :] for a in true_list]).reshape(-1, 2)
        y_pred_lf = np.vstack([a[:, low_freq_mask_, :] for a in pred_list]).reshape(-1, 2)
        mse2, rmse2, mae2, smape_lf = evaluate_model(y_true_lf, y_pred_lf)
        print(f"{name} Low-Freq (<1 Hz): MSE={mse2:.6f}, RMSE={rmse2:.6f}, MAE={mae2:.6f}, SMAPE={smape_lf:.2f}%")
        return (mse, rmse, mae, smape_all, mse2, rmse2, mae2, smape_lf)

    return (mse, rmse, mae, smape_all)

tf_metrics = print_metrics_block("Teacher-Forcing 1-step", all_tf_true_inv, all_tf_pred_inv, low_freq_mask)
roll_metrics = print_metrics_block("Rolling Free-run (SS+K-step+alpha)", all_roll_true_inv, all_roll_pred_inv, low_freq_mask)

if SAVE_OUTPUTS:
    with open(os.path.join(FIGURE_DIR, f"{TEST_SAMPLE}_metrics_summary.txt"), "w", encoding="utf-8") as f:
        f.write("=== Metrics Summary (Optimized Rolling) ===\n")
        f.write(f"TEST_SAMPLE = {TEST_SAMPLE}\n")
        f.write(f"LOOKBACK = {LOOKBACK}\n")
        f.write(f"ROLLOUT_K = {ROLLOUT_K}\n")
        f.write(f"SS: start={SS_START_EPOCH}, end={SS_END_EPOCH}, p_min={SS_P_MIN}\n")
        f.write(f"ROLL_ALPHA = {ROLL_ALPHA}, DECAY={ROLL_ALPHA_DECAY}, rate={ROLL_ALPHA_DECAY_RATE}\n")
        f.write(f"CLIP_PRED_TO_01 = {CLIP_PRED_TO_01}\n\n")
        f.write(f"Teacher-Forcing: {tf_metrics}\n")
        f.write(f"Rolling Free-run: {roll_metrics}\n")

# ============================================================
# 11) 可视化 + 保存 npz（保留你原来的输出）
# ============================================================
for item in per_series_results if SAVE_OUTPUTS else []:
    sid = item["sample_id"]
    freqs = item["freqs_loaded"]
    sort_idx = item["freq_sort_idx"]

    true_full = item["roll_true_full_inv"]   # [T,F,2]
    pred_full = item["roll_pred_full_inv"]   # [T,F,2]
    T_full = true_full.shape[0]

    tf_true = item["tf_true_inv"]
    tf_pred = item["tf_pred_inv"]

    # 保存数组
    npz_path = os.path.join(FIGURE_DIR, f"{sid}_predictions_optimized.npz")
    np.savez_compressed(
        npz_path,
        freqs=freqs,
        true_full=true_full,
        roll_pred_full=pred_full,
        tf_true=tf_true if tf_true is not None else np.array([]),
        tf_pred=tf_pred if tf_pred is not None else np.array([]),
        lookback=np.array([LOOKBACK], dtype=np.int32),
        rollout_k=np.array([ROLLOUT_K], dtype=np.int32),
        roll_alpha=np.array([ROLL_ALPHA], dtype=np.float32),
    )

    # 1) Nyquist & Bode
    steps = pick_steps(T_full)
    if not steps:
        continue

    fig, axes = plt.subplots(len(steps), 2, figsize=(13, 4.2 * len(steps)))
    if len(steps) == 1:
        axes = [axes]

    for j, t in enumerate(steps):
        y_true_t = true_full[t]
        y_roll_t = pred_full[t]

        y_tf_t = None
        if tf_pred is not None and t >= LOOKBACK:
            k = t - LOOKBACK
            if 0 <= k < tf_pred.shape[0]:
                y_tf_t = tf_pred[k]

        Zr_true, Zi_true = reconstruct_rect_from_log(y_true_t[:, 0], y_true_t[:, 1])
        Zr_roll, Zi_roll = reconstruct_rect_from_log(y_roll_t[:, 0], y_roll_t[:, 1])
        if y_tf_t is not None:
            Zr_tf, Zi_tf = reconstruct_rect_from_log(y_tf_t[:, 0], y_tf_t[:, 1])

        ax_nyq = axes[j][0]
        ax_nyq.plot(Zr_true, -Zi_true, 'o-', label='True', markersize=4)
        if y_tf_t is not None:
            ax_nyq.plot(Zr_tf, -Zi_tf, 'x--', label='Pred (TF)', markersize=4)
        ax_nyq.plot(Zr_roll, -Zi_roll, 's--', label='Pred (Rolling)', markersize=4)
        ax_nyq.set_xlabel("Z' (Ω)")
        ax_nyq.set_ylabel("-Z'' (Ω)")
        ax_nyq.set_title(f"{sid} | Time Step {t}")
        ax_nyq.grid(True)
        ax_nyq.axis('equal')
        ax_nyq.legend()

        ax_bode = axes[j][1]
        mag_true = (10 ** y_true_t[:, 0])[sort_idx]
        mag_roll = (10 ** y_roll_t[:, 0])[sort_idx]
        phase_true_deg = np.degrees(y_true_t[:, 1])[sort_idx]
        phase_roll_deg = np.degrees(y_roll_t[:, 1])[sort_idx]

        ax_bode.loglog(freqs_sorted, mag_true, 'o-', label='|Z| True')
        if y_tf_t is not None:
            mag_tf = (10 ** y_tf_t[:, 0])[sort_idx]
            phase_tf_deg = np.degrees(y_tf_t[:, 1])[sort_idx]
            ax_bode.loglog(freqs_sorted, mag_tf, 'x--', label='|Z| Pred (TF)')
        ax_bode.loglog(freqs_sorted, mag_roll, 's--', label='|Z| Pred (Rolling)')
        ax_bode.set_xlabel("Frequency (Hz)")
        ax_bode.set_ylabel("|Z| (Ω)")
        ax_bode.grid(True, which="both", ls="--")

        ax_phase = ax_bode.twinx()
        ax_phase.semilogx(freqs_sorted, phase_true_deg, 'o-', label='Phase True')
        if y_tf_t is not None:
            ax_phase.semilogx(freqs_sorted, phase_tf_deg, 'x--', label='Phase Pred (TF)')
        ax_phase.semilogx(freqs_sorted, phase_roll_deg, 's--', label='Phase Pred (Rolling)')
        ax_phase.set_ylabel("Phase (°)")

        h1, l1 = ax_bode.get_legend_handles_labels()
        h2, l2 = ax_phase.get_legend_handles_labels()
        ax_bode.legend(h1 + h2, l1 + l2, loc="best")
        ax_bode.set_title(f"Bode | {sid} | Time Step {t}")

    plt.tight_layout()
    out_png = os.path.join(FIGURE_DIR, f"{sid}_nyquist_bode_TF_vs_Rolling_optimized.png")
    plt.savefig(out_png, dpi=220, bbox_inches='tight')
    plt.close()

    # 2) 时间序列对比（高/中/低频点）
    idx_high = int(np.argmax(freqs))
    idx_low  = int(np.argmin(freqs))
    idx_mid  = int(np.argsort(freqs)[len(freqs)//2])
    pick_idx = [idx_high, idx_mid, idx_low]
    pick_name = ["High-f", "Mid-f", "Low-f"]

    t_axis = np.arange(T_full)
    fig = plt.figure(figsize=(13, 8))
    ax1 = plt.subplot(2, 1, 1)
    ax2 = plt.subplot(2, 1, 2)

    for k, fi in enumerate(pick_idx):
        true_log = true_full[:, fi, 0]
        roll_log = pred_full[:, fi, 0]
        true_phase  = np.degrees(true_full[:, fi, 1])
        roll_phase_ts = np.degrees(pred_full[:, fi, 1])

        ax1.plot(t_axis, true_log, '-',  label=f"True log|Z| ({pick_name[k]} @ {freqs[fi]:.3g}Hz)")
        ax1.plot(t_axis, roll_log, '--', label=f"Rolling log|Z| ({pick_name[k]})")
        ax2.plot(t_axis, true_phase,  '-',  label=f"True Phase ({pick_name[k]} @ {freqs[fi]:.3g}Hz)")
        ax2.plot(t_axis, roll_phase_ts,  '--', label=f"Rolling Phase ({pick_name[k]})")

        if tf_pred is not None:
            tf_log = tf_pred[:, fi, 0]
            tf_phase_ts = np.degrees(tf_pred[:, fi, 1])
            ax1.plot(t_axis[LOOKBACK:], tf_log, ':', label=f"TF log|Z| ({pick_name[k]})")
            ax2.plot(t_axis[LOOKBACK:], tf_phase_ts,  ':', label=f"TF Phase ({pick_name[k]})")

    ax1.set_title(f"{sid} | log|Z| over time (TF vs Rolling, optimized)")
    ax1.set_xlabel("Time step")
    ax1.set_ylabel("log10(|Z|)")
    ax1.grid(True)
    ax1.legend(ncol=2, fontsize=9)

    ax2.set_title(f"{sid} | Phase over time (TF vs Rolling, optimized)")
    ax2.set_xlabel("Time step")
    ax2.set_ylabel("Phase (deg)")
    ax2.grid(True)
    ax2.legend(ncol=2, fontsize=9)

    plt.tight_layout()
    out_png2 = os.path.join(FIGURE_DIR, f"{sid}_timeseries_TF_vs_Rolling_optimized.png")
    plt.savefig(out_png2, dpi=220, bbox_inches='tight')
    plt.close()

print(f"\nDone. Figures / arrays saved to: {FIGURE_DIR}")
