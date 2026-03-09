import os
import argparse
import h5py
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from scipy.signal import find_peaks

from utils.preprocess import (
    butter_bandpass_filter,
    cross_correlation_align,
    generate_derivatives,
)


def center_crop(x: np.ndarray, L: int) -> np.ndarray:
    if x.shape[-1] == L:
        return x
    if x.shape[-1] < L:
        pad = L - x.shape[-1]
        left = pad // 2
        right = pad - left
        return np.pad(x, (left, right), mode='edge')
    start = (x.shape[-1] - L) // 2
    return x[start:start + L]


def compute_bp_label(sbp: float, dbp: float) -> int:
    # 1: 正常 (90≤SBP≤140 且 60≤DBP≤90)
    # 2: 高血压 (SBP>140 或 DBP>90)
    # 3: 低血压 (其他)
    if 90 <= sbp <= 140 and 60 <= dbp <= 90:
        return 1
    elif sbp > 140 or dbp > 90:
        return 2
    else:
        return 3


def extract_sbp_dbp(abp_seg: np.ndarray, distance: int = 60) -> tuple:
    # 使用 scipy find_peaks 更稳健
    peaks, _ = find_peaks(abp_seg, distance=distance)
    valleys, _ = find_peaks(-abp_seg, distance=distance)
    if len(peaks) == 0 or len(valleys) == 0:
        return None, None
    sbp = float(np.median(abp_seg[peaks]))
    dbp = float(np.median(abp_seg[valleys]))
    return sbp, dbp


def segment_into_10s(ppg: np.ndarray, abp: np.ndarray, fs: int = 125, segment_size: int = 10):
    L = len(ppg)
    seg_len = fs * segment_size
    if L < seg_len:
        return []
    # 若长度是 3*10s（常见 30s），则切 3 段；否则按 10s 步长滑动切整段
    segments = []
    if L >= 3 * seg_len and L % seg_len == 0:
        n_segs = L // seg_len
        for i in range(n_segs):
            s = i * seg_len
            e = s + seg_len
            segments.append((ppg[s:e], abp[s:e]))
    else:
        n_segs = L // seg_len
        for i in range(n_segs):
            s = i * seg_len
            e = s + seg_len
            segments.append((ppg[s:e], abp[s:e]))
    return segments


def process_and_pack(ppg: np.ndarray, abp: np.ndarray, fs: int, target_len: int) -> tuple:
    # 1. 同带宽滤波
    ppg_f = butter_bandpass_filter(ppg, lowcut=0.5, highcut=8, fs=fs)
    abp_f = butter_bandpass_filter(abp, lowcut=0.5, highcut=8, fs=fs)
    # 2. 相位对齐（移动 PPG 与 ABP 对齐）
    ppg_aligned, _ = cross_correlation_align(ppg_f, abp_f)
    # 3. 统一长度
    ppg_c = center_crop(ppg_aligned, target_len)
    abp_c = center_crop(abp_f, target_len)
    # 4. 导数
    vpg, apg = generate_derivatives(ppg_c)
    dynamic = np.stack([ppg_c, vpg, apg], axis=0).astype(np.float32)
    label = abp_c.astype(np.float32)
    return dynamic, label


def save_split_h5(path: str, data: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path, 'w') as f:
        for k, v in data.items():
            f.create_dataset(k, data=v, compression='gzip', compression_opts=9)


def main():
    parser = argparse.ArgumentParser(description='Offline preprocess MIMIC-BP train_10s.h5 to processed 3x1024 dynamic + labels')
    parser.add_argument('--input_path', type=str, default='/bp_estimate_data/MIMIC-BP/train_10s.h5')
    parser.add_argument('--output_dir', type=str, default='data/processed')
    parser.add_argument('--fs', type=int, default=125)
    parser.add_argument('--target_len', type=int, default=1024)
    parser.add_argument('--segment_size', type=int, default=10)
    parser.add_argument('--val_ratio', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)

    print(f'Reading input: {args.input_path}')
    with h5py.File(args.input_path, 'r') as f:
        ppg_data = f['ppg'][:]
        abp_data = f['abp'][:]
        patients = f['patients'][:]
        # 兼容 bytes
        if isinstance(patients[0], bytes):
            patients = [p.decode() for p in patients]
        else:
            patients = [str(p) for p in patients]

    # 根据患者划分 train/val
    unique_patients = sorted(list(set(patients)))
    train_patients, val_patients = train_test_split(unique_patients, test_size=args.val_ratio, random_state=args.seed)
    train_pat_set = set(train_patients)

    train_dyn, train_abp, train_sbp, train_dbp, train_lbl = [], [], [], [], []
    train_pids, train_sids = [], []
    val_dyn, val_abp, val_sbp, val_dbp, val_lbl = [], [], [], [], []
    val_pids, val_sids = [], []

    print('Preprocessing and segmenting...')
    for i in tqdm(range(len(ppg_data))):
        pid = patients[i]
        ppg = ppg_data[i]
        abp = abp_data[i]

        segs = segment_into_10s(ppg, abp, fs=args.fs, segment_size=args.segment_size)
        if not segs:
            continue

        for j, (ppg_seg, abp_seg) in enumerate(segs):
            # 提取 SBP/DBP 标签（在滤波/对齐前后理论略有差异，这里直接对 10s abp_seg 计算）
            sbp_raw, dbp_raw = extract_sbp_dbp(abp_seg)
            if sbp_raw is None or dbp_raw is None:
                continue
            bp_label = compute_bp_label(sbp_raw, dbp_raw)

            # 预处理到 1024 和三通道
            dynamic, abp_1024 = process_and_pack(ppg_seg, abp_seg, fs=args.fs, target_len=args.target_len)

            seg_id = f"{pid}_{i}_{j}"
            if pid in train_pat_set:
                train_dyn.append(dynamic)
                train_abp.append(abp_1024)
                train_sbp.append(sbp_raw)
                train_dbp.append(dbp_raw)
                train_lbl.append(bp_label)
                train_pids.append(pid.encode('ascii', 'ignore'))
                train_sids.append(seg_id.encode('ascii', 'ignore'))
            else:
                val_dyn.append(dynamic)
                val_abp.append(abp_1024)
                val_sbp.append(sbp_raw)
                val_dbp.append(dbp_raw)
                val_lbl.append(bp_label)
                val_pids.append(pid.encode('ascii', 'ignore'))
                val_sids.append(seg_id.encode('ascii', 'ignore'))

    # 转为 ndarray
    def to_np(lst, dtype=None):
        if len(lst) == 0:
            return np.empty((0,), dtype=dtype) if dtype is not None else np.empty((0,))
        arr = np.array(lst)
        if dtype is not None:
            return arr.astype(dtype)
        return arr

    train_data = {
        'dynamic': to_np(train_dyn, dtype=np.float32),              # (N, 3, 1024)
        'abp': to_np(train_abp, dtype=np.float32),                  # (N, 1024)
        'sbp': to_np(train_sbp, dtype=np.float32),                  # (N,)
        'dbp': to_np(train_dbp, dtype=np.float32),                  # (N,)
        'bp_label': to_np(train_lbl, dtype=np.int32),               # (N,)
        'patient_ids': to_np(train_pids),                           # (N,)
        'segment_ids': to_np(train_sids),                           # (N,)
    }
    val_data = {
        'dynamic': to_np(val_dyn, dtype=np.float32),
        'abp': to_np(val_abp, dtype=np.float32),
        'sbp': to_np(val_sbp, dtype=np.float32),
        'dbp': to_np(val_dbp, dtype=np.float32),
        'bp_label': to_np(val_lbl, dtype=np.int32),
        'patient_ids': to_np(val_pids),
        'segment_ids': to_np(val_sids),
    }

    # 保存为我方 DataLoader 自动识别的文件名
    out_train = os.path.join(args.output_dir, 'train_10s_with_labels.h5')
    out_val = os.path.join(args.output_dir, 'test_10s_with_labels.h5')
    print(f'Saving train to {out_train} ({len(train_data["abp"])})')
    save_split_h5(out_train, train_data)
    print(f'Saving val/test to {out_val} ({len(val_data["abp"])})')
    save_split_h5(out_val, val_data)

    print('Done.')


if __name__ == '__main__':
    main()
