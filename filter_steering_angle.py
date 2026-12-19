import numpy as np
import argparse
from pathlib import Path
import matplotlib.pyplot as plt

class Filter:
    def __init__(self, alpha=0.05, beta=0.15, window_size=28):
        self.alpha = alpha
        self.beta = beta
        self.window_size = window_size
        self.filtered_data_prev = None
        self.buffer = []

    def first_func(self, data, mean_prev, count_prev):
        if self.filtered_data_prev is None:
            self.filtered_data_prev = data
            self.buffer = [data] * self.window_size

        if abs(data - self.filtered_data_prev) > 100:
            filtered = self.filtered_data_prev
        else:
            filtered = self.beta * data + (1 - self.beta) * self.filtered_data_prev

        self.filtered_data_prev = filtered

        self.buffer.pop(0)
        self.buffer.append(filtered)
        sma = sum(self.buffer) / self.window_size

        mean_val = self.alpha * sma + (1 - self.alpha) * mean_prev
        count = count_prev + 1

        return mean_val, count


class Kalman:
    def __init__(self, K=17.3333, Q_kalman=0.001, R_kalman=0.005):
        self.K = K
        self.Q_kalman = Q_kalman
        self.R_kalman = R_kalman
        self.x_sincos = None
        self.P_sincos = np.eye(2)

    def algorithm(self, sin1, cos1, sin2, cos2):
        if self.x_sincos is None:
            self.x_sincos = np.array([sin1, cos1])

        # Нормализация
        amp1 = np.sqrt(sin1 ** 2 + cos1 ** 2)
        amp2 = np.sqrt(sin2 ** 2 + cos2 ** 2)
        norm1 = max(amp1, 0.05)
        norm2 = max(amp2, 0.1)

        sin1n = sin1 / norm1
        cos1n = cos1 / norm1
        sin2n = sin2 / norm2
        cos2n = cos2 / norm2

        # Калман-фильтр
        A = np.eye(2)
        Q = np.eye(2) * self.Q_kalman
        R = np.eye(2) * self.R_kalman

        self.x_sincos = A @ self.x_sincos
        self.P_sincos = A @ self.P_sincos @ A.T + Q

        z = np.array([sin1n, cos1n])
        y = z - self.x_sincos
        S = self.P_sincos + R
        K_gain = self.P_sincos @ np.linalg.inv(S)

        self.x_sincos += K_gain @ y
        self.P_sincos = (np.eye(2) - K_gain) @ self.P_sincos

        # Расчет угла
        sin_diff = self.x_sincos[0] * cos2n - self.x_sincos[1] * sin2n
        cos_diff = self.x_sincos[1] * cos2n + self.x_sincos[0] * sin2n
        angle = -(np.arctan2(sin_diff, cos_diff) * self.K / 2) * 180 / np.pi
        amp = np.sqrt(self.x_sincos[0]**2 + self.x_sincos[1]**2)

        return angle, amp


def filter_signal(df, column, alpha, beta, window_size):
    signal = np.asarray(df[column], dtype=float) / 1000.0
    time = np.asarray(df['Time'], dtype=float)

    filt = Filter(alpha, beta, window_size)
    mean_prev = signal[0]
    count_prev = 0
    filtered = []

    for val in signal:
        mean_val, count_prev = filt.first_func(val, mean_prev, count_prev)
        filtered.append(mean_val)
        mean_prev = mean_val

    return np.array(filtered), time

PARAMETERS = {
    'adc_sin1': (0.05, 0.15, 27),
    'adc_cos1': (0.05, 0.147, 27),
    'adc_sin2': (0.05, 0.13, 28),
    'adc_cos2': (0.05, 0.125, 27),
}


def calculate_angles(data, max_time=68):
    filtered = {}
    for key, parameters in PARAMETERS.items():
        filtered[key], time = filter_signal(data, key, *parameters)
    mask = time <= max_time
    kalman = Kalman()
    angles = []
    for s1, c1, s2, c2 in zip(*(filtered[key][mask] for key in PARAMETERS)):
        angle, _ = kalman.algorithm(s1, c1, s2, c2)
        angles.append(angle)
    if not angles:
        raise ValueError("No samples remain in the selected time interval.")
    return time[mask], np.asarray(angles)


def synthetic_data():
    """Deterministic example only; not measurements from the study."""
    rng = np.random.default_rng(42)
    time = np.linspace(0, 20, 2001)
    reference = 45 * np.sin(2 * np.pi * time / 12)
    phase2 = 0.3 * time
    phase1 = phase2 - np.deg2rad(reference) * 2 / 17.3333
    data = {'Time': time}
    for name, clean in [('adc_sin1', np.sin(phase1)), ('adc_cos1', np.cos(phase1)),
                        ('adc_sin2', np.sin(phase2)), ('adc_cos2', np.cos(phase2))]:
        data[name] = 1000 * clean + rng.normal(0, 20, time.size)
    return data, reference


def main():
    parser = argparse.ArgumentParser(description="Filter AMR channels and estimate steering angle.")
    parser.add_argument("csv", nargs="?", type=Path, default=Path("200st_20obmin_long_long_parsed_best_result_4-6deg.csv"))
    parser.add_argument("--demo", action="store_true", help="Use deterministic synthetic input.")
    parser.add_argument("--max-time", type=float, default=68)
    parser.add_argument("--output", type=Path, help="Save the plot instead of displaying it.")
    args = parser.parse_args()
    reference = None
    if args.demo:
        data, reference = synthetic_data()
    else:
        if not args.csv.is_file():
            parser.error(f"Measurements not found: {args.csv}. Supply a CSV or run --demo.")
        import pandas as pd
        data = pd.read_csv(args.csv)
        missing = [key for key in ('Time', *PARAMETERS) if key not in data]
        if missing or data.empty:
            parser.error(f"CSV has no valid data; missing columns: {missing}")

    time, angles = calculate_angles(data, args.max_time)
    plt.figure(figsize=(10.5, 4.7), layout="constrained")
    if reference is not None:
        plt.plot(time, reference[data['Time'] <= args.max_time], label="Synthetic reference", color="#8391a1", linewidth=1.5)
    plt.plot(time, angles, label="Filtered angle", color="#2563b5", linewidth=2)
    plt.xlabel("Time (s)")
    plt.ylabel("Angle (degrees)")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.title("Steering angle - synthetic example" if args.demo else "Steering angle after Kalman filter")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(args.output, dpi=150)
        plt.close()
    else:
        plt.show()
    print(f"Processed {len(angles)} samples.")


if __name__ == '__main__':
    main()
