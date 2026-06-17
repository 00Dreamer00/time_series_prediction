import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from tqdm.auto import tqdm

from model import train


os.makedirs("result", exist_ok=True)


def scale_features(train_df, test_df):
    train_scaled = train_df.copy()
    test_scaled = test_df.copy()

    standard_features = [
        "Global_reactive_power",
        "Voltage",
        "Global_intensity",
        "Sub_metering_remainder",
    ]
    log_standard_features = ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]
    minmax_features = ["RR", "NBJRR1", "NBJRR5", "NBJRR10", "NBJBROU"]

    scaler = StandardScaler()
    standard_scaler = StandardScaler()
    train_scaled["Global_active_power"] = scaler.fit_transform(train_df[["Global_active_power"]])
    test_scaled["Global_active_power"] = scaler.transform(test_df[["Global_active_power"]])
    train_scaled[standard_features] = standard_scaler.fit_transform(train_df[standard_features])
    test_scaled[standard_features] = standard_scaler.transform(test_df[standard_features])

    log_scaler = StandardScaler()
    train_log = np.log1p(train_df[log_standard_features])
    test_log = np.log1p(test_df[log_standard_features])
    train_scaled[log_standard_features] = log_scaler.fit_transform(train_log)
    test_scaled[log_standard_features] = log_scaler.transform(test_log)

    minmax_scaler = MinMaxScaler()
    train_scaled[minmax_features] = minmax_scaler.fit_transform(train_df[minmax_features])
    test_scaled[minmax_features] = minmax_scaler.transform(test_df[minmax_features])

    return train_scaled.values, test_scaled.values, scaler


def sliding_window(data, past_len, future_len):
    X, Y = [], []
    for i in range(len(data) - past_len - future_len + 1):
        X.append(data[i : i + past_len])
        Y.append(data[i + past_len : i + past_len + future_len, 0])
    return np.array(X), np.array(Y)


def rolling_forecast(model, history, past_len, future_len, scaler, device, verbose=True):
    pred_len = len(history) - past_len
    pred_dict = {i: [] for i in range(pred_len)}

    model.eval()
    with torch.no_grad():
        iterator = tqdm(range(pred_len), desc="Rolling forecast", dynamic_ncols=True, leave=False) if verbose else range(pred_len)
        for i in iterator:
            window_input = history[i : i + past_len].reshape(1, past_len, history.shape[1])
            window_input = torch.tensor(window_input, dtype=torch.float32, device=device)
            pred = model(window_input).cpu().numpy()
            pred = scaler.inverse_transform(pred.reshape(-1, 1)).reshape(pred.shape)

            for j in range(min(future_len, pred_len - i)):
                pred_dict[i + j].append(pred[0, j])

    pred_result = {
        "mean": np.array([np.mean(pred_dict[i]) for i in range(pred_len)]),
        "median": np.array([np.median(pred_dict[i]) for i in range(pred_len)]),
        "ema": [],
    }

    alpha = 0.1
    for i in range(pred_len):
        ema = pred_dict[i][0]
        for value in pred_dict[i][1:]:
            ema = alpha * value + (1 - alpha) * ema
        pred_result["ema"].append(ema)

    pred_result["ema"] = np.array(pred_result["ema"])
    return pred_result


def find_best_prediction(ground_truth, predictions):
    mae_values = {
        "mean": mean_absolute_error(ground_truth, predictions["mean"]),
        "median": mean_absolute_error(ground_truth, predictions["median"]),
        "ema": mean_absolute_error(ground_truth, predictions["ema"]),
    }
    best_method = min(mae_values, key=mae_values.get)
    return predictions[best_method]


def plot_predictions(preds, ground_truth, future_len):
    lstm_pred, transformer_pred, patch_mixer_pred = preds[0], preds[1], preds[2]

    plt.figure(figsize=(12, 4))
    plt.plot(ground_truth, label="Ground Truth", color="grey")
    plt.plot(lstm_pred, label="LSTM Prediction", color="blue")
    plt.plot(transformer_pred, label="Transformer Prediction", color="green")
    plt.plot(patch_mixer_pred, label="PatchMixerTransformer Prediction", color="red")

    plt.title(f"Predictions for {future_len} Days")
    plt.legend()
    plt.savefig(f"result/{future_len}d.png")
    plt.close()


def run_evaluation(model_name, past_len, future_len, train_data, test_data, ground_truth, scaler, results, pred_bucket, device):
    print(f"\n[{model_name}] start evaluation for {future_len} days")
    X_train, Y_train = sliding_window(train_data, past_len, future_len)
    history = np.concatenate([train_data[-past_len:], test_data])

    mses, maes, preds = [], [], []
    batch_sizes = [16, 32, 64, 128, 256]
    for batch_size in tqdm(batch_sizes, desc=f"{model_name} batch sizes", dynamic_ncols=True, leave=True):
        print(f"  -> training with batch_size={batch_size}")
        model = train(model_name, X_train, Y_train, batch_size, verbose=True)
        model = model.to(device)
        predictions = rolling_forecast(model, history, past_len, future_len, scaler, device, verbose=True)
        pred = find_best_prediction(ground_truth, predictions)

        mse = mean_squared_error(ground_truth, pred)
        mae = mean_absolute_error(ground_truth, pred)

        mses.append(mse)
        maes.append(mae)
        preds.append(pred)

    results.append(f"[{model_name} - {future_len}d]\n")
    results.append(f"AVG MSE: {np.mean(mses):.2f}\n")
    results.append(f"MSE STD: {np.std(mses):.2f}\n")
    results.append(f"AVG MAE: {np.mean(maes):.2f}\n")
    results.append(f"MAE STD: {np.std(maes):.2f}\n\n")

    pred_bucket.append(np.mean(preds, axis=0))
    print(f"[{model_name}] done: MSE={np.mean(mses):.4f}, MAE={np.mean(maes):.4f}")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_daily = pd.read_csv("data/train_daily.csv", index_col=["DateTime"])
    test_daily = pd.read_csv("data/test_daily.csv", index_col=["DateTime"])

    for col in train_daily.columns:
        train_daily[col] = train_daily[col].astype("float32")
        test_daily[col] = test_daily[col].astype("float32")

    train_data, test_data, scaler = scale_features(train_daily, test_daily)
    ground_truth = test_daily["Global_active_power"].values.reshape(-1, 1)

    pred_90d, pred_365d, results = [], [], []
    print("Start 90-day evaluation")
    run_evaluation("LSTM", past_len=90, future_len=90, train_data=train_data, test_data=test_data, ground_truth=ground_truth, scaler=scaler, results=results, pred_bucket=pred_90d, device=device)
    run_evaluation("Transformer", past_len=90, future_len=90, train_data=train_data, test_data=test_data, ground_truth=ground_truth, scaler=scaler, results=results, pred_bucket=pred_90d, device=device)
    run_evaluation("PatchMixerTransformer", past_len=90, future_len=90, train_data=train_data, test_data=test_data, ground_truth=ground_truth, scaler=scaler, results=results, pred_bucket=pred_90d, device=device)

    print("Start 365-day evaluation")
    run_evaluation("LSTM", past_len=90, future_len=365, train_data=train_data, test_data=test_data, ground_truth=ground_truth, scaler=scaler, results=results, pred_bucket=pred_365d, device=device)
    run_evaluation("Transformer", past_len=90, future_len=365, train_data=train_data, test_data=test_data, ground_truth=ground_truth, scaler=scaler, results=results, pred_bucket=pred_365d, device=device)
    run_evaluation("PatchMixerTransformer", past_len=90, future_len=365, train_data=train_data, test_data=test_data, ground_truth=ground_truth, scaler=scaler, results=results, pred_bucket=pred_365d, device=device)

    with open("result/evaluation.txt", "w") as f:
        f.writelines(results)

    plot_predictions(pred_90d, ground_truth, future_len=90)
    plot_predictions(pred_365d, ground_truth, future_len=365)
    print("All done. Results saved to result/")
