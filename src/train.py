
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import pytorch_lightning as pl
import matplotlib.pyplot as plt

"""
This script trains an LSTM model to predict monthly runoff based on historical data.

Core Components:
- RunoffDataset: A custom PyTorch Dataset to handle the specific sliding window logic.
- RunoffDataModule: A PyTorch Lightning DataModule for data loading, preprocessing, splitting, and batching.
- LSTMModel: A PyTorch Lightning Module defining the LSTM architecture and training logic.

Sliding Window Logic:
- Target (y): Runoff at month `t`.
- Features (X):
  - Runoff: Historical 12 months (from `t-12` to `t-1`).
  - Pr, Tas, Evs: Current month and historical 11 months (from `t-11` to `t`).

How to Run:

1. Activate your virtual environment.
2. Run the script from the root directory of the project:

   python src/train.py --data_path data/yangxian_flow.csv --max_epochs 50 --learning_rate 0.001

3. Adjust parameters as needed:

   - To change the dataset split (e.g., 70% train, 15% val, 15% test):
     python src/train.py --train_split 0.7 --val_split 0.15

   - To change LSTM parameters:
     python src/train.py --hidden_size 128 --num_layers 2
"""

class RunoffDataset(Dataset):
    """Custom PyTorch Dataset for runoff prediction."""
    def __init__(self, features, targets):
        self.features = features
        self.targets = targets

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]

class RunoffDataModule(pl.LightningDataModule):
    """PyTorch Lightning DataModule for loading and preparing the runoff data."""
    def __init__(self, data_path, train_split, val_split, batch_size, sequence_length=12):
        super().__init__()
        self.data_path = data_path
        self.train_split = train_split
        self.val_split = val_split
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.feature_scaler = None
        self.target_scaler = None

    def setup(self, stage=None):
        # 1. Load data
        df = pd.read_csv(self.data_path)
        df = df[["runoff", "pr", "tas", "evs"]]

        # 2. Create sliding window dataset
        X, y = [], []
        for i in range(self.sequence_length, len(df)):
            # Target: runoff at current month `i`
            target_val = df['runoff'].iloc[i]
            y.append(target_val)

            # Features:
            # Runoff history: t-12 to t-1
            runoff_hist = df['runoff'].iloc[i-self.sequence_length : i].values
            # Other features: t-11 to t (current month)
            pr_hist = df['pr'].iloc[i-self.sequence_length+1 : i+1].values
            tas_hist = df['tas'].iloc[i-self.sequence_length+1 : i+1].values
            evs_hist = df['evs'].iloc[i-self.sequence_length+1 : i+1].values

            # Combine features into a (sequence_length, num_features) array
            features = np.stack([runoff_hist, pr_hist, tas_hist, evs_hist], axis=1)
            X.append(features)

        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.float32).reshape(-1, 1)

        # 3. Split data
        n_samples = len(X)
        train_end = int(n_samples * self.train_split)
        val_end = train_end + int(n_samples * self.val_split)

        X_train, y_train = X[:train_end], y[:train_end]
        X_val, y_val = X[train_end:val_end], y[train_end:val_end]
        X_test, y_test = X[val_end:], y[val_end:]

        # 4. Normalize data (fit only on training data)
        self.feature_mean = np.mean(X_train, axis=(0, 1))
        self.feature_std = np.std(X_train, axis=(0, 1))
        self.target_mean = np.mean(y_train)
        self.target_std = np.std(y_train)

        X_train = (X_train - self.feature_mean) / self.feature_std
        X_val = (X_val - self.feature_mean) / self.feature_std
        X_test = (X_test - self.feature_mean) / self.feature_std

        y_train = (y_train - self.target_mean) / self.target_std
        y_val = (y_val - self.target_mean) / self.target_std
        y_test = (y_test - self.target_mean) / self.target_std

        # 5. Create Datasets
        self.train_dataset = RunoffDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
        self.val_dataset = RunoffDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
        self.test_dataset = RunoffDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False)

    def predict_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False)

class LSTMModel(pl.LightningModule):
    """LSTM model for runoff prediction."""
    def __init__(self, input_size, hidden_size, num_layers, learning_rate):
        super().__init__()
        self.save_hyperparameters()
        self.learning_rate = learning_rate

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True # Important: input shape is (batch, seq, feature)
        )
        self.fc = nn.Linear(hidden_size, 1)
        self.loss_fn = nn.MSELoss()

    def forward(self, x):
        # LSTM output: (batch, seq_len, hidden_size)
        lstm_out, _ = self.lstm(x)
        # We only need the output from the last time step for prediction
        last_time_step_out = lstm_out[:, -1, :]
        prediction = self.fc(last_time_step_out)
        return prediction

    def _common_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.loss_fn(y_hat, y)
        return loss

    def training_step(self, batch, batch_idx):
        loss = self._common_step(batch, batch_idx)
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self._common_step(batch, batch_idx)
        self.log('val_loss', loss, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def test_step(self, batch, batch_idx):
        loss = self._common_step(batch, batch_idx)
        self.log('test_loss', loss, on_epoch=True, prog_bar=True, logger=True)

        x, y = batch
        y_hat = self(x)
        return y, y_hat

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x, y = batch
        return self(x)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)

def main():
    parser = argparse.ArgumentParser(description="Train an LSTM for runoff prediction.")

    # --- Trainer Arguments ---
    parser.add_argument('--max_epochs', type=int, default=50, help='Maximum number of training epochs.')

    # --- Model Hyperparameters ---
    parser.add_argument('--hidden_size', type=int, default=64, help='Number of hidden units in the LSTM layer.')
    parser.add_argument('--num_layers', type=int, default=1, help='Number of LSTM layers.')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='Learning rate for the optimizer.')

    # --- Data Arguments ---
    parser.add_argument('--data_path', type=str, required=True, help='Path to the input CSV data file.')
    parser.add_argument('--train_split', type=float, default=0.7, help='Proportion of the dataset to use for training.')
    parser.add_argument('--val_split', type=float, default=0.15, help='Proportion of the dataset to use for validation.')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training.')
    parser.add_argument('--sequence_length', type=int, default=12, help='Length of the input sequence (window size).')

    args = parser.parse_args()

    # Ensure splits make sense
    if args.train_split + args.val_split >= 1.0:
        raise ValueError("Sum of train_split and val_split must be less than 1.0 to leave room for the test set.")

    print("---", "Hyperparameters", "---")
    for key, value in vars(args).items():
        print(f"{key}: {value}")
    print("-----------------------")

    # --- Initialization ---
    pl.seed_everything(42) # for reproducibility

    data_module = RunoffDataModule(
        data_path=args.data_path,
        train_split=args.train_split,
        val_split=args.val_split,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length
    )

    model = LSTMModel(
        input_size=4, # runoff, pr, tas, evs
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        learning_rate=args.learning_rate
    )

    # --- Training ---
    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        # callbacks=[pl.callbacks.EarlyStopping(monitor='val_loss', patience=5)] # Optional: uncomment for early stopping
    )

    print("\n--- Starting Training ---")
    trainer.fit(model, data_module)
    print("--- Training Finished ---\n")

    # --- Testing ---
    print("--- Starting Testing ---")
    trainer.test(model, datamodule=data_module)
    print("--- Testing Finished ---")

    # --- Prediction & Evaluation ---
    print("--- Generating Predictions & Evaluating ---")
    
    # 1. Get predictions
    predictions = trainer.predict(model, datamodule=data_module)
    
    # Concatenate all prediction tensors
    predictions = torch.cat(predictions, dim=0).numpy()

    # 2. Get true values
    y_true_scaled = np.array([data[1].item() for data in data_module.test_dataset])

    # 3. Inverse transform
    predictions_inversed = (predictions * data_module.target_std) + data_module.target_mean
    y_true_inversed = (y_true_scaled * data_module.target_std) + data_module.target_mean


    # 4. Calculate NSE
    def nse_score(y_true, y_pred):
        """Nash-Sutcliffe Efficiency."""
        return 1 - (np.sum((y_pred - y_true) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))

    nse = nse_score(y_true_inversed, predictions_inversed)
    print(f"Nash-Sutcliffe Efficiency (NSE): {nse:.4f}")

    # 5. Plot results
    plt.figure(figsize=(12, 6))
    plt.plot(y_true_inversed, label='Actual Runoff', color='blue', marker='o', linestyle='-')
    plt.plot(predictions_inversed, label='Predicted Runoff', color='red', marker='x', linestyle='--')
    plt.title('Actual vs. Predicted Monthly Runoff')
    plt.xlabel('Time Step (Month)')
    plt.ylabel('Runoff')
    plt.legend()
    plt.grid(True)
    
    # Save the figure
    results_path = 'results.png'
    plt.savefig(results_path)
    print(f"Results plot saved to {results_path}")
    
    plt.show()

if __name__ == '__main__':
    main()
