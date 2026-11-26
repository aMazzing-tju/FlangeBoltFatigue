
import os
import random
import copy

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_squared_error

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt


# ==========================================================
# 1. Basic configuration
# ==========================================================

plt.rcParams['font.family'] = 'Arial'

RANDOM_SEED = 42
TEST_SIZE = 0.1  # 实际为验证集比例，不是独立测试集比例

EPOCHS = 150
BATCH_SIZE = 32
LEARNING_RATE = 0.001

EARLY_STOPPING_PATIENCE = 20
SCHEDULER_PATIENCE = 15

NUM_MC_SAMPLES = 100

DATA_PATH = "loads.csv"
MODEL_PATH = "best_1dcnn_transformer.pth"


# ==========================================================
# 2. Reproducibility
# ==========================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(RANDOM_SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ==========================================================
# 3. Evaluation metrics
# ==========================================================

def calculate_metrics(y_true, y_pred):

    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()

    r2 = r2_score(y_true, y_pred)

    mape = np.mean(
        np.abs(y_true - y_pred) /
        np.maximum(np.abs(y_true), 1e-8)
    ) * 100

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    return r2, mape, rmse


# ==========================================================
# 4. Data loading
# ==========================================================

data = pd.read_csv(DATA_PATH)

X = data.iloc[:, 1:13].values.astype(np.float32)

y = data["WorstLife"].values.astype(np.float32)

# Logarithmic transformation
y_log = np.log1p(y).reshape(-1, 1)

print("\nDataset information")
print("-------------------------")
print("Total samples:", len(X))
print("Input features:", X.shape[1])


# ==========================================================
# 5. Dataset splitting
# ==========================================================

# 90% training set, 10% validation set
# No independent test set is used in this study.

indices = np.arange(len(X))

train_idx, val_idx = train_test_split(
    indices,
    test_size=TEST_SIZE,
    random_state=RANDOM_SEED,
    shuffle=True
)

X_train_raw = X[train_idx]
X_val_raw = X[val_idx]

y_train_log = y_log[train_idx]
y_val_log = y_log[val_idx]

print("\nDataset splitting")
print("-------------------------")
print("Training samples:", len(train_idx))
print("Validation samples:", len(val_idx))
print("Training ratio: 90%")
print("Validation ratio: 10%")


# ==========================================================
# 6. Data normalization
# ==========================================================

# IMPORTANT:
# Fit scalers using training data only.
# Validation data must not participate in fitting.

scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_train_scaled = scaler_X.fit_transform(X_train_raw)

X_val_scaled = scaler_X.transform(X_val_raw)

y_train_scaled = scaler_y.fit_transform(y_train_log)

y_val_scaled = scaler_y.transform(y_val_log)


# Convert to PyTorch tensors

X_train_tensor = torch.tensor(
    X_train_scaled,
    dtype=torch.float32
).unsqueeze(1)

X_val_tensor = torch.tensor(
    X_val_scaled,
    dtype=torch.float32
).unsqueeze(1)

y_train_tensor = torch.tensor(
    y_train_scaled,
    dtype=torch.float32
)

y_val_tensor = torch.tensor(
    y_val_scaled,
    dtype=torch.float32
)


# Move validation data to device

X_val_tensor = X_val_tensor.to(device)
y_val_tensor = y_val_tensor.to(device)


# ==========================================================
# 7. Model definition
# ==========================================================

class CNNTransformerWithPE(nn.Module):

    def __init__(self, seq_len=12, d_model=64):

        super(CNNTransformerWithPE, self).__init__()

        # CNN feature extraction
        self.conv1 = nn.Conv1d(
            1, 32,
            kernel_size=3,
            padding=1
        )

        self.conv2 = nn.Conv1d(
            32, d_model,
            kernel_size=3,
            padding=1
        )

        self.relu = nn.ReLU()

        self.dropout = nn.Dropout(0.1)

        # Learnable positional encoding
        self.position_encoding = nn.Parameter(
            torch.randn(1, seq_len, d_model)
        )

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=128,
            batch_first=True
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        # Fully connected regression head
        self.fc1 = nn.Linear(
            d_model * seq_len,
            128
        )

        self.fc2 = nn.Linear(
            128,
            1
        )

    def forward(self, x):

        x = self.relu(self.conv1(x))

        x = self.relu(self.conv2(x))

        # [B, 64, 12] -> [B, 12, 64]
        x = x.permute(0, 2, 1)

        x = x + self.position_encoding

        x = self.transformer_encoder(x)

        x = x.reshape(x.size(0), -1)

        x = self.dropout(
            self.relu(self.fc1(x))
        )

        return self.fc2(x)


# ==========================================================
# 8. Model initialization
# ==========================================================

model = CNNTransformerWithPE().to(device)

criterion = nn.MSELoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=SCHEDULER_PATIENCE
)


# ==========================================================
# 9. DataLoader
# ==========================================================

generator = torch.Generator()

generator.manual_seed(RANDOM_SEED)

train_loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(
        X_train_tensor,
        y_train_tensor
    ),
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=generator
)


# ==========================================================
# 10. Training with validation-based early stopping
# ==========================================================

best_val_loss = float("inf")

best_epoch = 0

patience_counter = 0

history = []

for epoch in range(EPOCHS):

    # --------------------------
    # Training
    # --------------------------

    model.train()

    epoch_loss = 0.0

    for batch_X, batch_y in train_loader:

        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)

        preds = model(batch_X)

        loss = criterion(preds, batch_y)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        epoch_loss += loss.item()

    epoch_loss /= len(train_loader)


    # --------------------------
    # Validation
    # --------------------------

    model.eval()

    with torch.no_grad():

        val_preds = model(X_val_tensor)

        val_loss = criterion(
            val_preds,
            y_val_tensor
        ).item()


    # Learning rate adjustment
    scheduler.step(val_loss)


    # Save best model
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        best_epoch = epoch + 1

        patience_counter = 0

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

    else:

        patience_counter += 1


    history.append({
        "Epoch": epoch + 1,
        "Training Loss": epoch_loss,
        "Validation Loss": val_loss,
        "Learning Rate": optimizer.param_groups[0]["lr"]
    })


    print(
        f"Epoch {epoch+1:03d}/{EPOCHS} | "
        f"Train Loss: {epoch_loss:.6f} | "
        f"Val Loss: {val_loss:.6f} | "
        f"Best Val Loss: {best_val_loss:.6f}"
    )


    # Early stopping
    if patience_counter >= EARLY_STOPPING_PATIENCE:

        print(
            f"\nEarly stopping at epoch {epoch+1}"
        )

        break


# Save training history
pd.DataFrame(history).to_csv(
    "training_history.csv",
    index=False
)


# ==========================================================
# 11. Load the best model
# ==========================================================

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )
)

model.eval()


# ==========================================================
# 12. Deterministic validation evaluation
# ==========================================================

with torch.no_grad():

    y_pred_scaled = model(X_val_tensor).cpu().numpy()

    y_true_scaled = y_val_tensor.cpu().numpy()


# Inverse normalization and logarithmic transformation

y_pred_val = np.expm1(
    scaler_y.inverse_transform(y_pred_scaled)
).flatten()

y_true_val = np.expm1(
    scaler_y.inverse_transform(y_true_scaled)
).flatten()


# Calculate deterministic validation metrics

r2, mape, rmse = calculate_metrics(
    y_true_val,
    y_pred_val
)


print("\n===================================")
print("Deterministic Validation Results")
print("===================================")

print("Best epoch:", best_epoch)

print(f"Validation R²:   {r2:.4f}")

print(f"Validation MAPE: {mape:.2f}%")

print(f"Validation RMSE: {rmse:.2f}")


# ==========================================================
# 13. MC Dropout uncertainty estimation
# ==========================================================

# Keep the model in evaluation mode,
# but activate Dropout layers only.

model.eval()

for module in model.modules():

    if isinstance(module, nn.Dropout):
        module.train()


all_predictions = []

with torch.no_grad():

    for _ in range(NUM_MC_SAMPLES):

        pred_scaled = model(X_val_tensor).cpu().numpy()

        pred_rescaled = np.expm1(
            scaler_y.inverse_transform(pred_scaled)
        ).flatten()

        all_predictions.append(pred_rescaled)


all_predictions = np.array(all_predictions)


# Mean and standard deviation of MC predictions

mean_predictions = np.mean(
    all_predictions,
    axis=0
)

std_predictions = np.std(
    all_predictions,
    axis=0
)


# Evaluate MC mean predictions separately

mc_r2, mc_mape, mc_rmse = calculate_metrics(
    y_true_val,
    mean_predictions
)


print("\n===================================")
print("MC Dropout Validation Results")
print("===================================")

print(f"MC Mean R²:   {mc_r2:.4f}")

print(f"MC Mean MAPE: {mc_mape:.2f}%")

print(f"MC Mean RMSE: {mc_rmse:.2f}")


# ==========================================================
# 14. Save validation predictions
# ==========================================================

results = pd.DataFrame({

    "Reference Fatigue Life": y_true_val,

    "Deterministic Prediction": y_pred_val,

    "MC Mean Prediction": mean_predictions,

    "MC Standard Deviation": std_predictions

})

results.to_csv(
    "validation_predictions.csv",
    index=False
)


# ==========================================================
# 15. Plot deterministic validation performance
# ==========================================================

plt.figure(figsize=(6, 6))

plt.scatter(
    y_true_val,
    y_pred_val,
    s=25,
    alpha=0.65,
    color="#FD6E6F",
    label="Validation data"
)

min_val = min(
    np.min(y_true_val),
    np.min(y_pred_val)
)

max_val = max(
    np.max(y_true_val),
    np.max(y_pred_val)
)

x_line = np.linspace(
    min_val * 0.9,
    max_val * 1.1,
    100
)

plt.plot(
    x_line,
    x_line,
    "b--",
    linewidth=1.5,
    label="y = x"
)

plt.xscale("log")
plt.yscale("log")

plt.xlabel(
    "Reference numerical fatigue life (cycles)",
    fontsize=12
)

plt.ylabel(
    "Predicted numerical fatigue life (cycles)",
    fontsize=12
)

plt.text(
    0.05,
    0.92,
    f"R² = {r2:.4f}\nMAPE = {mape:.2f}%",
    transform=plt.gca().transAxes,
    fontsize=12,
    verticalalignment="top"
)

plt.legend(
    loc="lower right",
    frameon=True
)

plt.tight_layout()

plt.savefig(
    "CNNTransformer_Validation.png",
    dpi=600,
    bbox_inches="tight"
)

plt.close()


# ==========================================================
# 16. Plot MC Dropout uncertainty
# ==========================================================

sorted_idx = np.argsort(y_true_val)

y_sorted = y_true_val[sorted_idx]

mean_sorted = mean_predictions[sorted_idx]

std_sorted = std_predictions[sorted_idx]


plt.figure(figsize=(6, 6))

plt.scatter(
    y_true_val,
    mean_predictions,
    s=15,
    alpha=0.6,
    color="#FD6E6F",
    label="MC mean prediction",
    zorder=3
)

plt.plot(
    y_sorted,
    mean_sorted,
    color="#D4D4D4",
    linewidth=1.5,
    label="Mean prediction"
)

# Uncertainty intervals
for k, color, alpha, label in [
    (1, "#001080", 0.20, "±1σ"),
    (2, "#50BDFF", 0.15, "±2σ"),
    (3, "#B7E5FF", 0.20, "±3σ")
]:

    lower = np.maximum(
        mean_sorted - k * std_sorted,
        1e-8
    )

    upper = mean_sorted + k * std_sorted

    plt.fill_between(
        y_sorted,
        lower,
        upper,
        color=color,
        alpha=alpha,
        label=label
    )


# Reference line
min_val = np.min(y_true_val)

max_val = np.max(y_true_val)

x_line = np.linspace(
    min_val * 0.8,
    max_val * 1.2,
    100
)

plt.plot(
    x_line,
    x_line,
    "r--",
    linewidth=1.5,
    label="y = x"
)

plt.xscale("log")
plt.yscale("log")

plt.xlabel(
    "Reference numerical fatigue life (cycles)",
    fontsize=12
)

plt.ylabel(
    "Predicted numerical fatigue life (cycles)",
    fontsize=12
)

plt.title(
    "MC Dropout Uncertainty Estimation",
    fontsize=13
)

plt.text(
    0.05,
    0.92,
    f"R² = {mc_r2:.4f}\nMAPE = {mc_mape:.2f}%",
    transform=plt.gca().transAxes,
    fontsize=12,
    verticalalignment="top"
)

plt.legend(
    fontsize=9,
    loc="lower right",
    frameon=True
)

plt.tight_layout()

plt.savefig(
    "CNNTransformer_MC_Dropout.png",
    dpi=600,
    bbox_inches="tight"
)

plt.close()


# ==========================================================
# 17. Save model and preprocessing parameters
# ==========================================================

joblib.dump(
    scaler_X,
    "scaler_X.pkl"
)

joblib.dump(
    scaler_y,
    "scaler_y.pkl"
)


# Save the complete dataset transformed using
# the training-fitted scaler.

X_scaled_all = scaler_X.transform(X)

np.save(
    "X_scaled.npy",
    X_scaled_all
)


# Save reproducible split indices

np.save(
    "train_indices.npy",
    train_idx
)

np.save(
    "validation_indices.npy",
    val_idx
)


print("\n===================================")
print("Training and evaluation completed.")
print("===================================")

print("Saved files:")
print("- best_1dcnn_transformer.pth")
print("- scaler_X.pkl")
print("- scaler_y.pkl")
print("- training_history.csv")
print("- validation_predictions.csv")
print("- CNNTransformer_Validation.png")
print("- CNNTransformer_MC_Dropout.png")
print("- X_scaled.npy")
print("- train_indices.npy")
print("- validation_indices.npy")
