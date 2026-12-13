# ==========================================
# NEURAL NETWORK LEARNING LAB
# DATA PREPROCESSING
# ==========================================

library(readr)
library(dplyr)
library(ggplot2)
#library(caret)

# Load sensor dataset
sensor_data <- read_csv("sensor_dataset.csv")

# Select input features and output targets
X <- sensor_data %>%
  select(temperature_c, vibration_mm_s, pressure_kpa)

Y <- sensor_data %>%
  select(overheat_alert, fault_alert)

# ==========================================
# DATASET SPLITTING (70% / 15% / 15%)
# ==========================================
set.seed(42)
total_rows <- nrow(sensor_data)

train_index <- sample(1:total_rows, size = 126)
remaining_index <- setdiff(1:total_rows, train_index)
val_index <- sample(remaining_index, size = 27)
test_index <- setdiff(remaining_index, val_index)

X_train <- X[train_index, ]
Y_train <- Y[train_index, ]
X_val   <- X[val_index, ]
Y_val   <- Y[val_index, ]
X_test  <- X[test_index, ]
Y_test  <- Y[test_index, ]

# ==========================================
# DATA STANDARDIZATION (Training Stats Only)
# ==========================================
train_means <- sapply(X_train, mean)
train_sds   <- sapply(X_train, sd)

X_train_scaled <- as.data.frame(scale(X_train, center = train_means, scale = train_sds))
X_val_scaled   <- as.data.frame(scale(X_val,   center = train_means, scale = train_sds))
X_test_scaled  <- as.data.frame(scale(X_test,  center = train_means, scale = train_sds))

# ==========================================
# SAVE PREPROCESSED DATA
# ==========================================
prepared_data <- list(
  X_train = X_train_scaled,
  Y_train = Y_train,
  X_val = X_val_scaled,
  Y_val = Y_val,
  X_test = X_test_scaled,
  Y_test = Y_test,
  train_means = train_means,
  train_sds = train_sds
)

saveRDS(prepared_data, "preprocessed_data.rds")
cat("Data preprocessing completed successfully! Saved preprocessed_data.rds\n")