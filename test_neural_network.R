# ==========================================
# TEST NEURAL NETWORK
# ==========================================

source("neural_network.R")
prepared_data <- readRDS("preprocessed_data.rds")

model <- train_network(
  X_train = prepared_data$X_train,
  Y_train = prepared_data$Y_train,
  X_val = prepared_data$X_val,
  Y_val = prepared_data$Y_val,
  learning_rate = 0.01,
  epochs = 100,
  activation = "ReLU",
  seed = 42
)

cat("\nTRAINING COMPLETED\n")
print(tail(model$history, 1))

cat("\nNETWORK DIMENSIONS\n")
print(dim(model$parameters$W1))
print(dim(model$parameters$W2))
print(dim(model$parameters$W3))

test_predictions <- predict_network(model, prepared_data$X_test)
print(head(test_predictions, 10))

stopifnot(all(test_predictions$Overheat_Probability >= 0 & test_predictions$Overheat_Probability <= 1))
stopifnot(all(test_predictions$Fault_Probability >= 0 & test_predictions$Fault_Probability <= 1))

cat("\nAll neural network tests passed!\n")