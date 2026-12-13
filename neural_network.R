# ==========================================
# NEURAL NETWORK LEARNING LAB
# NEURAL NETWORK IMPLEMENTATION (BASE R)
# ==========================================

# Activation functions & derivatives
sigmoid <- function(x) {
  x <- pmax(pmin(x, 35), -35)
  1 / (1 + exp(-x))
}

relu <- function(x) {
  pmax(x, 0)
}

sigmoid_derivative <- function(a) {
  a * (1 - a)
}

relu_derivative <- function(z) {
  ifelse(z > 0, 1, 0)
}

activate <- function(x, activation) {
  if (activation == "ReLU") return(relu(x))
  if (activation == "Sigmoid") return(sigmoid(x))
  stop("Invalid activation function")
}

activation_gradient <- function(z, a, activation) {
  if (activation == "ReLU") return(relu_derivative(z))
  if (activation == "Sigmoid") return(sigmoid_derivative(a))
  stop("Invalid activation function")
}

# ==========================================
# WEIGHT AND BIAS INITIALIZATION (3-5-4-2)
# ==========================================
initialize_network <- function(seed = 42) {
  set.seed(seed)
  
  W1 <- matrix(rnorm(3 * 5, mean = 0, sd = sqrt(1 / 3)), nrow = 3, ncol = 5)
  b1 <- rep(0, 5)
  
  W2 <- matrix(rnorm(5 * 4, mean = 0, sd = sqrt(1 / 5)), nrow = 5, ncol = 4)
  b2 <- rep(0, 4)
  
  W3 <- matrix(rnorm(4 * 2, mean = 0, sd = sqrt(1 / 4)), nrow = 4, ncol = 2)
  b3 <- rep(0, 2)
  
  list(W1 = W1, b1 = b1, W2 = W2, b2 = b2, W3 = W3, b3 = b3)
}

# ==========================================
# FORWARD PROPAGATION
# ==========================================
forward_propagation <- function(X, parameters, activation = "ReLU") {
  Z1 <- sweep(X %*% parameters$W1, 2, parameters$b1, "+")
  A1 <- activate(Z1, activation)
  
  Z2 <- sweep(A1 %*% parameters$W2, 2, parameters$b2, "+")
  A2 <- activate(Z2, activation)
  
  Z3 <- sweep(A2 %*% parameters$W3, 2, parameters$b3, "+")
  Y_hat <- sigmoid(Z3)
  
  list(Z1 = Z1, A1 = A1, Z2 = Z2, A2 = A2, Z3 = Z3, Y_hat = Y_hat)
}

# ==========================================
# BINARY CROSS-ENTROPY LOSS
# ==========================================
binary_cross_entropy <- function(Y, Y_hat) {
  epsilon <- 1e-12
  Y_hat <- pmax(pmin(Y_hat, 1 - epsilon), epsilon)
  -mean(Y * log(Y_hat) + (1 - Y) * log(1 - Y_hat))
}

# ==========================================
# BACKPROPAGATION & GRADIENT DESCENT
# ==========================================
backpropagation <- function(X, Y, parameters, forward, activation) {
  dZ3 <- (forward$Y_hat - Y) / length(Y)
  dW3 <- t(forward$A2) %*% dZ3
  db3 <- colSums(dZ3)
  
  dA2 <- dZ3 %*% t(parameters$W3)
  dZ2 <- dA2 * activation_gradient(forward$Z2, forward$A2, activation)
  dW2 <- t(forward$A1) %*% dZ2
  db2 <- colSums(dZ2)
  
  dA1 <- dZ2 %*% t(parameters$W2)
  dZ1 <- dA1 * activation_gradient(forward$Z1, forward$A1, activation)
  dW1 <- t(X) %*% dZ1
  db1 <- colSums(dZ1)
  
  list(dW1 = dW1, db1 = db1, dW2 = dW2, db2 = db2, dW3 = dW3, db3 = db3)
}

update_parameters <- function(parameters, gradients, learning_rate) {
  parameters$W1 <- parameters$W1 - learning_rate * gradients$dW1
  parameters$b1 <- parameters$b1 - learning_rate * gradients$db1
  parameters$W2 <- parameters$W2 - learning_rate * gradients$dW2
  parameters$b2 <- parameters$b2 - learning_rate * gradients$db2
  parameters$W3 <- parameters$W3 - learning_rate * gradients$dW3
  parameters$b3 <- parameters$b3 - learning_rate * gradients$db3
  parameters
}

# ==========================================
# COMPLETE NEURAL NETWORK TRAINING
# ==========================================
train_network <- function(
    X_train, Y_train, X_val, Y_val,
    learning_rate = 0.01, epochs = 100, activation = "ReLU", seed = 42
) {
  X_train <- as.matrix(X_train)
  Y_train <- as.matrix(Y_train)
  X_val   <- as.matrix(X_val)
  Y_val   <- as.matrix(Y_val)
  
  if (!activation %in% c("ReLU", "Sigmoid")) stop("Activation must be ReLU or Sigmoid")
  if (learning_rate < 0.001 || learning_rate > 0.1) stop("Learning rate must be between 0.001 and 0.1")
  if (epochs < 1) stop("Epochs must be positive")
  if (ncol(X_train) != 3 || ncol(Y_train) != 2) stop("Expected 3 input features and 2 outputs")
  
  parameters <- initialize_network(seed)
  history <- data.frame(Epoch = integer(), Training_Loss = numeric(), Validation_Loss = numeric())
  
  for (epoch in seq_len(epochs)) {
    forward <- forward_propagation(X_train, parameters, activation)
    gradients <- backpropagation(X_train, Y_train, parameters, forward, activation)
    parameters <- update_parameters(parameters, gradients, learning_rate)
    
    train_forward <- forward_propagation(X_train, parameters, activation)
    val_forward   <- forward_propagation(X_val, parameters, activation)
    
    history <- rbind(
      history,
      data.frame(
        Epoch = epoch,
        Training_Loss = binary_cross_entropy(Y_train, train_forward$Y_hat),
        Validation_Loss = binary_cross_entropy(Y_val, val_forward$Y_hat)
      )
    )
  }
  
  list(
    parameters = parameters,
    activation = activation,
    learning_rate = learning_rate,
    epochs = epochs,
    history = history
  )
}

# ==========================================
# MACHINE ALERT PREDICTION
# ==========================================
predict_network <- function(model, new_data) {
  new_data <- as.matrix(new_data)
  result <- forward_propagation(new_data, model$parameters, model$activation)
  probabilities <- result$Y_hat
  predictions <- ifelse(probabilities >= 0.5, 1, 0)
  
  data.frame(
    Overheat_Probability = probabilities[, 1],
    Fault_Probability = probabilities[, 2],
    Overheat_Alert = predictions[, 1],
    Fault_Alert = predictions[, 2]
  )
}