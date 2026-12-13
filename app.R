# =====================================================
# NEURAL NETWORK LEARNING LAB
# MODERN INDUSTRIAL MONITORING DASHBOARD
# =====================================================

library(shiny)
library(shinydashboard)
library(dplyr)
library(ggplot2)
library(readr)
library(DT)

source("neural_network.R")
prepared_data <- readRDS("preprocessed_data.rds")

# -------------------- UI -----------------------------
ui <- dashboardPage(
  skin = "blue",
  
  dashboardHeader(title = "NEURAL LAB", titleWidth = 260),
  
  dashboardSidebar(
    width = 260,
    sidebarMenu(
      menuItem("Overview", tabName = "overview", icon = icon("tachometer-alt")),
      menuItem("Model Training", tabName = "training", icon = icon("brain")),
      menuItem("Performance", tabName = "performance", icon = icon("chart-line")),
      menuItem("Live Prediction", tabName = "prediction", icon = icon("microchip")),
      menuItem("Neuron Analysis", tabName = "neurons", icon = icon("project-diagram")),
      menuItem("Experiments", tabName = "experiments", icon = icon("flask"))
    ),
    br(),
    h4("MODEL CONFIGURATION", style = "color:white; padding-left:15px;"),
    numericInput("learning_rate", "Learning Rate", 0.01, min = 0.001, max = 0.1, step = 0.001),
    numericInput("epochs", "Training Epochs", 100, min = 1, max = 2000, step = 50),
    radioButtons("activation", "Activation Function", choices = c("ReLU", "Sigmoid"), selected = "ReLU", inline = TRUE),
    actionButton("train", "TRAIN NETWORK", icon = icon("play"), class = "btn-success")
  ),
  
  dashboardBody(
    tags$head(
      tags$style(HTML("
        body, .content-wrapper { background-color: #eef2f7; }
        .main-header .logo { font-weight: bold; letter-spacing: 2px; }
        .main-sidebar { background-color: #101d32; }
        .sidebar-menu > li > a { color: #dce6f2; font-size: 14px; }
        .sidebar-menu > li.active > a { background-color: #087eae !important; }
        .content-header h1 { color: #14243a; font-weight: bold; }
        .box { border-radius: 12px; border-top: 3px solid #168aad; box-shadow: 0 3px 12px rgba(0,0,0,0.07); }
        .small-box { border-radius: 12px; box-shadow: 0 3px 12px rgba(0,0,0,0.08); }
        .btn { border-radius: 7px; font-weight: bold; }
        .content { padding: 20px; }
      "))
    ),
    
    tabItems(
      # OVERVIEW
      tabItem(
        tabName = "overview",
        fluidRow(
          box(
            width = 12, status = "primary", solidHeader = TRUE,
            title = "INDUSTRIAL MACHINE INTELLIGENCE",
            h2("Neural Network Learning Lab", style = "color:#087eae;font-weight:bold;"),
            p("Intelligent machine monitoring and dual-alert prediction system."),
            p("Architecture: 3 Input Neurons → 5 → 4 → 2 Output Neurons")
          )
        ),
        fluidRow(
          valueBoxOutput("machine_count", width = 3),
          valueBoxOutput("overheat_count", width = 3),
          valueBoxOutput("fault_count", width = 3),
          valueBoxOutput("model_status", width = 3)
        ),
        fluidRow(
          box(title = "Dataset Alert Distribution", status = "primary", width = 6, plotOutput("alert_chart", height = 300)),
          box(title = "Sensor Dataset Overview", status = "info", width = 6, tableOutput("dataset_summary"))
        )
      ),
      
      # TRAINING
      tabItem(
        tabName = "training",
        fluidRow(
          box(
            title = "Neural Network Training", status = "primary", width = 12,
            h3("Training Configuration"),
            textOutput("training_status"),
            verbatimTextOutput("training_summary")
          )
        ),
        fluidRow(
          box(title = "Training and Validation Loss", status = "primary", width = 12, plotOutput("loss_plot", height = 350))
        )
      ),
      
      # PERFORMANCE
      tabItem(
        tabName = "performance",
        fluidRow(
          box(title = "Test Dataset Evaluation", status = "primary", width = 12, DTOutput("metrics_table"))
        )
      ),
      
      # PREDICTION
      tabItem(
        tabName = "prediction",
        fluidRow(
          box(
            title = "Machine Sensor Input", status = "primary", width = 5,
            numericInput("temperature_c", "Temperature (°C)", as.numeric(prepared_data$train_means[1])),
            numericInput("vibration", "Vibration (mm/s)", as.numeric(prepared_data$train_means[2])),
            numericInput("pressure", "Pressure (kPa)", as.numeric(prepared_data$train_means[3])),
            actionButton("predict", "ANALYSE MACHINE", icon = icon("search"), class = "btn-primary")
          ),
          box(
            title = "Prediction Results", status = "success", width = 7,
            uiOutput("prediction_status"),
            DTOutput("manual_prediction")
          )
        )
      ),
      
      # NEURON ANALYSIS
      tabItem(
        tabName = "neurons",
        fluidRow(
          box(
            title = "Network Architecture", status = "primary", width = 12,
            h3("3 → 5 → 4 → 2", style = "text-align:center;color:#087eae;font-weight:bold;"),
            p("Input Layer | Hidden Layer 1 | Hidden Layer 2 | Output Layer", style = "text-align:center;")
          )
        ),
        fluidRow(
          box(title = "Intermediate Neuron Values", status = "info", width = 12, DTOutput("neuron_table"))
        )
      ),
      
      # EXPERIMENTS (WITH CSV DOWNLOAD)
      tabItem(
        tabName = "experiments",
        fluidRow(
          box(
            title = "Controlled Experiment Laboratory", status = "primary", width = 12,
            p("Compare controlled training configurations using the exact same dataset split, seed (42), and gradient descent optimizer."),
            actionButton("run_experiments", "RUN CONTROLLED EXPERIMENTS", icon = icon("flask"), class = "btn-success"),
            downloadButton("download_experiments", "Download Experiments CSV", class = "btn-primary", style = "margin-left: 10px;"),
            br(), br(),
            DTOutput("experiment_table")
          )
        )
      )
    )
  )
)

# -------------------- SERVER --------------------------
server <- function(input, output, session) {
  model <- reactiveVal(NULL)
  prediction_clicked <- reactiveVal(FALSE)
  
  observeEvent(input$train, {
    validate(
      need(input$learning_rate >= 0.001 && input$learning_rate <= 0.1, "Learning rate must be between 0.001 and 0.1."),
      need(input$epochs >= 1, "Epochs must be at least 1.")
    )
    withProgress(message = "Training neural network...", {
      incProgress(0.3)
      fitted <- train_network(
        prepared_data$X_train, prepared_data$Y_train,
        prepared_data$X_val, prepared_data$Y_val,
        learning_rate = input$learning_rate, epochs = input$epochs,
        activation = input$activation, seed = 42
      )
      incProgress(0.7)
      model(fitted)
    })
  }, ignoreInit = FALSE)
  
  output$machine_count <- renderValueBox({
    valueBox(nrow(prepared_data$X_train) + nrow(prepared_data$X_val) + nrow(prepared_data$X_test),
             "Total Machines", icon = icon("industry"), color = "blue")
  })
  
  output$overheat_count <- renderValueBox({
    valueBox(sum(prepared_data$Y_train[,1]) + sum(prepared_data$Y_val[,1]) + sum(prepared_data$Y_test[,1]),
             "Overheat Alerts", icon = icon("temperature-high"), color = "red")
  })
  
  output$fault_count <- renderValueBox({
    valueBox(sum(prepared_data$Y_train[,2]) + sum(prepared_data$Y_val[,2]) + sum(prepared_data$Y_test[,2]),
             "Fault Alerts", icon = icon("exclamation-triangle"), color = "yellow")
  })
  
  output$model_status <- renderValueBox({
    valueBox(if (is.null(model())) "Ready" else "Trained", "Network Status", icon = icon("brain"), color = "green")
  })
  
  output$alert_chart <- renderPlot({
    y <- rbind(as.matrix(prepared_data$Y_train), as.matrix(prepared_data$Y_val), as.matrix(prepared_data$Y_test))
    chart_data <- data.frame(
      Alert = c("No Alerts", "Overheat Only", "Fault Only", "Both Alerts"),
      Count = c(sum(y[,1] == 0 & y[,2] == 0), sum(y[,1] == 1 & y[,2] == 0),
                sum(y[,1] == 0 & y[,2] == 1), sum(y[,1] == 1 & y[,2] == 1))
    )
    ggplot(chart_data, aes(x = Alert, y = Count, fill = Alert)) +
      geom_col(width = 0.65) +
      geom_text(aes(label = Count), vjust = -0.5) +
      scale_fill_brewer(palette = "Set2") +
      theme_minimal(base_size = 13) +
      theme(legend.position = "none", axis.text.x = element_text(angle = 15, hjust = 1)) +
      labs(x = NULL, y = "Number of Machines")
  })
  
  output$dataset_summary <- renderTable({
    data.frame(
      Dataset = c("Training", "Validation", "Testing", "Total"),
      Records = c(nrow(prepared_data$X_train), nrow(prepared_data$X_val), nrow(prepared_data$X_test), 180)
    )
  })
  
  output$training_status <- renderText({
    req(model())
    "STATUS: NETWORK TRAINED (Fresh initialization via seed = 42)"
  })
  
  output$training_summary <- renderPrint({
    req(model())
    h <- tail(model()$history, 1)
    f_val <- forward_propagation(as.matrix(prepared_data$X_val), model()$parameters, model()$activation)
    val_preds <- ifelse(f_val$Y_hat >= 0.5, 1, 0)
    val_acc <- mean(val_preds == as.matrix(prepared_data$Y_val)) * 100
    
    cat("Hidden Activation :", model()$activation, "\n")
    cat("Learning Rate     :", model()$learning_rate, "\n")
    cat("Epochs Completed  :", model()$epochs, "\n")
    cat("Final Train Loss  :", round(h$Training_Loss, 4), "\n")
    cat("Final Val Loss    :", round(h$Validation_Loss, 4), "\n")
    cat("Validation Acc    :", paste0(round(val_acc, 2), "%"), "\n")
  })
  
  output$loss_plot <- renderPlot({
    req(model())
    h <- model()$history
    ggplot(h, aes(x = Epoch)) +
      geom_line(aes(y = Training_Loss, color = "Training Loss"), linewidth = 1.2) +
      geom_line(aes(y = Validation_Loss, color = "Validation Loss"), linewidth = 1.2) +
      scale_color_manual(values = c("Training Loss" = "#087eae", "Validation Loss" = "#f08a24")) +
      labs(title = "Epoch-wise Binary Cross-Entropy Loss", x = "Epoch", y = "Binary Cross-Entropy", color = NULL) +
      theme_minimal(base_size = 14)
  })
  
  output$metrics_table <- renderDT({
    req(model())
    pred <- predict_network(model(), prepared_data$X_test)
    actual <- as.matrix(prepared_data$Y_test)
    predicted <- as.matrix(pred[, c("Overheat_Alert", "Fault_Alert")])
    
    metrics <- lapply(1:2, function(j) {
      a <- actual[,j]; p <- predicted[,j]
      tp <- sum(a == 1 & p == 1); tn <- sum(a == 0 & p == 0)
      fp <- sum(a == 0 & p == 1); fn <- sum(a == 1 & p == 0)
      precision <- ifelse(tp + fp == 0, 0, tp/(tp+fp))
      recall <- ifelse(tp + fn == 0, 0, tp/(tp+fn))
      f1 <- ifelse(precision + recall == 0, 0, 2*precision*recall/(precision+recall))
      data.frame(
        Alert = c("Overheat", "Fault")[j],
        Accuracy = round((tp+tn)/length(a), 4),
        Precision = round(precision, 4),
        Recall = round(recall, 4),
        F1_Score = round(f1, 4)
      )
    })
    datatable(do.call(rbind, metrics), options = list(dom = "t", pageLength = 5), rownames = FALSE)
  })
  
  manual_scaled <- reactive({
    req(model())
    raw <- matrix(c(input$temperature_c, input$vibration, input$pressure), nrow = 1)
    means <- as.numeric(prepared_data$train_means)
    sds <- as.numeric(prepared_data$train_sds)
    sweep(sweep(raw, 2, means, "-"), 2, sds, "/")
  })
  
  manual_forward <- reactive({
    forward_propagation(manual_scaled(), model()$parameters, model()$activation)
  })
  
  observeEvent(input$predict, { prediction_clicked(TRUE) })
  
  output$prediction_status <- renderUI({
    req(model(), prediction_clicked())
    p <- as.numeric(manual_forward()$Y_hat[1,])
    if (any(p >= 0.5)) {
      div(style = "padding:15px;background:#fff0e8;border-radius:10px;margin-bottom:15px;",
          h3("ALERT DETECTED", style = "color:#c0392b;font-weight:bold;"),
          p("The network predicts at least one machine alert."))
    } else {
      div(style = "padding:15px;background:#e8f8ef;border-radius:10px;margin-bottom:15px;",
          h3("MACHINE NORMAL", style = "color:#16834a;font-weight:bold;"),
          p("No alerts predicted by the network."))
    }
  })
  
  output$manual_prediction <- renderDT({
    req(model(), prediction_clicked())
    p <- as.numeric(manual_forward()$Y_hat[1,])
    datatable(
      data.frame(Alert = c("Overheat Alert", "Fault Alert"), Probability = round(p, 4), Prediction = ifelse(p >= 0.5, "YES", "NO")),
      options = list(dom = "t"), rownames = FALSE
    )
  })
  
  output$neuron_table <- renderDT({
    req(model(), prediction_clicked())
    f <- manual_forward()
    datatable(
      data.frame(
        Layer = c(rep("Hidden Layer 1", 5), rep("Hidden Layer 2", 4), rep("Output Layer", 2)),
        Neuron = c(paste0("H1-", 1:5), paste0("H2-", 1:4), "Overheat", "Fault"),
        Z_Value = round(c(as.numeric(f$Z1), as.numeric(f$Z2), as.numeric(f$Z3)), 4),
        Activation_Value = round(c(as.numeric(f$A1), as.numeric(f$A2), as.numeric(f$Y_hat)), 4)
      ),
      options = list(pageLength = 11), rownames = FALSE
    )
  })
  
  experiments <- eventReactive(input$run_experiments, {
    configs <- data.frame(
      Experiment = c(
        "1. LR = 0.001 (ReLU, 100 ep)",
        "2. LR = 0.01 (ReLU, 100 ep)",
        "3. LR = 0.1 (ReLU, 100 ep)",
        "4. Sigmoid (LR 0.01, 100 ep)",
        "5. Epochs = 300 (ReLU, LR 0.01)"
      ),
      Activation = c("ReLU", "ReLU", "ReLU", "Sigmoid", "ReLU"),
      Learning_Rate = c(0.001, 0.01, 0.1, 0.01, 0.01),
      Epochs = c(100, 100, 100, 100, 300)
    )
    
    withProgress(message = "Running 5 controlled experiments...", {
      results <- lapply(1:nrow(configs), function(i) {
        incProgress(1 / nrow(configs))
        fitted <- train_network(
          prepared_data$X_train, prepared_data$Y_train,
          prepared_data$X_val, prepared_data$Y_val,
          learning_rate = configs$Learning_Rate[i], epochs = configs$Epochs[i],
          activation = configs$Activation[i], seed = 42
        )
        last_hist <- tail(fitted$history, 1)
        f_val <- forward_propagation(as.matrix(prepared_data$X_val), fitted$parameters, fitted$activation)
        val_preds <- ifelse(f_val$Y_hat >= 0.5, 1, 0)
        val_acc <- mean(val_preds == as.matrix(prepared_data$Y_val)) * 100
        
        data.frame(
          Experiment = configs$Experiment[i],
          Activation = configs$Activation[i],
          Learning_Rate = configs$Learning_Rate[i],
          Epochs = configs$Epochs[i],
          Training_Loss = round(last_hist$Training_Loss, 4),
          Validation_Loss = round(last_hist$Validation_Loss, 4),
          Validation_Accuracy = paste0(round(val_acc, 2), "%")
        )
      })
      do.call(rbind, results)
    })
  }, ignoreInit = TRUE)
  
  output$experiment_table <- renderDT({
    req(experiments())
    datatable(experiments(), options = list(dom = "t"), rownames = FALSE)
  })
  
  output$download_experiments <- downloadHandler(
    filename = function() {
      paste0("controlled_experiment_results_", Sys.Date(), ".csv")
    },
    content = function(file) {
      req(experiments())
      write.csv(experiments(), file, row.names = FALSE)
    }
  )
}

# ---------------- RUN APPLICATION --------------------
shinyApp(ui = ui, server = server)