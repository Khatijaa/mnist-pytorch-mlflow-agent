# MNIST Classification with PyTorch, MLflow, and LangChain

## Overview

This project demonstrates a complete MLOps workflow using:

- **PyTorch** for training a CNN model on the MNIST dataset
- **MLflow** for experiment tracking and model registry
- **LangChain** for building an AI agent that can use the trained model as a tool
- **OpenAI GPT models** for tool-calling and reasoning

## Workflow

1. Train a CNN model on MNIST.
2. Log metrics and artifacts using MLflow.
3. Register the trained model in the MLflow Model Registry.
4. Load the registered model.
5. Expose the model as a LangChain Tool.
6. Use an AI Agent to classify handwritten digit images.

---

# Project Structure

```text
project/
│
├── train_model.py
├── app.py
├── data/
├── test/
│   └── image.png
├── mlruns/
└── README.md
```

---

# Requirements

Install dependencies:

```bash
pip install torch torchvision
pip install mlflow
pip install langchain langchain-openai
pip install pillow
```

---

# Start MLflow Server

```bash
mlflow server --host 127.0.0.1 --port 5000
```

Open the MLflow UI:

```text
http://127.0.0.1:5000
```

---

# Model Architecture

The CNN model consists of:

```python
Conv2d(1 → 32)
Conv2d(32 → 64)
MaxPool2d
Linear(9216 → 128)
Linear(128 → 10)
```

---

# Training the Model

Run:

```bash
python train.py
```

The training process logs:

- Training Loss
- Accuracy
- Mean Squared Error (MSE)
- Mean Absolute Error (MAE)

Example:

```python
mlflow.log_metric("train_loss", loss.item(), step=batch_idx)
mlflow.log_metric("accuracy", acc.item(), step=batch_idx)
mlflow.log_metric("MSE", mse.item(), step=batch_idx)
mlflow.log_metric("MAE", mae.item(), step=batch_idx)
```

---

# Model Registration

After training, the model is automatically registered in MLflow:

```python
mlflow.pytorch.log_model(
    model,
    "model",
    registered_model_name="MNIST-CNN-Model"
)
```

You can view model versions in the MLflow Model Registry.

---

# Loading the Registered Model

```python
MODEL_URI = "models:/MNIST-CNN-Model/latest"

model = mlflow.pytorch.load_model(MODEL_URI)
model.eval()
```

---

# LangChain Tool

The model is exposed as a LangChain Tool:

```python
@tool
def predict_digit_image(image_path: str) -> str:
```

Example:

```python
predict_digit_image("test/image.png")
```

Output:

```text
The predicted digit is: 7
```

---

# Creating the Agent

```python
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

llm = ChatOpenAI(model="gpt-4o-mini")

agent = create_agent(
    model=llm,
    tools=[predict_digit_image],
    system_prompt="You are a helpful assistant capable of predicting digits from images."
)
```

---

# Running the Agent

Example input:

```python
inputs = {
    "messages": [
        {
            "role": "user",
            "content": "What is the digit in this image? test/image.png"
        }
    ]
}
```

Run:

```bash
python agent.py
```

Example output:

```text
The predicted digit is: 5
```

---

# MLOps Pipeline

```text
PyTorch Training
        │
        ▼
MLflow Tracking
        │
        ▼
Model Registry
        │
        ▼
Load Model
        │
        ▼
LangChain Tool
        │
        ▼
AI Agent
```

---

# Features

- CNN-based handwritten digit classification
- Experiment tracking with MLflow
- Model Registry integration
- Model versioning
- LangChain Tool support
- AI Agent integration
- End-to-end MLOps workflow

---

# Future Improvements

- FastAPI deployment
- Docker containerization
- GitHub Actions CI/CD
- Kubernetes deployment
- Model monitoring
- Automatic retraining pipelines
- MLflow Serving Endpoint

---

# Author

**Khatija Azeem**

- Masters in AI and Machine Learning
- AI Engineer
- MLOps Engineer
- LLM Developer
