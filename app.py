import mlflow.pytorch
import torch
import torchvision.transforms as transforms
from PIL import Image
from langchain.tools import tool
from langchain.agents import create_agent
from langchain.tools import tool
# Load model once at startup for high performance
MODEL_URI = "models:/MNIST-CNN-Model/latest"
try:
    model = mlflow.pytorch.load_model(MODEL_URI)
    model.eval()
except Exception as e:
    print(f"Error loading model from MLflow: {e}")
    model = None

@tool
def predict_digit_image(image_path: str) -> str:
    """
    Predicts the digit written in an image file.
    Input: A string representing the file path to the image.
    Output: A string containing the predicted digit.
    """
    if model is None:
        return "Error: The model is not loaded."

    try:
        # Preprocessing to match the training data format
        transform = transforms.Compose([
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        # Load and process the image
        image = Image.open(image_path).convert('L')
        input_tensor = transform(image).unsqueeze(0)
        
        # Inference
        with torch.no_grad():
            output = model(input_tensor)
            prediction = output.argmax(dim=1).item()
            
        return f"The predicted digit is: {prediction}"
    
    except Exception as e:
        return f"Failed to process image: {str(e)}"
    


# List of tools for your agent
tools = [predict_digit_image]

# Create the agent
graph = create_agent(
    model="anthropic:claude-sonnet-4-5-20250929",
    tools=tools,
    system_prompt="You are a helpful assistant capable of predicting digits from images."
)

# Example usage
inputs = {"messages": [{"role": "user", "content": "What is the digit in this image? /path/to/image.png"}]}
for chunk in graph.stream(inputs, stream_mode="updates"):
    print(chunk)