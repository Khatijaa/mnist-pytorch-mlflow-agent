
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import mlflow
import mlflow.pytorch

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Models")

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.flatten(torch.max_pool2d(x, 2), 1)
        x = torch.relu(self.fc1(x))
        return torch.log_softmax(self.fc2(x), dim=1)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
train_loader = DataLoader(datasets.MNIST('./data', train=True, download=True, transform=transform), batch_size=64, shuffle=True)

mlflow.pytorch.autolog()

with mlflow.start_run(run_name="MNIST_Experiment_v1"):
    model = Net().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    model.train()

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)

        loss = nn.functional.nll_loss(output, target)

        loss.backward()
        optimizer.step()

        pred = output.argmax(dim=1)

        acc = (pred == target).float().mean()
        mse = ((pred.float() - target.float()) ** 2).mean()
        mae = torch.abs(pred.float() - target.float()).mean()

        mlflow.log_metric("train_loss", loss.item(), step=batch_idx)
        mlflow.log_metric("accuracy", acc.item(), step=batch_idx)
        mlflow.log_metric("MSE", mse.item(), step=batch_idx)
        mlflow.log_metric("MAE", mae.item(), step=batch_idx)

        if batch_idx == 100:
            break
    mlflow.pytorch.log_model(
            model,
            "model",
            registered_model_name="MNIST-CNN-Model"
        )

    print("Training and logging completed successfully!")