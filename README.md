# PyTorch-Linear-Regression-NN
## 🎯 AIM  
To design, implement, and evaluate a neural network regression model for predicting continuous values from a synthetic dataset.

---

## 📚 THEORY  
Regression is a fundamental machine learning task used to predict **continuous output values** based on input features.

Traditional approaches like linear regression assume simple relationships and may fail with complex data patterns. Neural networks overcome this by learning patterns directly from data using layers of neurons and optimization techniques.

In this experiment, a **feedforward neural network with a single linear layer** is implemented to approximate a linear function. The model learns optimal parameters (**weight and bias**) using **gradient descent** and minimizes prediction error through a loss function.

> 💡 **One-line takeaway:**  
> Neural network regression = learning the best-fit relationship from data using optimization instead of formulas.

---


## ⚙️ DESIGN STEPS  

### 🔹 STEP 1: Generate Dataset  
Create input values from 1 to 50 and introduce random noise to simulate real-world variations.

### 🔹 STEP 2: Initialize the Neural Network Model  
Define a linear model using `torch.nn.Linear()` with randomly initialized weights and bias.

### 🔹 STEP 3: Define Loss Function and Optimizer  
- Loss Function: Mean Squared Error (MSE)  
- Optimizer: Stochastic Gradient Descent (SGD)  
- Learning Rate: 0.0001  

### 🔹 STEP 4: Train the Model  
Train the model over multiple epochs:
- Forward pass  
- Loss computation  
- Backpropagation  
- Parameter updates  

### 🔹 STEP 5: Plot the Loss Curve  
Track loss values across epochs to visualize convergence.

### 🔹 STEP 6: Visualize the Best-Fit Line  
Compare predicted outputs with actual dataset values.

### 🔹 STEP 7: Make Predictions  
Use the trained model to predict outputs for new input values.


## PROGRAM
```python
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
X=torch.linspace(1,50,50).reshape(-1,1)
torch.manual_seed(71)
e=torch.randint(-8,9,(50,1),dtype=torch.float)
Y=2*X+1+e
plt.scatter(X,Y,color='red')
plt.xlabel('X')
plt.ylabel('Y')
class Model(nn.Module):
  def __init__(self,in_features,out_features):
    super().__init__()
    self.linear=nn.Linear(in_features,out_features)

  def forward(self,x):
    return self.linear(x)
torch.manual_seed(47)
model=Model(1,1)
model.linear.bias.item()
x=torch.tensor([2.0])
print(model.forward(x))
x1=np.linspace(0,50,50)
x1
w1=0.1059
b1=0.963
y1=w1*x1+b1
y1
plt.plot(x1,y1,'r')
plt.scatter(X,Y)
criterion=nn.MSELoss()
optimizer=torch.optim.SGD(model.parameters(),lr=0.0001)
epochs=50
losses=[]
for epoch in range(1,epochs+1):
  optimizer.zero_grad()
  y_pred=model(X)
  loss=criterion(y_pred,Y)
  losses.append(loss.item())
  loss.backward()
  optimizer.step()
  print(f"epoch: {epoch:2} loss: {loss.item():10.08f}  weight: {model.linear.weight.item():10.08f}  bias: {model.linear.bias.item():10.08f}")
plt.plot(range(epochs),losses,color="Blue")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss Curve")
plt.show()
final_weight=model.linear.weight.item()
final_bias=model.linear.bias.item()
print(f"\nFinal Weight : {final_weight:.8f} ,Final Bias: {final_bias}")
x1=torch.tensor([X.min().item(),X.max().item()])
y1=x1*final_weight+final_bias
plt.scatter(X,Y,label='Original Data')
plt.plot(x1,y1,'r',label='Best-Fit Line')
plt.xlabel('X')
plt.ylabel('Y')
plt.title('Best-Fit Line')
plt.legend()
plt.show()
x_new=torch.tensor([[120.0]])
y_new_pred=model(x_new).item()
print(f"Prediction for x = 120 : {y_new_pred:.8f}")
```
## OUTPUT 

<img width="735" height="530" alt="image" src="https://github.com/user-attachments/assets/40070976-533d-44dd-8476-90f1603454a5" />


<img width="740" height="521" alt="image" src="https://github.com/user-attachments/assets/ac488509-1e45-418d-8a63-94f0fbb9314b" />

<img width="638" height="700" alt="image" src="https://github.com/user-attachments/assets/b9f76293-e3f1-4b91-9b35-22eac2e1e76d" />


<img width="744" height="575" alt="image" src="https://github.com/user-attachments/assets/ce82e914-89ea-464d-8c50-f046747f2ed6" />

<img width="776" height="565" alt="image" src="https://github.com/user-attachments/assets/44208f3e-1de2-4d6c-b6da-4b9d901976d3" />

## OBSERVATIONS
The loss decreases steadily, indicating effective learning.
The model converges to optimal weight and bias values.
The predicted line closely follows the data trend despite noise.
## RESULT

A neural network regression model was successfully developed using PyTorch. The model effectively learned the underlying relationship in the dataset and produced accurate predictions for unseen inputs.

## FUTURE ENHANCEMENTS
Use advanced optimizers like Adam
Extend to multi-layer neural networks
Apply on real-world datasets
Introduce train-test split for evaluation


