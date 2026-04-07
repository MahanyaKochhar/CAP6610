import numpy as np


def prepare_data(rng):
    x1 = rng.uniform(low=-1,high=1.8,size=1000)
    x2 = rng.uniform(low=-0.09,high=1.50,size=1000)
    X = np.stack((x1,x2),axis=1)
    cond1 = x2 >= 0
    cond2 = x1 + x2 - 2 <= 0
    cond3 = x1 - x2 + 1 >= 0
    y = np.where(np.logical_and.reduce([cond1, cond2, cond3]), 1, -1)
    y = y.reshape(y.shape[0],-1)
    return X,y

def NN(X , y_true):
    class SimpleNeuralNetwork:
        def __init__(self):
            self.W1 = np.array([[-1,-1],[1,-1],[0,1]])
            self.b1 = np.array([2,1,0])
            self.W2 = np.array([[1,1,1]])
            self.b2 = np.array([-2.5])
        def forward(self,X):
            Z1 = X @ self.W1.T + self.b1
            A1 = np.where(Z1 >= 0 , 1,-1)
            Z2 = A1 @ self.W2.T + self.b2
            A2 = np.where(Z2 >= 0,1, -1)
            return A2

    model = SimpleNeuralNetwork()
    y_pred = model.forward(X)
    
    
    print(f"Accuracy of Optimal Classifier Neural Network :  {np.mean(y_pred == y_true)}")


def activation(Z):
    act = 2 / (1 + np.exp(-Z)) - 1
    return act


def loss(y_true,y_pred):
    N = y_true.shape[0]
    loss = (1 / (2 * N)) * np.sum(np.square(y_true - y_pred))
    return loss

class NeuralNetwork:
    def __init__(self,rng):
        self.rng = rng
        self.params = {}
        self.params["W1"] = rng.uniform(low=0,high=1,size=(3,2))
        self.params["b1"] = np.zeros(3)
        self.params["W2"] = rng.uniform(low=0,high=1,size=(1,3))
        self.params["b2"] = np.zeros(1)
        self.eta = 1
        self.gradients = {}
        self.store = {}

    def forward(self,X):
        self.store[f"A0"] = X
        input = X
        out = None
        for layer in range(1,3,1):
            Z = input @ self.params[f"W{layer}"].T + self.params[f"b{layer}"]
            A = activation(Z)
            self.store[f"Z{layer}"] = Z
            self.store[f"A{layer}"] = A
            out = A
            input = out
        return out
    
    def backward(self,y_true,y_pred):
        
        idx = self.rng.integers(0, y_true.shape[0])
        self.gradients["dE_dA2"] = y_pred[idx] - y_true[idx]
        for layer in range(2,0,-1):
            print(f"Current Layer : {layer} ")

            A_layer = self.store[f"A{layer}"][idx]
            A_prev = self.store[f"A{layer - 1}"][idx]

            dZ = self.gradients[f"dE_dA{layer}"] * (((1 + A_layer) * (1 - A_layer)) / 2)
            self.gradients[f"dE_dZ{layer}"] = dZ

            dW = dZ[:, np.newaxis] @ A_prev[np.newaxis, :]
            self.gradients[f"dE_dW{layer}"] = dW

            db = dZ.copy()
            self.gradients[f"dE_db{layer}"] = db

            dA_prev = self.params[f"W{layer}"].T @ dZ
            self.gradients[f"dE_dA{layer - 1}"] = dA_prev
        
        for layer in range(2,0,-1):
            self.params[f"W{layer}"] = self.params[f"W{layer}"] - self.eta * self.gradients[f"dE_dW{layer}"]
            self.params[f"b{layer}"] = self.params[f"b{layer}"] - self.eta * self.gradients[f"dE_db{layer}"]

    def backward_batch(self,y_true,y_pred):
        N = y_true.shape[0]
        num_layers = sum(1 for key in self.params if key.startswith("W"))

        self.gradients[f"dE_dA{num_layers}"] = (y_pred - y_true) / N
        for layer in range(num_layers,0,-1):

            A_layer = self.store[f"A{layer}"]
            A_prev = self.store[f"A{layer - 1}"]

            dZ = self.gradients[f"dE_dA{layer}"] * (((1 + A_layer) * (1 - A_layer)) / 2)
            self.gradients[f"dE_dZ{layer}"] = dZ

            dW = dZ.T @ A_prev
            self.gradients[f"dE_dW{layer}"] = dW

            db = np.sum(dZ,axis=0)
            self.gradients[f"dE_db{layer}"] = db

            dA_prev = dZ @ self.params[f"W{layer}"]
            self.gradients[f"dE_dA{layer - 1}"] = dA_prev

        for layer in range(num_layers,0,-1):
            self.params[f"W{layer}"] = self.params[f"W{layer}"] - self.eta * self.gradients[f"dE_dW{layer}"]
            self.params[f"b{layer}"] = self.params[f"b{layer}"] - self.eta * self.gradients[f"dE_db{layer}"]
        


if __name__ == "__main__":
    seed = 42
    rng = np.random.default_rng(seed)
    X,y_true = prepare_data(rng)
    cnt = np.sum(y_true == 1)
    
    NN(X,y_true)


    print(f"Shape of X : {X.shape} ")
    print(f"Shape of y : {y_true.shape}")
    
    model = NeuralNetwork(rng)

    for epoch in range(100000):
        out = model.forward(X)
        model.backward_batch(y_true,out)
        if epoch % 1000 == 0:
            loss_val = loss(y_true,out)
            print(f"Loss Value at epoch :  {epoch} {loss_val:.5f}" )

    print(f"Model Parameters : {model.params}")