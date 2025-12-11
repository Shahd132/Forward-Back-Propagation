import numpy as np
import requests
import gzip

def download_mnist(URL):
    response=requests.get(URL)
    return gzip.decompress(response.content)

URL="https://storage.googleapis.com/cvdf-datasets/mnist/"
minst_files={
    "train_imgs":"train-images-idx3-ubyte.gz",
    "train_labels":"train-labels-idx1-ubyte.gz",
    "test_imgs":"t10k-images-idx3-ubyte.gz",
    "test_labels":"t10k-labels-idx1-ubyte.gz"
}
train_imgs=np.frombuffer(download_mnist(URL+minst_files["train_imgs"]),dtype=np.uint8,offset=16).reshape(-1,28,28)
train_labels=np.frombuffer(download_mnist(URL+minst_files["train_labels"]),dtype=np.uint8,offset=8)
test_imgs=np.frombuffer(download_mnist(URL+minst_files["test_imgs"]),dtype=np.uint8,offset=16).reshape(-1,28,28)
test_labels=np.frombuffer(download_mnist(URL+minst_files["test_labels"]),dtype=np.uint8,offset=8)

train_imgs=train_imgs/255.0
test_imgs=test_imgs/255.0

train_imgs=train_imgs.reshape(train_imgs.shape[0],-1)
test_imgs=test_imgs.reshape(test_imgs.shape[0],-1)

def one_hot(labels,classes=10):
    one_hot_matrix=np.zeros((labels.size,classes))
    one_hot_matrix[np.arange(labels.size),labels]=1
    return one_hot_matrix
train_labels_oh=one_hot(train_labels)
test_labels_oh=one_hot(test_labels)

hidden_layers=int(input("Enter number of hidden layers: "))
neurons=[int(input(f'Enter neurons in layer {i+1}: ')) for i in range(hidden_layers)]
activation_choice=input("Choose activation function (sigmoid / relu): ").lower()

def sigmoid(x):
    return 1/(1+np.exp(-x))

def relu(x):
    return np.maximum(0,x)

def softmax(x):
    exps = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exps / np.sum(exps, axis=1, keepdims=True)

def initialize_parameters(layer_sizes):
    parameters = {}
    for i in range(1, len(layer_sizes)):
        parameters[f"W{i}"]=np.random.randn(layer_sizes[i],layer_sizes[i-1])*0.01
        parameters[f"b{i}"]=np.zeros((layer_sizes[i],1))
    return parameters

def forward_propagation(X, parameters, activation_choice):
    cache={}
    A=X.T  
    cache["A0"]=A
    L = len(parameters)//2 
    for i in range(1, L):
        W=parameters[f"W{i}"]
        b=parameters[f"b{i}"]
        Net=np.dot(W,A)+b
        if activation_choice == "sigmoid":
            A=sigmoid(Net)
        else:
            A=relu(Net)
        cache[f"Z{i}"]=Net
        cache[f"A{i}"]=A

    W=parameters[f"W{L}"]
    b=parameters[f"b{L}"]
    NetO=np.dot(W,A)+b
    Output=softmax(NetO)

    cache[f"Z{L}"]=NetO
    cache[f"A{L}"]=Output

    return Output, cache
