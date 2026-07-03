import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import functions
import Relu
import Sigmoid
import FullyConnected


IMAGEWIDTH = 28 # MNIST images are 28x28 pixels
IMAGESIZE = IMAGEWIDTH * IMAGEWIDTH
HIDDEN_LAYER = 16
CATEGORIES = 10  # Digits 0-9


class TorchModel(nn.Module):
    """
    PyTorch feedforward neural network for MNIST classification with two hidden layers

    Includes final softmax layer and model moving to specified device
    """
    def __init__(self, device='cpu'):
        super(TorchModel, self).__init__()
        self.fc1 = nn.Linear(IMAGESIZE, HIDDEN_LAYER)
        self.fc2 = nn.Linear(HIDDEN_LAYER, HIDDEN_LAYER)
        self.fc3 = nn.Linear(HIDDEN_LAYER, CATEGORIES)
        self.activation = F.relu

        self.device = device
        self.to(self.device)

        self.partial_values = {}  # to store intermediate values for visualization
    
    def forward(self, x):
        x = x.to(self.device)
        x = self.activation(self.fc1(x))
        self.partial_values['fc_1'] = x.detach().cpu().numpy().copy()
        x = self.activation(self.fc2(x))
        self.partial_values['fc_2'] = x.detach().cpu().numpy().copy()
        x = torch.softmax(self.fc3(x), dim=1)
        self.partial_values['fc_3'] = x.detach().cpu().numpy().copy()
        return x
    
    def parameter_count(self):
        """
        Compute the total number of parameters in the model
        """
        return sum(p.numel() for p in self.parameters())

    def get_layer_activations(self):
        """
        Get the activations of all layers (remember only last layer has softmax applied)
        """
        return self.partial_values


class NumpyModel:
    """
    Feedforward neural network for MNIST classification implemented using NumPy with two hidden layers
    Includes final softmax layer.
    """
    def __init__(self, param_dict=None):
        if param_dict:
            self.layers = {}
            self.load_parameters(param_dict)
        else:
            self.layers = {
                "fc1": FullyConnected.FullyConnected(IMAGESIZE, HIDDEN_LAYER),
                "act1": Relu.Relu(),
                "fc2": FullyConnected.FullyConnected(HIDDEN_LAYER, HIDDEN_LAYER),
                "act2": Relu.Relu(),
                "fc3": FullyConnected.FullyConnected(HIDDEN_LAYER, 10),
            }

        self.partial_values = {}  # to store intermediate values for visualization
    
    def forward(self, x):
        x = self.layers["act1"].forward(self.layers["fc1"].forward(x))
        self.partial_values['fc1'] = x.copy()
        x = self.layers["act2"].forward(self.layers["fc2"].forward(x))
        self.partial_values['fc2'] = x.copy()
        x = functions.softmax(self.layers["fc3"].forward(x))
        self.partial_values['fc3'] = x.copy()
        return x
    
    def parameter_count(self):
        """
        Compute the total number of parameters in the model
        """
        return (self.layers["fc1"].parameter_count() +
                self.layers["fc2"].parameter_count() +
                self.layers["fc3"].parameter_count())
    
    def parameters_dict(self):
        """
        Return a dictionary of all model parameters
        """
        return {
            "fc1_w": self.layers["fc1"].weights,
            "fc1_b": self.layers["fc1"].biases,
            "fc2_w": self.layers["fc2"].weights,
            "fc2_b": self.layers["fc2"].biases,
            "fc3_w": self.layers["fc3"].weights,
            "fc3_b": self.layers["fc3"].biases,
            "input_count": IMAGESIZE,
            "hidden_size": HIDDEN_LAYER,
            "output_size": CATEGORIES
        }

    def load_parameters(self, param_dict):
        """
        Load model parameters from a dictionary
        """
        self.layers["fc1"] = FullyConnected.FullyConnected(
            param_dict["input_count"],
            param_dict["hidden_size"],
            param_dict={"weights": param_dict["fc1_w"], "biases": param_dict["fc1_b"]}
        )
        self.layers["fc2"] = FullyConnected.FullyConnected(
            param_dict["hidden_size"],
            param_dict["hidden_size"],
            param_dict={"weights": param_dict["fc2_w"], "biases": param_dict["fc2_b"]}
        )
        self.layers["fc3"] = FullyConnected.FullyConnected(
            param_dict["hidden_size"],
            param_dict["output_size"],
            param_dict={"weights": param_dict["fc3_w"], "biases": param_dict["fc3_b"]}
        )
        self.layers["act1"] = Relu.Relu()
        self.layers["act2"] = Relu.Relu()

    def layers_sizes(self):
        """
        Return a list of the sizes of each layer in the model
        """
        return [IMAGESIZE, HIDDEN_LAYER, HIDDEN_LAYER, CATEGORIES]

    def get_layer_activations(self):
        """
        Get the activations of all layers (remember only last layer has softmax applied)
        """
        return self.partial_values
