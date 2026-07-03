import torch
import torch.nn as nn
import torch.nn.functional as F

import functions
import Relu
import FullyConnected


IMAGEWIDTH = 28 # MNIST images are 28x28 pixels
IMAGESIZE = IMAGEWIDTH * IMAGEWIDTH
HIDDEN_LAYER = 24


class MNIST8Net(nn.Module):
    """
    PyTorch MNIST-8 model scaled down for laptop usage.

    Includes final softmax layer and model moving to specified device.
    """

    def __init__(self, conv1_out=8, conv2_out=16, fc1_out=128):
        super(MNIST8Net, self).__init__()

        # --- Feature Extraction Layers ---
        # Conv 1: Input is 1 channel (grayscale), output is 'conv1_out' channels
        # Kernel 5x5 with padding=2 keeps spatial dimensions at 28x28
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=conv1_out, kernel_size=5, padding=2)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # Downsamples 28x28 -> 14x14

        # Conv 2: Input matches conv1 output, output is 'conv2_out' channels
        # Padding=2 keeps spatial dimensions at 14x14 before pooling
        self.conv2 = nn.Conv2d(in_channels=conv1_out, out_channels=conv2_out, kernel_size=5, padding=2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # Downsamples 14x14 -> 7x7

        # --- Linear / Classification Layers ---
        # After two rounds of max pooling, an MNIST image (28x28) is reduced to 7x7.
        # The flattened size is: output_channels * 7 * 7
        self.flatten_dim = conv2_out * 7 * 7

        self.fc1 = nn.Linear(self.flatten_dim, fc1_out)
        self.fc2 = nn.Linear(fc1_out, 10)  # 10 output classes for digits 0-9

    def forward(self, x):
        # Block 1
        x = F.relu(self.conv1(x))
        x = self.pool1(x)

        # Block 2
        x = F.relu(self.conv2(x))
        x = self.pool2(x)

        # Flatten the feature maps into a 1D vector for the fully connected layers
        # x.size(0) extracts the current batch size dynamically
        x = x.view(x.size(0), -1)

        # Fully Connected Block
        x = F.relu(self.fc1(x))
        x = self.fc2(x)  # Output logits (Raw scores before Softmax)

        return x
    
    def parameter_count(self):
        """
        Compute the total number of parameters in the model
        """
        return sum(p.numel() for p in self.parameters())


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
            "output_size": 10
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
        return [IMAGESIZE, HIDDEN_LAYER, HIDDEN_LAYER, 10]

    def get_layer_activations(self):
        """
        Get the activations of all layers (remember only last layer has softmax applied)
        """
        return self.partial_values
