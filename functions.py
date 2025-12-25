import numpy as np


def softmax(input):
    """
    Does a softmax
    """
    c = np.max(input,axis=1,keepdims=True)
    exp = np.exp(input-c)
    return exp / np.sum(exp,axis=1,keepdims=True)


def normalize(input_data):
    """
    Normalize input to [0, 1]
    """
    min_val = np.min(input_data)
    max_val = np.max(input_data)
    return (input_data - min_val) / (max_val - min_val)


def mean_cross_entropy(predictions, one_hot):
    """
    Computes the mean cross-entropy loss given predictions and one-hot encoded true labels

    Both <prediction> and <one_hot> must have shape (batch_size, num_classes)
    """
    assert predictions.shape == one_hot.shape, "Predictions and one-hot labels must have the same shape."

    cross_entropy = -np.sum(one_hot * np.log(predictions))
    return cross_entropy / predictions.shape[0] # return mean of batch


def compute_accuracy(proba, labels):
        """
        Compute the accuracy given predicted probabilities and true labels

        Converts soft predictions to hard predictions (argmax)
        """
        pred = proba.argmax(axis=1)
        return np.mean(pred == labels)
