from model import TorchModel, NumpyModel, CATEGORIES
from mnist_load import torch_data_loaders, numpy_data_loaders
from functions import mean_cross_entropy, compute_accuracy

import os
import sys
import numpy as np
import pickle

import torch

# TODO: implement learning rate decay

EPOCHS = 200
BATCH_SIZE = 400
LEARNING_RATE = 0.005
MOMENTUM = 0.8


def torch_train():
    """
    Train the PyTorch model on the MNIST dataset
    """

    # Initialize model, loss function, optimizer, and data loaders
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = TorchModel(device=DEVICE)
    if os.path.exists('weights.pth'):
        weights = torch.load('weights.pth', weights_only=True)
        model.load_state_dict(weights)

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM)

    train_loader, validation_loader = torch_data_loaders(batch_size=BATCH_SIZE)


    # Training loop
    for epoch in range(EPOCHS):
        model.train(True)
        avg_loss = 0
        for batch_idx, (data, labels) in enumerate(train_loader):
            optimizer.zero_grad()
            output = model(data)
            loss = loss_fn(output, labels)
            loss.backward()
            optimizer.step()
            avg_loss += loss.item()
        
        avg_loss /= len(train_loader)
        print(f"Epoch {epoch+1} completed. Average Loss: {avg_loss}")
        
        # Validation step
        if (epoch + 1) % 20 == 0:
            model.eval()
            validation_loss = 0
            correct = 0
            with torch.no_grad():
                for data, labels in validation_loader:
                    output = model(data)
                    validation_loss += loss_fn(output, labels).item()
                    pred = output.argmax(dim=1, keepdim=True)
                    correct += pred.eq(labels.view_as(pred)).sum().item()
                
            validation_loss /= len(validation_loader)
            accuracy = 100. * correct / (len(validation_loader))
            print(f"Validation Loss: {validation_loss}, Accuracy: {accuracy}%")


    # Save model weights
    torch.save(model.state_dict(), 'weights.pth')


def numpy_train():
    """
    Train the handwritten NumPy model on the MNIST dataset
    """
    X_train_int, y_train = numpy_data_loaders(True)
    X_test_int, y_test = numpy_data_loaders(False)

    (n, input_count) = X_train_int.shape

    # convert integers between 0 and 255 to floats from 0 to 1
    X_train = X_train_int / 255.0
    X_test = X_test_int / 255.00

    # Batch
    batch_count = n // BATCH_SIZE

    # Create the layers and put them in a dictionary
    model = NumpyModel()

    # Figure out how many parameters we are tuning
    parameter_count = model.parameter_count()
    print(f"Tuning {parameter_count:,d} parameters:")

    # Analysis
    mean_loss_log = np.zeros(EPOCHS)

    # Training loop
    for epoch in range(EPOCHS):
        
        batch_loss_log = np.zeros(batch_count)
        start_sample = 0

        for batch_index in range(batch_count):

            next_start_sample = start_sample + BATCH_SIZE
            batch_X = X_train[start_sample:next_start_sample]

            # Labels as one-hot-per-row
            batch_y = np.eye(CATEGORIES)[y_train[start_sample:next_start_sample]]

            # Forward pass
            y_hat = model.forward(batch_X)

            # loss
            # print(f"y_hat: {y_hat}\n batch_y: {batch_y}")
            batch_loss = mean_cross_entropy(y_hat, batch_y)
            batch_loss_log[batch_index] = batch_loss

            # Do backpropogation to compute gradients
            dL_dd = (y_hat - batch_y) / BATCH_SIZE
            grad_fc3_w = model.layers["fc3"].weights_gradient(dL_dd)
            grad_fc3_b = model.layers["fc3"].biases_gradient(dL_dd)
            dL_dc = model.layers["fc3"].backward(dL_dd)
            dL_dc = model.layers["act2"].backward(dL_dc)
            grad_fc2_w = model.layers["fc2"].weights_gradient(dL_dc)
            grad_fc2_b = model.layers["fc2"].biases_gradient(dL_dc)
            dL_db = model.layers["fc2"].backward(dL_dc)
            dL_da = model.layers["act1"].backward(dL_db)
            grad_fc1_w = model.layers["fc1"].weights_gradient(dL_da)
            grad_fc1_b = model.layers["fc1"].biases_gradient(dL_da)

            # Update the weights
            fc1_w = model.fc1.weights
            model.fc1.weights = fc1_w - LEARNING_RATE * grad_fc1_w
            fc1_b = model.fc1.biases
            model.fc1.biases = fc1_b - LEARNING_RATE * grad_fc1_b
            fc2_w = model.fc2.weights
            model.fc2.weights = fc2_w - LEARNING_RATE * grad_fc2_w
            fc2_b = model.fc2.biases
            model.fc2.biases = fc2_b - LEARNING_RATE * grad_fc2_b
            fc3_w = model.fc3.weights
            model.fc3.weights = fc3_w - LEARNING_RATE * grad_fc3_w
            fc3_b = model.fc3.biases
            model.fc3.biases = fc3_b - LEARNING_RATE * grad_fc3_b

            # Next batch
            start_sample = next_start_sample
            if y_hat[0,0] == 'nan':
                exit(1)
        
        # Record
        mean_loss = batch_loss_log.mean()
        print(f"Epoch {epoch + 1} loss: {mean_loss:.6f}")
        mean_loss_log[epoch] = mean_loss

        # Every 20 epochs check the accuracy
        if (epoch + 1) % 20 == 0:

            # Check the accuracy on training data
            proba = model.forward(X_train)
            assert proba.shape == (X_train.shape[0], CATEGORIES)
            accuracy = compute_accuracy(proba, y_train)
            print(f"*** Epoch {epoch + 1}: \n\tTrain Accuracy {100.0 * accuracy:.1f}%")

            # Check the accuracy on testin data
            proba = model.forward(X_test)
            assert proba.shape == (X_test.shape[0], CATEGORIES)
            accuracy = compute_accuracy(proba, y_test)
            print(f"\t Test Accuracy {100.0 * accuracy:.1f}%")


    # Save model's weights and biases
    with open("weights.pkl", "wb") as f:
        pickle.dump(model.parameters_dict(), f)

    # Save loss log
    with open("losslog.pkl", "wb") as f:
        pickle.dump(mean_loss_log, f)


def main():
    """
    Handle training of the specified model:
    - 'torch' or 't' for PyTorch model
    - 'both' or 'b' for both models
    - If no argument is given, defaults to NumPy model
    """
    # TODO: allow for retraining from saved weights
    if len(sys.argv) < 2 or sys.argv[1] not in ['torch', 't']:
        print("Training NumPy model...")
        numpy_train()
        print("NumPy model training completed.\n")
    elif sys.argv[1] in ['torch', 't', 'both', 'b']:
        print("Training PyTorch model...")
        torch_train()
        print("PyTorch model training completed.\n")
    else:
        print("Unknown model type specified.")
        print("Usage: train.py <torch|t> (for PyTorch model) <both|b> (for both models) no argument (for NumPy model)")


if __name__ == "__main__":
    main()
