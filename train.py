from model import TorchModel, NumpyModel, CATEGORIES
from mnist_load import torch_data_loaders, numpy_data_loaders
from functions import mean_cross_entropy, compute_accuracy

import os
import numpy as np
import pickle
import argparse

import torch


EPOCHS = 60
BATCH_SIZE = 400
LEARNING_RATE = 0.02
DECAY = 0.1
PHASES = 3
MOMENTUM = 0.8


def torch_train(resume_training: bool = False):
    """
    Train the PyTorch model on the MNIST dataset
    """

    # Initialize model, loss function, optimizer, and data loaders
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = TorchModel(device=DEVICE)
    if os.path.exists('weights.pth'):
    if resume_training and os.path.exists('weights.pth'):
        weights = torch.load('weights.pth', weights_only=True)
        model.load_state_dict(weights)

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=(EPOCHS // PHASES), gamma=DECAY)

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

        scheduler.step()  # lr decay

        # Validation step
        if (epoch + 1) % 20 == 0:
            model.eval()
            validation_loss = 0
            correct = 0
            total_samples = 0

            with torch.no_grad():
                for data, labels in validation_loader:
                    data.to(DEVICE)
                    labels.to(DEVICE)

                    output = model(data)
                    validation_loss += loss_fn(output, labels).item()
                    pred = output.argmax(dim=1, keepdim=True)
                    correct += pred.eq(labels.view_as(pred)).sum().item()
                    total_samples += labels.size(0)

            validation_loss /= len(validation_loader)
            accuracy = 100. * correct / total_samples
            print(f"Validation Loss: {validation_loss}, Accuracy: {accuracy}%")


    # Save model weights
    torch.save(model.state_dict(), 'weights.pth')


def numpy_train(resume_training: bool = False):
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
    lr_decay_rate = EPOCHS // PHASES

    # Initialize model
    if resume_training and os.path.exists('weights.pkl'):
        weights = pickle.load(open('weights.pkl', 'rb'))
        model = NumpyModel(param_dict=weights)
    else:
        model = NumpyModel()

    # Figure out how many parameters we are tuning
    parameter_count = model.parameter_count()
    print(f"Tuning {parameter_count:,d} parameters:")

    # Analysis
    mean_loss_log = np.zeros(EPOCHS)

    # Training loop
    for epoch in range(EPOCHS):
        lr = LEARNING_RATE * (DECAY ** ((epoch + 1) // lr_decay_rate))
        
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
            fc1_w = model.layers["fc1"].weights
            model.layers["fc1"].weights = fc1_w - lr * grad_fc1_w
            fc1_b = model.layers["fc1"].biases
            model.layers["fc1"].biases = fc1_b - lr * grad_fc1_b
            fc2_w = model.layers["fc2"].weights
            model.layers["fc2"].weights = fc2_w - lr * grad_fc2_w
            fc2_b = model.layers["fc2"].biases
            model.layers["fc2"].biases = fc2_b - lr * grad_fc2_b
            fc3_w = model.layers["fc3"].weights
            model.layers["fc3"].weights = fc3_w - lr * grad_fc3_w
            fc3_b = model.layers["fc3"].biases
            model.layers["fc3"].biases = fc3_b - lr * grad_fc3_b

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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train MNIST models using NumPy, PyTorch, or all available models."
    )

    # Choose which framework to run
    parser.add_argument(
        '--model', '-m',
        type=str,
        default='numpy',
        choices=['numpy', 'n', 'torch', 't', 'all', 'a'],
        help="Specify which model framework to train (default: numpy)"
    )

    # Quality-of-Life flag to resume training from saved weights
    parser.add_argument(
        '--resume', '-r',
        action='store_true',  # boolean, default = true
        help="Load existing weights from 'weights.pth' (for PyTorch model) or 'weights.pkl' (for Numpy model) "
             "instead of initializing a new model"
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.model in ['numpy', 'n', 'all', 'a']:
        print("Training NumPy model...")
        numpy_train(resume_training=args.resume)
        print("NumPy model training completed.\n")

    if args.model in ['torch', 't', 'all', 'a']:
        print("Training PyTorch model...")
        torch_train(resume_training=args.resume)
        print("PyTorch model training completed.\n")
