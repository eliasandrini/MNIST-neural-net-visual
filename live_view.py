import tkinter as tk
import pickle

from model import NumpyModel
from image_utilities import round_rectangle, ImageGrid, color_from_val, BLACK
from NumpyNet.functions import normalize


# CONSTANTS
WIDTH = 1680
HEIGHT = 840
# net drawing
RIGHT_PADDING = 350
LEFT_PADDING = -100
HALF = WIDTH // 2
NODE_SIZE = 30
FILL_PADDING = 5


## LOAD MODEL
with open("weights.pkl", "rb") as f:
    data = pickle.load(f)
    model = NumpyModel(param_dict=data)

## SETUP GUI
root = tk.Tk()

root.title("MNIST Neural Network Live View")
canvas = tk.Canvas(root, width=WIDTH, height=HEIGHT, bg="white")
root.resizable(False, False)


def create_nodes(layer_sizes):
    """
    Create nodes for each neuron in the network (skip input as the image will be displayed separately)
    """
    network = {}
    layer_sizes = layer_sizes[1:] # skip input layer

    x_spacing = (HALF - LEFT_PADDING - RIGHT_PADDING) // (len(layer_sizes) - 1)

    for layer_index, layer_size in enumerate(layer_sizes, 1):
        network[f"fc{layer_index}"] = []

        x = HALF + LEFT_PADDING + (layer_index - 1) * x_spacing

        for neuron_index in range(layer_size):
            y = (neuron_index + 1) * (HEIGHT // (layer_size + 1))

            network[f"fc{layer_index}"].append({
                "position": (x, y),
                "image": round_rectangle(canvas, x, y, x + NODE_SIZE, y + NODE_SIZE,
                                         radius=10, outline="black", fill="white", width=3),
                "fill": color_from_val(BLACK)
            })
    
    return network


def show_prediction(model_output):
    """
    Display the model's prediction on the canvas
    """
    predicted_class = model_output.argmax()
    confidence = model_output[0][predicted_class]
    text = f"Prediction: {predicted_class}\nConfidence: {confidence*100:.0f}%"

    canvas.delete("prediction_text")
    canvas.create_text(
        WIDTH - RIGHT_PADDING // 2, HEIGHT // 2,
        text=text,
        font=("Arial", 24),
        fill="black",
        tags="prediction_text"
    )


def fill_nodes(nodes_dict: dict):
    """
    Fill the nodes with colors based on their activation values
    """
    layer_keys = list(nodes_dict.keys())
    layers_activations = model.get_layer_activations()

    for layer_key in layer_keys:
        # apply normalize to normalize activations for better visualization
        if not all(0 <= val <= 1 for val in layers_activations[layer_key][0]):
            activations = normalize(layers_activations[layer_key])[0]
        else:
            activations = layers_activations[layer_key][0]

        for neuron_index, neuron in enumerate(nodes_dict[layer_key]):
            activation_value = activations[neuron_index]
            gray_value = int(activation_value * 255)
            hex_value = color_from_val(gray_value)

            canvas.itemconfig(neuron["image"], fill=hex_value)


def on_mouse_click(event=None):
    """
    Update the network visualization and prediction when the image grid changes

    If event is None then just update based on current image
    """
    if event:
        mouse_x = event.x
        mouse_y = event.y
        image_grid.update_image(mouse_x, mouse_y)

    input_data = image_grid.model_input()
    output = model.forward(input_data)
    fill_nodes(network_dict)
    show_prediction(output)


def draw_connections(nodes_dict: dict):
    """
    Draw connections between neurons in the network (will not change dynamically)
    """
    layer_keys = list(nodes_dict.keys())

    for layer_index in range(1, len(layer_keys)):
        current_layer_key = layer_keys[layer_index]
        previous_layer_key = layer_keys[layer_index - 1]

        for neuron in nodes_dict[current_layer_key]:
            x, y = neuron["position"]

            for prev_neuron in nodes_dict[previous_layer_key]:
                prev_x, prev_y = prev_neuron["position"]

                canvas.create_line(
                    prev_x + NODE_SIZE, prev_y + NODE_SIZE // 2,
                    x, y + NODE_SIZE // 2,
                    fill="gray",
                    width=2
                )


# FILL WINDOW WITH COMPONENTS
# Create network nodes and connections
network_dict = create_nodes(model.layers_sizes())
draw_connections(network_dict)
image_grid = ImageGrid(canvas, WIDTH // 4 - 300, HEIGHT // 2 - 280, pixel_size=20)

canvas.bind('<Button-1>', on_mouse_click)
canvas.bind('<B1-Motion>', on_mouse_click)
on_mouse_click()  # Initial update

# reset image and reload prediction
reset_button = tk.Button(root, text="Clear", command=lambda:[image_grid.reset(),on_mouse_click()])
reset_button.pack(side=tk.LEFT)

canvas.pack()
root.mainloop()
