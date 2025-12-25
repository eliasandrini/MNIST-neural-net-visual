from model import IMAGEWIDTH
from numba import njit
import numpy as np


EFFECT_RADIUS = 2
WHITE = 255

@njit
def distance_squared(x1, y1, x2, y2):
    """
    Calculate squared distance between two points (x1, y1) and (x2, y2)
    """
    return (x1 - x2) ** 2 + (y1 - y2) ** 2

def color_from_val(value):
    """
    Convert a grayscale value (0-255) to a hex color string
    """
    hex_value = f"{int(value):02x}"
    return f"#{hex_value}{hex_value}{hex_value}"


class ImageGrid:
    """
    Class to handle the display of the input image on the left side of the canvas
    """
    def __init__(self, canvas, x, y, pixel_size=50):
        """
        Initialize the image grid on the given canvas at position (x, y)
        """
        self.canvas = canvas
        self.x = x
        self.y = y
        self.pixel_size = pixel_size
        self.rectangles = []
        self.effect_radius = self.pixel_size * EFFECT_RADIUS
        self.effect_radius_sqrd = self.effect_radius ** 2

        for i in range(IMAGEWIDTH):
            row = []
            for j in range(IMAGEWIDTH):
                rect = canvas.create_rectangle(
                    x + j * pixel_size,
                    y + i * pixel_size,
                    x + (j + 1) * pixel_size,
                    y + (i + 1) * pixel_size,
                    outline="black",
                    fill=color_from_val(WHITE)
                )
                row.append((rect, WHITE)) # store rectangle and current value
            self.rectangles.append(row)
        


    def update_image(self, mouse_x, mouse_y):
        """
        Update the image grid based on the current cursor position
        """
        if not self.on_image(mouse_x, mouse_y): return
        
        # Update rectangles based on distance to mouse position
        for i in range(IMAGEWIDTH):
            for j in range(IMAGEWIDTH):
                rect, current_value = self.rectangles[i][j]
                center_x, center_y = self.rectangle_center(i, j)
                dist_sq = distance_squared(mouse_x, mouse_y, center_x, center_y)
                
                if dist_sq < self.effect_radius_sqrd:
                    # Calculate new intensity based on distance
                    intensity = min(current_value, int((dist_sq * WHITE / self.effect_radius_sqrd)))
                    if intensity != current_value:
                        self.canvas.itemconfig(rect, fill=color_from_val(intensity))
                        self.rectangles[i][j] = (rect, intensity)
    
    def rectangle_center(self, i, j):
        """
        Get the center coordinates of the rectangle at grid position (i, j)
        """
        rect_x1 = self.x + j * self.pixel_size
        rect_y1 = self.y + i * self.pixel_size
        rect_x2 = rect_x1 + self.pixel_size
        rect_y2 = rect_y1 + self.pixel_size
        return (rect_x1 + rect_x2) / 2, (rect_y1 + rect_y2) / 2

    def inside(self, i, j):
        """
        Check if the grid position (i, j) is inside the image grid
        """
        return 0 <= i < IMAGEWIDTH and 0 <= j < IMAGEWIDTH

    def on_image(self, mouse_x, mouse_y):
        """
        Check if the mouse position is over the image grid
        """
        return (self.x <= mouse_x < self.x + IMAGEWIDTH * self.pixel_size and
                self.y <= mouse_y < self.y + IMAGEWIDTH * self.pixel_size)

    def reset(self):
        """
        Reset the image grid to all white
        """
        for i in range(IMAGEWIDTH):
            for j in range(IMAGEWIDTH):
                rect, _ = self.rectangles[i][j]
                self.canvas.itemconfig(rect, fill=f"#{WHITE:02x}{WHITE:02x}{WHITE:02x}")
                self.rectangles[i][j] = (rect, WHITE)

    def model_input(self):
        """
        Get the current image grid as a flattened list of pixel values (0-255)
        """
        input_data = np.zeros((IMAGEWIDTH, IMAGEWIDTH), dtype=np.float32)
        for i in range(IMAGEWIDTH):
            for j in range(IMAGEWIDTH):
                _, value = self.rectangles[i][j]
                input_data[i, j] = value / 255.0  # normalize to [0, 1]
        
        # flip color
        input_data = 1 - input_data
        return input_data.flatten().reshape(1, -1)


def round_rectangle(canvas, x1, y1, x2, y2, radius=25, **kwargs):
    """
    Draw a rounded rectangle on the given Tkinter canvas
    """
        
    points = [x1+radius, y1,
              x1+radius, y1,
              x2-radius, y1,
              x2-radius, y1,
              x2, y1,
              x2, y1+radius,
              x2, y1+radius,
              x2, y2-radius,
              x2, y2-radius,
              x2, y2,
              x2-radius, y2,
              x2-radius, y2,
              x1+radius, y2,
              x1+radius, y2,
              x1, y2,
              x1, y2-radius,
              x1, y2-radius,
              x1, y1+radius,
              x1, y1+radius,
              x1, y1]

    return canvas.create_polygon(points, **kwargs, smooth=True)
