import torch
import numpy as np

class GradientTextureGenerator:
    """
    A custom node for ComfyUI that generates a black and white gradient texture.
    """
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "texture_width": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 8}),
                "texture_height": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 8}),
                "gradient_direction": (["vertical", "horizontal"],),
                "gradient_start_position": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01}),
                "gradient_end_position": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "generate_gradient"
    CATEGORY = "generators" # You can find this node in the "generators" category

    def generate_gradient(self, texture_width, texture_height, gradient_direction, gradient_start_position, gradient_end_position):
        # Ensure start is less than end for correct calculation
        start_pos = min(gradient_start_position, gradient_end_position)
        end_pos = max(gradient_start_position, gradient_end_position)
        
        # Avoid division by zero if start and end are the same
        if start_pos == end_pos:
            end_pos += 1e-5

        if gradient_direction == "vertical":
            # Create a 1D gradient ramp from top to bottom
            ramp = np.linspace(0, 1, texture_height)[:, np.newaxis]
            # Repeat it across the width to create a 2D gradient
            gradient = np.tile(ramp, (1, texture_width))
        else: # horizontal
            # Create a 1D gradient ramp from left to right
            ramp = np.linspace(0, 1, texture_width)[np.newaxis, :]
            # Repeat it down the height to create a 2D gradient
            gradient = np.tile(ramp, (texture_height, 1))

        # Scale and shift the gradient based on start/end positions
        # This formula remaps the range [start_pos, end_pos] to [0, 1]
        scaled_gradient = (gradient - start_pos) / (end_pos - start_pos)

        # Clip the values to ensure everything outside the range is either 0 or 1
        clipped_gradient = np.clip(scaled_gradient, 0, 1)

        # Invert the gradient to go from white (1.0) to black (0.0)
        final_gradient = 1.0 - clipped_gradient
        
        # Convert the 2D grayscale gradient to a 3D RGB image format (H, W, C)
        image_np = np.stack([final_gradient] * 3, axis=-1)

        # Convert the NumPy array to a PyTorch tensor
        image_tensor = torch.from_numpy(image_np).unsqueeze(0).to(torch.float32)
        
        # The final tensor needs to be in Batch, Height, Width, Channel format
        # [1, texture_height, texture_width, 3]
        return (image_tensor,)

# A dictionary that ComfyUI uses to know what nodes are in this file
NODE_CLASS_MAPPINGS = {
    "GradientTextureGenerator": GradientTextureGenerator
}

# A dictionary that ComfyUI uses to display the node's name
NODE_DISPLAY_NAME_MAPPINGS = {
    "GradientTextureGenerator": "Gradient Texture Generator"
}