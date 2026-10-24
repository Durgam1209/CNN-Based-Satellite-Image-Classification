
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None

        self.forward_handle = target_layer.register_forward_hook(
            self._save_activations
        )

    def _save_activations(self, module, inputs, output):
        self.activations = output

        # Make the target output available for gradient computation.
        if not output.requires_grad:
            output.requires_grad_(True)

        output.register_hook(self._save_gradients)

    def _save_gradients(self, gradient):
        self.gradients = gradient

    def generate(self, image_tensor, class_index=None):
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None

        with torch.enable_grad():
            logits = self.model(image_tensor)

            if class_index is None:
                class_index = logits.argmax(dim=1).item()

            logits[:, class_index].sum().backward()

        if self.activations is None:
            raise RuntimeError("Grad-CAM failed to capture activations.")

        if self.gradients is None:
            raise RuntimeError(
                "Grad-CAM failed to capture gradients. "
                "Check the target layer and model configuration."
            )

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=image_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        cam = cam[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam.detach().cpu(), class_index

    def close(self):
        self.forward_handle.remove()
