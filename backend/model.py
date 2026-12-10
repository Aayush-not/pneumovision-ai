
import torch
import torch.nn as nn
import numpy as np
import base64
import io

from pathlib import Path
from torchvision import models, transforms
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_model.pth"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


class PneumoVisionModel:

    def __init__(self):

        self.model = models.resnet18(weights=None)

        self.model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(512, 2)
        )

        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=False
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.to(DEVICE)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        print("PneumoVision AI model loaded!")
        print("Device:", DEVICE)

    def predict(self, image_path):

        image = Image.open(image_path).convert("RGB")

        tensor = self.transform(image)
        tensor = tensor.unsqueeze(0).to(DEVICE)

        with torch.no_grad():

            output = self.model(tensor)

            probabilities = torch.softmax(
                output, dim=1
            )[0]

            predicted_index = probabilities.argmax().item()

        return {
            "prediction": CLASS_NAMES[predicted_index],
            "confidence": round(
                probabilities[predicted_index].item() * 100, 2
            ),
            "probabilities": {
                CLASS_NAMES[i]: round(
                    probabilities[i].item() * 100, 2
                )
                for i in range(2)
            }
        }

    def generate_gradcam(self, image_path):

        image = Image.open(image_path).convert("RGB")
        original = image.resize((224, 224))

        tensor = self.transform(image)
        tensor = tensor.unsqueeze(0).to(DEVICE)

        activations = []
        gradients = []

        target_layer = self.model.layer4[-1]

        def forward_hook(module, inputs, output):
            activations.append(output)
            output.register_hook(
                lambda grad: gradients.append(grad)
            )

        handle = target_layer.register_forward_hook(
            forward_hook
        )

        try:
            self.model.zero_grad(set_to_none=True)

            with torch.enable_grad():

                output = self.model(tensor)

                probabilities = torch.softmax(
                    output, dim=1
                )[0]

                predicted_index = probabilities.argmax().item()

                output[0, predicted_index].backward()

                activation = activations[0].detach()
                gradient = gradients[0].detach()

                weights = gradient.mean(
                    dim=(2, 3), keepdim=True
                )

                cam = (weights * activation).sum(
                    dim=1, keepdim=True
                ).relu()

                cam = torch.nn.functional.interpolate(
                    cam,
                    size=(224, 224),
                    mode="bilinear",
                    align_corners=False
                )

                cam = cam[0, 0].cpu().numpy()

            # Normalize heatmap
            cam = cam - cam.min()
            cam = cam / (cam.max() + 1e-8)

            # Jet-style color map
            red = np.clip(
                1.5 - np.abs(4 * cam - 3), 0, 1
            )
            green = np.clip(
                1.5 - np.abs(4 * cam - 2), 0, 1
            )
            blue = np.clip(
                1.5 - np.abs(4 * cam - 1), 0, 1
            )

            heatmap_array = np.stack(
                [red, green, blue], axis=-1
            )

            heatmap_array = (
                heatmap_array * 255
            ).astype(np.uint8)

            heatmap = Image.fromarray(
                heatmap_array, mode="RGB"
            )

            overlay = Image.blend(
                original,
                heatmap,
                alpha=0.4
            )

            def encode_image(img):
                buffer = io.BytesIO()
                img.save(buffer, format="PNG")

                return base64.b64encode(
                    buffer.getvalue()
                ).decode("utf-8")

            return {
                "prediction": CLASS_NAMES[predicted_index],
                "confidence": round(
                    probabilities[predicted_index].item() * 100, 2
                ),
                "heatmap": encode_image(heatmap),
                "overlay": encode_image(overlay)
            }

        finally:
            handle.remove()
            self.model.zero_grad(set_to_none=True)
