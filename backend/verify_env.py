import platform
import sys

print("Python:", sys.version)
print("Platform:", platform.platform())

try:
    import torch
    import torchvision
    print("PyTorch:", torch.__version__)
    print("Torchvision:", torchvision.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("Training device: CPU (expect slow training)")
except Exception as exc:
    print("PyTorch/Torchvision import failed:", repr(exc))
    raise

try:
    import sklearn, pandas, PIL
    print("scikit-learn:", sklearn.__version__)
    print("pandas:", pandas.__version__)
    print("Pillow:", PIL.__version__)
except Exception as exc:
    print("Dependency check failed:", repr(exc))
    raise

print("\nEnvironment check completed.")
