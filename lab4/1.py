import torch

print("CUDA доступна:", torch.cuda.is_available())
print("Версія CUDA:", torch.version.cuda)
print("Кількість GPU:", torch.cuda.device_count())
print("Назва GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "нема")