cd ~/qdml && .venv/bin/python tests/test_quantum.py 2>&1 | tail -3
.venv/bin/python -c "import torchvision; torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1); print('weights ok')" 2>&1 | tail -1
