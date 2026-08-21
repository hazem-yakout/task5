import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

from torch.utils.data import DataLoader, random_split
from torchvision.models import (
    resnet34,
    ResNet34_Weights,
    mobilenet_v2,
    MobileNet_V2_Weights
)

import matplotlib.pyplot as plt


# =========================================================
# Configuration
# =========================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 32
EPOCHS = 5
LR = 1e-4

EPSILON = 8 / 255

IMAGE_SIZE = 224

SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

print("Device:", DEVICE)


# =========================================================
# Dataset
# =========================================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


dataset = torchvision.datasets.Caltech101(
    root="./data",
    target_type="category",
    download=True,
    transform=transform
)

NUM_CLASSES = len(dataset.categories)

print("Number of classes:", NUM_CLASSES)


# =========================================================
# Train / Validation / Test Split
# =========================================================

total_size = len(dataset)

train_size = int(0.7 * total_size)
val_size = int(0.15 * total_size)
test_size = total_size - train_size - val_size

train_dataset, val_dataset, test_dataset = random_split(
    dataset,
    [train_size, val_size, test_size],
    generator=torch.Generator().manual_seed(SEED)
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)


# =========================================================
# ResNet-34
# =========================================================

def create_resnet():

    model = resnet34(
        weights=ResNet34_Weights.DEFAULT
    )

    # Freeze everything
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze last convolutional block
    for param in model.layer4.parameters():
        param.requires_grad = True

    # Replace classifier
    model.fc = nn.Linear(
        model.fc.in_features,
        NUM_CLASSES
    )

    return model.to(DEVICE)


# =========================================================
# MobileNetV2
# =========================================================

def create_mobilenet():

    model = mobilenet_v2(
        weights=MobileNet_V2_Weights.DEFAULT
    )

    # Freeze everything
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze last convolutional block
    for param in model.features[-1].parameters():
        param.requires_grad = True

    # Replace classifier
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        NUM_CLASSES
    )

    return model.to(DEVICE)


# =========================================================
# Training
# =========================================================

def train_model(model, epochs=EPOCHS):

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=LR
    )

    for epoch in range(epochs):

        model.train()

        total_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

            predictions = outputs.argmax(1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

        train_acc = 100 * correct / total

        val_acc = evaluate(
            model,
            val_loader
        )

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"| Loss: {total_loss / len(train_loader):.4f} "
            f"| Train Acc: {train_acc:.2f}% "
            f"| Val Acc: {val_acc:.2f}%"
        )


# =========================================================
# Evaluation
# =========================================================

def evaluate(model, loader):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            predictions = outputs.argmax(1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    return 100 * correct / total


# =========================================================
# FGSM Attack
# =========================================================

def fgsm_attack(
    model,
    images,
    labels,
    epsilon
):

    images = images.clone().detach()
    images.requires_grad = True

    outputs = model(images)

    loss = nn.CrossEntropyLoss()(
        outputs,
        labels
    )

    model.zero_grad()

    loss.backward()

    gradient = images.grad.data

    adversarial_images = (
        images +
        epsilon * gradient.sign()
    )

    return adversarial_images.detach()


# =========================================================
# Adversarial Evaluation
# =========================================================

def evaluate_adversarial(
    model,
    loader,
    epsilon
):

    model.eval()

    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        images.requires_grad = True

        outputs = model(images)

        loss = nn.CrossEntropyLoss()(
            outputs,
            labels
        )

        model.zero_grad()

        loss.backward()

        gradient = images.grad.data

        adversarial_images = (
            images +
            epsilon * gradient.sign()
        )

        outputs = model(
            adversarial_images.detach()
        )

        predictions = outputs.argmax(1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    return 100 * correct / total


# =========================================================
# Vanilla Saliency Map
# =========================================================

def saliency_map(
    model,
    image,
    label=None
):

    model.eval()

    image = image.clone().detach()
    image.requires_grad = True

    output = model(image)

    if label is None:
        label = output.argmax(1)

    score = output[
        torch.arange(output.size(0)),
        label
    ].sum()

    model.zero_grad()

    score.backward()

    gradients = image.grad.abs()

    saliency = gradients.max(
        dim=1
    )[0]

    saliency -= saliency.min()

    saliency /= (
        saliency.max() + 1e-8
    )

    return saliency.detach()


# =========================================================
# Grad-CAM
# =========================================================

class GradCAM:

    def __init__(
        self,
        model,
        target_layer
    ):

        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        target_layer.register_forward_hook(
            self.save_activation
        )

        target_layer.register_full_backward_hook(
            self.save_gradient
        )

    def save_activation(
        self,
        module,
        input,
        output
    ):

        self.activations = output

    def save_gradient(
        self,
        module,
        grad_input,
        grad_output
    ):

        self.gradients = grad_output[0]

    def generate(
        self,
        image,
        class_idx=None
    ):

        self.model.eval()

        output = self.model(image)

        if class_idx is None:
            class_idx = output.argmax(
                dim=1
            )

        score = output[
            torch.arange(output.size(0)),
            class_idx
        ].sum()

        self.model.zero_grad()

        score.backward()

        gradients = self.gradients
        activations = self.activations

        weights = gradients.mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = (
            weights * activations
        ).sum(dim=1)

        cam = torch.relu(cam)

        cam = torch.nn.functional.interpolate(
            cam.unsqueeze(1),
            size=image.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze(1)

        cam -= cam.flatten(
            1
        ).min(1)[0].view(-1, 1, 1)

        cam /= (
            cam.flatten(1).max(1)[0]
            .view(-1, 1, 1)
            + 1e-8
        )

        return cam.detach()


# =========================================================
# Visualization
# =========================================================

def show_forensic_analysis(
    model,
    image,
    label,
    target_layer
):

    model.eval()

    image = image.unsqueeze(0).to(DEVICE)
    label = torch.tensor(
        [label],
        device=DEVICE
    )

    # -----------------------------------------
    # Clean prediction
    # -----------------------------------------

    with torch.no_grad():

        clean_output = model(image)

        clean_prediction = (
            clean_output.argmax(1).item()
        )

    # -----------------------------------------
    # Attack
    # -----------------------------------------

    adversarial = fgsm_attack(
        model,
        image,
        label,
        EPSILON
    )

    with torch.no_grad():

        adv_output = model(adversarial)

        adv_prediction = (
            adv_output.argmax(1).item()
        )

    # -----------------------------------------
    # Saliency
    # -----------------------------------------

    clean_saliency = saliency_map(
        model,
        image
    )

    adv_saliency = saliency_map(
        model,
        adversarial
    )

    # -----------------------------------------
    # Grad-CAM
    # -----------------------------------------

    cam = GradCAM(
        model,
        target_layer
    )

    clean_cam = cam.generate(
        image
    )

    adv_cam = cam.generate(
        adversarial
    )

    # -----------------------------------------
    # Display
    # -----------------------------------------

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(15, 8)
    )

    axes[0, 0].imshow(
        image[0].detach().cpu()
        .permute(1, 2, 0)
    )

    axes[0, 0].set_title(
        f"Clean\nPrediction: {clean_prediction}"
    )

    axes[0, 1].imshow(
        clean_saliency[0].cpu(),
        cmap="hot"
    )

    axes[0, 1].set_title(
        "Clean Saliency"
    )

    axes[0, 2].imshow(
        clean_cam[0].cpu(),
        cmap="jet"
    )

    axes[0, 2].set_title(
        "Clean Grad-CAM"
    )

    # Adversarial

    axes[1, 0].imshow(
        adversarial[0].detach().cpu()
        .permute(1, 2, 0)
    )

    axes[1, 0].set_title(
        f"Adversarial\nPrediction: {adv_prediction}"
    )

    axes[1, 1].imshow(
        adv_saliency[0].cpu(),
        cmap="hot"
    )

    axes[1, 1].set_title(
        "Adversarial Saliency"
    )

    axes[1, 2].imshow(
        adv_cam[0].cpu(),
        cmap="jet"
    )

    axes[1, 2].set_title(
        "Adversarial Grad-CAM"
    )

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()
    plt.show()


# =========================================================
# Main
# =========================================================

def main():

    print("\nCreating ResNet-34...")

    model = create_resnet()

    print("\nTraining ResNet-34...")

    train_model(model)

    torch.save(
        model.state_dict(),
        "resnet34_caltech101.pth"
    )

    # -----------------------------------------
    # Clean accuracy
    # -----------------------------------------

    clean_accuracy = evaluate(
        model,
        test_loader
    )

    print(
        f"\nClean Accuracy: "
        f"{clean_accuracy:.2f}%"
    )

    # -----------------------------------------
    # FGSM accuracy
    # -----------------------------------------

    adversarial_accuracy = (
        evaluate_adversarial(
            model,
            test_loader,
            EPSILON
        )
    )

    print(
        f"FGSM Accuracy: "
        f"{adversarial_accuracy:.2f}%"
    )

    # -----------------------------------------
    # Grad-CAM target layer
    # -----------------------------------------

    target_layer = model.layer4[-1].conv2

    # -----------------------------------------
    # Forensic example
    # -----------------------------------------

    image, label = test_dataset[0]

    show_forensic_analysis(
        model,
        image,
        label,
        target_layer
    )


if __name__ == "__main__":
    main()