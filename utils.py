import torch
import torchvision
import matplotlib.pyplot as plt
import torch.nn as nn
from torchcam.methods import GradCAM
from torchcam.utils import overlay_mask
from PIL import Image
from torchvision.transforms.functional import to_pil_image


def setup_model(device):
    weights = torchvision.models.DenseNet201_Weights.DEFAULT
    model = torchvision.models.densenet201(weights=weights).to(device)
    model.eval()

    return weights, model


def load_image(path, weights, device):
    img = Image.open(path).convert('RGB')
    preprocess = weights.transforms()   
    preprocessed_img = preprocess(img) 
    tensor_img = preprocessed_img.unsqueeze(0).to(device) 

    plt.imshow(img)
    plt.axis('off')
    plt.tight_layout()

    return img, tensor_img


def layer_vizualization(model, img, tensor_img, weights, layer_number, ax):
    model.eval()
    device = next(model.parameters()).device
    tensor_img = tensor_img.to(device)

    # hämtar alla konvolutionslager från denseblock
    conv_layers = [block for block in model.modules() if isinstance(block, nn.Conv2d)]
    target_layer = conv_layers[layer_number]
   
    cam_layer = GradCAM(model=model, target_layer=target_layer)

    output = model(tensor_img) 
    y_pred = torch.argmax(output, dim = 1)
    output_class = weights.meta["categories"][y_pred.item()]


    cams_layer = cam_layer(class_idx=y_pred.tolist(), scores=output) 
    cam = cams_layer[0]

    result_layer = overlay_mask(img, to_pil_image(cam, mode="F"), alpha=0.5)

    ax.imshow(result_layer)
    ax.axis('off')
    ax.set_title(f"Image layer {layer_number}")
    cam_layer.remove_hooks()

    return output_class


def visualise_multiple_layers(model, images, tensor_images, layer_numbers, weights):
    number_imgs = len(images)
    number_layers = len(layer_numbers)

    fig, axes = plt.subplots(number_imgs, number_layers, figsize=(30,10))

    model.eval()

    for row, (img, tensor_img) in enumerate(zip(images, tensor_images)):
        for col, layer_number in enumerate(layer_numbers):
            ax = axes[row, col]
            output_class = layer_vizualization(model, img, tensor_img, weights, layer_number, ax)

            if col == 0:
                print(f"Bild {row + 1} identifierades som {output_class}")

    plt.subplots_adjust(wspace=0.05, hspace=0.01)
    plt.show()