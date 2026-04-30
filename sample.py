# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Sample new images from a pre-trained SiT.
"""
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from torchvision.utils import save_image
from diffusers.models import AutoencoderKL
import argparse
import sys
from time import time
from PIL import Image
import numpy as np
import os

from SiT_models import SiT_models
from models import Simple_models

def find_model(model_name, sample=False):
    """
    Finds a pre-trained SiT model, downloading it if necessary. Alternatively, loads a model from a local path.
    """
    assert os.path.isfile(model_name), f'Could not find checkpoint at {model_name}'
    checkpoint = torch.load(model_name, map_location=lambda storage, loc: storage, weights_only=False)        
    if "ema" in checkpoint and sample:  # supports checkpoints from train.py
        checkpoint = checkpoint["model"]
    return checkpoint

def main(args):    
    print("Setting up...")
    torch.manual_seed(args.seed)
    torch.set_grad_enabled(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.teacher_ckpt is None:
        assert args.model == "SiT-XL/2", "Only SiT-XL/2 models are available for auto-download."
        assert args.image_size in [256, 512]
        assert args.num_classes == 1000
        assert args.image_size == 256, "512x512 models are not yet available for auto-download." # remove this line when 512x512 models are available
        learn_sigma = args.image_size == 256
    else:
        learn_sigma = True

    # Load model:
    latent_size = args.image_size // 8
    teacher = SiT_models[args.teacher](
        input_size=latent_size,
        num_classes=args.teacher_num_classes,
        learn_sigma=learn_sigma,
    ).to(device)
    print(f"Teacher: {args.teacher}")
    # Auto-download a pre-trained model or load a custom SiT checkpoint from train.py:
    ckpt_path = args.teacher_ckpt
    state_dict = find_model(ckpt_path,sample=True)
    teacher.load_state_dict(state_dict)
    print("Loaded Teacher Model")
    teacher.eval()  # important!
    
    models = []
    for model, path in zip(args.models, args.models_ckpt):
    	new_model = Simple_models[model](
    		input_size=latent_size,
        	num_classes=args.num_classes,
        	prev_velocity = args.prev_velocity,
    	).to(device)

    	model_ckpt = find_model(path, sample=True)
    	new_model.load_state_dict(model_ckpt)
    	models.append(new_model)
    	print(f"Loaded {model}")

    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device)    
    class_labels = torch.randint(args.num_classes, (args.num_samples,))
    # class_labels = torch.arange(0, args.num_classes)
    if args.class_idx:
        class_labels = torch.ones_like(class_labels) * args.class_idx
    x = torch.randn(len(class_labels), 4, latent_size, latent_size, device=device)

    n = len(class_labels)    
    y = class_labels.to(device)
    # Setup classifier-free guidance:
    z = torch.cat([x, x], 0)
    y_null = torch.tensor([args.teacher_num_classes] * n, device=device)
    y2 = torch.cat([y, y_null], 0)
    t = torch.zeros_like(y2)

    # Sample images:
    start_time = time()
    velocities = teacher.forward_with_cfg(z, t, y2, args.cfg_scale)
    velocity, _ = velocities.chunk(2, dim=0)
    
    dt = 1.0/(len(models)+1)
    x += dt * velocity
    for each in models:
    	velocity = each(x, y, velocity)
    	x += dt * velocity
    print(f"Sampling took {time() - start_time:.2f} seconds.")   
    with torch.no_grad():
        samples = vae.decode(x / 0.18215).sample       
    
    name = args.name.replace(".png", f"_seed{args.seed}.png")
    save_image(samples, name, nrow=4, normalize=True, value_range=(-1, 1))
    print(f"Saved final image to {args.name}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
       
    parser.add_argument("--teacher", type=str, choices=list(SiT_models.keys()), default="SiT-XL/2")
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="mse")
    parser.add_argument("--image-size", type=int, choices=[256, 512], default=256)
    parser.add_argument("--teacher-num-classes", type=int, default=1000)
    parser.add_argument("--teacher-ckpt", type=str, default="/home/venky/dkarthik/baselines/SiT/pretrained_models/SiT-XL-2-256x256.pt")
    parser.add_argument("--cfg-scale", type=float, default=4.0)
     
    parser.add_argument("--models", type=str, help="string of model types")
    parser.add_argument("--models-ckpt", type=str, help="all models' ckpt files")
    parser.add_argument("--num-classes", type=str, help="number of classes", default=10)
    parser.add_argument("--prev-velocity", action="store_true", help="whether the model takes in the previous velocity as input")

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", type=str, default="sample.png")
    parser.add_argument("--num-samples", type=int, default=12, help="Number of samples to generate")
    parser.add_argument("--class-idx", type=int, default=None, help="class index for generation. leave for random classes")
    
    args = parser.parse_known_args()[0]
    
    sampling_root = "visuals"    
    args.name = os.path.join(sampling_root, args.name)
    os.makedirs(sampling_root, exist_ok=True)
    args.models = args.models.split(",")
    args.models_ckpt = args.models_ckpt.split(",")
    for each in args.models_ckpt:
        assert os.path.isfile(each), f"Could not find checkpoint at {each}"

    print("args parsed")
    main(args)

# python sample.py --models "Simple-XXS/2,Simple-XXS/2,Simple-XXS/2,Simple-XXS/2,Simple-XXS/2,Simple-XXS/2,Simple-XXS/2,Simple-XXS/2,Simple-XXS/2," --models-ckpt "./results/002-Simple-XXS-2-step1/checkpoints/624_0002500.pt,./results/005-Simple-XXS-2-step2/checkpoints/999_0005000.pt,./results/006-Simple-XXS-2-step3/checkpoints/624_0002500.pt,./results/007-Simple-XXS-2-step4/checkpoints/624_0002500.pt,./results/009-Simple-XXS-2-step5/checkpoints/624_0002500.pt,./results/011-Simple-XXS-2-step6/checkpoints/624_0002500.pt,./results/012-Simple-XXS-2-step7/checkpoints/624_0002500.pt,./results/008-Simple-XXS-2-step8/checkpoints/624_0002500.pt,./results/010-Simple-XXS-2-step8/checkpoints/624_0002500.pt" --prev-velocity