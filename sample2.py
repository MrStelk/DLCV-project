# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Sample new images from a pre-trained Simple model.
"""
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from torchvision.utils import save_image
from diffusers.models import AutoencoderKL
import argparse
from time import time
import os

from SiT_models import SiT_models
from models2 import Simple_models


def find_model(model_name, sample=False):
    assert os.path.isfile(model_name), f'Could not find checkpoint at {model_name}'
    checkpoint = torch.load(model_name, map_location=lambda storage, loc: storage, weights_only=False)
    if "ema" in checkpoint and sample:
        checkpoint = checkpoint["model"]    
    return checkpoint


def main(args):
    print("Setting up...")
    torch.manual_seed(args.seed)
    torch.set_grad_enabled(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    latent_size = args.image_size // 8
    dt = 1.0 / (args.num_sampling_steps - 1)

    # Load teacher
    teacher = SiT_models[args.teacher](
        input_size=latent_size,
        num_classes=args.teacher_num_classes,
        learn_sigma=True,
    ).to(device)
    state_dict = find_model(args.teacher_ckpt, sample=True)
    teacher.load_state_dict(state_dict)
    teacher.eval()
    print(f"Loaded teacher: {args.teacher}")

    # Load student
    model = Simple_models[args.model](
        input_size=latent_size,
        num_classes=args.num_classes,
        prev_velocity=args.prev_velocity,
    ).to(device)
    state_dict = find_model(args.model_ckpt, sample=args.use_ema)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Loaded student: {args.model} ({'EMA' if args.use_ema else 'model'})")

    # Load VAE
    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device)

    # Class labels
    if args.class_idx is not None:
        class_labels = torch.full((args.num_samples,), args.class_idx, dtype=torch.long)
    else:
        class_labels = torch.randint(args.num_classes, (args.num_samples,))
    
    n = len(class_labels)
    y = class_labels.to(device)
    
    # Starting noise
    x0 = torch.randn(n, 4, latent_size, latent_size, device=device)

    # CFG setup for teacher bootstrap
    y_null = torch.full((n,), args.teacher_num_classes, device=device, dtype=torch.long)
    y_cfg = torch.cat([y, y_null])
    x0_cfg = torch.cat([x0, x0])
    t_zero = torch.zeros(n * 2, device=device, dtype=torch.float32)

    # Bootstrap: teacher call at t=0
    print("Bootstrapping with teacher at t=0...")
    start_time = time()
    
    velocity = teacher.forward_with_cfg(x0_cfg, t_zero, y_cfg, args.cfg_scale)
    prev_velocity, _ = velocity.chunk(2, dim=0)   # (n, 4, 32, 32)

    # Sampling loop — student takes over from t=dt
    print(f"Sampling {args.num_sampling_steps} steps...")
    x = x0.clone()
    
    for t in torch.linspace(dt, 1 - dt, args.num_sampling_steps - 2, device=device):
        t_batch = t.repeat(n)
        x = x + dt * prev_velocity                          # Euler step with prev velocity
        prev_velocity = model(x, t_batch, y, prev_velocity) # predict next velocity

    print(f"Sampling took {time() - start_time:.2f} seconds.")

    # Decode
    samples = vae.decode(x / 0.18215).sample

    # Save
    os.makedirs(os.path.dirname(args.name) if os.path.dirname(args.name) else ".", exist_ok=True)
    name = args.name.replace(".png", f"_seed{args.seed}.png")
    save_image(samples, name, nrow=4, normalize=True, value_range=(-1, 1))
    print(f"Saved to {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Teacher args
    parser.add_argument("--teacher", type=str, choices=list(SiT_models.keys()), default="SiT-XL/2")
    parser.add_argument("--teacher-ckpt", type=str, default="/home/venky/dkarthik/baselines/SiT/pretrained_models/SiT-XL-2-256x256.pt")
    parser.add_argument("--teacher-num-classes", type=int, default=1000)
    parser.add_argument("--cfg-scale", type=float, default=4.0)

    # Student args
    parser.add_argument("--model", type=str, choices=list(Simple_models.keys()), default="Simple-S/2")
    parser.add_argument("--model-ckpt", type=str, required=True)
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--prev-velocity", action="store_true")
    parser.add_argument("--use-ema", action="store_true", default=True,
                        help="Load EMA weights (default: True)")

    # VAE / image
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="mse")
    parser.add_argument("--image-size", type=int, choices=[256, 512], default=256)

    # Sampling
    parser.add_argument("--num-sampling-steps", type=int, default=250)
    parser.add_argument("--num-samples", type=int, default=12)
    parser.add_argument("--class-idx", type=int, default=None,
                        help="Fix all samples to this class. Leave unset for random classes.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", type=str, default="sample.png")

    args = parser.parse_args()
    sampling_root = "visuals"    
    args.name = os.path.join(sampling_root, args.name)
    main(args)

# Example usage:
# python sample2.py --model-ckpt "results_new/005-Simple-S-2/checkpoints/560_0017952.pt" --prev-velocity 