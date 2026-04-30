# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
A minimal training script for SiT using Hugging Face Accelerate.
"""
import torch
# the first flag below was False when we tested this script but True makes A100 training a lot faster:
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from torch.utils.data import DataLoader
from utils import DatasetFolder
from torchvision import transforms
import numpy as np
from collections import OrderedDict
from copy import deepcopy
from glob import glob
from time import time
import argparse
import logging
import os

# Accelerate imports
from accelerate import Accelerator
from accelerate.utils import set_seed

from models4 import Simple_models
from SiT_models import SiT_models
from diffusers import AutoencoderKL
import wandb_utils


#################################################################################
#                             Training Helper Functions                         #
#################################################################################

def find_model(model_name, sample=False):
    """
    Finds a pre-trained SiT model, downloading it if necessary. Alternatively, loads a model from a local path.
    """
    assert os.path.isfile(model_name), f'Could not find checkpoint at {model_name}'
    checkpoint = torch.load(model_name, map_location=lambda storage, loc: storage, weights_only=False)        
    if "ema" in checkpoint and sample:  # supports checkpoints from train.py
        checkpoint = checkpoint["ema"]
    return checkpoint

@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    Step the EMA model towards the current model.
    """
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())

    for name, param in model_params.items():
        # TODO: Consider applying only to params that require_grad to avoid small numerical changes of pos_embed
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def requires_grad(model, flag=True):
    """
    Set requires_grad flag for all parameters in a model.
    """
    for p in model.parameters():
        p.requires_grad = flag


def create_logger(logging_dir):
    """
    Create a logger that writes to a log file and stdout.
    """
    # Accelerate handles process filtering, but we explicitly check main process for file logging
    logging.basicConfig(
        level=logging.INFO,
        format='[\033[34m%(asctime)s\033[0m] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
    )
    logger = logging.getLogger(__name__)
    return logger


def center_crop_arr(pil_image, image_size):
    """
    Center cropping implementation from ADM.
    """
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX
        )

    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
    )

    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size])

#################################################################################
#                                  Training Loop                                #
#################################################################################

def main(args, loaded_state_dict=None):
    """
    Trains a new SiT model using Accelerate.
    """
    # Setup Accelerate:
    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
        log_with="wandb" if args.wandb else None
    )
    device = accelerator.device

    # Setup seeds
    seed = args.global_seed + accelerator.process_index
    set_seed(seed)

    # Calculate local batch size based on number of processes
    if args.global_batch_size % accelerator.num_processes != 0:
        raise ValueError(f"Batch size {args.global_batch_size} must be divisible by number of processes {accelerator.num_processes}.")
    local_batch_size = int(args.global_batch_size // accelerator.num_processes)
    
    print(f"Starting process: {accelerator.process_index}, seed={seed}, world_size={accelerator.num_processes}. Local BS={local_batch_size}")

    # Setup an experiment folder:
    if accelerator.is_main_process:
        if args.ckpt is not None:            
            ckpt_path_abs = os.path.abspath(args.ckpt)
            checkpoint_dir = os.path.dirname(ckpt_path_abs) # .../checkpoints
            experiment_dir = os.path.dirname(checkpoint_dir) # .../00X-Experiment-Name
            
            experiment_name = os.path.basename(experiment_dir)
            logger = create_logger(experiment_dir)
            logger.info(f"Resuming experiment in existing directory: {experiment_dir}")
            wandb_init_kwargs = {
                "wandb": {
                    "entity": os.environ.get("ENTITY", ""),
                    "name": experiment_name,
                    "id": experiment_name,     # Force the run ID to match the folder name
                    "resume": "allow"          # Append to run if exists, else create new
                }
            }

        else:
            os.makedirs(args.results_dir, exist_ok=True)  
            experiment_index = len(glob(f"{args.results_dir}/*"))
            model_string_name = args.model.replace("/", "-") 
            experiment_name = f"{experiment_index:03d}-{model_string_name}"
            experiment_dir = f"{args.results_dir}/{experiment_name}" 
            checkpoint_dir = f"{experiment_dir}/checkpoints" 
            os.makedirs(checkpoint_dir, exist_ok=True)
            
            logger = create_logger(experiment_dir)
            logger.info(f"Created new experiment directory: {experiment_dir}")
            
            wandb_init_kwargs = {
                "wandb": {
                    "entity": os.environ.get("ENTITY", ""),
                    "name": experiment_name
                }
            }

        if args.wandb:
            project = os.environ.get("PROJECT", "SiT")
            accelerator.init_trackers(
                project_name=project, 
                config=vars(args),
                init_kwargs=wandb_init_kwargs
            )
            
    else:
        logger = logging.getLogger(__name__)
        logger.addHandler(logging.NullHandler())
        if args.ckpt is not None:
             ckpt_path_abs = os.path.abspath(args.ckpt)
             checkpoint_dir = os.path.dirname(ckpt_path_abs)
             experiment_dir = os.path.dirname(checkpoint_dir)
        else:
             checkpoint_dir = None
             experiment_dir = None

    # Create model:
    assert args.image_size % 8 == 0, "Image size must be divisible by 8 (for the VAE encoder)."
    latent_size = args.image_size // 8
    model = Simple_models[args.model](
        input_size=latent_size,
        num_classes=args.num_classes,
        prev_velocity = args.prev_velocity
    )
    
    teacher = SiT_models[args.teacher](
        input_size=latent_size,
        num_classes=args.teacher_num_classes,
        learn_sigma=True,
    ).to(device)
    print(f"Teacher: {args.teacher}")
    ckpt_path = args.teacher_ckpt
    state_dict = find_model(ckpt_path,sample=True)
    teacher.load_state_dict(state_dict)
    print("Loaded Teacher Model")
    teacher.eval()

    # EMA Model
    ema = deepcopy(model).to(device)  
    
    if args.ckpt is not None:
        if loaded_state_dict is not None:
            state_dict = loaded_state_dict
        else:
            state_dict = find_model(args.ckpt)
        ckpt_path = args.ckpt
        model.load_state_dict(state_dict["model"])
        ema.load_state_dict(state_dict["ema"]) 
        if accelerator.is_main_process:
            logger.info(f"Loaded {args.ckpt}")
    requires_grad(ema, False)                

    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device)
    requires_grad(vae, False)
    vae.eval()

    if accelerator.is_main_process:
        logger.info(f"Simple Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Setup optimizer:
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0)

    # Load optimizer state if resuming
    if args.ckpt is not None and "opt" in state_dict:
        opt.load_state_dict(state_dict["opt"])
        
    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
    ])
    
    full_dataset = DatasetFolder(
        root=args.latent_data_path, 
        loader=lambda x: torch.from_numpy(np.load(x)), 
        num_classes = args.num_classes,
        extensions=('.npy',),
        transform=transform
    )
    
    # DataLoader - Accelerate handles the sampler automatically
    loader = DataLoader(
        full_dataset,
        batch_size=local_batch_size, # Use calculated local batch size
        shuffle=True, 
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )

    if accelerator.is_main_process:
        print(f"Using {len(full_dataset.classes)} classes found in: {args.latent_data_path}")

    # Prepare models, optimizer, and dataloader with Accelerate
    model, opt, loader = accelerator.prepare(model, opt, loader)

    # Initialize EMA weights with synced model weights
    update_ema(ema, accelerator.unwrap_model(model), decay=0) 
    model.train() 
    ema.eval()

    # Variables for monitoring/logging:
    train_steps = 0
    log_steps = 0
    running_loss = 0
    start_epochs=0
    criterion = torch.nn.MSELoss()
    dt = 1/(args.num_sampling_steps-1)

    if args.ckpt is not None:
        try:
            ckpt_name = os.path.basename(args.ckpt)
            stats = ckpt_name.split('.')[0].split('_')
            train_steps = int(stats[1])
            start_epochs = int(stats[0])
            print(f"Resuming training from step: {train_steps}")
        except ValueError:
            print("Warning: Could not parse step count from checkpoint filename. Starting at step 0.")

    start_time = time()
    if accelerator.is_main_process:
        logger.info(f"Training for {args.epochs} epochs...")
        
    all_ys = torch.arange(0, args.num_classes, device=device)
    ys = torch.tensor_split(all_ys, accelerator.num_processes)[accelerator.process_index]
    n = ys.size(0)
    zs = torch.randn(n, 4, latent_size, latent_size, device=device)
    zs = torch.cat([zs, zs], 0)
    y_null = torch.tensor([args.num_classes] * n, device=device)
    ys_cfg = torch.cat([ys, y_null], 0)
    t_zero = torch.zeros(n * 2, device=device, dtype=torch.float32)

    with torch.no_grad():                
        sampling_velocity = teacher.forward_with_cfg(zs, t_zero, ys_cfg, args.cfg_scale) # (2B, 4, 32, 32)
        sampling_prev_velocity, _ = sampling_velocity.chunk(2, dim=0) # (B, 4, 32, 32)  
    sampling_x0, _ = zs.chunk(2, dim=0)
    
    for epoch in range(start_epochs, args.epochs):
        if accelerator.is_main_process:
            logger.info(f"Beginning epoch {epoch}...")
            
        for x, y in loader:
            # x (B, 4, 32, 32)
            # y (B,)

            with torch.no_grad():
                z = torch.randn(x.shape[0], 4, latent_size, latent_size, device=device) # (B, 4, 32, 32)
                t = torch.randint(1, args.num_sampling_steps-1, (x.shape[0], ), device=device)/(args.num_sampling_steps-1) # (B,)
                
                null_labels = torch.full((x.shape[0],), args.teacher_num_classes, device=device, dtype=torch.long)
                y_cfg = torch.cat([y, null_labels])
                t_cfg = torch.cat([t, t])
                
                xt = torch.lerp(z, x, t.view(-1,1,1,1))
                xt_input = torch.cat([xt, xt])

                velocity = teacher.forward_with_cfg(xt_input, t_cfg, y_cfg, args.cfg_scale) # (2B, 4, 32, 32)
                prev_velocity, _ = velocity.chunk(2, dim=0) # (B, 4, 32, 32)

                xt1 = xt + dt*prev_velocity
                xt1_cfg = torch.cat([xt1, xt1])
                t_cfg.add_(dt)
                velocity = teacher.forward_with_cfg(xt1_cfg, t_cfg, y_cfg, args.cfg_scale) # (2B, 4, 32, 32)
                velocity, _ = velocity.chunk(2, dim=0) # (B, 4, 32, 32)
            prediction = model(xt1, t+dt, y, prev_velocity)
            loss = criterion(prediction, velocity)            
            
            # Optimization step
            accelerator.backward(loss)
            opt.step()
            opt.zero_grad()
            
            update_ema(ema, accelerator.unwrap_model(model))

            # Logging
            running_loss += loss.item()
            log_steps += 1
            train_steps += 1
            
            if train_steps % args.log_every == 0:
                torch.cuda.synchronize()
                end_time = time()
                steps_per_sec = log_steps / (end_time - start_time)
                
                # Gather loss across processes for logging
                avg_loss = torch.tensor(running_loss / log_steps, device=device)
                avg_loss = accelerator.reduce(avg_loss, reduction="mean") # Average across GPUs
                
                if accelerator.is_main_process:
                    logger.info(f"(step={train_steps:07d}) Train Loss: {avg_loss.item():.4f}, Train Steps/Sec: {steps_per_sec:.2f}")
                    if args.wandb:
                        accelerator.log(
                            {"train loss": avg_loss.item(), "train steps/sec": steps_per_sec},
                            step=train_steps
                        )
                
                running_loss = 0
                log_steps = 0
                start_time = time()

        # Save Checkpoint
        if epoch % args.ckpt_every == 0 and epoch > 0:
            if accelerator.is_main_process:
                checkpoint = {
                    "model": accelerator.unwrap_model(model).state_dict(),
                    "ema": ema.state_dict(),
                    "opt": opt.state_dict(),
                    "args": args
                }
                checkpoint_path = f"{checkpoint_dir}/{epoch}_{train_steps:07d}.pt"
                torch.save(checkpoint, checkpoint_path)
                logger.info(f"Saved checkpoint to {checkpoint_path}")
            
            accelerator.wait_for_everyone()
            
            # Sampling
        if epoch % args.sample_every == 0 and epoch > 0:
            if accelerator.is_main_process:
                logger.info("Generating EMA samples...")            
            with torch.no_grad():
                x0 = sampling_x0.clone()
                prev_velocity=sampling_prev_velocity.clone()
                for t in torch.linspace(dt,1-dt,args.num_sampling_steps-2,device=device):
                    t_batch = t.repeat(n)
                    x0 += dt*prev_velocity
                    velocity = model(x0, t_batch, ys, prev_velocity)
                    prev_velocity = velocity
            samples = vae.decode(x0/0.18215).sample
                
            # Gather samples from all GPUs
            # (B, 3, H, W) -> (World_Size * B, 3, H, W)
            all_samples = accelerator.gather(samples)

            if accelerator.is_main_process:
                 if args.wandb:
                    wandb_utils.log_image(all_samples, train_steps)
                 logger.info("Generating EMA samples done.")
            
            accelerator.wait_for_everyone()

    model.eval()
    if accelerator.is_main_process:
        logger.info("Done!")
    
    accelerator.end_training()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, choices=list(Simple_models.keys()), default="Simple-S/2")
    parser.add_argument("--num-sampling-steps", type=int, default=250)
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--ckpt", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--prev-velocity", action="store_true")
    
    parser.add_argument("--teacher", type=str, choices=list(SiT_models.keys()), default="SiT-XL/2")
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="mse")
    parser.add_argument("--image-size", type=int, choices=[256, 512], default=256)
    parser.add_argument("--teacher-num-classes", type=int, default=1000)
    parser.add_argument("--teacher-ckpt", type=str, default="/home/venky/dkarthik/baselines/SiT/pretrained_models/SiT-XL-2-256x256.pt")
    parser.add_argument("--cfg-scale", type=float, default=4.0)

    parser.add_argument("--latent-data-path", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=601)
    parser.add_argument("--global-batch-size", type=int, default=400)

    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--ckpt-every", type=int, default=40)
    parser.add_argument("--sample-every", type=int, default=5)    
    
    parser.add_argument("--num-workers", type=int, default=3)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--grad_accumulation", type=int, default=4, help="gradient accumulation steps")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--mixed-precision", type=str, default="no", choices=["no", "fp16", "bf16"], help="Whether to use mixed precision. Choose 'no', 'fp16' or 'bf16'")
    parser.add_argument("--results-dir", type=str, default="results_new")
    args = parser.parse_args()
    loaded_state_dict = None

    if args.ckpt:
        print(f"Loading config from checkpoint: {args.ckpt}")
        loaded_state_dict = find_model(args.ckpt)
        ckpt_args = loaded_state_dict["args"]     
        fixed_args = ["wandb", "model", 
        "image_size", "num_classes", "num_sampling_steps"]
        for k, v in vars(ckpt_args).items():
            if not hasattr(args, k):
                continue
            if k in fixed_args:
                print(f"  Using fixed arg {k} = {v}")
                setattr(args, k, v)
                continue
            if getattr(args, k) == getattr(ckpt_args, k):                 
                print(f"  Resuming arg: {k} = {v}")
            else:
                print(f"  Overriding arg: {k} = {getattr(args, k)} (Command Line)")

    main(args, loaded_state_dict)