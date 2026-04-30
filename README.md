# DLCV-project
- SiT_models.py : model file for teacher network.
- models2.py : Model file containing velocity as extra tokens.
- models3.py : Model file containing velocity as global conditioning.
- models4.py : Model file containing velocity as extra input channels.
- train.py : Trains stack of individual networks on trajectory dataset.
- train2.py : Trains one time conditioned student network.
- sample.py : Sampling script for stack of individual networks.
- sample2.py : Sampling script for time conditioned student network.
- utils.py: custom DataLoader.
- wandb_utils.py: utils for connection and loggin to wandb.


To run train2.py: 
```
accelerate launch --multi_gpu --num_processes 2 --mixed_precision bf16 train2.py --latent-data-path "data_path" --wandb
```
use python train2.py -h to see the available flags, default values and configure accordingly.

