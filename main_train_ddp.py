import yaml
import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl

from models.carzero_net import CARZeroLightningModel
from data.openi_dataset import OpenIDataset

def main():
    # Set floating point precision matrix for your L4 Tensor Cores
    torch.set_float32_matmul_precision('medium')

    print("⚙️ Loading Configuration Matrix...")
    with open('configs/carzero_config.yaml', 'r') as file:
        config = yaml.safe_load(file)

    print("🧠 Initializing CARZero Lightning Module...")
    model = CARZeroLightningModel(config)

    print("📦 Booting Open-I Data Processing Units...")
    # Point directly to your newly generated LLM file and Kaggle images
    prod_dataset = OpenIDataset(
        csv_file="data/carzero_cleaned_reports.csv",
        image_dir="data/images/images_normalized/"  # <--- MUST MATCH THIS
    )
    
    # Setup production data feed pipelines
    dataloader = DataLoader(
        prod_dataset, 
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=0,      # Running on main thread forces instant execution
        pin_memory=True
    )

    print("⚡ Booting PyTorch Lightning Cloud Trainer...")
    trainer = pl.Trainer(
        accelerator=config['hardware']['accelerator'],
        devices=config['hardware']['devices'],
        precision=config['hardware']['precision'],
        max_epochs=5,  # Running 5 epochs to verify optimization curves
        log_every_n_steps=5
    )

    print("🚀 Unleashing CARZero Pipeline on Active GPU Hardware...")
    trainer.fit(model, dataloader)
    print("🏆 PRODUCTION TRAINING COMPLETED SUCCESSFULLY!")

if __name__ == "__main__":
    main()