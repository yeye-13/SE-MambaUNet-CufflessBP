import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import ReduceLROnPlateau

from models import SEMambaUNet
from dataset import create_data_loaders
from losses import get_loss_function
from utils.metrics import calculate_metrics
from utils.post_process import extract_bp_batch, calculate_bp_metrics

def parse_args():
    parser = argparse.ArgumentParser(description='Train SE-MambaUNet for Blood Pressure Estimation')
    
    # Data parameters
    parser.add_argument('--data_dir', type=str, default='data/processed', 
                        help='Directory containing processed data')
    parser.add_argument('--batch_size', type=int, default=32, 
                        help='Batch size for training')
    parser.add_argument('--segment_length', type=int, default=1024, 
                        help='Length of each segment in samples')
    parser.add_argument('--overlap', type=float, default=0.5, 
                        help='Overlap ratio between consecutive segments')
    
    # Model parameters
    parser.add_argument('--in_channels', type=int, default=3, 
                        help='Number of input channels (PPG, VPG, APG)')
    parser.add_argument('--static_dim', type=int, default=153, 
                        help='Dimension of static features')
    parser.add_argument('--base_dim', type=int, default=32, 
                        help='Base number of channels in the model')
    parser.add_argument('--num_layers', type=int, default=4, 
                        help='Number of down/up sampling layers')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=100, 
                        help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-3, 
                        help='Initial learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, 
                        help='Weight decay')
    parser.add_argument('--loss', type=str, default='hybrid', 
                        choices=['mse', 'hybrid', 'multiscale'],
                        help='Loss function to use')
    parser.add_argument('--alpha', type=float, default=1.0, 
                        help='Weight for MSE loss in hybrid loss')
    parser.add_argument('--beta', type=float, default=0.5, 
                        help='Weight for Pearson loss in hybrid loss')
    
    # Checkpoint and logging
    parser.add_argument('--log_dir', type=str, default='logs', 
                        help='Directory for saving logs and checkpoints')
    parser.add_argument('--exp_name', type=str, default='exp1', 
                        help='Experiment name')
    parser.add_argument('--resume', type=str, default=None, 
                        help='Path to checkpoint to resume from')
    
    # Hardware
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to use for training')
    parser.add_argument('--num_workers', type=int, default=4, 
                        help='Number of workers for data loading')
    
    return parser.parse_args()

class Trainer:
    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)
        
        # Create log directory
        self.log_dir = os.path.join(args.log_dir, args.exp_name)
        os.makedirs(self.log_dir, exist_ok=True)
        
        # TensorBoard writer
        self.writer = SummaryWriter(log_dir=self.log_dir)
        
        # Initialize model
        self.model = SEMambaUNet(
            in_channels=args.in_channels,
            static_dim=args.static_dim,
            base_dim=args.base_dim,
            num_layers=args.num_layers
        ).to(self.device)
        
        # Loss function
        self.criterion = get_loss_function(
            args.loss,
            alpha=args.alpha,
            beta=args.beta
        )
        
        # Optimizer and scheduler
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay
        )
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )
        
        # Data loaders
        loaders = create_data_loaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            segment_length=args.segment_length,
            overlap=args.overlap,
            num_workers=args.num_workers
        )
        self.train_loader = loaders['train']
        self.val_loader = loaders['val']
        self.test_loader = loaders['test']
        
        # Training state
        self.start_epoch = 0
        self.best_val_loss = float('inf')
        
        # Load checkpoint if resuming
        if args.resume is not None:
            self._load_checkpoint(args.resume)
    
    def train_epoch(self, epoch):
        self.model.train()
        epoch_loss = 0.0
        
        for batch_idx, batch in enumerate(self.train_loader):
            # Move data to device
            dynamic = batch['dynamic'].to(self.device)  # [B, 3, L]
            static = batch['static'].to(self.device) if 'static' in batch else None
            target = batch['label'].to(self.device)     # [B, 1, L]
            
            # Forward pass
            self.optimizer.zero_grad()
            output = self.model(dynamic, static)        # [B, 1, L]
            
            # Compute loss
            loss_dict = self.criterion(output, target)
            loss = loss_dict['total']
            
            # Backward pass and optimize
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # Update statistics
            epoch_loss += loss.item()
            
            # Log training progress
            if batch_idx % 50 == 0:
                print(f'Train Epoch: {epoch} [{batch_idx * len(dynamic)}/{len(self.train_loader.dataset)} ' 
                      f'({100. * batch_idx / len(self.train_loader):.0f}%)]\tLoss: {loss.item():.6f}')
                
                # Log to TensorBoard
                step = epoch * len(self.train_loader) + batch_idx
                self.writer.add_scalar('train/loss', loss.item(), step)
                for k, v in loss_dict.items():
                    self.writer.add_scalar(f'train/{k}', v.item() if isinstance(v, torch.Tensor) else v, step)
        
        # Calculate average loss for the epoch
        avg_loss = epoch_loss / len(self.train_loader)
        print(f'====> Epoch: {epoch} Average loss: {avg_loss:.6f}')
        
        return avg_loss
    
    def validate(self, epoch, data_loader, mode='val'):
        self.model.eval()
        val_loss = 0.0
        all_outputs = []
        all_targets = []
        
        with torch.no_grad():
            for batch in data_loader:
                # Move data to device
                dynamic = batch['dynamic'].to(self.device)  # [B, 3, L]
                static = batch['static'].to(self.device) if 'static' in batch else None
                target = batch['label'].to(self.device)     # [B, 1, L]
                
                # Forward pass
                output = self.model(dynamic, static)        # [B, 1, L]
                
                # Compute loss
                loss_dict = self.criterion(output, target)
                loss = loss_dict['total']
                
                # Update statistics
                val_loss += loss.item()
                
                # Store outputs and targets for metrics calculation
                all_outputs.append(output.cpu().numpy())
                all_targets.append(target.cpu().numpy())
        
        # Calculate average loss
        avg_loss = val_loss / len(data_loader)
        
        # Calculate BP metrics
        all_outputs = np.concatenate(all_outputs, axis=0)  # [N, 1, L]
        all_targets = np.concatenate(all_targets, axis=0)  # [N, 1, L]
        
        # Calculate waveform metrics
        metrics = calculate_metrics(
            torch.from_numpy(all_outputs),
            torch.from_numpy(all_targets)
        )
        
        # Calculate BP-specific metrics
        bp_metrics = calculate_bp_metrics(
            all_outputs.squeeze(1),  # [N, L]
            all_targets.squeeze(1),  # [N, L]
            fs=125  # Assuming 125Hz sampling rate
        )
        
        # Print and log metrics
        print(f'\n{mode.capitalize()} set: Average loss: {avg_loss:.6f}\n')
        print('Waveform Metrics:')
        for k, v in metrics.items():
            print(f'{k}: {v:.4f}')
            self.writer.add_scalar(f'{mode}/waveform_{k}', v, epoch)
        
        print('\nBP Metrics:')
        for bp_type, bp_vals in bp_metrics.items():
            if isinstance(bp_vals, dict):
                for k, v in bp_vals.items():
                    print(f'{bp_type}_{k}: {v:.4f}')
                    self.writer.add_scalar(f'{mode}/{bp_type}_{k}', v, epoch)
            else:
                print(f'{bp_type}: {bp_vals:.4f}')
                self.writer.add_scalar(f'{mode}/{bp_type}', bp_vals, epoch)
        
        # Log learning rate
        lr = self.optimizer.param_groups[0]['lr']
        self.writer.add_scalar('lr', lr, epoch)
        
        return avg_loss, metrics, bp_metrics
    
    def train(self):
        for epoch in range(self.start_epoch, self.args.epochs):
            # Train for one epoch
            train_loss = self.train_epoch(epoch)
            
            # Validate
            val_loss, val_metrics, val_bp_metrics = self.validate(epoch, self.val_loader, 'val')
            
            # Update learning rate
            self.scheduler.step(val_loss)
            
            # Save checkpoint
            is_best = val_loss < self.best_val_loss
            self.best_val_loss = min(val_loss, self.best_val_loss)
            
            self._save_checkpoint({
                'epoch': epoch + 1,
                'state_dict': self.model.state_dict(),
                'optimizer': self.optimizer.state_dict(),
                'scheduler': self.scheduler.state_dict(),
                'best_val_loss': self.best_val_loss,
                'val_metrics': val_metrics,
                'val_bp_metrics': val_bp_metrics
            }, is_best)
            
            # Test every 5 epochs
            if (epoch + 1) % 5 == 0:
                test_loss, test_metrics, test_bp_metrics = self.validate(epoch, self.test_loader, 'test')
    
    def _save_checkpoint(self, state, is_best):
        checkpoint_path = os.path.join(self.log_dir, 'checkpoint.pth')
        torch.save(state, checkpoint_path)
        
        if is_best:
            best_path = os.path.join(self.log_dir, 'model_best.pth')
            torch.save(state, best_path)
    
    def _load_checkpoint(self, checkpoint_path):
        if os.path.isfile(checkpoint_path):
            print(f"Loading checkpoint '{checkpoint_path}'")
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            
            self.start_epoch = checkpoint['epoch']
            self.best_val_loss = checkpoint['best_val_loss']
            
            # Load model state
            self.model.load_state_dict(checkpoint['state_dict'])
            
            # Load optimizer state
            if 'optimizer' in checkpoint:
                self.optimizer.load_state_dict(checkpoint['optimizer'])
            
            # Load scheduler state
            if 'scheduler' in checkpoint and checkpoint['scheduler'] is not None:
                self.scheduler.load_state_dict(checkpoint['scheduler'])
            
            print(f"Loaded checkpoint '{checkpoint_path}' (epoch {checkpoint['epoch']}, val_loss {checkpoint['best_val_loss']:.6f})")
        else:
            print(f"No checkpoint found at '{checkpoint_path}'")
