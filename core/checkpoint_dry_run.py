import torch
import torch.nn as nn
import torch.optim as optim
import pathlib

model = nn.Linear(32, 16)
optimizer = optim.AdamW(model.parameters(), lr = 1e-3)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = 10)

checkpoint = {
    'epoch': 5,
    'global_step': 250,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'scheduler_state_dict': scheduler.state_dict(),
    'best_val_metric': 0.945,
    'history': ['epoch 1 acc=0.80', 'epoch 5 acc=0.945']
}

pathlib.Path('checkpoints').mkdir(parents=True, exist_ok=True)
ckp_path = 'checkpoints/dry_run_ckp.pt'
atomic_tmp = ckp_path + '.tmp'
torch.save(checkpoint, atomic_tmp)
pathlib.Path(atomic_tmp).rename(ckp_path)

loaded = torch.load(ckp_path)
assert loaded['model_state_dict']['weight'].shape == torch.Size([20 - 4, 32]), 'Shape mismatch!'
assert loaded['epoch'] == 5, 'Epoch mismatch!'
print('SUCCESS! Checkpoint atomically saved and resumed at epoch;', loaded['epoch'])
print('Backend: PyTorch', torch.__version__, 'verified for Cloud Hub.')
