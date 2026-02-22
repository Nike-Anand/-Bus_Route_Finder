import math
import os
import pickle
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Device:", DEVICE)

with open('training_data.pkl', 'rb') as f:
    td = pickle.load(f)

training_data = td['training_data']
NUM_STOPS  = td['num_stops']
NUM_ROUTES = td['num_routes']
stop2id  = td['stop2id']
id2stop  = td['id2stop']
route2id = td['route2id']
id2route = td['id2route']

print(f"Examples: {len(training_data)}, stops: {NUM_STOPS}, routes: {NUM_ROUTES}")


class BusRouteDataset(Dataset):
    def __init__(self, data, num_routes, num_stops):
        self.data = data
        self.num_routes = num_routes
        self.num_stops = num_stops

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        has_direct = 1.0 if item['has_direct'] else 0.0
        direct_vec = torch.zeros(self.num_routes)
        for r in item['direct_routes']:
            direct_vec[r] = 1.0

        transfer_id = bus1_id = bus2_id = 0
        has_connecting = 0.0

        if item['best_connecting'] is not None:
            has_connecting = 1.0
            transfer_id = item['best_connecting']['transfer']
            bus1_id = item['best_connecting']['bus1']
            bus2_id = item['best_connecting']['bus2']

        return {
            'from_id': torch.tensor(item['from_id'], dtype=torch.long),
            'to_id': torch.tensor(item['to_id'], dtype=torch.long),
            'has_direct': torch.tensor(has_direct, dtype=torch.float),
            'direct_routes': direct_vec,
            'has_connecting': torch.tensor(has_connecting, dtype=torch.float),
            'transfer_id': torch.tensor(transfer_id, dtype=torch.long),
            'bus1_id': torch.tensor(bus1_id, dtype=torch.long),
            'bus2_id': torch.tensor(bus2_id, dtype=torch.long),
        }


class BusRouteSLM(nn.Module):
    def __init__(self, num_stops, num_routes, d_model=128, nhead=4,
                 num_layers=4, dim_ff=256, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.stop_embedding = nn.Embedding(num_stops, d_model)
        self.position_embedding = nn.Embedding(2, d_model)  # pos 0 = FROM, pos 1 = TO

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

        self.shared_fc = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.head_has_direct     = nn.Linear(d_model, 1)
        self.head_direct_routes  = nn.Linear(d_model, num_routes)
        self.head_has_connecting = nn.Linear(d_model, 1)
        self.head_transfer       = nn.Linear(d_model, num_stops)
        self.head_bus1           = nn.Linear(d_model, num_routes)
        self.head_bus2           = nn.Linear(d_model, num_routes)

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, from_ids, to_ids):
        B = from_ids.size(0)
        pos = torch.arange(2, device=from_ids.device).unsqueeze(0).expand(B, -1)
        x = self.stop_embedding(torch.stack([from_ids, to_ids], dim=1)) + self.position_embedding(pos)
        x = self.norm(self.transformer(x * math.sqrt(self.d_model)))
        h = self.shared_fc(torch.cat([x[:, 0, :], x[:, 1, :]], dim=1))
        return (
            self.head_has_direct(h).squeeze(-1),
            self.head_direct_routes(h),
            self.head_has_connecting(h).squeeze(-1),
            self.head_transfer(h),
            self.head_bus1(h),
            self.head_bus2(h),
        )


def train_model():
    d_model = 128
    nhead = 4
    num_layers = 4
    dim_ff = 256
    dropout = 0.1
    batch_size = 512
    lr = 1e-3
    epochs = 30

    split = int(0.9 * len(training_data))
    train_ds = BusRouteDataset(training_data[:split], NUM_ROUTES, NUM_STOPS)
    val_ds   = BusRouteDataset(training_data[split:], NUM_ROUTES, NUM_STOPS)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}")

    model = BusRouteSLM(
        num_stops=NUM_STOPS, num_routes=NUM_ROUTES,
        d_model=d_model, nhead=nhead, num_layers=num_layers,
        dim_ff=dim_ff, dropout=dropout
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    bce = nn.BCEWithLogitsLoss()
    ce  = nn.CrossEntropyLoss()
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = correct = total = 0

        for batch in train_loader:
            from_ids  = batch['from_id'].to(DEVICE)
            to_ids    = batch['to_id'].to(DEVICE)
            hd_target = batch['has_direct'].to(DEVICE)
            dr_target = batch['direct_routes'].to(DEVICE)
            hc_target = batch['has_connecting'].to(DEVICE)
            tf_target = batch['transfer_id'].to(DEVICE)
            b1_target = batch['bus1_id'].to(DEVICE)
            b2_target = batch['bus2_id'].to(DEVICE)

            opt.zero_grad()
            hd_pred, dr_pred, hc_pred, tf_pred, b1_pred, b2_pred = model(from_ids, to_ids)

            loss = (
                bce(hd_pred, hd_target) * 2.0 +
                bce(dr_pred, dr_target) +
                bce(hc_pred, hc_target)
            )

            conn_mask = hc_target > 0.5
            if conn_mask.any():
                loss = loss + ce(tf_pred[conn_mask], tf_target[conn_mask])
                loss = loss + ce(b1_pred[conn_mask], b1_target[conn_mask])
                loss = loss + ce(b2_pred[conn_mask], b2_target[conn_mask])

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            total_loss += loss.item() * from_ids.size(0)
            correct += ((torch.sigmoid(hd_pred) > 0.5).float() == hd_target).sum().item()
            total += from_ids.size(0)

        scheduler.step()

        train_acc = correct / total * 100

        model.eval()
        val_correct = val_total = 0
        with torch.no_grad():
            for batch in val_loader:
                from_ids  = batch['from_id'].to(DEVICE)
                to_ids    = batch['to_id'].to(DEVICE)
                hd_target = batch['has_direct'].to(DEVICE)

                hd_pred, *_ = model(from_ids, to_ids)
                val_correct += ((torch.sigmoid(hd_pred) > 0.5).float() == hd_target).sum().item()
                val_total += from_ids.size(0)

        val_acc = val_correct / val_total * 100
        avg_loss = total_loss / total
        print(f"  Epoch {epoch:2d}/{epochs}  loss={avg_loss:.4f}  train={train_acc:.1f}%  val={val_acc:.1f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'num_stops': NUM_STOPS,
                'num_routes': NUM_ROUTES,
                'd_model': d_model,
                'nhead': nhead,
                'num_layers': num_layers,
                'dim_ff': dim_ff,
                'stop2id': stop2id,
                'id2stop': id2stop,
                'route2id': route2id,
                'id2route': id2route,
                'val_acc': best_val_acc,
                'epoch': epoch,
            }, 'bus_route_slm.pth')
            print(f"    saved (val={best_val_acc:.1f}%)")

    size_mb = os.path.getsize('bus_route_slm.pth') / 1024 / 1024
    print(f"\nDone. Best val={best_val_acc:.1f}%  model size={size_mb:.1f}MB")
    return model


if __name__ == '__main__':
    train_model()
