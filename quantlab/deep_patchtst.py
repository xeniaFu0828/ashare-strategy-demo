from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from quantlab.utils import model_pred_to_score, rank_ic, score_to_action


@dataclass
class PatchTSTConfig:
    lookback: int = 64
    patch_len: int = 12
    stride: int = 6
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.22
    asset_emb_dim: int = 8
    mlp_hidden: int = 64
    lr: float = 1.5e-4
    weight_decay: float = 2e-3
    batch_size: int = 256
    epochs: int = 20
    patience: int = 6
    grad_clip: float = 1.0
    valid_fraction: float = 0.16
    test_fraction: float = 0.12
    device: str = "auto"


class PatchWindowDataset:
    def __init__(
        self,
        df: pd.DataFrame,
        feature_columns: List[str],
        label_column: str,
        lookback: int,
        start_date: pd.Timestamp | None = None,
        end_date: pd.Timestamp | None = None,
    ):
        import torch

        self.meta: List[Tuple[pd.Timestamp, str]] = []
        features: List[np.ndarray] = []
        asset_ids: List[int] = []
        targets: List[float] = []
        directions: List[float] = []

        for symbol, group in df.groupby("symbol", sort=False):
            group = group.sort_values("date").reset_index(drop=True)
            if len(group) <= lookback:
                continue

            x = group[feature_columns].to_numpy(dtype=np.float32)
            asset = group["asset_id"].to_numpy(dtype=np.int64)
            target = group[label_column].to_numpy(dtype=np.float32)
            future_ret = group.get("future_ret_10", group[label_column]).to_numpy(dtype=np.float32)
            dates = pd.to_datetime(group["date"])

            for end_idx in range(lookback, len(group)):
                dt = pd.Timestamp(dates.iloc[end_idx])
                if start_date is not None and dt < start_date:
                    continue
                if end_date is not None and dt > end_date:
                    continue
                y = target[end_idx]
                if not np.isfinite(y):
                    continue
                features.append(x[end_idx - lookback : end_idx])
                asset_ids.append(int(asset[end_idx]))
                targets.append(float(y))
                directions.append(float(future_ret[end_idx] > 0))
                self.meta.append((dt, str(symbol)))

        n_features = len(feature_columns)
        self.x = torch.tensor(np.asarray(features), dtype=torch.float32) if features else torch.zeros((0, lookback, n_features))
        self.asset_id = torch.tensor(np.asarray(asset_ids), dtype=torch.long) if asset_ids else torch.zeros((0,), dtype=torch.long)
        self.target = torch.tensor(np.asarray(targets), dtype=torch.float32).view(-1, 1) if targets else torch.zeros((0, 1))
        self.direction = torch.tensor(np.asarray(directions), dtype=torch.float32).view(-1, 1) if directions else torch.zeros((0, 1))

    def __len__(self) -> int:
        return len(self.meta)

    def __getitem__(self, idx: int):
        return {
            "x": self.x[idx],
            "asset_id": self.asset_id[idx],
            "target": self.target[idx],
            "direction": self.direction[idx],
        }


class PatchTSTModel:
    @staticmethod
    def build(config: PatchTSTConfig, n_features: int, n_assets: int):
        import math
        import torch
        from torch import nn

        class PatchEmbedding(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(n_features * config.patch_len, config.d_model)

            def forward(self, x):
                patches = x.unfold(dimension=1, size=config.patch_len, step=config.stride)
                patches = patches.transpose(-1, -2).contiguous().flatten(start_dim=2)
                return self.proj(patches)

        class PositionEncoding(nn.Module):
            def __init__(self, max_len: int = 512):
                super().__init__()
                position = torch.arange(max_len).unsqueeze(1)
                div = torch.exp(torch.arange(0, config.d_model, 2) * (-math.log(10000.0) / config.d_model))
                pe = torch.zeros(max_len, config.d_model)
                pe[:, 0::2] = torch.sin(position * div)
                pe[:, 1::2] = torch.cos(position * div)
                self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

            def forward(self, x):
                return x + self.pe[:, : x.size(1)]

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.patch = PatchEmbedding()
                self.pos = PositionEncoding()
                self.asset_emb = nn.Embedding(n_assets, config.asset_emb_dim)
                enc_layer = nn.TransformerEncoderLayer(
                    d_model=config.d_model,
                    nhead=config.n_heads,
                    dim_feedforward=config.d_model * 4,
                    dropout=config.dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.encoder = nn.TransformerEncoder(enc_layer, num_layers=config.n_layers)
                self.pool = nn.Sequential(nn.LayerNorm(config.d_model), nn.Linear(config.d_model, 1))
                head_in = config.d_model + config.asset_emb_dim
                self.shared = nn.Sequential(
                    nn.LayerNorm(head_in),
                    nn.Linear(head_in, config.mlp_hidden),
                    nn.GELU(),
                    nn.Dropout(config.dropout),
                )
                self.return_head = nn.Linear(config.mlp_hidden, 1)
                self.direction_head = nn.Linear(config.mlp_hidden, 1)

            def forward(self, x, asset_id):
                tokens = self.pos(self.patch(x))
                encoded = self.encoder(tokens)
                weights = torch.softmax(self.pool(encoded).squeeze(-1), dim=1).unsqueeze(-1)
                pooled = (encoded * weights).sum(dim=1)
                latent = self.shared(torch.cat([pooled, self.asset_emb(asset_id)], dim=-1))
                return {
                    "pred": self.return_head(latent),
                    "direction_logit": self.direction_head(latent),
                }

        return Model()


class PatchTSTResearchAgent:
    def __init__(self, config: PatchTSTConfig | None = None):
        self.config = config or PatchTSTConfig()
        self.scaler: StandardScaler | None = None
        self.asset_to_id: Dict[str, int] = {}
        self.model = None

    def _device(self):
        import torch

        if self.config.device != "auto":
            return torch.device(self.config.device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    @staticmethod
    def split_bounds(df: pd.DataFrame, valid_fraction: float, test_fraction: float) -> Dict[str, Tuple[pd.Timestamp, pd.Timestamp]]:
        dates = np.array(sorted(pd.to_datetime(df["date"]).unique()))
        n = len(dates)
        test_len = max(1, int(n * test_fraction))
        valid_len = max(1, int(n * valid_fraction))
        train_end = n - valid_len - test_len
        valid_end = n - test_len
        return {
            "train": (pd.Timestamp(dates[0]), pd.Timestamp(dates[train_end - 1])),
            "valid": (pd.Timestamp(dates[train_end]), pd.Timestamp(dates[valid_end - 1])),
            "test": (pd.Timestamp(dates[valid_end]), pd.Timestamp(dates[-1])),
        }

    def prepare_frame(
        self,
        df: pd.DataFrame,
        feature_columns: List[str],
        *,
        preserve_asset_ids: bool = False,
    ) -> pd.DataFrame:
        out = df.sort_values(["symbol", "date"]).copy()
        if preserve_asset_ids and self.asset_to_id:
            out["asset_id"] = (
                out["symbol"]
                .astype(str)
                .map(lambda s: self.asset_to_id.get(str(s), 0))
                .astype(int)
            )
        else:
            self.asset_to_id = {
                symbol: idx
                for idx, symbol in enumerate(sorted(out["symbol"].astype(str).unique()))
            }
            out["asset_id"] = out["symbol"].astype(str).map(self.asset_to_id).astype(int)
        out[feature_columns] = out[feature_columns].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return out

    def fit(
        self,
        df: pd.DataFrame,
        feature_columns: List[str],
        label_column: str,
    ) -> Dict:
        import torch
        import torch.nn.functional as F
        from torch.utils.data import DataLoader

        frame = self.prepare_frame(df, feature_columns)
        bounds = self.split_bounds(frame, self.config.valid_fraction, self.config.test_fraction)
        train_mask = (pd.to_datetime(frame["date"]) >= bounds["train"][0]) & (pd.to_datetime(frame["date"]) <= bounds["train"][1])

        self.scaler = StandardScaler()
        frame.loc[:, feature_columns] = self.scaler.fit_transform(frame[feature_columns])

        train_ds = PatchWindowDataset(frame, feature_columns, label_column, self.config.lookback, *bounds["train"])
        valid_ds = PatchWindowDataset(frame, feature_columns, label_column, self.config.lookback, *bounds["valid"])
        test_ds = PatchWindowDataset(frame, feature_columns, label_column, self.config.lookback, *bounds["test"])

        device = self._device()
        self.model = PatchTSTModel.build(self.config, len(feature_columns), len(self.asset_to_id)).to(device)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.config.lr, weight_decay=self.config.weight_decay)
        train_loader = DataLoader(train_ds, batch_size=self.config.batch_size, shuffle=True)
        valid_loader = DataLoader(valid_ds, batch_size=self.config.batch_size, shuffle=False)

        best_state = None
        best_ic = -np.inf
        bad_epochs = 0
        history = []

        for epoch in range(1, self.config.epochs + 1):
            self.model.train()
            losses = []
            for batch in train_loader:
                x = batch["x"].to(device)
                asset_id = batch["asset_id"].to(device)
                target = batch["target"].to(device)
                direction = batch["direction"].to(device)
                opt.zero_grad(set_to_none=True)
                out = self.model(x, asset_id)
                loss = F.mse_loss(out["pred"], target) + 0.08 * F.binary_cross_entropy_with_logits(out["direction_logit"], direction)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
                opt.step()
                losses.append(float(loss.detach().cpu()))

            valid_pred = self.predict_dataset(valid_ds)
            valid_ic = valid_pred.groupby("date", group_keys=False).apply(
                lambda g: rank_ic(g["pred"], g["actual"]) if len(g) >= 5 else np.nan
            ).mean()
            row = {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)) if losses else np.nan,
                "valid_rank_ic": float(valid_ic) if np.isfinite(valid_ic) else np.nan,
            }
            history.append(row)

            if np.isfinite(valid_ic) and valid_ic > best_ic:
                best_ic = float(valid_ic)
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.config.patience:
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        valid_pred = self.predict_dataset(valid_ds)
        test_pred = self.predict_dataset(test_ds)
        return {
            "bounds": bounds,
            "history": pd.DataFrame(history),
            "valid_pred": valid_pred,
            "test_pred": test_pred,
            "valid_metrics": self.metrics(valid_pred),
            "test_metrics": self.metrics(test_pred),
            "n_train_samples": len(train_ds),
            "n_valid_samples": len(valid_ds),
            "n_test_samples": len(test_ds),
            "n_train_rows": int(train_mask.sum()),
        }

    def predict_dataset(self, dataset: PatchWindowDataset) -> pd.DataFrame:
        import torch
        from torch.utils.data import DataLoader

        if self.model is None:
            raise RuntimeError("PatchTST model is not fitted")
        device = self._device()
        self.model.eval()
        preds, actuals, probs = [], [], []
        loader = DataLoader(dataset, batch_size=self.config.batch_size, shuffle=False)
        with torch.no_grad():
            for batch in loader:
                out = self.model(batch["x"].to(device), batch["asset_id"].to(device))
                preds.extend(out["pred"].detach().cpu().numpy().reshape(-1).tolist())
                actuals.extend(batch["target"].detach().cpu().numpy().reshape(-1).tolist())
                probs.extend(torch.sigmoid(out["direction_logit"]).detach().cpu().numpy().reshape(-1).tolist())
        frame = pd.DataFrame(dataset.meta, columns=["date", "symbol"])
        frame["pred"] = preds
        frame["actual"] = actuals
        frame["direction_prob"] = probs
        return frame

    @staticmethod
    def metrics(pred_df: pd.DataFrame) -> Dict[str, float]:
        if pred_df.empty:
            return {"daily_rank_ic": np.nan, "top_bottom_spread": np.nan, "direction_accuracy": np.nan}
        daily_ic = pred_df.groupby("date", group_keys=False).apply(
            lambda g: rank_ic(g["pred"], g["actual"]) if len(g) >= 5 else np.nan
        ).dropna()
        spreads = []
        for _, group in pred_df.groupby("date"):
            if len(group) < 8:
                continue
            top = group.nlargest(max(1, int(len(group) * 0.2)), "pred")
            bottom = group.nsmallest(max(1, int(len(group) * 0.2)), "pred")
            spreads.append(float(top["actual"].mean() - bottom["actual"].mean()))
        direction_acc = float(((pred_df["direction_prob"] >= 0.5) == (pred_df["actual"] > 0)).mean())
        return {
            "daily_rank_ic": float(daily_ic.mean()) if len(daily_ic) else np.nan,
            "top_bottom_spread": float(np.mean(spreads)) if spreads else np.nan,
            "direction_accuracy": direction_acc,
        }

    def build_latest_scores(
        self,
        df: pd.DataFrame,
        feature_columns: List[str],
        model_source: str = "PatchTST",
    ) -> pd.DataFrame:
        import torch

        if self.model is None or self.scaler is None:
            raise RuntimeError("PatchTST model is not fitted")

        frame = self.prepare_frame(
            df,
            feature_columns,
            preserve_asset_ids=bool(self.asset_to_id),
        )
        frame.loc[:, feature_columns] = self.scaler.transform(frame[feature_columns])

        rows = []
        for symbol, group in frame.groupby("symbol", sort=False):
            group = group.sort_values("date")
            if len(group) < self.config.lookback:
                continue
            last = group.iloc[-1]
            rows.append({
                "symbol": str(symbol),
                "asset_type": last.get("asset_type", "股票"),
                "score_date": pd.Timestamp(last["date"]).strftime("%Y-%m-%d"),
                "asset_id": int(last["asset_id"]),
                "x": group[feature_columns].tail(self.config.lookback).to_numpy(dtype=np.float32),
            })

        if not rows:
            raise ValueError("no latest windows available")

        device = self._device()
        self.model.eval()
        x = torch.tensor(np.asarray([r["x"] for r in rows]), dtype=torch.float32).to(device)
        asset_id = torch.tensor(np.asarray([r["asset_id"] for r in rows]), dtype=torch.long).to(device)
        with torch.no_grad():
            out = self.model(x, asset_id)
            pred = out["pred"].detach().cpu().numpy().reshape(-1)
            prob = torch.sigmoid(out["direction_logit"]).detach().cpu().numpy().reshape(-1)

        scores = model_pred_to_score(pred)
        result = pd.DataFrame([{k: v for k, v in r.items() if k not in {"x", "asset_id"}} for r in rows])
        result["model_score"] = scores
        result["technical_score"] = 50.0
        result["risk_score"] = 50.0
        result["final_score"] = result["model_score"]
        result["model_action"] = result["model_score"].map(score_to_action)
        result["model_rank"] = result["model_score"].rank(ascending=False, method="first").astype(int)
        result["universe_size"] = int(len(result))
        result["model_source"] = model_source
        result["score_method"] = "patchtst_quantlab"
        result["model_pred_return"] = pred
        result["direction_prob"] = prob
        return result.sort_values("model_rank").reset_index(drop=True)

    def save_checkpoint(
        self,
        path: Path,
        feature_columns: List[str],
        label_column: str,
    ) -> None:
        import torch
        from dataclasses import asdict
        from pathlib import Path as PathType

        if self.model is None or self.scaler is None:
            raise RuntimeError("PatchTST is not fitted")
        out = PathType(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": asdict(self.config),
                "state_dict": self.model.state_dict(),
                "scaler_mean": self.scaler.mean_,
                "scaler_scale": self.scaler.scale_,
                "asset_to_id": self.asset_to_id,
                "feature_columns": list(feature_columns),
                "label_column": label_column,
            },
            out,
        )

    @classmethod
    def load_checkpoint(cls, path: Path) -> PatchTSTResearchAgent:
        import torch
        from dataclasses import fields
        from pathlib import Path as PathType

        bundle = torch.load(PathType(path), map_location="cpu", weights_only=False)
        valid_keys = {f.name for f in fields(PatchTSTConfig)}
        config = PatchTSTConfig(
            **{k: v for k, v in bundle["config"].items() if k in valid_keys}
        )
        agent = cls(config)
        agent.scaler = StandardScaler()
        agent.scaler.mean_ = bundle["scaler_mean"]
        agent.scaler.scale_ = bundle["scaler_scale"]
        agent.asset_to_id = {str(k): int(v) for k, v in bundle["asset_to_id"].items()}
        feature_columns = list(bundle["feature_columns"])
        n_features = len(feature_columns)
        n_assets = max(len(agent.asset_to_id), 1)
        device = agent._device()
        agent.model = PatchTSTModel.build(config, n_features, n_assets).to(device)
        agent.model.load_state_dict(bundle["state_dict"])
        agent.model.eval()
        return agent
