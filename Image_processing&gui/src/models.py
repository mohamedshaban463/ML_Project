from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize

from src.preprocessing import CNN_IMG_SIZE, load_cnn_uint8, whiten_pca_features


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention block."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        weights = self.fc(x.mean(dim=(2, 3))).view(b, c, 1, 1)
        return x * weights


class ResSEBlock(nn.Module):
    """Residual 3x3 convolutional block with BatchNorm, SiLU, and SE attention."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SEBlock(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.se(self.bn2(self.conv2(out)))
        return self.act(out + self.skip(x))


class FlowerSEResNet(nn.Module):
    """Custom SE-Residual CNN trained from scratch for flower recognition."""

    def __init__(
        self,
        num_classes: int = 5,
        embed_dim: int = 128,
        channels: tuple[int, int, int, int, int] = (28, 56, 104, 156, 208),
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        c0, c1, c2, c3, c4 = channels
        self.config = {
            "num_classes": int(num_classes),
            "embed_dim": int(embed_dim),
            "channels": tuple(int(c) for c in channels),
            "dropout": float(dropout),
        }

        self.stem = nn.Sequential(
            nn.Conv2d(3, c0, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.SiLU(inplace=True),
        )
        self.stage1 = ResSEBlock(c0, c1, stride=2)
        self.stage2 = nn.Sequential(
            ResSEBlock(c1, c2, stride=2, dropout=0.05),
            ResSEBlock(c2, c2, stride=1),
        )
        self.stage3 = nn.Sequential(
            ResSEBlock(c2, c3, stride=2, dropout=0.10),
            ResSEBlock(c3, c3, stride=1),
        )
        self.stage4 = ResSEBlock(c3, c4, stride=2, dropout=0.15)

        self.embed_proj = nn.Sequential(
            nn.Linear(c4 * 2, embed_dim, bias=False),
            nn.BatchNorm1d(embed_dim),
            nn.SiLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        avg_pool = x.mean(dim=(2, 3))
        max_pool = x.amax(dim=(2, 3))
        return self.embed_proj(torch.cat([avg_pool, max_pool], dim=1))

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.forward_features(x), p=2, dim=1)

    def forward(self, x: torch.Tensor, return_embedding: bool = False):
        emb = self.forward_features(x)
        logits = self.head(emb)
        if return_embedding:
            return logits, F.normalize(emb, p=2, dim=1)
        return logits


def build_hybrid_features(
    cnn_embeddings: np.ndarray,
    pca_features: np.ndarray | None = None,
    variances: np.ndarray | None = None,
    n_pca: int = 80,
    whitening_exponent: float = 1.0,
    alpha: float = 0.35,
) -> np.ndarray:
    """Combine L2-normalized CNN embeddings with whitened hand-crafted PCA features."""
    emb_norm = normalize(np.asarray(cnn_embeddings, dtype=np.float32), norm="l2")
    if alpha <= 0.0 or n_pca <= 0 or pca_features is None or variances is None:
        return emb_norm

    pca_arr = np.asarray(pca_features, dtype=np.float32)
    var_slice = np.asarray(variances[:n_pca], dtype=np.float32)
    whitened = whiten_pca_features(pca_arr, var_slice, exponent=whitening_exponent)
    pca_norm = normalize(whitened, norm="l2")
    combined = np.hstack([emb_norm, float(alpha) * pca_norm])
    return normalize(combined, norm="l2").astype(np.float32)


class KMeansClassifier:
    """K-Means classifier mapping cluster centroids to smoothed training class probabilities."""

    def __init__(
        self,
        kmeans: KMeans,
        cluster_probs: np.ndarray,
        mode: str = "soft",
        gamma: float = 8.0,
    ) -> None:
        self.kmeans = kmeans
        self.cluster_probs_ = np.asarray(cluster_probs, dtype=np.float64)
        self.mode = mode
        self.gamma = float(gamma)
        self.classes_ = np.arange(self.cluster_probs_.shape[1], dtype=int)

    @classmethod
    def from_fitted(
        cls,
        kmeans: KMeans,
        y_train: np.ndarray,
        num_classes: int,
        smoothing: float = 0.5,
        mode: str = "soft",
        gamma: float = 8.0,
    ) -> "KMeansClassifier":
        counts = np.zeros((kmeans.n_clusters, num_classes), dtype=np.float64)
        for cluster_id, label in zip(kmeans.labels_, y_train):
            counts[int(cluster_id), int(label)] += 1.0
        cluster_probs = (counts + smoothing) / (
            counts.sum(axis=1, keepdims=True) + num_classes * smoothing
        )
        return cls(kmeans=kmeans, cluster_probs=cluster_probs, mode=mode, gamma=gamma)

    @classmethod
    def fit_new(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        num_classes: int = 5,
        n_clusters: int = 200,
        n_init: int = 20,
        smoothing: float = 0.5,
        mode: str = "soft",
        gamma: float = 8.0,
        random_state: int = 42,
    ) -> "KMeansClassifier":
        kmeans = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=random_state)
        kmeans.fit(X)
        return cls.from_fitted(
            kmeans=kmeans,
            y_train=y,
            num_classes=num_classes,
            smoothing=smoothing,
            mode=mode,
            gamma=gamma,
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.mode == "hard":
            X_km = np.asarray(X, dtype=self.kmeans.cluster_centers_.dtype)
            clusters = self.kmeans.predict(X_km)
            return self.cluster_probs_[clusters]

        X = np.asarray(X, dtype=np.float64)
        centers = np.asarray(self.kmeans.cluster_centers_, dtype=np.float64)
        sq_dists = (
            np.sum(X ** 2, axis=1, keepdims=True)
            + np.sum(centers ** 2, axis=1)[None, :]
            - 2.0 * (X @ centers.T)
        )
        dists = np.sqrt(np.maximum(sq_dists, 0.0))
        scaled = -self.gamma * (dists - dists.min(axis=1, keepdims=True))
        weights = np.exp(scaled)
        weights /= weights.sum(axis=1, keepdims=True)
        return weights @ self.cluster_probs_

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


class FlowerEnsembleClassifier:
    """Weighted probability ensemble combining Custom CNN, KNN, and K-Means."""

    def __init__(
        self,
        cnn_model: FlowerSEResNet,
        channel_mean: np.ndarray | list[float],
        channel_std: np.ndarray | list[float],
        img_size: int,
        knn_model,
        kmeans_model: KMeansClassifier,
        hybrid_config: dict,
        weights: tuple[float, float, float] | list[float],
        class_names: list[str],
        use_tta: bool = True,
    ) -> None:
        self.cnn_model = cnn_model.eval()
        self.channel_mean = np.asarray(channel_mean, dtype=np.float32).reshape(1, 3, 1, 1)
        self.channel_std = np.asarray(channel_std, dtype=np.float32).reshape(1, 3, 1, 1)
        self.img_size = int(img_size)
        self.knn_model = knn_model
        self.kmeans_model = kmeans_model
        self.hybrid_config = dict(hybrid_config)
        w = np.asarray(weights, dtype=np.float64)
        self.weights = (w / w.sum()).tolist()
        self.class_names = list(class_names)
        self.use_tta = bool(use_tta)

    def _images_to_uint8_tensor(self, images) -> torch.Tensor:
        if isinstance(images, Image.Image):
            arr = load_cnn_uint8(images, size=self.img_size)
            return torch.from_numpy(arr).unsqueeze(0)
        if isinstance(images, torch.Tensor):
            return images if images.ndim == 4 else images.unsqueeze(0)
        arrs = [load_cnn_uint8(im, size=self.img_size) for im in images]
        return torch.from_numpy(np.stack(arrs))

    @torch.no_grad()
    def predict_cnn(self, images, batch_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
        self.cnn_model.eval()
        x_u8 = self._images_to_uint8_tensor(images)
        mean_t = torch.from_numpy(self.channel_mean)
        std_t = torch.from_numpy(self.channel_std)

        probs_all, emb_all = [], []
        for start in range(0, len(x_u8), batch_size):
            bx = (x_u8[start : start + batch_size].float() / 255.0 - mean_t) / std_t
            logits1, emb1 = self.cnn_model(bx, return_embedding=True)
            probs1 = F.softmax(logits1, dim=1)
            if self.use_tta:
                logits2, emb2 = self.cnn_model(torch.flip(bx, dims=[3]), return_embedding=True)
                probs = 0.5 * (probs1 + F.softmax(logits2, dim=1))
                emb = F.normalize(0.5 * (emb1 + emb2), p=2, dim=1)
            else:
                probs = probs1
                emb = emb1
            probs_all.append(probs.cpu().numpy())
            emb_all.append(emb.cpu().numpy())
        return np.vstack(probs_all), np.vstack(emb_all)

    def _build_hybrid(self, embeddings: np.ndarray, pca_features: np.ndarray | None, prefix: str) -> np.ndarray:
        cfg = self.hybrid_config[prefix]
        return build_hybrid_features(
            cnn_embeddings=embeddings,
            pca_features=pca_features,
            variances=self.hybrid_config["variances"],
            n_pca=cfg["n_pca"],
            whitening_exponent=cfg["whitening_exponent"],
            alpha=cfg["alpha"],
        )

    def predict_components(self, images, pca_features: np.ndarray | None = None) -> dict:
        cnn_probs, embeddings = self.predict_cnn(images)
        z_knn = self._build_hybrid(embeddings, pca_features, prefix="knn")
        z_km = self._build_hybrid(embeddings, pca_features, prefix="kmeans")
        knn_probs = self.knn_model.predict_proba(z_knn)
        km_probs = self.kmeans_model.predict_proba(z_km)
        w_cnn, w_knn, w_km = self.weights
        ens_probs = w_cnn * cnn_probs + w_knn * knn_probs + w_km * km_probs
        return {
            "cnn_probs": cnn_probs,
            "knn_probs": knn_probs,
            "kmeans_probs": km_probs,
            "ensemble_probs": ens_probs,
            "embeddings": embeddings,
        }

    def predict_proba(self, images, pca_features: np.ndarray | None = None) -> np.ndarray:
        return self.predict_components(images, pca_features)["ensemble_probs"]

    def predict(self, images, pca_features: np.ndarray | None = None) -> np.ndarray:
        return self.predict_proba(images, pca_features).argmax(axis=1)

    def to_artifact(self) -> dict:
        cpu_state = {k: v.detach().cpu().clone() for k, v in self.cnn_model.state_dict().items()}
        return {
            "artifact_type": "flower_cnn_knn_kmeans_ensemble",
            "cnn_config": dict(self.cnn_model.config),
            "cnn_state_dict": cpu_state,
            "channel_mean": self.channel_mean.ravel().tolist(),
            "channel_std": self.channel_std.ravel().tolist(),
            "img_size": self.img_size,
            "knn_model": self.knn_model,
            "kmeans_model": self.kmeans_model,
            "hybrid_config": self.hybrid_config,
            "weights": list(self.weights),
            "class_names": list(self.class_names),
            "use_tta": self.use_tta,
        }

    @classmethod
    def from_artifact(cls, artifact: dict) -> "FlowerEnsembleClassifier":
        cnn = FlowerSEResNet(**artifact["cnn_config"])
        cnn.load_state_dict(artifact["cnn_state_dict"])
        cnn.eval()
        return cls(
            cnn_model=cnn,
            channel_mean=artifact["channel_mean"],
            channel_std=artifact["channel_std"],
            img_size=artifact.get("img_size", CNN_IMG_SIZE),
            knn_model=artifact["knn_model"],
            kmeans_model=artifact["kmeans_model"],
            hybrid_config=artifact["hybrid_config"],
            weights=artifact["weights"],
            class_names=artifact["class_names"],
            use_tta=artifact.get("use_tta", True),
        )
