"""Map every drone recording in the project by spectral shape and cluster it.

Each point is one 1 s window: the time-mean of the frozen 64-band log-mel
frontend with its own mean removed, so the map shows spectral shape, not
level. Per recording the N loudest windows are kept, since flyovers hold the
drone only around the pass-by. t-SNE for the picture, k-means (k picked by
silhouette on the PCA features) for the clusters.

ITU ARIS (sealed_peek) is the test set and is left out on purpose.

    uv run python scripts/plot_drone_clusters.py
"""
from __future__ import annotations

import glob
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

from dad.config import DEFAULT
from dad.features import LogMel
from dad.realdata import load_manifest
from dad.wavio import read_wav

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "drone_clusters"
PER_REC = 8
SR = DEFAULT.sample_rate
lm = LogMel()


def windows(x: np.ndarray) -> list[np.ndarray]:
    """Spectral shape of the PER_REC loudest non-overlapping 1 s windows."""
    w = [x[i:i + SR] for i in range(0, len(x) - SR + 1, SR)]
    w = sorted(w, key=lambda a: -float(np.mean(a.astype(np.float64) ** 2)))[:PER_REC]
    out = []
    for a in w:
        m = lm.frames(a).mean(axis=1)
        out.append(m - m.mean())
    return out


def collect():
    feats, dataset, drone, own = [], [], [], []

    def add(x, ds, dr, mine=False):
        for f in windows(x):
            feats.append(f); dataset.append(ds); drone.append(dr); own.append(mine)

    for r in load_manifest():
        if r.label == 1:
            add(r.audio(), r.source, r.attributes.get("model") or r.labels)
    for f in sorted(glob.glob(str(ROOT / "data/processed/stems/drone/glasgow_1m/*.wav"))):
        add(read_wav(f).audio, "glasgow", Path(f).stem.split("_")[1])
    for f in sorted(glob.glob(str(ROOT / "PeterDrones/*.wav"))):
        add(read_wav(f).audio, "PeterDrones", Path(f).stem)
    for f in sorted(glob.glob(str(ROOT / "data/recordedDroneClipped/*.wav"))):
        add(read_wav(f).audio, "Mathias (recordedDroneClipped)", Path(f).stem.split("_")[0], mine=True)
    return np.array(feats), np.array(dataset), np.array(drone), np.array(own)


def main() -> None:
    X, ds, dr, own = collect()
    assert len(X) == len(ds) == len(dr) and np.isfinite(X).all()
    Z = PCA(n_components=20, random_state=0).fit_transform((X - X.mean(0)) / (X.std(0) + 1e-9))
    sil = {k: silhouette_score(Z, KMeans(k, n_init=10, random_state=0).fit_predict(Z),
                               sample_size=min(3000, len(Z)), random_state=0) for k in range(3, 13)}
    k = max(sil, key=sil.get)
    cl = KMeans(k, n_init=10, random_state=0).fit_predict(Z)
    E = TSNE(perplexity=40, init="pca", random_state=0).fit_transform(Z)

    print(f"{len(X)} windows, {len(set(zip(ds, dr)))} dataset/drone pairs; silhouette by k:",
          {kk: round(v, 3) for kk, v in sil.items()}, f"-> k={k}")
    for c in range(k):
        m = cl == c
        top = Counter(f"{a}:{b}" for a, b in zip(ds[m], dr[m])).most_common(4)
        print(f"cluster {c}: {m.sum()} windows | " + ", ".join(f"{n} {v}" for n, v in top))

    fig, ax = plt.subplots(1, 3, figsize=(22, 7.5), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    names = sorted(set(ds))
    cmap = plt.get_cmap("tab10")
    for i, n in enumerate(names):
        m = ds == n
        big = n == "Mathias (recordedDroneClipped)" or n == "PeterDrones"
        ax[0].scatter(E[m, 0], E[m, 1], s=40 if big else 6, color=cmap(i % 10), label=f"{n} ({m.sum()})",
                      marker="*" if n == "Mathias (recordedDroneClipped)" else "o",
                      edgecolor="k" if big else "none", linewidth=0.4, alpha=1 if big else 0.6, zorder=3 if big else 1)
    ax[0].legend(fontsize=8, markerscale=1.5, loc="best")
    ax[0].set_title("t-SNE of drone windows, coloured by dataset")
    for c in range(k):
        m = cl == c
        ax[1].scatter(E[m, 0], E[m, 1], s=6, color=plt.get_cmap("tab20")(c), alpha=0.7)
        ax[1].annotate(str(c), E[m].mean(0), fontsize=13, weight="bold", ha="center")
    ax[1].scatter(E[own, 0], E[own, 1], s=40, marker="*", facecolor="none", edgecolor="k", linewidth=0.6,
                  label="Mathias (recordedDroneClipped)")
    ax[1].legend(fontsize=8)
    ax[1].set_title(f"k-means clusters (k={k}, best silhouette {sil[k]:.2f})")
    for a in ax[:2]:
        a.set_xticks([]); a.set_yticks([])
    for c in range(k):
        ax[2].plot(X[cl == c].mean(0), color=plt.get_cmap("tab20")(c), label=f"cluster {c} ({(cl == c).sum()})")
    ax[2].set_xlabel("log-mel band (50 Hz to 8 kHz)")
    ax[2].set_ylabel("log-mel, window mean removed")
    ax[2].set_title("Mean spectral shape per cluster")
    ax[2].legend(fontsize=8)
    fig.suptitle(f"Drone recordings by spectral shape: {len(X)} windows of 1 s, "
                 f"up to {PER_REC} loudest per recording, ITU ARIS excluded")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "drone_clusters.png", dpi=130)
    print("wrote", OUT / "drone_clusters.png")


if __name__ == "__main__":
    main()
