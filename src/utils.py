"""Shared utilities for the FinSignal pipeline."""

import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


SENTIMENT_MAP = {"negative": -1, "neutral": 0, "positive": 1}
LABEL_MAP = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}

TICKERS = ["AAPL", "MSFT", "GOOGL", "JPM", "GS"]


def load_phrasebank(path: str = "data/all-data.csv") -> pd.DataFrame:
    df = pd.read_csv(path, encoding="latin1", header=None, names=["sentiment", "text"])
    df["text"] = df["text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    df["label"] = df["sentiment"].map(LABEL_MAP)
    df["score"] = df["sentiment"].map(SENTIMENT_MAP)
    return df


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\-\.\,\%]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def plot_class_distribution(df: pd.DataFrame, title: str = "Sentiment Distribution",
                             save_path: str | None = None) -> None:
    counts = df["sentiment"].value_counts()
    colors = {"negative": "#e74c3c", "neutral": "#95a5a6", "positive": "#2ecc71"}
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(counts.index, counts.values,
                  color=[colors.get(c, "#3498db") for c in counts.index])
    ax.bar_label(bars, fmt="%d", padding=3)
    ax.set_title(title)
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Count")
    sns.despine()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def plot_confusion_matrix(cm: np.ndarray, labels: list[str],
                           title: str = "Confusion Matrix",
                           save_path: str | None = None) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()
