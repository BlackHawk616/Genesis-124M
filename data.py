# --- Data Loading and Preprocessing ---

import torch
from torch.utils.data import Dataset, DataLoader
import tiktoken


# --- Dataset ---

class GPTDataset(Dataset):
    """Sliding-window dataset for next-token prediction."""

    def __init__(self, txt: str, tokenizer: tiktoken.Encoding, max_length: int, stride: int):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})

        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i: i + max_length]
            target_chunk = token_ids[i + 1: i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


# --- DataLoader factory ---

def create_dataloader(
    txt: str,
    tokenizer: tiktoken.Encoding,
    batch_size: int = 4,
    max_length: int = 256,
    stride: int = 128,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    dataset = GPTDataset(txt, tokenizer, max_length, stride)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )


# --- Train / Val split ---

def load_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def train_val_split(text: str, train_ratio: float = 0.9) -> tuple[str, str]:
    split_idx = int(len(text) * train_ratio)
    return text[:split_idx], text[split_idx:]


def get_dataloaders(
    text_path: str,
    tokenizer: tiktoken.Encoding,
    batch_size: int = 4,
    max_length: int = 256,
    stride: int = 128,
    train_ratio: float = 0.9,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    text = load_text(text_path)
    train_text, val_text = train_val_split(text, train_ratio)

    train_loader = create_dataloader(
        train_text, tokenizer,
        batch_size=batch_size, max_length=max_length, stride=stride,
        shuffle=True, drop_last=True, num_workers=num_workers,
    )
    val_loader = create_dataloader(
        val_text, tokenizer,
        batch_size=batch_size, max_length=max_length, stride=stride,
        shuffle=False, drop_last=False, num_workers=num_workers,
    )
    return train_loader, val_loader
