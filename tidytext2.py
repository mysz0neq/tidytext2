import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from tokenizers import Tokenizer
import pandas as pd
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
import math
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from datasets import load_dataset
import re

TRAIN=False

REPO_ID = "minishlab/potion-multilingual-128M"

tokenizer_path = hf_hub_download(repo_id=REPO_ID, filename="tokenizer.json")
weights_path = hf_hub_download(repo_id=REPO_ID, filename="model.safetensors")

tokenizer = Tokenizer.from_file(tokenizer_path)
raw_embeddings = next(iter(load_file(weights_path).values())).float()  # [500353, 256]

vocab_size, embed_dim = raw_embeddings.shape
pad_id = vocab_size 

padded_weights = torch.cat([raw_embeddings, torch.zeros(1, embed_dim)], dim=0)

class PositionalEncoding(nn.Module):
    def __init__(self,
                 d_model,
                 max_len=512):
        super().__init__()
        pe=torch.zeros(max_len,d_model)
        position=torch.arange(0,max_len,dtype=torch.float32).unsqueeze(1)
        
        div_term=torch.exp(torch.arange(0,d_model,2,dtype=torch.float32)*(-math.log(10000.0)/d_model))
        
        pe[:, 0::2]=torch.sin(position*div_term)
        pe[:, 1::2]=torch.cos(position*div_term)
        
        self.register_buffer("pe",pe.unsqueeze(0),persistent=False)
    def forward(self,
                x):
        return x + self.pe[:, :x.size(1)]
        
class TidyText(nn.Module):
    def __init__(self,
                 pretrained_embeddings,
                 pad_id,
                 max_len=512,
                 nhead=4,
                 num_layers=2,
                 dim_feedforward=512,
                 dropout=0.3):
        super().__init__()
        
        embed_dim=pretrained_embeddings.size(1)
        self.embedding=nn.Embedding.from_pretrained(pretrained_embeddings,freeze=True,padding_idx=pad_id)
        self.embed_norm=nn.LayerNorm(embed_dim)
        self.pos_embedding=PositionalEncoding(embed_dim,max_len)
        self.in_dropout=nn.Dropout(dropout)
        
        encoder_layer=nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )
        self.encoder=nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False
        )
        
        self.seed=nn.Parameter(torch.randn(1,1,embed_dim)*0.02)
        self.pma=nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=nhead,
            dropout=dropout*0.5,
            batch_first=True
        )
        self.pma_norm=nn.LayerNorm(embed_dim)
        
        self.head=nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim,64),
            nn.GELU(),
            nn.Linear(64,1),
            nn.Tanh()
        )
        
    def forward(self,
                input_ids,
                padding_mask):
        B,T=input_ids.shape
        
        x=self.pos_embedding(self.embed_norm(self.embedding(input_ids)))
        x=self.in_dropout(x)
        
        h_L=self.encoder(x,src_key_padding_mask=padding_mask)
        query=self.seed.expand(B,-1,-1)
        pooled, _ =self.pma(
            query=query,
            key=h_L,
            value=h_L,
            key_padding_mask=padding_mask,
            need_weights=False
        )
        z=self.pma_norm(pooled.squeeze(1))
        
        return self.head(z).squeeze(-1)
    def plot(
        self,
        text,
        tokenizer,
        window_size=128,
        batch_size=64,
        smooth=1,
        title="Przebieg sentymentu",
    ):
        device = next(self.parameters()).device
        pad_id = self.embedding.padding_idx

        ids = torch.tensor(tokenizer.encode(str(text)).ids, dtype=torch.long)
        if len(ids) == 0:
            raise ValueError("Pusty tekst po tokenizacji.")

        chunks = torch.split(ids, split_size_or_sections=window_size)

        self.eval()
        scores = []
        with torch.no_grad():
            for i in range(0, len(chunks), batch_size):
                batch_chunks = chunks[i : i + batch_size]
                padded = torch.nn.utils.rnn.pad_sequence(
                    batch_chunks, batch_first=True, padding_value=pad_id
                ).to(device)
                mask = padded == pad_id
                preds = self(padded, mask) 
                scores.extend(preds.cpu().tolist())

        x = range(len(scores))
        plt.figure(figsize=(12, 5))
        plt.axhline(0.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)

        if smooth > 1 and len(scores) >= smooth:
            smoothed = pd.Series(scores).rolling(window=smooth, center=True).mean()
            plt.plot(x, scores, alpha=0.25, linewidth=0.8, label="Surowe okna")
            plt.plot(x, smoothed, linewidth=2.0, label=f"Średnia krocząca ({smooth})")
            plt.legend()
        else:
            plt.plot(x, scores, marker="o" if len(scores) < 30 else None)

        plt.ylim(-1, 1)
        plt.xlabel(f"Indeks okna ({window_size} tokenów)")
        plt.ylabel("Sentyment [-1, 1]")
        plt.title(title)
        plt.tight_layout()
        plt.show()
        return scores
        
class TTDataset(Dataset):
    def __init__(self,
                 texts,
                 scores,
                 tokenizer,
                 max_len=512):
        super().__init__()
        self.samples=[]
        self.lengths=[]
        for text, score in zip(texts,scores):
            ids=tokenizer.encode(str(text)).ids
            self.lengths.append(len(ids))
            if 0<len(ids)<max_len:
                self.samples.append((torch.tensor(ids,dtype=torch.long),float(score)))
    def __len__(self):
        return len(self.samples)
    def __getitem__(self,idx):
        return self.samples[idx]
    def stats(self,max_len=512):
        avg=sum(self.lengths)/len(self.lengths)
        maxl=max(self.lengths)
        ile_odpada=(torch.tensor(self.lengths)>max_len).sum()
        return avg,maxl,ile_odpada
        
def make_collate_fn(pad_id):
    def collate_fn(batch):
        sequences,scores=zip(*batch)
        padded_ids=torch.nn.utils.rnn.pad_sequence(sequences,batch_first=True,padding_value=pad_id)
        padding_mask=(padded_ids==pad_id)
        targets=torch.tensor(scores,dtype=torch.float32)
        return padded_ids,padding_mask,targets
    return collate_fn

def normalize_scores(df, col, neutral, alpha=0.4):
    centered = df[col] - neutral
    rms = np.sqrt(np.mean(centered[df["split"] == "train"] ** 2))
    return np.tanh(alpha * (centered / rms))

def train_val_split(series,prop=0.8):
    np.random.seed(0)
    text_ids=pd.Series(series["identifier"].unique())
    train_ids=text_ids.sample(frac=prop)
    series["split"]=np.where(series["identifier"].isin(train_ids),"train","val")
    return series
    
device=torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Urządzenie: ",device)
model=TidyText(pretrained_embeddings=padded_weights,
               pad_id=pad_id).to(device)

trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
frozen=sum(p.numel() for p in model.parameters() if not p.requires_grad)
print(f"Parametry trenowalne: {trainable:,} | Zamrożone: {frozen:,}")

####################
# ŁADOWANIE DANYCH #
####################
def clean_allegro(df):
    df = df.copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.contains(r"[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż0-9]", regex=True)]
    df["_norm"] = df["text"].str.lower().str.replace(r"\s+", " ", regex=True)
    df = df.drop_duplicates(subset=["_norm"])
    return df
def clean_ptb(text):
    text = re.sub(r"\s+([,.!?;:])", r"\1", str(text))
    text = re.sub(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", text)
    return text
collate=make_collate_fn(pad_id)
if TRAIN:
    emobank = pd.read_csv(Path(__file__).parent / "emobank.csv").dropna(subset=["text", "V", "id"]).copy()
    emobank["identifier"] = emobank["id"].str.rsplit("_", n=2).str[0]
    emobank = train_val_split(emobank)
    emobank["score"] = normalize_scores(emobank, "V", neutral=3.0)
    emobank["source"] = "emobank"

    fiction4sentiment = pd.read_parquet("hf://datasets/chcaa/fiction4sentiment/data/train-00000-of-00001.parquet").dropna(subset=["text", "label", "id"]).copy()
    fiction4sentiment = fiction4sentiment[~fiction4sentiment["text"].str.contains("REDACTED", na=False)].copy()
    fiction4sentiment["identifier"] = fiction4sentiment["id"]
    fiction4sentiment = train_val_split(fiction4sentiment)
    fiction4sentiment["score"] = normalize_scores(fiction4sentiment, "label", neutral=5.0)
    fiction4sentiment["source"] = "fiction4sentiment"



    allegro = load_dataset("allegro/klej-allegro-reviews")
    allegro_train = clean_allegro(allegro["train"].to_pandas().dropna(subset=["text", "rating"]))
    allegro_val = clean_allegro(allegro["validation"].to_pandas().dropna(subset=["text", "rating"]))
    leaked = allegro_val["_norm"].isin(set(allegro_train["_norm"]))
    allegro_val = allegro_val[~leaked]
    min_value = min(allegro_train["rating"].value_counts().min(),700)
    allegro_train = pd.concat(
        [g.sample(n=min_value, random_state=0) for _, g in allegro_train.groupby("rating")],
        ignore_index=True,
    ).assign(split="train")
    allegro_val = allegro_val.assign(split="val")

    allegro_df = pd.concat([allegro_train, allegro_val], ignore_index=True).drop(columns=["_norm"])
    allegro_df["score"] = normalize_scores(allegro_df, "rating", neutral=3.0)
    allegro_df["source"] = "allegro"


    sst_5 = load_dataset("SetFit/sst5")
    sst_5_train = sst_5["train"].to_pandas().dropna(subset=["text", "label"])
    min_value = sst_5_train["label"].value_counts().min()
    sst_5_train = pd.concat(
        [g.sample(n=min_value, random_state=0) for _, g in sst_5_train.groupby("label")],
        ignore_index=True,
    ).assign(split="train")
    sst_5_val = sst_5["validation"].to_pandas().dropna(subset=["text", "label"]).assign(split="val")

    sst_5_df = pd.concat([sst_5_train, sst_5_val], ignore_index=True)
    sst_5_df["text"] = sst_5_df["text"].map(clean_ptb)
    sst_5_df["score"] = normalize_scores(sst_5_df, "label", neutral=2.0)
    sst_5_df["source"] = "sst_5"


    df=pd.concat([emobank,fiction4sentiment,allegro_df,sst_5_df],ignore_index=True,join="inner")

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]

    train_df=df[df["split"]=="train"]
    val_df=df[df["split"]=="val"]

    train_ds=TTDataset(train_df["text"],train_df["score"],tokenizer)
    val_ds=TTDataset(val_df["text"],val_df["score"],tokenizer)

    avg,maxl,ile_odpada=TTDataset(df["text"],df["score"],tokenizer).stats()
    print("===SUROWY ZBIÓR===")
    print(f"Średnia długość tekstu: {avg} | Maksymalna długość tekstu: {maxl}\nUsuniętych tekstów: {ile_odpada}\n")

    val_loaders = {
        src: DataLoader(
            TTDataset(grp["text"], grp["score"], tokenizer),
            batch_size=64,
            shuffle=False,
            collate_fn=collate,
        )
        for src, grp in val_df.groupby("source")
    }

    train_loader=DataLoader(train_ds,batch_size=32,shuffle=True,collate_fn=collate)
    val_loader=DataLoader(val_ds,batch_size=64,shuffle=False,collate_fn=collate)

    criterion=nn.HuberLoss(delta=0.5)
    optimizer=torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=3e-4,
        weight_decay=0.02
    )
    epochs=15
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs)

    best_val_loss=float("inf")
    for epoch in range(1,epochs+1):
        model.train()
        train_loss=0.0
        
        for ids, mask, targets in train_loader:
            ids,mask,targets = ids.to(device), mask.to(device), targets.to(device)
            
            optimizer.zero_grad()
            preds=model(ids,mask)
            loss=criterion(preds,targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),max_norm=1.0)
            optimizer.step()
            
            train_loss+=loss.item()*ids.size(0)
        train_loss/=len(train_ds)
        scheduler.step()
        
        model.eval()
        per_src_loss, per_src_r = {}, {}
        with torch.no_grad():
            for src, loader in val_loaders.items():
                src_loss = 0.0
                preds_list, targets_list = [], []
                for ids, mask, targets in loader:
                    ids, mask, targets = ids.to(device), mask.to(device), targets.to(device)
                    preds = model(ids, mask)
                    src_loss += criterion(preds, targets).item() * ids.size(0)
                    preds_list.append(preds.cpu())
                    targets_list.append(targets.cpu())

                all_p, all_t = torch.cat(preds_list), torch.cat(targets_list)
                per_src_loss[src] = src_loss / len(loader.dataset)
                per_src_r[src] = torch.corrcoef(torch.stack([all_p, all_t]))[0, 1].item()

        val_loss = sum(per_src_loss.values()) / len(per_src_loss)
        r_str = " | ".join(f"{k}: {v:.3f}" for k, v in per_src_r.items())
        print(f"Epoka {epoch:02d}/{epochs} | train: {train_loss:.4f} | val: {val_loss:.4f} | r -> {r_str}")
        
        if val_loss<best_val_loss:
            best_val_loss=val_loss
            trainable_state={
                k: v.cpu() for k,v in model.state_dict().items()
                if k!= "embedding.weight"
            }
            save_path=Path(__file__).parent/"tidytext_best.pt"
            torch.save(trainable_state,save_path)
    print("Trening zakonczony")

model.load_state_dict(
    torch.load(Path(__file__).parent / "tidytext_best.pt", weights_only=True),
    strict=False,
)
model.eval()

while True:
    text=str(input("Tekst: "))
    if text:
        encoded = [torch.tensor(tokenizer.encode(text).ids, dtype=torch.long)]
        ids = nn.utils.rnn.pad_sequence(encoded, batch_first=True, padding_value=pad_id).to(device)
        mask = (ids == pad_id)

        scores = model(ids, mask).cpu().tolist()

        print(f"{scores[0]:+.3f} | {text}")