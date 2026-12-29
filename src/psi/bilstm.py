"""E06. Un BiLSTM lit le début et la fin du récit dans les deux sens."""
import argparse
import copy
import math
import re
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset

from psi import config
from psi.dataset import charger_mode
from psi.model_io import mesures, nouvelle_experience, terminer

PAD, UNK = 0, 1
TOKEN = re.compile(r"\w+|[^\w\s]")


def tokeniser(texte):
    return TOKEN.findall(texte.casefold())


def vocabulaire_train(textes, limite=20000):
    compte = Counter()
    longueurs = []
    for texte in textes:
        mots = tokeniser(texte)
        compte.update(mots)
        longueurs.append(len(mots))
    # Les indices 0 et 1 restent disponibles pour le remplissage et les mots inconnus.
    vocab = {mot: indice for indice, (mot, _) in enumerate(compte.most_common(limite), start=2)}
    longueur = max(1, min(256, math.ceil(np.percentile(longueurs, 95))))
    return vocab, longueur


class TextDataset(Dataset):
    def __init__(self, avis, vocabulaire, longueur_max):
        self.sequences = []
        self.cibles = avis.sentiment.tolist()
        self.tronques = 0
        for texte in avis.texte:
            mots = tokeniser(texte)
            if len(mots) > longueur_max:
                self.tronques += 1
                fin = longueur_max // 2
                mots = mots[:longueur_max - fin] + (mots[-fin:] if fin else [])
            indices = [vocabulaire.get(mot, UNK) for mot in mots]
            self.sequences.append(torch.tensor(indices or [UNK], dtype=torch.long))

    def __len__(self):
        return len(self.cibles)

    def __getitem__(self, index):
        return self.sequences[index], self.cibles[index]


def collate_fn(exemples):
    sequences, cibles = zip(*exemples)
    longueurs = torch.tensor([len(s) for s in sequences])
    return pad_sequence(sequences, batch_first=True, padding_value=PAD), longueurs, torch.tensor(cibles)


class BiLSTM(nn.Module):
    def __init__(self, taille_vocab, embedding=48, cache=32, dropout=.2):
        super().__init__()
        self.embedding = nn.Embedding(taille_vocab, embedding, padding_idx=PAD)
        self.lstm = nn.LSTM(embedding, cache, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.sortie = nn.Linear(2 * cache, len(config.SENTIMENTS))

    def forward(self, indices, longueurs):
        vecteurs = self.embedding(indices)
        # Avec les longueurs réelles, les deux derniers états ignorent les PAD.
        paquet = pack_padded_sequence(vecteurs, longueurs.cpu(), batch_first=True, enforce_sorted=False)
        _, (etats, _) = self.lstm(paquet)
        deux_sens = torch.cat([etats[-2], etats[-1]], dim=1)
        return self.sortie(self.dropout(deux_sens))


def apprendre_lot(modele, lot, optimiseur, critere, appareil):
    indices, longueurs, cibles = lot
    optimiseur.zero_grad()
    logits = modele(indices.to(appareil), longueurs)
    perte = critere(logits, cibles.to(appareil))
    if not torch.isfinite(perte):
        raise ValueError("Perte BiLSTM non finie.")
    perte.backward()
    nn.utils.clip_grad_norm_(modele.parameters(), max_norm=1.0, error_if_nonfinite=True)
    optimiseur.step()
    return perte.item()


@torch.no_grad()
def predire(modele, lots, appareil):
    modele.eval()
    resultat = []
    for indices, longueurs, _ in lots:
        resultat.extend(modele(indices.to(appareil), longueurs).argmax(dim=1).cpu().tolist())
    return resultat


def verifier_petit_lot(exemples, architecture, appareil):
    petit = torch.utils.data.Subset(exemples, range(min(16, len(exemples))))
    lots = DataLoader(petit, batch_size=16, collate_fn=collate_fn)
    lot = next(iter(lots))
    essai = BiLSTM(**architecture).to(appareil)
    optimiseur = torch.optim.AdamW(essai.parameters(), lr=.015)
    for etape in range(1, 101):
        essai.train()
        perte = apprendre_lot(essai, lot, optimiseur, nn.CrossEntropyLoss(), appareil)
        predictions = predire(essai, lots, appareil)
        exacts = np.mean(np.array(predictions) == lot[2].numpy())
        if exacts == 1 and perte < .15:
            break
    return {"taille": len(petit), "iterations": etape, "accuracy": float(exacts), "perte": perte}


def charger(chemin):
    contenu = torch.load(chemin, map_location="cpu", weights_only=True)
    modele = BiLSTM(**contenu["architecture"])
    modele.load_state_dict(contenu["poids"])
    return modele.eval(), contenu["vocabulaire"], contenu["longueur_max"]


def entrainer(mode, epochs):
    debut = time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(config.SEED)
    appareil = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, val = charger_mode(mode)
    vocab, longueur = vocabulaire_train(train.texte)
    arch = dict(taille_vocab=len(vocab) + 2, embedding=48, cache=32, dropout=.2)
    params = {"architecture": arch, "epochs_max": epochs, "longueur_max": longueur, "batch": 64,
              "lr": .003, "patience": 2, "gradient_max": 1.0, "tokens_max_vocab": 20000,
              "optimiseur": "AdamW", "threads_cpu": torch.get_num_threads()}
    art, rep, bilan = nouvelle_experience(mode, "bilstm", train, val, params)
    apprentissage = TextDataset(train, vocab, longueur)
    validation = TextDataset(val, vocab, longueur)
    bilan["appareil"] = str(appareil)
    bilan["troncature"] = {"train": apprentissage.tronques / len(train), "validation": validation.tronques / len(val)}
    bilan["surapprentissage_16"] = verifier_petit_lot(apprentissage, arch, appareil)

    # Repartir de poids neufs après le contrôle sur seize exemples.
    torch.manual_seed(config.SEED)
    modele = BiLSTM(**arch).to(appareil)
    optimiseur = torch.optim.AdamW(modele.parameters(), lr=params["lr"])
    effectifs = np.bincount(train.sentiment, minlength=len(config.SENTIMENTS))
    poids = len(train) / (len(effectifs) * np.maximum(effectifs, 1))
    critere = nn.CrossEntropyLoss(weight=torch.tensor(poids, dtype=torch.float, device=appareil))
    bilan["poids_classes_train"] = poids.tolist()
    lots = DataLoader(apprentissage, batch_size=64, shuffle=True, collate_fn=collate_fn)
    lots_val = DataLoader(validation, batch_size=64, collate_fn=collate_fn)
    bilan["courbe"] = []
    meilleur = -1
    for epoch in range(1, epochs + 1):
        modele.train()
        somme = 0
        for lot in lots:
            somme += apprendre_lot(modele, lot, optimiseur, critere, appareil) * len(lot[2])
        predictions = predire(modele, lots_val, appareil)
        scores = mesures(val.sentiment, predictions)
        bilan["courbe"].append({"epoch": epoch, "perte_train": somme / len(train), "f1_macro": scores["f1_macro"]})
        print("BiLSTM", mode, "époque", epoch, "F1 macro", round(scores["f1_macro"], 4), flush=True)
        if scores["f1_macro"] > meilleur:
            meilleur = scores["f1_macro"]
            meilleur_etat = copy.deepcopy(modele.state_dict())
            bilan["meilleure_epoque"] = epoch
            bilan["mesures"] = scores
        elif epoch - bilan["meilleure_epoque"] >= params["patience"]:
            break
    modele.load_state_dict(meilleur_etat)
    chemin = art / "bilstm.pt"
    torch.save({"poids": meilleur_etat, "architecture": arch, "vocabulaire": vocab, "longueur_max": longueur,
                "classes": config.SENTIMENTS}, chemin)
    relu, vocab_relu, longueur_relue = charger(chemin)
    lots_relus = DataLoader(TextDataset(val, vocab_relu, longueur_relue), batch_size=64, collate_fn=collate_fn)
    if predire(modele.cpu(), lots_val, "cpu") != predire(relu, lots_relus, "cpu"):
        raise ValueError("BiLSTM rechargé différent.")
    bilan["rechargement_verifie"] = True
    terminer(art, rep, bilan, debut)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "quick"], default="smoke")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Le nombre d'époques doit être positif.")
    entrainer(args.mode, args.epochs)
