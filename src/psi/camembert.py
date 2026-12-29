"""E07. Adapter la tête de CamemBERT ou ajuster tous ses poids sur GPU."""
import argparse
import time

from psi import config
from psi.dataset import charger_mode
from psi.model_io import mesures, nouvelle_experience, terminer

MODELE = "almanach/camembert-base"
REVISION = "a75967561c78f2aa81cc41045378d3b4ee25af9e"


def charger_local(dossier):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(dossier, local_files_only=True)
    modele = AutoModelForSequenceClassification.from_pretrained(dossier, local_files_only=True)
    return tokenizer, modele.eval()


def charger_base(hors_ligne=False):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    copie = config.ARTIFACTS / "pretrained" / MODELE
    source = copie if (copie / "sentencepiece.bpe.model").exists() else MODELE
    options = dict(num_labels=len(config.SENTIMENTS), id2label=dict(enumerate(config.SENTIMENTS)),
                   label2id={s: i for i, s in enumerate(config.SENTIMENTS)})
    try:
        tokenizer = AutoTokenizer.from_pretrained(source, revision=REVISION, local_files_only=True)
        modele = AutoModelForSequenceClassification.from_pretrained(source, revision=REVISION, local_files_only=True, **options)
    except OSError:
        if hors_ligne:
            raise
        tokenizer = AutoTokenizer.from_pretrained(MODELE, revision=REVISION)
        modele = AutoModelForSequenceClassification.from_pretrained(MODELE, revision=REVISION, **options)
    return tokenizer, modele


def choisir_parametres(modele, methode):
    # La tête de classification reçoit uniquement la représentation du premier token.
    for parametre in modele.base_model.parameters():
        parametre.requires_grad = methode == "finetune"
    return sum(p.numel() for p in modele.parameters() if p.requires_grad)


def encoder_lot(tokenizer, textes, appareil):
    tokens = tokenizer(list(textes), max_length=256, truncation=True, padding=True, return_tensors="pt")
    return {cle: tokens[cle].to(appareil) for cle in ["input_ids", "attention_mask"]}


def representations(modele, tokenizer, textes, appareil, batch):
    import torch
    # L'encodeur gelé ne change jamais. Calculer ses représentations une seule fois.
    # Grouper des longueurs voisines réduit le remplissage ; on restitue l'ordre initial.
    ordre = sorted(range(len(textes)), key=lambda i: len(textes[i]))
    sortie = torch.empty(len(textes), 1, modele.config.hidden_size)
    modele.base_model.eval()
    with torch.no_grad():
        for debut in range(0, len(ordre), batch):
            indices = ordre[debut:debut + batch]
            tokens = encoder_lot(tokenizer, [textes[i] for i in indices], appareil)
            etats = modele.base_model(**tokens).last_hidden_state
            sortie[indices] = etats[:, :1].cpu()
            if debut and debut % 1024 == 0:
                print("Textes encodés", debut, "/", len(textes), flush=True)
    return sortie


def entrainer(methode, mode, epochs, hors_ligne=False):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader

    debut = time.perf_counter()
    torch.manual_seed(config.SEED)
    torch.set_num_threads(4)
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    train, val = charger_mode(mode)
    taux = .001 if methode == "head" else .00002
    batch = 8
    params = {"base": MODELE, "revision": REVISION, "max_length": 256, "batch": batch, "epochs": epochs, "lr": taux,
              "padding": "dynamique", "optimiseur": "AdamW", "methode": methode,
              "threads_cpu": torch.get_num_threads()}
    art, rep, bilan = nouvelle_experience(mode, "camembert-" + methode, train, val, params)
    bilan["appareil"] = appareil
    if methode == "finetune" and appareil == "cpu":
        bilan["raison"] = "Ajustement intégral réservé à une machine avec GPU."
        terminer(art, rep, bilan, debut, "non exécuté")
        return
    try:
        tokenizer, modele = charger_base(hors_ligne)
    except (ImportError, OSError) as exc:
        bilan["raison"] = f"Chargement des dépendances ou des poids indisponible ({type(exc).__name__})."
        terminer(art, rep, bilan, debut, "bloqué")
        return
    bilan["parametres_entrainables"] = choisir_parametres(modele, methode)
    bilan["parametres_totaux"] = sum(p.numel() for p in modele.parameters())
    modele.to(appareil)
    textes_train = train.texte.tolist()
    textes_val = val.texte.tolist()
    cibles = torch.tensor(train.sentiment.tolist(), dtype=torch.long)
    controle = encoder_lot(tokenizer, textes_train[:batch], appareil)
    modele.eval()
    with torch.no_grad():
        essai = modele(**controle, labels=cibles[:batch].to(appareil))
    assert controle["input_ids"].shape == controle["attention_mask"].shape
    assert essai.logits.shape == (len(cibles[:batch]), len(config.SENTIMENTS))
    assert torch.isfinite(essai.loss)
    bilan["formes_controle"] = {"tokens_et_masque": list(controle["input_ids"].shape),
                               "labels": list(cibles[:batch].shape), "logits": list(essai.logits.shape)}

    if methode == "head":
        cache_train = representations(modele, tokenizer, textes_train, appareil, batch)
        cache_val = representations(modele, tokenizer, textes_val, appareil, batch)
    optimiseur = torch.optim.AdamW((p for p in modele.parameters() if p.requires_grad), lr=taux)
    poids = len(train) / (len(config.SENTIMENTS) * torch.bincount(cibles, minlength=len(config.SENTIMENTS)).clamp_min(1))
    critere = nn.CrossEntropyLoss(weight=poids.to(appareil))
    bilan["poids_classes_train"] = poids.tolist()
    lots = DataLoader(range(len(train)), batch_size=batch, shuffle=True)
    meilleur = -1
    bilan["courbe"] = []
    for epoch in range(1, epochs + 1):
        modele.train()
        if methode == "head":
            modele.base_model.eval()
        total = 0
        for indices in lots:
            optimiseur.zero_grad()
            if methode == "head":
                logits = modele.classifier(cache_train[indices].to(appareil))
            else:
                tokens = encoder_lot(tokenizer, [textes_train[i] for i in indices], appareil)
                logits = modele(**tokens).logits
            perte = critere(logits, cibles[indices].to(appareil))
            if not torch.isfinite(perte):
                raise ValueError("Perte CamemBERT non finie.")
            perte.backward()
            nn.utils.clip_grad_norm_(modele.parameters(), 1., error_if_nonfinite=True)
            optimiseur.step()
            total += perte.item() * len(indices)
        modele.eval()
        predictions = []
        with torch.no_grad():
            for i in range(0, len(val), batch):
                if methode == "head":
                    logits = modele.classifier(cache_val[i:i + batch].to(appareil))
                else:
                    logits = modele(**encoder_lot(tokenizer, textes_val[i:i + batch], appareil)).logits
                predictions.extend(logits.argmax(dim=1).cpu().tolist())
        score = mesures(val.sentiment, predictions)
        bilan["courbe"].append({"epoch": epoch, "perte_train": total / len(train), "f1_macro": score["f1_macro"]})
        if score["f1_macro"] > meilleur:
            meilleur = score["f1_macro"]
            bilan["mesures"] = score
            bilan["meilleure_epoque"] = epoch
            modele.save_pretrained(art)
            tokenizer.save_pretrained(art)
            with torch.no_grad():
                temoin = modele(**encoder_lot(tokenizer, textes_val[:batch], appareil)).logits.argmax(dim=1).cpu()
        print(methode, mode, "époque", epoch, "F1 macro", round(score["f1_macro"], 4), flush=True)
    tokenizer_relu, relu = charger_local(art)
    with torch.no_grad():
        apres = relu(**encoder_lot(tokenizer_relu, textes_val[:batch], "cpu")).logits.argmax(dim=1)
    if not torch.equal(temoin, apres):
        raise ValueError("CamemBERT rechargé différent sur le lot de validation.")
    bilan["rechargement_verifie"] = True
    terminer(art, rep, bilan, debut)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["head", "finetune"], required=True)
    parser.add_argument("--mode", choices=["smoke", "quick"], default="smoke")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--offline", action="store_true", help="Utiliser uniquement les poids locaux")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Le nombre d'époques doit être positif.")
    entrainer(args.method, args.mode, args.epochs, args.offline)
