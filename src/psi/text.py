"""E04. Texte commun à l'apprentissage et à la prédiction."""
import hashlib
import html
import re
import unicodedata

import pandas as pd


# Une liste fermée évite d'effacer des expressions comme « <2 jours ».
BALISE = re.compile(
    r"</?(?:p|br|div|span|b|strong|i|em|u|s|a|ul|ol|li|blockquote|h[1-6]|hr|table|tr|td|th|img|sup|sub)"
    r"(?=[\s/>])(?:[^>\"']|\"[^\"]*\"|'[^']*')*>", re.IGNORECASE
)

# Seuls ces mots courants du domaine peuvent apparaître dans les tableaux publics.
MOTS_PUBLICS = set("""
accueil accès accessible administration administratif administratifs adresse aide agent agents
agréable aimable attente attend attendu aucun aucune aucune bien bon bonne carte changement
clair claire compliqué compliquée compte contact contacter correctement courrier demande demandes
démarche démarches délai délais difficulté difficultés disponible document documents dossier
dossiers droit droits efficace efficacité email envoi espace explication explications facile
formulaire formulaires guichet impossible information informations internet jamais ligne long
longue mail merci message messages mois numérique obtenir pas patience personne personnel
positif possible problème problèmes rapide rapidement reçu recevoir remboursement rendez
renseignements réponse réponses répondu réactivité satisfait satisfaite satisfaction service
services simple simplicité site situation suivi téléphone téléphonique toujours traitement
traité très utile usager usagers vous
""".split())


def nettoyer_partie(valeur):
    if pd.isna(valeur):
        return ""
    texte = html.unescape(str(valeur))
    texte = BALISE.sub(" ", texte)
    texte = unicodedata.normalize("NFC", texte)
    return " ".join(texte.split())


def build_text(title, description):
    titre = nettoyer_partie(title)
    recit = nettoyer_partie(description)
    if titre and recit:
        return titre + "\n\n" + recit
    return titre or recit


def empreinte(texte):
    return hashlib.sha256(texte.encode("utf-8")).hexdigest()


def groupe_texte(texte):
    cle = " ".join(texte.casefold().split())
    return empreinte(cle)
