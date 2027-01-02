# V1 · Préparation locale et déploiement manuel

Le dépôt de développement reste la source du code. La préparation produit deux racines autonomes à examiner séparément. Utiliser un dépôt GitHub **privé** par contexte et n’y placer que les fichiers approuvés. Le code de développement, les environnements de test, le CSV, les splits et le Parquet textuel restent hors de ces dépôts.

## 1. Préparer sur Windows

Depuis la racine, avec les ressources de référence restaurées selon le [guide local](reproduction.md) et le Python 3.14 de la V1 :

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip check
python scripts/prepare_deploy.py --nom v1-candidate
$lot = (Resolve-Path dist/deploy/v1-candidate).Path
Import-Csv "$lot/inventaire.csv" | Format-Table destination,chemin,octets,sensibilite
Get-Content "$lot/revue-confidentialite.json"
foreach ($item in (Import-Csv "$lot/inventaire.csv")) {
    $path = Join-Path (Join-Path $lot $item.destination) $item.chemin
    if ((Get-FileHash -LiteralPath $path).Hash -ne $item.sha256) { throw "Copie différente : $path" }
}
$recette = Join-Path $env:TEMP ('psi-tests-' + [guid]::NewGuid())
python -m pytest -q -p no:cacheprovider --basetemp $recette
git diff --check
git status --short
```

Le nom du lot doit être neuf. Pour préparer un jeu fictif, utiliser un `PSI_ROOT` fictif déjà préparé selon le parcours B de reproduction et un autre `--nom`. Le script n’entraîne rien. Les deux racines générées sont `backend/` et `frontend/`. Conserver l’inventaire et la revue de confidentialité en dehors des racines à publier. La préparation s’arrête si les fichiers de provenance ou l’un des poids ne concordent pas.

Le fichier principal `requirements.txt` reste la référence pour travailler sur tout le projet. Les anciens profils API/app servent toujours à la démonstration Windows. Les courtes listes sous `deployment/` indiquent les paquets directs de chaque hébergeur. La préparation reprend les versions validées dans `constraints-windows.txt` pour écrire les deux véritables `requirements.txt`. Aucune installation éditable, aucun import depuis un dossier parent et aucun chemin Windows ne sont nécessaires dans ces deux racines.

## 2. Décider quelles ressources distribuer

| Destination | À examiner avant toute copie vers GitHub |
|---|---|
| Backend privé | Manifeste actif original et deux joblib du run classique. Les vectoriseurs contiennent du vocabulaire appris. Examiner sa sensibilité localement. Les poids restent dans `artifacts/`, à l’extérieur de tout répertoire statique. |
| Frontend privé | Projection sous `data/processed/experiences.parquet`, métadonnées de présentation sous `artifacts/`, mesures et matrices agrégées sous `reports/`. Examiner aussi les libellés de catégories, métadonnées et possibilités de recoupement par les filtres. |

**Décision préalable sur la confidentialité.** La projection conserve la granularité nécessaire aux filtres exacts. Sa clé est un numéro propre à la projection. Elle exclut les identifiants sources, récits, titres, tags et dates de réponse individuelles. La présence d’une réponse et le délai restent disponibles. La combinaison date de publication × organisme × région × canaux isole de nombreux avis. Une personne ayant accès à l’application peut également interroger des cellules très petites. Un dépôt privé ne résout pas ce risque pour une interface publique. Réserver la démonstration réelle à des lecteurs autorisés jusqu’à la revue. Si la revue refuse cette granularité, utiliser le parcours fictif, ou valider séparément une diffusion agrégée par mois avec regroupement/suppression des petites cellules ; les décomptes par jour et certaines intersections changeraient.

La source est la DITP, Services Publics+. L’interface indique le lien source, le caractère indépendant et les bornes du snapshot. La Licence Ouverte 2.0 demande l’attribution et la date de mise à jour des informations réutilisées. Avant diffusion, confirmer la date exacte du snapshot auprès de sa provenance ; le dernier jour de publication d’un témoignage n’établit pas cette date. [Jeu officiel](https://www.data.gouv.fr/datasets/liste-des-experiences-partagees-par-les-usagers) · [Licence](https://github.com/etalab/licence-ouverte/blob/master/LO.md)

## 3. Publication GitHub après votre revue

Pour le dépôt de développement, revoir et sélectionner explicitement le script, les deux profils, l’exemple de secrets, les changements API/client, les textes d’attribution, les contraintes, les tests et la documentation. Garder la modification locale préexistante de `.gitignore` séparée. Par exemple :

```powershell
git add -- scripts/prepare_deploy.py deployment tests/test_deployment.py api/main.py app/api_client.py app/main.py app/views/analyse.py constraints-windows.txt requirements.txt README.md docs/deployment_v1.md docs/bilan_E13.md
git diff --cached --stat
git diff --cached
# Après approbation personnelle
git commit -m "E13 : préparer les deux contextes de déploiement V1"
git push origin coding
```

Pour chaque destination, créer vous-même un dépôt privé vide puis le cloner **hors du dossier de développement**. Copier depuis le lot uniquement les fichiers examinés. Une méthode consiste à dupliquer localement `inventaire.csv`, mettre `approuvé` dans la colonne `revue` des seuls fichiers autorisés, puis utiliser le code suivant par destination. Garder l’inventaire original intact et contrôler les SHA avant copie. Utiliser un clone propre pour éviter de conserver d’anciennes ressources.

```powershell
$role = 'backend' # puis refaire pour frontend
$clone = (Resolve-Path (Read-Host 'Dossier du clone privé de cette destination')).Path
$revue = Import-Csv (Read-Host 'Chemin de la copie annotée de l’inventaire')
foreach ($i in ($revue | Where-Object { $_.destination -eq $role -and $_.revue -eq 'approuvé' })) {
    $src = Join-Path (Join-Path $lot $role) $i.chemin
    if ((Get-FileHash -LiteralPath $src).Hash -ne $i.sha256) { throw $i.chemin }
    $dst = Join-Path $clone $i.chemin
    New-Item -ItemType Directory -Force -Path (Split-Path $dst) | Out-Null
    Copy-Item -LiteralPath $src -Destination $dst
    git -C $clone add -- $i.chemin
}
git -C $clone diff --cached --stat
# Seulement après revue
git -C $clone commit -m "Préparer la V1 revue"
git -C $clone push origin HEAD
```

## 4. FastAPI sur Vercel, en premier

Créer le projet avec votre compte Vercel et importer le dépôt backend privé. Choisir le preset **FastAPI**, Root Directory **.**, branche correspondant à la révision approuvée. Le point d’entrée explicite est `main:app` dans `pyproject.toml`. Il importe l’ASGI d’`api/main.py`. `.python-version` demande **3.14**. Laisser Vercel installer le `requirements.txt` racine, sans commande de build, serveur Uvicorn permanent, rewrite ou répertoire de sortie personnalisé. Les deux poids et le manifeste doivent figurer dans cette même révision. La fonction utilise le système de fichiers du bundle en lecture. [FastAPI sur Vercel](https://vercel.com/docs/frameworks/backend/fastapi) · [Runtime Python](https://vercel.com/docs/functions/runtimes/python)

Définir **PSI_API_KEY** dans les variables secrètes du projet et des environnements autorisés. Générer une valeur aléatoire forte dans votre gestionnaire de secrets, puis utiliser la même valeur dans Streamlit. Le point d’entrée généré exige cette configuration. Par défaut `PSI_ROOT` désigne la racine du backend ; aucune valeur n’est nécessaire dans la console. Laisser les protections CORS/XSRF usuelles. Configurer les contrôles d’accès, budgets, alertes et protections contre l’abus disponibles pour votre plan. Une clé partagée protège l’accès direct aux prédictions ; un formulaire ouvert aux visiteurs peut encore consommer le quota.

Le plan Hobby avec Fluid Compute annonce 2 Go de mémoire, une durée maximale de 300 s et une limite Python de 500 Mo non compressés. Consulter les conditions du plan pour votre usage. L’estimation locale est dans le [bilan](bilan_E13.md). Mesurer ensuite le bundle construit, le démarrage à froid et les invocations. Si le build dépasse la limite, examiner la liste des fichiers et des dépendances installées. En cas d’indisponibilité des versions Linux, suspendre la publication. Si `/ready` renvoie 503, contrôler la clé configurée, la casse des chemins, le manifeste et les deux SHA. [Limites Vercel](https://vercel.com/docs/functions/limitations)

Après votre déploiement, relever l’URL HTTPS réelle dans Vercel. Pour la recette, disposer de la clé dans la variable d’environnement de votre terminal privé puis exécuter :

```powershell
$url = (Read-Host 'URL HTTPS du backend Vercel').TrimEnd('/')
if (([uri]$url).Scheme -ne 'https') {throw 'HTTPS requis'}
Invoke-RestMethod "$url/health"
Invoke-RestMethod "$url/ready" # version attendue : e09-d428f41ec33e
$headers = @{'X-API-Key'=$env:PSI_API_KEY}
$body = @{title='Accueil fictif'; description='L’accueil a été aimable mais je reste sans réponse.'} | ConvertTo-Json
foreach ($route in @('predict','predict?explain=true')) {
    Invoke-RestMethod "$url/$route" -Method Post -Headers $headers -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
}
```

Vérifier six classes, version, avertissements et, pour la seconde route, explication cohérente. Un appel de prédiction sans clé doit recevoir 401. Contrôler aussi `/docs` et `/openapi.json`. Éviter les valeurs de clé dans les URL, captures et journaux.

## 5. Streamlit Community Cloud

Connecter votre compte GitHub au dépôt **frontend** approuvé. Sélectionner la branche voulue, Root Directory logique **.**, fichier principal **app/main.py**. Dans *Advanced settings*, choisir Python **3.14**. Le seul fichier de dépendances détectable est à la racine du contexte. Le thème généré laisse la plateforme gérer le port et l’adresse réseau. Le monorepo de développement conserve sa liaison locale à la boucle locale. [Dépendances et priorité de détection](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies) · [Configuration et version Python](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

Dans *Secrets*, reprendre les trois clés de `.streamlit/secrets.toml.example`. Renseigner `PSI_API_URL` avec l’URL HTTPS Vercel, `PSI_API_KEY` avec la clé partagée et `PSI_API_TIMEOUT` avec un nombre de secondes, par exemple 30. Les clés TOML de premier niveau sont exposées comme variables d’environnement ; le client lit ces variables. L’exemple n’est pas chargé automatiquement. Garder `PSI_ROOT` absent pour utiliser les ressources du contexte. Le marqueur `app/.psi-cloud` exige URL et clé. Le client transmet la clé dans un en-tête côté serveur. Un délai dépassé déclenche un message ; l’application ne resoumet pas le récit automatiquement.

Examiner les logs de build pour les versions et ceux du runtime pour les fichiers manquants. Vérifier les quatre KPI sans filtre, le téléphone (49 776), l’Île-de-France (37 439), l’intersection (11 660) et octobre–novembre 2026 (6 516). Vérifier les trois exemples fictifs, les métriques de validation et de test sauvegardées, puis la panne et la reprise de l’API si possible. Contrôler les permissions des visiteurs et les informations révélées par les filtres avant de partager une URL avec un recruteur.

## 6. Après votre recette distante

Ajouter au README les URL réellement validées et consigner les versions des deux déploiements. Vérifier que le tag envisagé est libre. Les commandes suivantes sont réservées à l’auteur après validation :

```powershell
git tag -a v1.0.0 -m "V1 validée"
git push origin v1.0.0
```

Créer ensuite la release GitHub avec les notes de recette et les références des deux révisions approuvées. En cas de régression, restaurer sur chaque plateforme le dernier déploiement validé avec sa configuration et son lot de ressources apparié, ou créer un commit de réversion dans le dépôt concerné. Recontrôler `/ready`, les six prédictions et les KPI avant de partager à nouveau.
