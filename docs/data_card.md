# Fiche de données · Expériences Services Publics+

Les usagers publient des témoignages sur leurs démarches auprès des services publics. L’export de la Direction interministérielle de la transformation publique sert ici à étudier les ressentis déclarés et les dimensions de service annotées. L’unité d’analyse est une expérience publiée. [Source officielle](https://www.data.gouv.fr/datasets/liste-des-experiences-partagees-par-les-usagers)

## Périmètre et préparation

Le CSV de référence contient **176 396 lignes et 70 colonnes**. Le projet retient 17 colonnes, supprime trois copies strictes et arbitre les versions d’un même identifiant. Le Parquet final contient **176 384 expériences distinctes et 18 colonnes**. Les dates de publication vont du 22 mars 2019 au 24 décembre 2026. Les 53 colonnes écartées comprennent notamment les pseudonymes, des informations redondantes et des variables étrangères aux objectifs. Le dictionnaire du dépôt décrit les décisions colonne par colonne. [Dictionnaire de sélection](../src/psi/colonnes.csv)

| Variable | Rôle et interprétation |
|---|---|
| `experience_id` | Identifiant texte, préserve les zéros initiaux, rattache les versions |
| `title`, `description` | Seules entrées textuelles du modèle |
| `sentiment` | Ressenti global déclaré, cible à trois classes |
| `accessibility`, `information`, `relationship`, `responsiveness`, `simplicity` | Cinq annotations distinctes, chacune négative, neutre, positive ou manquante |
| `organization`, `region` | Organisme de la typologie principale et région de l’usager |
| `channel`, `business_tags` | Canaux de contact et thèmes métier |
| `created_date`, `published_date` | Dates de rédaction et de publication |
| `status`, `first_response_date` | État du témoignage et première réponse datée |
| `response_delay_days` | Jours calendaires de la publication à la première réponse, zéro inclus |

Le nettoyage normalise les chaînes en Unicode NFC et conserve les absences. Pour un identifiant répété, les différences de statut ou de date de première réponse peuvent être arbitrées si une seule version datée est cohérente. Un identifiant absent, une contradiction de contenu ou une chronologie impossible à départager sont isolés. Un délai négatif ou une date indisponible ne produit pas de délai valide. Les tests couvrent les conflits et les dates invalides sur des cas fictifs.

## Couverture et limites

L’export nettoyé comprend 122 875 ressentis négatifs, 41 242 positifs et 12 267 neutres. La première réponse est datée pour 148 137 avis, avec un délai médian de trois jours. Cet indicateur mesure une prise de contact. L’issue effective de la démarche demeure inconnue.

Un même témoignage peut citer plusieurs canaux, comme 72 826 expériences de cet export. La table dédupliquée expérience–canal permet d’inclure les 49 776 témoignages citant le téléphone sans les compter deux fois dans la sélection. Les volumes des canaux peuvent donc se chevaucher.

Les annotations d’aspect couvrent de 23 633 expériences pour Relation à 123 896 pour Accessibilité. Une annotation manquante laisse ouverte la présence du sujet dans le texte. Les personnes qui témoignent, les démarches concernées et la sélection éditoriale peuvent différer de l’ensemble des usagers. Les comparaisons portent sur les expériences publiées et demandent une lecture des effectifs.

Le CSV, les Parquet et les récits restent locaux. L’interface de démonstration montre des agrégats et des témoignages fictifs. L’empreinte de référence et les chemins de restauration figurent dans le [guide de reproduction](reproduction.md).
