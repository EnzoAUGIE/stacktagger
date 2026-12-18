# StackTagger

Suggestion automatique de tags Stack Overflow à partir du seul titre d'une question, et recherche de questions déjà posées qui lui ressemblent. Ce glossaire fixe le vocabulaire commun au code, aux tests, aux rapports et aux agents.

## Langage

### Données

**Question** :
Un post Stack Overflow identifié par son `post_id`. C'est l'unité de base du projet : on compte, on découpe et on évalue en questions, jamais en lignes du CSV.
_Éviter_ : post, ligne, exemple, sample

**Titre** :
Le texte court (15 à 150 caractères) qui résume une **Question**. C'est la seule entrée des modèles.
_Éviter_ : texte, body, phrase

**Tag** :
Un mot-clé attribué par l'auteur à une **Question** (de 1 à 5 par question, 682 distincts avec `null`, 681 sans, jeu historique). Il est écrit tel quel, ponctuation comprise (`c#`, `c++`, `.net`, `asp.net-mvc`).
_Éviter_ : catégorie, mot-clé, classe

**Position du tag** :
Le rang (0 à 4) d'un **Tag** dans la liste saisie par l'auteur. Il fixe l'ordre des **Tags** d'une **Question**.
_Éviter_ : index, ordre

**Tag `null`** :
Un vrai **Tag** nommé littéralement « null » (4 **Questions** du jeu historique). C'est une valeur à conserver, pas une donnée manquante.
_Éviter_ : valeur manquante, NaN

**Format long** :
La forme brute du CSV, avec une ligne par couple (**Question**, **Tag**).
_Éviter_ : format brut

**Format large** :
La forme de travail, avec une ligne par **Question** : `post_id`, **Titre**, liste ordonnée de ses **Tags**.
_Éviter_ : table pivotée, dataset (trop vague)

### Jeux de données et générations

**Jeu historique** :
`stackoverflow_posts.csv` (questions d'environ 2009, source `historical`). Tous les chiffres de ce glossaire qui ne précisent rien le concernent.
_Éviter_ : jeu v1, ancien jeu

**Jeu récent** :
`stackoverflow_questions.csv` (source `recent`, identifiants `r-<n>`, `n` étant le rang de la ligne dans le fichier). Lecture seule, ouvert une seule fois pour mesurer la **Dérive**.
_Éviter_ : nouveau jeu, jeu v2

**Dérive** :
La baisse de la **Métrique principale** d'un modèle entre son **Test** d'origine et le **Jeu récent**, à **Seuils par tag** inchangés.
_Éviter_ : drift (en prose française), dégradation

**Faux positif hors espace** :
Une **Prédiction** non vide pour une **Question hors espace** du **Jeu récent**.
_Éviter_ : fausse alerte

**Négatif** :
Une **Question hors espace** du **Jeu récent** que le **Split** de la génération `v2` inclut, avec un ensemble de **Labels** vide : le modèle apprend qu'une **Prédiction** n'est parfois pas attendue. Le taux de **Faux positifs hors espace** se mesure sur les **Négatifs** du **Test récent**.
_Éviter_ : exemple négatif (ambigu avec un tag absent), question rejetée

**Génération** :
`v1` (entraînée sur le **Jeu historique**) ou `v2` (**Jeu historique** et **Jeu récent**). On ne dit pas « version de modèle ».
_Éviter_ : version, release

**Test récent** :
Le **Test** de la génération `v2`, formé uniquement de questions du **Jeu récent** : ses **Questions étiquetées** et les **Négatifs** de la part test. Les métriques se calculent sur les **Questions étiquetées** ; les **Négatifs** servent au taux de **Faux positifs hors espace**.
_Éviter_ : test v2 (ambigu avec la génération)

**Test v1 (informatif, déjà consulté)** :
Le **Test** de la génération `v1` quand il sert à évaluer un modèle `v2` : il a déjà été ouvert, son score est donné à titre d'information.
_Éviter_ : test historique

**Ouverture unique** :
Le fait qu'un **Test** ne serve qu'à une seule exécution d'évaluation.
_Éviter_ : test jeté

### Espace de labels

**Espace de labels** :
La liste ordonnée des **Tags** que les modèles savent prédire : les 30 **Tags** les plus fréquents (le **Top-30**). Elle est figée une fois pour toutes et partagée par tous les modèles.
_Éviter_ : vocabulaire, classes, top-k (ambigu)

**Top-30** :
Le contenu de l'**Espace de labels**, c'est-à-dire les 30 **Tags** les plus fréquents (du plus fréquent, `c#`, aux moins fréquents, à 55 occurrences, jeu historique).
_Éviter_ : top-k (réservé au nombre de suggestions et aux métriques de classement)

**Label** :
Un **Tag** qui appartient à l'**Espace de labels**. Les **Labels** d'une **Question** sont ses **Tags** restreints au **Top-30**.
_Éviter_ : étiquette, cible

**Tag rare** :
Un **Tag** hors de l'**Espace de labels** (651 **Tags** du jeu historique). Il n'est jamais prédit.
_Éviter_ : tag de longue traîne, tag inconnu

**Question étiquetée** :
Une **Question** qui possède au moins un **Label** (3 573 **Questions** du jeu historique). Seules ces **Questions** servent à l'entraînement et à l'évaluation.
_Éviter_ : question valide, question filtrée

**Question hors espace** :
Une **Question** qui n'a que des **Tags rares** (1 036 **Questions** du jeu historique). En `v1`, elle n'apparaît dans aucun **Split** ; en `v2`, seuls les **Négatifs**, **Questions hors espace** du **Jeu récent**, entrent dans le **Split**, avec un ensemble de **Labels** vide. Les autres sont exclues de l'entraînement et de l'évaluation, mais restent dans l'**Index de similarité**.
_Éviter_ : question rejetée, question non labellisée

### Découpage

**Split** :
La partition unique des **Questions étiquetées** en **Train**, **Val** et **Test** (70 / 15 / 15), faite au niveau de la **Question** et partagée par tous les modèles.
_Éviter_ : fold, découpe, partition (seule)

**Train** :
La part du **Split** sur laquelle les modèles apprennent.
_Éviter_ : jeu d'apprentissage

**Val** :
La part du **Split** qui sert à tout réglage : hyperparamètres, **Seuils par tag**, arrêt anticipé.
_Éviter_ : dev, jeu de tuning

**Test** :
La part du **Split** réservée à l'évaluation finale. On ne s'en sert qu'une fois, pour le **Rapport comparatif**, et jamais pour régler quoi que ce soit.
_Éviter_ : holdout, jeu d'évaluation (ambigu avec Val)

**Fuite** :
La présence d'une même **Question** dans deux parts du **Split**, ou l'usage du **Test** pour un réglage.
_Éviter_ : contamination, leak

### Prédiction

**Score** :
La probabilité estimée par un modèle qu'un **Label** s'applique à un **Titre**, entre 0 et 1. Un modèle produit un **Score** par **Label**.
_Éviter_ : proba, confiance, logit

**Seuil par tag** :
La valeur propre à chaque **Label**, réglée sur **Val**, à partir de laquelle un **Score** devient une **Prédiction**.
_Éviter_ : cutoff, seuil global

**Prédiction** :
L'ensemble des **Labels** dont le **Score** atteint leur **Seuil par tag**. Il peut être vide.
_Éviter_ : sortie, résultat

**Classement** :
Les **Labels** triés par **Score** décroissant, sans aucun seuil.
_Éviter_ : ranking (en prose française), tri

**Suggestion** :
Les premiers **Labels** du **Classement** montrés à l'utilisateur (5 par défaut), chacun avec son **Score** et l'indication qu'il atteint ou non son **Seuil par tag**.
_Éviter_ : recommandation, top-k (sauf comme nom de paramètre)

### Évaluation

**Métrique principale** :
Le micro-F1 sur le **Test**, calculé à partir des **Prédictions**. Il départage les modèles hors égalité statistique ; quand leurs IC95 se recouvrent, on applique le critère de l'[ADR 0005](docs/adr/0005-critere-de-recommandation-de-mise-en-prod.md) : P@1, puis R@3, puis la latence.
_Éviter_ : score (ambigu avec **Score**), accuracy

**Métriques de classement** :
Les métriques calculées sur le **Classement**, sans seuil : Precision@1, Precision@3, Recall@3 et LRAP.
_Éviter_ : métriques top-k

**Plancher** :
La performance du modèle naïf (M0), en dessous de laquelle un modèle n'apporte rien.
_Éviter_ : baseline (réservé à M1, la baseline Data Science)

**Baseline** :
Le modèle Data Science de référence (M1, TF-IDF + linéaire), que le modèle Deep Learning doit battre.
_Éviter_ : modèle de référence, benchmark

**Seuil de non-régression** :
Le micro-F1 minimal sur **Val** que la **Baseline** doit atteindre pour que la CI passe (0,58).
_Éviter_ : seuil (seul, ambigu avec **Seuil par tag**)

**Rapport comparatif** :
Le document généré qui compare tous les modèles sur le même **Test**, avec les mêmes métriques. Tous ses chiffres viennent de fichiers de métriques produits par le code.
_Éviter_ : benchmark, tableau de résultats

### Recherche

**Index de similarité** :
L'ensemble des **Titres** de toutes les **Questions** (4 609 du jeu historique, **Questions hors espace** comprises), représentés de façon à pouvoir retrouver les plus proches d'un nouveau **Titre**.
_Éviter_ : base vectorielle, corpus

**Question similaire** :
Une **Question** de l'**Index de similarité** proche d'un **Titre** saisi, renvoyée avec un score de similarité. C'est un **Doublon** potentiel.
_Éviter_ : voisin, résultat de recherche

**Doublon** :
Une **Question** qui pose le même problème qu'une **Question** existante. L'utilisateur l'évite grâce aux **Questions similaires**.
_Éviter_ : duplicate

**Tag-overlap@5** :
La part des 5 **Questions similaires** d'une **Question** du **Test** qui partagent au moins un **Tag** avec elle.
_Éviter_ : précision de recherche

### Service

**Mode dégradé** :
L'état du service quand un modèle attendu est absent : le service démarre quand même avec les modèles disponibles et signale l'absence.
_Éviter_ : panne partielle, fallback

**Réveil** :
Le premier accès à un service mis en veille faute de trafic : l'hébergeur le redémarre, puis le service recharge ses modèles. L'utilisateur attend environ une minute ou plus et peut relancer.
_Éviter_ : démarrage à froid (dans l'interface), panne

**Parité** :
L'accord entre deux façons d'exécuter le même encodeur (deux moteurs d'encodage), mesuré sur **Val** : embeddings, **Métrique principale** de **Val** et **Tag-overlap@5**. Elle autorise ou non à servir l'une à la place de l'autre.
_Éviter_ : équivalence, validation

**Lot de titres** :
Ensemble de 1 à `max_batch_titles` **Titres** soumis en une fois, par JSON ou par fichier ; chaque **Titre** reçoit sa **Suggestion**.
_Éviter_ : batch (en prose), fichier (le fichier n'est qu'un transport)

## Relations

- Une **Question** a un **Titre** et de 1 à 5 **Tags**, ordonnés par **Position du tag**.
- Les **Labels** d'une **Question** sont ses **Tags** qui appartiennent au **Top-30**. Une **Question étiquetée** a au moins un **Label**, une **Question hors espace** n'en a aucun.
- Le **Split** ne contient que des **Questions étiquetées**. L'**Index de similarité** contient toutes les **Questions**.
- Un modèle transforme un **Titre** en un **Score** par **Label**. Les **Seuils par tag** transforment ces **Scores** en **Prédiction**, et le tri des **Scores** donne le **Classement**, dont la tête forme la **Suggestion**.

## Exemple de dialogue

> **Dev :** « La question 2002570 n'a que le tag `null`. Elle est dans le **Split** ? »
> **Expert du domaine :** « Non. `null` est un vrai **Tag**, on le garde au chargement, mais c'est un **Tag rare**. Comme cette question n'a aucun **Label**, c'est une **Question hors espace** : elle n'apparaît ni dans **Train**, ni dans **Val**, ni dans **Test**, mais on peut la retrouver comme **Question similaire**. »
> **Dev :** « Et si un modèle ne dépasse aucun **Seuil par tag** pour un titre ? »
> **Expert du domaine :** « Alors sa **Prédiction** est vide, et c'est compté comme tel dans la **Métrique principale**. La **Suggestion** affiche quand même la tête du **Classement**, en indiquant qu'aucun tag n'atteint son seuil. »

## Ambiguïtés signalées

- « top-k » désignait trois choses : la taille de l'**Espace de labels** (30, clé `labels.top_k` de la config), le nombre de tags d'une **Suggestion** (paramètre `top_k` de l'API, 5 par défaut) et le k des **Métriques de classement** (@1, @3). En prose, on dit **Top-30**, **Suggestion** et **Métriques de classement**. « top_k » ne reste que comme nom de paramètre technique.
- « baseline » désignait à la fois M0 et M1 : **Baseline** = M1, **Plancher** = M0.
- « seuil » seul est ambigu : dire **Seuil par tag** ou **Seuil de non-régression**.
