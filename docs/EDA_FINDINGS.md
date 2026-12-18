# EDA préliminaire — `stackoverflow_posts.csv`

> Analyse faite avant le lancement du projet, pour que le PRD repose sur des chiffres réels.
> Les agents doivent **reproduire et compléter** ces résultats dans `notebooks/01_eda.ipynb`, pas les recopier aveuglément.

## 1. Structure brute

| Élément | Valeur |
|---|---|
| Lignes | 9 999 |
| Colonnes | `post_id` (int), `tag_name` (str), `tag_id` (int), `tag_position` (int 0–4), `title` (str) |
| Format | **long** : 1 ligne = 1 couple (question, tag) |
| Questions uniques (`post_id`) | **4 609** |
| Titres uniques | 4 608 (1 seul titre en double : "Help with SELECT statement", 2 posts distincts) |
| Doublons (ligne entière / couple post-tag) | 0 / 0 |
| `tag_name` ↔ `tag_id` | bijection stricte (1 id par tag, 1 tag par id) |
| Plage `post_id` | 1 987 528 → 2 008 043 (questions de ~2009 : iPhone, Flex, ASP.NET…) |
| Langue | anglais |

### ⚠️ Piège de chargement
Le tag **`null`** existe réellement (4 lignes). `pd.read_csv` le transforme en `NaN` par défaut.
→ Charger **obligatoirement** avec `pd.read_csv(path, keep_default_na=False)` et couvrir ce cas par un test unitaire.

## 2. Texte

| Statistique | Caractères | Mots |
|---|---|---|
| Moyenne | 49,4 | 8,1 |
| Médiane | 47 | 8 |
| Min / Max | 15 / 150 | 1 / 28 |

→ Titres très courts : `max_length = 48` tokens suffit largement pour un Transformer.

## 3. Labels (tags)

- **682 tags distincts** en comptant `null` (**681** sans lui), très longue traîne ; seuls **55 tags** ont ≥ 30 occurrences.
- Tags par question : 1 → 1 323 · 2 → 1 727 · 3 → 1 104 · 4 → 365 · 5 → 90.
- `tag_position` : 0 → 4 579 · 1 → 3 245 · 2 → 1 566 · 3 → 503 · 4 → 106.

### Couverture selon le nombre de tags retenus

| Top-K tags | Fréquence du K-ième | Questions couvertes | % |
|---|---|---|---|
| 10 | 190 | 2 599 | 56,4 % |
| 20 | 90 | 3 272 | 71,0 % |
| **30** | **55** | **3 573** | **77,5 %** |
| 50 | 33 | 3 847 | 83,5 % |

### Top-30 retenu (décision du PRD)
c# 505 · php 469 · java 361 · javascript 268 · iphone 248 · python 233 · .net 232 · asp.net 229 · jquery 221 · c++ 190 · html 163 · mysql 155 · sql 135 · objective-c 119 · asp.net-mvc 110 · c 106 · ruby-on-rails 105 · css 100 · android 98 · sql-server 90 · wpf 86 · django 71 · ruby 68 · ajax 62 · vb.net 61 · xml 61 · regex 59 · database 56 · apache-flex 55 · actionscript-3 55

Après filtrage sur ce top-30 : **3 573 questions**, **1,335 label/question** (1 → 2 540 · 2 → 890 · 3 → 123 · 4 → 18 · 5 → 2).

### Co-occurrences les plus fréquentes (dans le top-30)
(.net, c#) 104 · (mysql, php) 71 · (iphone, objective-c) 71 · (javascript, jquery) 71 · (asp.net, c#) 67 · (css, html) 39 · (html, javascript) 36 · (c#, wpf) 33 · (mysql, sql) 30 · (javascript, php) 27

→ Tags fortement hiérarchiques / corrélés : à montrer en heatmap, et à discuter dans l'analyse d'erreurs.

## 4. Baseline éclair (sanity check, NON optimisée)

Protocole : top-30, split aléatoire 80/20 (seed 42, **non stratifié**), TF-IDF mots (1-2) + caractères `char_wb` (2-5), One-vs-Rest LogisticRegression (C=10, `class_weight="balanced"`).

| Seuil | micro-F1 | macro-F1 |
|---|---|---|
| 0,3 | 0,561 | 0,574 |
| 0,4 | 0,579 | 0,590 |
| 0,5 | 0,586 | 0,591 |

| Ranking | Valeur |
|---|---|
| Precision@1 | 0,629 |
| Precision@3 | 0,300 (plafond théorique ≈ 1,335/3 = 0,445) |
| Recall@3 | 0,703 |
| Latence CPU (1 titre, M-series/Linux) | ~4,7 ms |

→ Ordre de grandeur attendu pour la baseline propre : **micro-F1 ≈ 0,58–0,63**. DistilBERT devrait viser **+3 à +8 points**, sans garantie vu la petite taille du jeu (≈ 2 500 titres en train). Un résultat « BERT ≈ baseline » est **acceptable et à argumenter** (coût/latence vs gain).

## 5. Jeu récent (stackoverflow_questions.csv)

<!-- BEGIN:recent-dataset -->
Généré par `make drift-report` depuis `reports/drift_recent.json`, ne pas éditer (mesure du 2026-12-18T09:53:24Z, commit fbe108c). Source des chiffres : `reports/drift_recent.json`.

### Chiffres bruts

| Indicateur | Valeur |
|---|---|
| Lignes de données lues | 4000 |
| Questions retenues | 4000 |
| Questions écartées (titre vide) | 0 |
| BOM UTF-8 présent | oui |
| Tags distincts | 3859 |
| Tags distincts hors `null` | 3858 |
| Affectations de tags | 13066 |
| Tags par question (moyenne) | 3.27 |
| Tags par question (répartition 0 à 5) | 0 → 0 · 1 → 0 · 2 → 1158 · 3 → 1275 · 4 → 910 · 5 → 657 |
| Occurrences du tag `null` | 1 |
| Tags modifiés par la normalisation | 0 |
| Doublons de tags supprimés | 0 |
| Titre, caractères (moyenne · médiane · min · max) | 72.2 · 69.0 · 15.0 · 150.0 |
| Titre, mots (moyenne · médiane · min · max) | 11.4 · 11.0 · 2.0 · 30.0 |
| Titres en double dans le jeu récent | 0 |
| Titres communs avec le jeu historique (4609 questions) | 0 |
| Titres communs, sans tenir compte de la casse | 0 |
| Questions avec au moins un tag du Top-30 v1 | 2310 |
| Questions sans aucun tag du Top-30 v1 (hors espace) | 1690 |
| Labels du Top-30 par question étiquetée (moyenne) | 1.16 |
| Labels du Top-30 par question étiquetée (répartition) | 1 → 1983 · 2 → 285 · 3 → 41 · 4 → 1 · 5 → 0 |

### Fréquence des 30 tags dans les deux jeux

Part = questions portant le tag / questions du jeu.

| Tag | Historique (questions) | Historique (part) | Récent (questions) | Récent (part) | Écart (points) |
|---|---|---|---|---|---|
| `c#` | 505 | 11.0 % | 226 | 5.7 % | -5.3 |
| `php` | 469 | 10.2 % | 80 | 2.0 % | -8.2 |
| `java` | 361 | 7.8 % | 204 | 5.1 % | -2.7 |
| `javascript` | 268 | 5.8 % | 252 | 6.3 % | +0.5 |
| `iphone` | 248 | 5.4 % | 2 | 0.1 % | -5.3 |
| `python` | 233 | 5.1 % | 584 | 14.6 % | +9.5 |
| `.net` | 232 | 5.0 % | 36 | 0.9 % | -4.1 |
| `asp.net` | 229 | 5.0 % | 14 | 0.4 % | -4.6 |
| `jquery` | 221 | 4.8 % | 10 | 0.2 % | -4.5 |
| `c++` | 190 | 4.1 % | 339 | 8.5 % | +4.4 |
| `html` | 163 | 3.5 % | 157 | 3.9 % | +0.4 |
| `mysql` | 155 | 3.4 % | 20 | 0.5 % | -2.9 |
| `sql` | 135 | 2.9 % | 80 | 2.0 % | -0.9 |
| `objective-c` | 119 | 2.6 % | 6 | 0.1 % | -2.4 |
| `asp.net-mvc` | 110 | 2.4 % | 1 | 0.0 % | -2.4 |
| `c` | 106 | 2.3 % | 175 | 4.4 % | +2.1 |
| `ruby-on-rails` | 105 | 2.3 % | 18 | 0.4 % | -1.8 |
| `css` | 100 | 2.2 % | 144 | 3.6 % | +1.4 |
| `android` | 98 | 2.1 % | 169 | 4.2 % | +2.1 |
| `sql-server` | 90 | 2.0 % | 42 | 1.1 % | -0.9 |
| `wpf` | 86 | 1.9 % | 10 | 0.2 % | -1.6 |
| `django` | 71 | 1.5 % | 25 | 0.6 % | -0.9 |
| `ruby` | 68 | 1.5 % | 19 | 0.5 % | -1.0 |
| `ajax` | 62 | 1.3 % | 5 | 0.1 % | -1.2 |
| `vb.net` | 61 | 1.3 % | 12 | 0.3 % | -1.0 |
| `xml` | 61 | 1.3 % | 13 | 0.3 % | -1.0 |
| `regex` | 59 | 1.3 % | 19 | 0.5 % | -0.8 |
| `database` | 56 | 1.2 % | 18 | 0.4 % | -0.8 |
| `actionscript-3` | 55 | 1.2 % | 0 | 0.0 % | -1.2 |
| `apache-flex` | 55 | 1.2 % | 0 | 0.0 % | -1.2 |

### Vocabulaire

#### Tags du Top-30 v1 disparus (aucune question récente)

`actionscript-3`, `apache-flex`.

#### Tags émergents (20 premiers, absents du jeu historique)

| Tag | Questions récentes | Part sur 4000 questions |
|---|---|---|
| `best-practices` | 190 | 4.8 % |
| `advice` | 116 | 2.9 % |
| `flutter` | 75 | 1.9 % |
| `vs-code` | 71 | 1.8 % |
| `rust` | 64 | 1.6 % |
| `language-lawyer` | 61 | 1.5 % |
| `apache-iotdb` | 59 | 1.5 % |
| `kotlin` | 59 | 1.5 % |
| `swift` | 58 | 1.5 % |
| `time-series` | 52 | 1.3 % |
| `swiftui` | 51 | 1.3 % |
| `spring-boot` | 49 | 1.2 % |
| `typescript` | 47 | 1.2 % |
| `python-typing` | 42 | 1.1 % |
| `tooling-recommendation` | 42 | 1.1 % |
| `angular` | 41 | 1.0 % |
| `ggplot2` | 37 | 0.9 % |
| `dolphindb` | 33 | 0.8 % |
| `reactjs` | 33 | 0.8 % |
| `docker` | 30 | 0.8 % |

#### Top-30 du jeu récent contre Top-30 v1

- Tags communs : 11.
- Seulement dans le Top-30 récent : `best-practices`, `r`, `advice`, `ios`, `flutter`, `vs-code`, `postgresql`, `rust`, `language-lawyer`, `windows`, `apache-iotdb`, `kotlin`, `swift`, `excel`, `node.js`, `time-series`, `swiftui`, `linux`, `spring-boot`.
- Seulement dans le Top-30 v1 : `iphone`, `.net`, `asp.net`, `jquery`, `mysql`, `objective-c`, `asp.net-mvc`, `ruby-on-rails`, `sql-server`, `wpf`, `django`, `ruby`, `ajax`, `vb.net`, `xml`, `regex`, `database`, `actionscript-3`, `apache-flex`.
<!-- END:recent-dataset -->
