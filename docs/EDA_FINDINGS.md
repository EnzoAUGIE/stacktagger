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
