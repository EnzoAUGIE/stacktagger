# Dérive des modèles v1 sur le jeu récent

Généré par `make drift-report` depuis `reports/drift_recent.json`, ne pas éditer (mesure du 2026-12-18T09:53:24Z, commit fbe108c).

## 1. Protocole

- Fichier : `data/raw/stackoverflow_questions.csv` (sha256 `1072583417b51e9758189f91b4c63ebe0d92fc40e9708d8a05304473ace1c249`), lecture seule, ouvert une seule fois.
- Espace de labels : data/processed/labels.json, Top-30 v1, inchangé.
- Seuils : seuils par tag v1, non réajustés.
- Référence : reports/metrics/<m>.json, relus sans recalcul.
- Bootstrap : 1000 tirages, confiance 0.95, seed 42.
- Modèles : `naive`, `tfidf_linear`, `minilm_linear`, `distilbert`.
- Questions récentes : 4000, dont 2310 avec au moins un tag du Top-30 v1 (mesure) et 1690 sans (faux positifs hors espace).

## 2. Test v1 contre jeu récent

| Modèle | micro-F1 Test v1 [IC95] | micro-F1 jeu récent [IC95] | Baisse (points) |
|---|---|---|---|
| `naive` | 0.548 [0.512 ; 0.585] | 0.367 [0.346 ; 0.388] | 18.07 |
| `tfidf_linear` | 0.621 [0.590 ; 0.655] | 0.406 [0.387 ; 0.425] | 21.46 |
| `minilm_linear` | 0.616 [0.589 ; 0.644] | 0.529 [0.513 ; 0.545] | 8.72 |
| `distilbert` | 0.589 [0.555 ; 0.625] | 0.416 [0.397 ; 0.435] | 17.31 |

Une baisse négative est une hausse. Mêmes seuils par tag que sur le Test v1.

| Modèle | macro-F1 v1 → récent (30 labels) | macro-F1 récent (labels présents) | P@1 v1 → récent | R@3 v1 → récent | P@3 récent / plafond | Prédictions vides |
|---|---|---|---|---|---|---|
| `naive` | 0.517 → 0.368 | 0.395 (28 labels) | 0.547 → 0.319 | 0.594 → 0.394 | 0.147 / 0.387 | 0.713 |
| `tfidf_linear` | 0.613 → 0.342 | 0.367 (28 labels) | 0.662 → 0.430 | 0.725 → 0.557 | 0.212 / 0.387 | 0.474 |
| `minilm_linear` | 0.601 → 0.396 | 0.425 (28 labels) | 0.698 → 0.581 | 0.807 → 0.741 | 0.283 / 0.387 | 0.332 |
| `distilbert` | 0.576 → 0.347 | 0.371 (28 labels) | 0.677 → 0.469 | 0.731 → 0.576 | 0.221 / 0.387 | 0.282 |

## 3. Faux positifs hors espace

Questions sans aucun tag du Top-30 v1 : tout tag prédit est un faux positif.

| Modèle | Questions hors espace | Part avec au moins un tag prédit | Tags prédits (moyenne) | Tags les plus prédits (questions) |
|---|---|---|---|---|
| `naive` | 1690 | 0.052 | 0.054 | `android` (16), `database` (14), `.net` (9), `sql` (8), `asp.net` (7), `iphone` (7), `python` (6), `c` (4), `css` (4), `c++` (3) |
| `tfidf_linear` | 1690 | 0.297 | 0.349 | `c#` (112), `iphone` (50), `asp.net` (46), `.net` (44), `java` (43), `c` (34), `php` (31), `javascript` (28), `html` (26), `objective-c` (25) |
| `minilm_linear` | 1690 | 0.447 | 0.575 | `c++` (132), `.net` (126), `java` (125), `sql` (114), `iphone` (82), `c#` (67), `ruby-on-rails` (54), `javascript` (41), `sql-server` (30), `php` (29) |
| `distilbert` | 1690 | 0.568 | 0.707 | `c#` (347), `asp.net` (156), `c++` (100), `c` (86), `iphone` (81), `java` (72), `php` (62), `android` (43), `.net` (40), `mysql` (33) |

## 4. F1 par tag (Test v1 → jeu récent)

— : label sans question récente (support 0).

| Tag | Support récent | `naive` | `tfidf_linear` | `minilm_linear` | `distilbert` |
|---|---|---|---|---|---|
| `c#` | 226 | 0.429 → 0.241 | 0.520 → 0.299 | 0.535 → 0.496 | 0.527 → 0.354 |
| `php` | 80 | 0.673 → 0.591 | 0.711 → 0.474 | 0.756 → 0.714 | 0.703 → 0.485 |
| `java` | 204 | 0.560 → 0.333 | 0.630 → 0.465 | 0.760 → 0.603 | 0.622 → 0.486 |
| `javascript` | 252 | 0.689 → 0.213 | 0.707 → 0.299 | 0.615 → 0.528 | 0.656 → 0.241 |
| `iphone` | 2 | 0.480 → 0.800 | 0.776 → 0.160 | 0.822 → 0.105 | 0.716 → 0.075 |
| `python` | 584 | 0.600 → 0.395 | 0.691 → 0.450 | 0.644 → 0.612 | 0.679 → 0.485 |
| `.net` | 36 | 0.417 → 0.237 | 0.452 → 0.184 | 0.464 → 0.207 | 0.441 → 0.233 |
| `asp.net` | 14 | 0.431 → 0.167 | 0.571 → 0.136 | 0.615 → 0.174 | 0.432 → 0.070 |
| `jquery` | 10 | 0.764 → 0.462 | 0.772 → 0.242 | 0.659 → 0.140 | 0.807 → 0.333 |
| `c++` | 339 | 0.537 → 0.284 | 0.553 → 0.391 | 0.655 → 0.610 | 0.548 → 0.533 |
| `html` | 157 | 0.500 → 0.316 | 0.538 → 0.467 | 0.567 → 0.489 | 0.488 → 0.407 |
| `mysql` | 20 | 0.649 → 0.308 | 0.682 → 0.213 | 0.739 → 0.333 | 0.571 → 0.262 |
| `sql` | 80 | 0.368 → 0.296 | 0.429 → 0.352 | 0.479 → 0.536 | 0.258 → 0.250 |
| `objective-c` | 6 | 0.364 → 0.286 | 0.500 → 0.194 | 0.467 → 0.500 | 0.500 → 0.150 |
| `asp.net-mvc` | 1 | 0.381 → 0.000 | 0.615 → 0.000 | 0.667 → 0.000 | 0.593 → 0.000 |
| `c` | 175 | 0.615 → 0.411 | 0.516 → 0.465 | 0.343 → 0.451 | 0.581 → 0.455 |
| `ruby-on-rails` | 18 | 0.316 → 0.105 | 0.750 → 0.606 | 0.636 → 0.282 | 0.688 → 0.440 |
| `css` | 144 | 0.500 → 0.453 | 0.560 → 0.483 | 0.634 → 0.737 | 0.522 → 0.505 |
| `android` | 169 | 0.696 → 0.610 | 0.667 → 0.629 | 0.720 → 0.563 | 0.692 → 0.617 |
| `sql-server` | 42 | 0.667 → 0.415 | 0.727 → 0.364 | 0.585 → 0.392 | 0.552 → 0.400 |
| `wpf` | 10 | 0.818 → 0.750 | 0.750 → 0.545 | 0.741 → 0.480 | 0.783 → 0.706 |
| `django` | 25 | 0.778 → 0.611 | 0.842 → 0.571 | 0.842 → 0.556 | 0.800 → 0.615 |
| `ruby` | 19 | 0.706 → 0.480 | 0.588 → 0.417 | 0.476 → 0.519 | 0.533 → 0.385 |
| `ajax` | 5 | 0.706 → 0.800 | 0.556 → 0.400 | 0.273 → 0.500 | 0.333 → 0.667 |
| `vb.net` | 12 | 0.364 → 0.154 | 0.364 → 0.143 | 0.286 → 0.154 | 0.308 → 0.125 |
| `xml` | 13 | 0.667 → 0.783 | 0.667 → 0.727 | 0.737 → 0.606 | 0.750 → 0.562 |
| `regex` | 19 | 0.714 → 0.500 | 0.900 → 0.595 | 0.875 → 0.606 | 0.800 → 0.483 |
| `database` | 18 | 0.125 → 0.048 | 0.125 → 0.000 | 0.308 → 0.000 | 0.182 → 0.074 |
| `actionscript-3` | 0 | 0.000 → — | 0.444 → — | 0.571 → — | 0.545 → — |
| `apache-flex` | 0 | 0.000 → — | 0.778 → — | 0.571 → — | 0.667 → — |

## 5. Fréquence des 30 tags dans les deux jeux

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

## 6. Proposition du seuil X du test de dérive

Méthode : X = ceil(100 × √(h_v1² + h_récent²)) points de micro-F1 pour le modèle de production, où h_v1 et h_récent sont les demi-largeurs des IC95 bootstrap du Test v1 et du jeu récent (échantillons indépendants, même protocole). Une baisse plus grande dépasse le bruit d'échantillonnage des deux mesures.

- Modèle de production : `minilm_linear`.
- Demi-largeur de l'IC95 du Test v1 : 0.0276.
- Demi-largeur de l'IC95 du jeu récent : 0.0158.
- Demi-largeur combinée : 0.0318.
- **X proposé : 4 points de micro-F1.**

| Modèle | Demi-largeur combinée | Baisse observée (points) | Baisse ≤ 4 points |
|---|---|---|---|
| `naive` | 0.0424 | 18.07 | non |
| `tfidf_linear` | 0.0375 | 21.46 | non |
| `minilm_linear` | 0.0318 | 8.72 | non |
| `distilbert` | 0.0395 | 17.31 | non |

Information : l'écart-type entre seeds de la configuration DistilBERT retenue, mesuré sur Val, vaut 0.0034, contre une demi-largeur combinée de 0.0318 pour `minilm_linear`. Il n'entre pas dans X.

Alternatives écartées :

- « baisse observée + marge » : le seuil se validerait lui-même ;
- un nombre rond arbitraire : rien dans les données ne le justifie ;
- un bootstrap apparié : impossible, les deux échantillons sont disjoints.

X est une proposition. Il est validé par Enzo avant d'être écrit dans `configs/config.yaml` (`drift.max_micro_f1_drop_points`).

## 7. Limites

- Le jeu récent contient les questions du futur Test v2 : les modèles v1 les ont évaluées ici, en agrégats seulement. Aucun choix v2 n'est réglé sur ces chiffres.
- Le Test v1 compte 539 questions, le jeu récent étiqueté 2310 : les deux intervalles n'ont pas la même largeur.
- La distribution des labels diffère entre les jeux (fréquences) : micro-F1 et macro-F1 ne mesurent pas exactement la même chose.
- P@3 est plafonné par le nombre de labels par question (colonne « plafond »).
- Les tags hors Top-30 v1 ne comptent ni comme vrais positifs ni comme faux négatifs.
