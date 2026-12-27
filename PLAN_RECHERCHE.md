# Plan de recherche sans poids préentraînés

1. **Mesurer le SVM.** Reprendre les signatures HSV, LBP et HOG, reproduire la précision à 3 du moteur classique et comparer les deux moteurs sur les mêmes requêtes.
2. **Tester un CNN entraîné depuis zéro.** Vérifier que CUDA voit la RTX 5070 Ti avant de lancer l’entraînement, puis afficher le périphérique utilisé. Garder peu de tâches de chargement en parallèle pour limiter la charge CPU. Appliquer les augmentations uniquement aux images d’entraînement et comparer les signatures apprises sur les mêmes requêtes de validation et de test.
3. **Comparer sur des photos externes.** Tester les deux moteurs sur les photos entières puis sur des rectangles fixés à l’avance.
4. **Intégrer le CNN dans Streamlit.** Brancher le moteur retenu, vérifier la recherche entière et recadrée et retirer l’ancien moteur.

## Expérience SVM

Le script réutilise un index classique avec HOG. La graine 42 réserve cinq images de validation et cinq de test par catégorie. Les autres images entraînent le classificateur et forment la galerie. Les étiquettes de la galerie servent à appliquer une pénalité en fonction de la marge du SVM pour chaque catégorie. Le classement conserve aussi la distance visuelle, y compris à l’intérieur d’une catégorie. Les marges ne sont pas des probabilités.

La validation choisit le paramètre de régularisation `C` et le poids du SVM selon P@3. Le test n’intervient ni dans l’entraînement ni dans le choix du réglage. Le programme affiche P@3, P@5 et P@10 sur le test. P@3 est la proportion moyenne de résultats de la bonne catégorie parmi les trois premiers.

```powershell
python -m pip install -r requirements-svm.txt
python build_index.py
python evaluate_svm.py
python -m unittest discover -s tests
```

Si l’index classique contient déjà HOG, passer l’indexation. Pour évaluer un index situé ailleurs, utiliser `python evaluate_svm.py --index chemin/vers/index_caltech101.npz`. Le benchmark limite à un thread les bibliothèques numériques sur CPU. Il ne télécharge aucun poids.

## Résultat sur Caltech-101

Essai sur l’index de 8 677 images, dont 7 667 pour l’entraînement et la galerie, 505 pour la validation et 505 pour le test. La validation a choisi `C = 1` et un poids SVM de 75 %. Le moteur conserve 25 % de distance visuelle dans le classement. Sur la validation, la P@3 est de 57,29 % pour la fusion et de 33,47 % pour le moteur classique.

| Méthode | P@3 | P@5 | P@10 |
| --- | ---: | ---: | ---: |
| HSV + LBP + HOG | 31,42 % | 29,43 % | 25,47 % |
| HSV + LBP + HOG + SVM | 53,99 % | 53,94 % | 53,82 % |
| CNN entraîné sur Caltech-101 | 62,57 % | 59,96 % | 55,70 % |

Le SVM gagne 22,57 points à P@3 par rapport à HSV + LBP + HOG. Le SVM seul prédit la bonne catégorie au premier rang dans 54,06 % des requêtes de test. Cette mesure de classification est distincte de la précision à 3 de la recherche.

Le benchmark complet a pris 164,1 secondes avec scikit-learn 1.10.0 et les bibliothèques numériques limitées à un thread CPU. Le découpage sépare les fichiers par chemin. Des images visuellement proches ou des variantes d’une même photo peuvent rester dans des ensembles différents.

## Expérience CNN

Le CNN part de poids aléatoires. Il reçoit les images en RGB, ramenées à 128 × 128 avec des marges grises pour conserver les proportions. Ses quatre blocs convolutifs apprennent une signature de 192 valeurs. Une couche de classification reçoit cette signature pendant l’entraînement. Les retournements, zooms, translations et variations de luminosité sont appliqués aux lots d’entraînement sur la carte graphique.

Pour une requête, le script compare sa signature aux signatures de la galerie par similarité cosinus. Le SVM et le CNN partagent le découpage de référence. À chaque époque, le script mesure la P@3 sur la validation. Il restaure les poids de l’époque qui a obtenu la meilleure P@3 de validation, puis mesure une seule fois P@3, P@5 et P@10 sur les images de test. Il affiche aussi l’exactitude de la couche de classification.

Depuis la racine du projet, dans le même environnement Python, avec PyTorch CUDA 13.0 pour la RTX 5070 Ti ([installation PyTorch](https://pytorch.org/get-started/locally/)) :

```powershell
python -m pip install numpy Pillow
python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
python train_cnn.py --smoke
python train_cnn.py --epochs 20
```

Le dossier `data/` doit contenir `101_ObjectCategories` et `index_caltech101.npz`. Si les données se trouvent ailleurs, passer `--data-dir "chemin/vers/data"`. Si l’index manque, le générer avec `python build_index.py`. Le script exige CUDA et BF16. Pillow lit et redimensionne les fichiers séquentiellement sur CPU, puis PyTorch garde les images préparées sur le GPU pour l’entraînement et la recherche. L’essai rapide vérifie la chaîne sur un sous-ensemble. L’essai complet enregistre les poids et les métriques dans `data/cnn_caltech101.pt`, ignoré par Git.

Sur la RTX 5070 Ti Laptop, les 20 époques en BF16 ont duré 85,1 secondes au total, préparation des images et évaluation comprises. Le pic d’allocation PyTorch a atteint 1 097 Mio. La validation a retenu l’époque 18 avec une P@3 de 61,85 %. Sur les 505 requêtes de test, le CNN atteint 62,57 % de P@3, soit 8,58 points au-dessus du SVM. Sa tête de classification atteint 70,10 % d’exactitude sur ces mêmes requêtes. Le résultat mesure des correspondances de catégorie sur Caltech-101.

## Comparaison sur des photos externes

Le test couvre huit photos de six catégories. Les objets cibles et les rectangles ont été fixés avant d’exécuter les moteurs. Le [manifeste](benchmarks/requetes_externes.json) contient les sources, les liens de téléchargement, les empreintes des fichiers exacts utilisés et les rectangles en coordonnées relatives (gauche, haut, droite, bas). Le script prépare chaque photo puis limite son côté le plus long à 1 600 pixels. Il applique ensuite le rectangle à cette même photo.

Le SVM reprend le réglage validé sur Caltech-101, avec `C = 1` et un poids de 75 % dans le classement. Le CNN reprend les poids de l’époque 18. Les deux méthodes interrogent les mêmes 7 667 images de galerie. La P@3 correspond au nombre de résultats de la catégorie attendue parmi les 24 résultats de chaque condition. Le score « une correspondance » compte les photos pour lesquelles la bonne catégorie apparaît au moins une fois dans les trois premiers résultats.

| Requête | SVM P@3 | CNN P@3 | SVM avec une correspondance | CNN avec une correspondance |
| --- | ---: | ---: | ---: | ---: |
| Photo entière | 25,00 % | 16,67 % | 2/8 | 2/8 |
| Photo recadrée | 37,50 % | 66,67 % | 3/8 | 6/8 |

| Objet cible | Entière SVM | Entière CNN | Recadrée SVM | Recadrée CNN |
| --- | ---: | ---: | ---: | ---: |
| Accordéon dans la rue | 0/3 | 0/3 | 3/3 | 3/3 |
| Avion à Gatwick | 0/3 | 0/3 | 0/3 | 3/3 |
| Avion sur le tarmac | 0/3 | 0/3 | 0/3 | 1/3 |
| Léopard dans un arbre | 0/3 | 0/3 | 0/3 | 0/3 |
| Harley-Davidson dans la rue | 3/3 | 1/3 | 3/3 | 3/3 |
| Royal Enfield au bord d’une route | 0/3 | 0/3 | 0/3 | 3/3 |
| Ordinateur portable fermé | 0/3 | 0/3 | 0/3 | 0/3 |
| Tournesol | 3/3 | 3/3 | 3/3 | 3/3 |

Le SVM obtient la meilleure P@3 sur les photos entières. Le CNN retrouve davantage d’objets lorsqu’une zone est sélectionnée. Le plan retient le CNN comme candidat pour Streamlit sur la base du test Caltech-101 et de l’usage avec rectangle. Les huit photos constituent un essai exploratoire. Les résultats évaluent la correspondance de catégorie pour un objet choisi dans chaque photo. L’import de la photo entière reste un cas à retester pendant l’intégration.

Pour refaire le test, installer les dépendances SVM et le PyTorch CUDA décrit ci-dessus, garder les poids du CNN dans `data/cnn_caltech101.pt` et placer les fichiers indiqués par le manifeste dans `data/requetes_externes/`. On peut télécharger les photos manquantes depuis la racine du projet.

```powershell
$photos = Get-Content -Raw -Encoding UTF8 benchmarks/requetes_externes.json | ConvertFrom-Json
New-Item -ItemType Directory -Force data/requetes_externes | Out-Null
foreach ($photo in $photos) {
    $destination = Join-Path 'data/requetes_externes' $photo.file
    if (-not (Test-Path -LiteralPath $destination)) {
        Invoke-WebRequest -Uri $photo.download -OutFile $destination
    }
    if ((Get-FileHash -LiteralPath $destination).Hash -ne $photo.sha256) {
        throw "Le fichier $destination diffère de la version utilisée pour le test."
    }
}
python compare_external.py
```

Pour une galerie située ailleurs, ajouter `--data-dir "chemin/vers/data"`. Les catégories et chemins des trois résultats de chaque recherche sont écrits dans `data/comparaison_externe.json`. Le CNN calcule ses signatures sur CUDA et le SVM est entraîné une seule fois sur CPU avec les bibliothèques numériques limitées à un thread.

## Reclassement par catégorie du CNN

Le benchmark recharge les poids de l’époque 18. Pour chaque requête, le score visuel est la similarité cosinus ramenée entre 0 et 1. Le score de catégorie est le logit de la catégorie de chaque image de galerie, normalisé entre le minimum et le maximum des logits de la requête. Le score final combine les deux selon le poids retenu.

Dix poids ont été comparés sur les 505 requêtes de validation. La P@3 atteint 70,69 % avec 50 % ou 65 % de poids pour le score de catégorie, contre 61,85 % avec le cosinus seul. En cas d’égalité, le script choisit le plus petit poids pour conserver davantage de contribution visuelle. Le poids retenu de 50 % est ensuite évalué sur le même test Caltech-101 que le CNN de référence et sur les photos externes.

| Classement sur les 505 requêtes de test | P@3 | P@5 | P@10 |
| --- | ---: | ---: | ---: |
| CNN, cosinus seul | 62,57 % | 59,96 % | 55,70 % |
| CNN, cosinus et score de catégorie | 70,83 % | 70,30 % | 69,50 % |

Le [lot externe élargi](benchmarks/requetes_externes_16.json) contient 16 photos de 13 catégories. Les huit photos précédentes y figurent. Les rectangles ont été fixés avant l’évaluation des classements. Chaque variante, entière et recadrée, fournit 48 résultats pour calculer sa P@3.

| Test externe | P@3 cosinus | P@3 avec catégorie | Photos avec au moins un résultat correct, cosinus puis catégorie |
| --- | ---: | ---: | ---: |
| Photo entière | 20,83 % | 27,08 % | 5/16 puis 5/16 |
| Photo recadrée | 52,08 % | 56,25 % | 9/16 puis 9/16 |

Le reclassement passe de 1 à 3 bonnes correspondances pour la pizza en photo entière et pour l’avion sur le tarmac après recadrage. Sur ce lot exploratoire, le gain vient de photos pour lesquelles le cosinus seul retrouvait déjà la bonne catégorie.

Pour reproduire l’essai, utiliser le bloc de téléchargement ci-dessus avec le [manifeste de 16 photos](benchmarks/requetes_externes_16.json). Garder les poids du CNN et lancer le script depuis la racine du projet.

```powershell
python evaluate_cnn_rerank.py
```

Passer `--data-dir "chemin/vers/data"` si la galerie est ailleurs. Le benchmark a pris 24,2 secondes sur la RTX 5070 Ti Laptop, chargement compris. Le fichier `data/reclassement_cnn.json` contient les métriques et les trois résultats de chaque requête.

## Intégration Streamlit

- [x] Brancher le CNN de l’époque 18 et le reclassement à 50 % dans l’application.
- [x] Construire l’index local des 8 677 images sur la RTX 5070 Ti et vérifier que l’application refuse un index associé à d’autres poids.
- [x] Tester l’import d’une photo externe, la recherche dans un rectangle, le retour au classement initial et le bouton d’exemple dans le navigateur en bloquant les requêtes externes.
- [x] Retirer l’ancien moteur et ses dépendances. Vérifier l’inférence CNN sur CUDA et sur CPU avec l’index local.

Lors de l’essai de Gatwick, la photo entière renvoie trois ferrys et la zone tracée autour de l’avion renvoie trois avions. La qualité sur les scènes entières reste un point de mesure du projet.
