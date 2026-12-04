# TP7 – Représentations contrastives (CI7)

**Wassim Triki** – CSC 8607, Deep Learning – cluster Albator (SLURM)

---

## Avant de commencer : ce que j'ai fait, en bref

Dans ce TP, on n'apprend pas à *classer* des images : on apprend à les *représenter*, c'est‑à‑dire à transformer chaque image en une liste de nombres (un « embedding ») telle que deux images qui se ressemblent aient des nombres proches.

Le TP a deux parties :

1. **CIFAR‑10 + SimCLR** (exercices 1 à 3) : j'entraîne un ResNet‑18 *sans aucune étiquette*. Le réseau apprend seulement que « deux versions déformées de la même photo doivent avoir des embeddings proches, et deux photos différentes des embeddings éloignés ». Ensuite je gèle ce réseau et je mesure ce qu'il a appris (k‑NN et sonde linéaire), puis je le compare à un réseau entraîné normalement avec les étiquettes.
2. **CUB‑200 (oiseaux)** (exercices 4 et 5) : je construis un petit moteur de recherche d'images. Je compare deux fonctions de coût (triplet loss et ArcFace) et je regarde, dans TensorBoard, comment les images sont organisées et où le moteur se trompe.

Tout a tourné sur le cluster. Un petit incident à signaler : un job d'entraînement CUB (57592) s'est bloqué sur le nœud `arcadia-slurm-node-1`. Je l'ai annulé avec `scancel` et relancé en excluant ce nœud (`--exclude=arcadia-slurm-node-1`). Les résultats ne sont pas touchés.

Les chiffres viennent de mes fichiers `results_*.csv` (affichés par `summarize.py`, tout est recopié à la fin du rapport). Je n'ai pas arrondi à ma convenance : quand une différence est trop petite pour être fiable, je le dis.

---

## Exercice 0 – Mise en place

Sortie de `ex0.sh` :

| Élément | Valeur |
|---|---|
| torch | 2.14.1 (CUDA 13.0) |
| torchvision | 0.29.2 |
| tensorboard | 2.21.0 |
| GPU | NVIDIA H100 NVL (une tranche MIG), bf16 disponible |
| Poids ImageNet du ResNet‑18 | téléchargés (`IMAGENET1K_V1`) |

Un point que je garde en tête pour la suite : les entraînements tournent sur des GPU partagés avec les autres étudiants. Les temps mesurés peuvent donc varier d'un run à l'autre pour une raison qui n'a rien à voir avec ce que je teste (on le verra à l'exercice 3).

---

## Exercice 1 – Pré‑entraîner SimCLR sans étiquettes

### 1.1 Le test de la perte (NT‑Xent)

Avant d'entraîner, on vérifie la perte avec trois cas dont on connaît la réponse (batch de 256 images, donc 2N = 512 vecteurs) :

```
deux vues identiques   : 1.5690
vues indépendantes     : 6.3559
toutes égales          : 6.2364 | log(2N-1) = 6.2364
```

Comment je lis ces trois valeurs :

- **Toutes égales : 6,2364 = log(511).** Si tous les vecteurs sont identiques, toutes les similarités sont égales, donc le réseau n'a aucune raison de préférer le vrai partenaire parmi les 511 candidats (512 − soi‑même). Il tire au hasard : la perte vaut exactement log(2N−1). C'est la « perte du hasard ».
- **Vues indépendantes : 6,356, un peu au‑dessus du hasard.** Les deux vues n'ont aucun lien. Les similarités ne sont pas toutes égales (elles fluctuent autour de 0), donc la perte moyenne est légèrement pire que le hasard parfait.
- **Deux vues identiques : 1,569, bien plus bas.** Chaque vecteur retrouve son jumeau avec une similarité de 1 (donc un logit de 1/τ = 5), alors que les autres similarités sont proches de 0. Le bon partenaire domine fortement. La perte n'est pas nulle parce qu'il reste 510 négatifs qui comptent un peu dans le dénominateur.

Ces trois valeurs sont exactement celles qu'on attend : la perte est donc correcte.

**Comparaison avec l'entraînement.** Dans mon vrai entraînement (`e30`, N = 512), la perte à la première itération vaut **6,8997**, et log(2N−1) = log(1023) = **6,9305**. On est tout près du hasard, un tout petit peu en dessous : au départ, le réseau n'a rien appris, comme prévu.

### 1.2 Dimensions, négatifs et mémoire (N = 512)

- Matrice des logits : **2N × 2N = 1024 × 1024**.
- Négatifs par ancre : **2N − 2 = 1022** (on enlève l'ancre elle‑même et son vrai partenaire).
- Mémoire de cette matrice en fp32 : 1024 × 1024 × 4 octets = 4 194 304 octets, soit **environ 4 Mo**.
- Pic mémoire mesuré (`peak_gb`) : **2,64 Go**.

La matrice des logits représente donc environ **0,16 %** du pic (à peu près 1/600). Elle ne pose aucun problème.

**Où passe la mémoire ?** Presque tout vient du ResNet‑18 : pour faire la rétropropagation, le GPU doit garder les résultats intermédiaires (les « activations ») de **1024 images** (2 vues × 512) à chaque couche. Comme on a retiré le max‑pooling et mis une première convolution de pas 1, les premières couches travaillent encore sur des cartes 32 × 32 avec 64 canaux, ce qui coûte cher. Les poids, les gradients et l'optimiseur (11 millions de paramètres) ne pèsent que quelques centaines de Mo.

### 1.3 Courbes TensorBoard

![k-NN pendant l'entraînement](img/ex1_knn_e30.png)

![Perte et temps par époque](img/ex1_loss_epoch_e30.png)

- La **perte** descend sans arrêt, de 6,90 au début à **3,08** à l'époque 30, presque en ligne droite.
- La **précision k‑NN** monte de façon régulière : elle passe d'environ 0,68 à l'époque 10 à **0,7804** à l'époque 30 (+1,2 point sur les 5 dernières époques seulement).

**Oui, elles progressent encore à la fin du job** : l'entraînement n'a pas convergé, il est simplement arrêté par le budget de 30 époques. Une partie du ralentissement final vient du fait que le taux d'apprentissage suit un cosinus et tend vers 0 à la fin. Sans cela, elle monterait sans doute encore, ce que suggèrent les checkpoints de 500 époques plus bas.

(La courbe `epoch_s` montre aussi que la durée d'une époque varie entre 13 et 25 secondes pour une configuration identique : c'est la charge du cluster, pas le code.)

### 1.4 Les faux négatifs

CIFAR‑10 a 10 classes réparties de façon égale. Pour une ancre d'un batch de 512 images, les 511 autres images ont environ 1 chance sur 10 d'être de la même classe. Cela fait environ **51 images** de la même classe, soit **≈ 102 négatifs sur 1022, donc à peu près 10 %**. Ce sont des « faux négatifs » : on demande au réseau de les éloigner alors qu'ils sont de la même classe.

**Est‑ce gênant ?** Un peu, oui : ces 10 % tirent dans le mauvais sens. Mais l'effet reste limité parce que le bon partenaire (la déformation de la même image) a toujours le rôle principal et que le tirage est aléatoire. Le vrai danger vient d'une température trop basse, qui donne beaucoup de poids aux négatifs les plus proches, justement ceux qui sont souvent de la même classe (voir exercice 3 : τ = 0,05 est moins bon que τ = 0,2). Avec 1000 classes comme ImageNet, le problème serait environ 100 fois plus petit (0,1 %).

### 1.5 Et si on oubliait de masquer la diagonale ?

La diagonale contient la similarité d'une image avec elle‑même : **s_ii = 1**, c'est le maximum possible (un logit de 1/τ = 5). Deux conséquences :

1. Ce terme entre dans le dénominateur du softmax comme un « négatif » toujours énorme. Même avec un partenaire parfait (similarité 1), la probabilité du bon partenaire ne peut pas dépasser 1/2 : la perte ne peut pas descendre sous log 2 ≈ 0,69 et la perte reste « bloquée » haute.
2. Son **gradient est nul** : un vecteur normalisé comparé à lui‑même vaut toujours 1, quoi que fasse le réseau. Ce terme ne peut donc jamais être réduit. Il ne fait que gaspiller de la place dans le softmax et fausser l'échelle des gradients. Le masque (`-inf` sur la diagonale) est indispensable.

---

## Exercice 2 – Évaluer les représentations

### 2.1 Tableau principal (encodeur gelé, 100 % des étiquettes)

| Encodeur | Époques | k‑NN | Sonde linéaire |
|---|---|---|---|
| Aléatoire (jamais entraîné) | 0 | 0,3901 | 0,4264 |
| SimCLR – **mon run** | 30 | 0,7800 | 0,8110 |
| SimCLR – enseignant | 10 | 0,6687 | 0,7315 |
| SimCLR – enseignant | 25 | 0,7034 | 0,7593 |
| SimCLR – enseignant | 50 | 0,7264 | 0,7700 |
| SimCLR – enseignant | 100 | 0,7140 | 0,7751 |
| SimCLR – enseignant | 200 | 0,7503 | 0,7957 |
| SimCLR – enseignant | 500 | 0,8753 | 0,8887 |
| Supervisé (30 époques) | 30 | 0,9271 | 0,9270 |

Précision de la **propre tête** du réseau supervisé (`results_sup.csv`) : **0,926**. C'est quasi identique à sa sonde (0,927) : ce qui compte, c'est que le réseau supervisé a déjà appris des features très linéaires pour la classification.

### 2.2 La précision en fonction du nombre d'époques

![Précision selon les époques](img/courbe_epoques.png)

**Comment évolue la précision ?** Elle monte lentement jusqu'à 200 époques (k‑NN de 0,67 à 0,75), puis fait un **gros saut entre 200 et 500 époques** (0,75 → 0,875). Le point à 100 époques est même un peu plus bas qu'à 50 (0,714 contre 0,726) : la courbe n'est pas strictement croissante.

**Quel rôle joue le taux d'apprentissage ?** Les checkpoints viennent d'un *seul* entraînement de 500 époques dont le taux d'apprentissage descend en cosinus. Un checkpoint à l'époque 50 est pris quand le taux d'apprentissage est encore **élevé** : les poids bougent beaucoup, la représentation est « bruyante ». Le dernier checkpoint (époque 500) est pris quand le taux d'apprentissage est presque nul : le réseau a pu se « poser » et affiner ses features. Voilà pourquoi le dernier saut est si grand : une bonne partie du gain vient de la phase de fin de cosinus.

**Mon run de 30 époques fait‑il mieux ou moins bien que le checkpoint de l'époque 25 ?** **Mieux**, nettement : 0,780 contre 0,703 en k‑NN, 0,811 contre 0,759 en sonde. Il dépasse même les checkpoints des époques 50, 100 et 200 (0,811 contre 0,796 en sonde pour l'époque 200). Pourquoi ? Mon run de 30 époques a un cosinus *complet* qui se termine à un taux d'apprentissage nul. Les checkpoints de l'enseignant à 25, 50, 100 ou 200 époques sont pris au milieu d'un entraînement beaucoup plus long, avec un taux d'apprentissage encore haut. Ce n'est pas une comparaison « entraînement de 25 époques » contre « entraînement de 30 époques ».

**Que dit cette courbe du budget ?** Les gains sont décroissants : 30 époques (≈ 9 minutes) donnent 0,78 ; 500 époques (51 minutes sur un GPU entier, environ 17 fois plus d'époques) donnent 0,875. On gagne environ 10 points pour 17 fois plus de calcul. SimCLR est très gourmand : il faut beaucoup de budget pour s'approcher des meilleurs résultats.

### 2.3 Sonde linéaire sur h ou sur z

| Encodeur | Fraction d'étiquettes | Sonde sur **h** (avant la tête) | Sonde sur **z** (après la tête) |
|---|---|---|---|
| Mon run (30 ép.) | 100 % | **0,8110** | 0,7612 |
| Mon run (30 ép.) | 10 % | **0,7744** | 0,7423 |
| Mon run (30 ép.) | 1 % | **0,6890** | 0,6531 |
| Enseignant (500 ép.) | 10 % | **0,8733** | 0,8638 |
| Enseignant (500 ép.) | 1 % | **0,8070** | 0,7957 |

**Oui, le constat de l'article SimCLR se vérifie** : la représentation *avant* la tête de projection (h) est meilleure que celle *après* (z), dans tous les cas. Chez mon run court, l'écart est de 3 à 5 points ; chez l'enseignant (500 époques), il n'est que d'environ 1 point.

**Pourquoi ?** La tête de projection est entraînée pour que z reste *identique* quelle que soit la déformation (couleur, recadrage…). Pour y arriver, elle jette de l'information qui n'aide pas pour la tâche contrastive mais qui peut servir à d'autres tâches (la couleur, la position, la taille de l'objet…). La représentation h est « en amont » : elle garde plus d'information.

### 2.4 Qu'est‑ce qu'un « budget égal » ?

Trois définitions possibles, avec mes deux entraînements de 30 époques :

| Définition | SimCLR | Supervisé | Ce que ça implique |
|---|---|---|---|
| **Époques** | 30 | 30 | Même nombre d'époques. |
| **Images traitées par le réseau** | 30 × 50 000 × **2 vues** = 3 000 000 | 30 × 50 000 = 1 500 000 | SimCLR passe 2 images par photo. À budget égal en images, il ne ferait que **15 époques**. |
| **Temps GPU** | 9,3 min | 3,8 min | SimCLR coûte **2,4 fois** plus. À temps égal, il ne ferait que ≈ 12 époques. |

**Dans chacune des trois définitions, le supervisé gagne à 100 % d'étiquettes** (0,927 contre 0,78 à 0,81). Et plus on est exigeant sur l'égalité du budget, plus l'écart se creuse (SimCLR aurait moins d'époques à budget égal). Mais ça ne veut pas dire que SimCLR est inutile, comme on le voit juste après.

### 2.5 Avec 10 % et 1 % des étiquettes

| Situation | Précision |
|---|---|
| SimCLR enseignant (500 ép.), sonde sur h, **100 %** des étiquettes | 0,8887 |
| SimCLR enseignant (500 ép.), sonde sur h, **10 %** | **0,8733** |
| SimCLR enseignant (500 ép.), sonde sur h, **1 %** | **0,8070** |
| Mon SimCLR (30 ép.), sonde sur h, **10 %** | 0,7744 |
| Supervisé, entraîné sur **10 %** (sa propre tête) | **0,6456** |

Avec 10 % des étiquettes (5000 images), SimCLR enseignant fait **plus de 20 points de mieux** que le supervisé (0,873 contre 0,646). Même mon SimCLR de seulement 30 époques fait 13 points de mieux (0,774 contre 0,646). Avec seulement 1 % des étiquettes (500 images !), SimCLR atteint encore 0,807.

**Quand le pré‑entraînement auto‑supervisé est‑il le plus utile ?** Quand on a **beaucoup d'images mais très peu d'étiquettes**. L'encodeur SimCLR a vu les 50 000 images (sans étiquettes), alors que le supervisé n'a vu que 5000 images. À 100 % d'étiquettes, le supervisé reprend l'avantage (0,927 contre 0,889).

### 2.6 Pourquoi l'encodeur aléatoire n'est‑il pas à 10 % ?

Il obtient 39 % (k‑NN) et 43 % (sonde), alors que le hasard serait à 10 %. Même avec des poids aléatoires, un ResNet n'est pas une boîte vide :

- Une **convolution** extrait déjà des informations utiles, même avec des poids au hasard : couleurs, contours, textures locales. La structure du réseau (convolutions, profondeur) apporte déjà de l'information utile.
- Dans CIFAR‑10, plusieurs classes ont des **couleurs ou fonds typiques** : ciel et eau bleus pour les avions et les bateaux, herbe verte pour les chevaux et les grenouilles. Ces indices sont faciles à capter, même avec des features aléatoires.
- Le k‑NN et la sonde linéaire travaillent sur 512 nombres. Ils peuvent donc tirer parti de n'importe quelle information qui reste, même grossière.

---

## Exercice 3 – Température et augmentations

### 3.1 Le tableau des six runs (10 époques, batch 256)

| Run | τ | Augmentations | **k‑NN** | Alignement (↓ mieux) | Uniformité (↓ plus étalé) | Perte finale |
|---|---|---|---|---|---|---|
| abl‑ref (référence) | 0,2 | complètes | **0,7019** | 0,3566 | −3,6965 | 2,6971 |
| abl‑tau005 | **0,05** | complètes | 0,6763 | 0,3767 | −3,4433 | 0,7130 |
| abl‑tau05 | **0,5** | complètes | 0,6697 | 0,2796 | −3,2921 | 4,6796 |
| abl‑tau1 | **1,0** | complètes | 0,6225 | 0,2391 | −2,7925 | 5,4327 |
| abl‑nocolor | 0,2 | **sans couleur** | 0,4590 | 0,1596 | −3,8430 | 2,0166 |
| abl‑nocrop | 0,2 | **sans recadrage** | 0,4332 | 0,0202 | −3,9248 | 1,6042 |

![k-NN des ablations](img/ex3_knn_ablations.png)

![Perte et durée d'époque des ablations](img/ex3_loss_epoch_ablations.png)

(L'alignement mesure la distance entre les deux vues d'une même image : plus c'est petit, mieux elles sont rapprochées. L'uniformité mesure si les points sont bien étalés sur la sphère : plus c'est négatif, plus c'est étalé.)

### 3.2 Effet de la température

La **température τ** règle le poids donné aux négatifs « difficiles » (ceux qui ressemblent à l'ancre) :

- **τ = 0,05 (très basse)** : presque toute l'attention va aux négatifs les plus proches. Le réseau pousse très fort ces voisins. Or, parmi eux, beaucoup sont de **faux négatifs** (≈ 10 % des négatifs sont de la même classe, et ils sont souvent les plus proches). Le résultat est moins bon que τ = 0,2 (0,676 contre 0,702), et même l'alignement et l'uniformité se dégradent un peu.
- **τ = 0,5 et 1,0 (hautes)** : tous les négatifs pèsent à peu près pareil, le signal des négatifs difficiles est dilué. Les vues d'une même image sont bien rapprochées (alignement plus faible, donc meilleur) mais l'espace est mal étalé (uniformité −3,29 puis −2,79, de plus en plus mauvaise). Le k‑NN tombe à 0,670 puis 0,623.
- **τ = 0,2 est un bon compromis** dans mon expérience.

**Pourquoi la perte finale ne permet‑elle pas de comparer deux températures ?** Parce que la perte dépend elle‑même de τ. Avec τ = 1 et un batch de 256, même une représentation *parfaite* ne peut pas descendre sous −1 + log(e + 510) ≈ **5,24** (les logits restent entre −1 et 1). Ma perte à τ = 1 vaut 5,43 : elle est collée à son plancher. À τ = 0,05, la perte peut tendre vers 0 (j'ai 0,71). Les deux valeurs ne sont pas comparables, et d'ailleurs elles ne classent pas les modèles correctement : 0,713 (τ = 0,05) contre 5,43 (τ = 1) ne dit rien sur la qualité, qui est mesurée par le k‑NN.

### 3.3 Supprimer la distorsion de couleur, puis le recadrage

- **Sans distorsion de couleur : k‑NN 0,459 (contre 0,702).** La perte est pourtant *plus basse* (2,02 contre 2,70) : l'entraînement a l'air plus facile. Le réseau a trouvé un **raccourci** : deux recadrages de la même photo ont presque le même *histogramme de couleurs*. Il lui suffit de comparer les couleurs globales pour retrouver son partenaire, sans comprendre ce que contient l'image (un chat, un avion…). La couleur est un indice trop facile, donc le réseau n'apprend pas des formes ni des objets.
- **Sans recadrage : k‑NN 0,433.** Pire encore. L'alignement est quasi nul (0,02) : les deux vues sont presque la même image (il ne reste que le retournement gauche‑droite). La tâche est trop facile, le réseau peut matcher les pixels sans rien apprendre de sémantique.

Dans les deux cas, l'alignement et l'uniformité ont l'air **très bons** (alignement 0,16 et 0,02, uniformité −3,84 et −3,92), alors que les features sont mauvaises. La leçon : ces deux mesures disent si la tâche contrastive est bien résolue, pas si la tâche est *intéressante*. Il faut des augmentations assez fortes pour empêcher les raccourcis.

### 3.4 Ces conclusions valent‑elles pour 500 époques ?

**Pas forcément.** À 10 époques, on regarde un réseau qui apprend encore ses premiers concepts. Avec un entraînement bien plus long, la température optimale peut changer (le réseau est plus puissant et peut tirer parti de négatifs plus difficiles), et même sans distorsion de couleur le réseau pourrait finir par apprendre autre chose que la couleur. Mes six runs n'ont en plus qu'**une seule graine**.

**Expérience pour vérifier :** refaire les six runs à **500 époques**. Coût : la somme des durées d'époque de mes six runs est d'environ 92 secondes (12,6 + 22,0 + 20,4 + 13,0 + 6,5 + 17,8), donc 500 époques coûtent à peu près **13 heures de GPU MIG** pour une seule graine, soit 1 à 3 heures par run, et **environ 40 heures** avec 3 graines. Et comme on n'a le droit qu'à un job MIG à la fois, ça prendrait plusieurs jours.

### 3.5 Pour aller plus loin : batch de 64, avec ou sans accumulation

| Run | Batch réel | Accumulation | k‑NN | Perte finale | Pic mémoire |
|---|---|---|---|---|---|
| abl‑ref | 256 | 1 | **0,7019** | 2,6971 | 1,42 Go |
| abl‑b64 | 64 | 1 | 0,6974 | 1,4962 | 0,82 Go |
| abl‑b64‑acc4 | 64 | 4 (taille « effective » 256) | 0,6940 | 1,5188 | 0,87 Go |

**L'accumulation de gradients remplace‑t‑elle un vrai grand batch pour InfoNCE ? Non.** Avec `acc4`, on additionne les gradients de 4 mini‑batchs de 64 : au final, le pas de mise à jour ressemble à celui d'un batch de 256. Mais **la perte InfoNCE se calcule à l'intérieur de chaque mini‑batch** : chaque ancre n'est comparée qu'à **126 négatifs** (au lieu de 510). La perte n'est pas une simple somme de pertes par image, car le dénominateur contient tous les autres exemples du batch. Les chiffres le confirment : `abl‑b64‑acc4` (perte 1,52, k‑NN 0,694) ressemble à `abl‑b64` (perte 1,50, k‑NN 0,697), pas à `abl‑ref` (perte 2,70, k‑NN 0,702). (Les différences de k‑NN entre ces trois runs, moins de 1 point avec une seule graine, restent dans le bruit : je ne conclurais pas sur le k‑NN seul.) De plus, la BatchNorm calcule ses statistiques sur 64 images, pas sur 256.

### 3.6 Durée d'une époque

| Run | epoch_s (secondes) |
|---|---|
| abl‑nocolor | **6,5** |
| abl‑ref | 12,6 |
| abl‑tau1 | 13,0 |
| abl‑b64‑acc4 | 13,3 |
| abl‑b64 | 15,4 |
| abl‑nocrop | 17,8 |
| abl‑tau05 | 20,4 |
| abl‑tau005 | 22,0 |

**Sans distorsion de couleur, l'époque est environ deux fois plus rapide** (6,5 s contre 12,6 s). Les runs sans recadrage ne sont **pas** plus rapides dans mes mesures (17,8 s) : la différence est noyée dans le bruit, car même des runs qui font *exactement* le même calcul (τ = 0,05, 0,2, 0,5 et 1 ne changent rien au coût) vont de 12,6 s à 22,0 s. C'est la charge du cluster qui varie (GPU et CPU partagés, nœuds différents).

**Ce qu'on en déduit :** le GPU fait le même travail dans tous ces runs. S'il suffit de supprimer la distorsion de couleur (une opération faite sur le **CPU**, dans les workers du DataLoader) pour diviser le temps par deux, c'est que **l'entraînement est limité par le chargement et la transformation des données**, pas par le calcul sur le GPU. C'est le même constat que à la séance 6 : un GPU rapide attend ses données si les augmentations sont trop lourdes pour le nombre de CPU disponibles (ici 3 workers).

---

## Exercice 4 – Recherche d'images sur CUB‑200

Protocole : les classes 1 à 80 servent à l'entraînement, 81 à 100 à la **validation** (choix de l'époque), 101 à 200 au **test** (classes jamais vues). La mesure est le **Recall@k** : pour une image requête, on cherche ses k plus proches voisins parmi toutes les autres, et on regarde si l'un d'eux est de la même espèce.

### 4.1 Test des pertes et tableau Recall@k

Test sur CPU (4 classes × 4 images, dimension 128) :

```
triplet aléatoire        : 0.3534   ancres actives : 1.0
triplet classes séparées : 0.0
ArcFace                  : 13.42    gradient fini : True
```

- **Triplet, classes parfaitement séparées : 0.** Chaque classe est collée sur son propre axe : le positif le plus loin est à distance ≈ 0 (c'est la même position), le négatif le plus proche est à distance √2 ≈ 1,41. Le coût est max(0, 0 − 1,41 + 0,2) = 0 : toutes les ancres respectent déjà la marge, plus rien à corriger.
- **Triplet aléatoire : 0,35, avec 100 % d'ancres actives.** Des vecteurs au hasard sont tous à peu près à la même distance les uns des autres : aucune ancre ne respecte la marge.
- **ArcFace : 13,4.** Bien plus que le hasard à 4 classes (log 4 ≈ 1,39). Avec un embedding aléatoire, le cosinus avec chaque prototype est proche de 0. La marge de 0,3 radian est ajoutée à l'angle de la bonne classe, qui passe de ≈ 90° à ≈ 107° : son logit devient négatif, environ −0,30 × 30 = −9, alors que les autres classes sont proches de 0. L'échelle s = 30 amplifie tout cela. Le gradient est bien fini : le `clamp` avant `acos` fait son travail.

**Recall@k sur le test (classes jamais vues) :**

| Modèle | R@1 | R@2 | R@4 | R@8 |
|---|---|---|---|---|
| `imagenet` (aucun entraînement) | 0,4784 | 0,6055 | **0,7326** | **0,8385** |
| `triplet` | 0,4600 | 0,5885 | 0,7097 | 0,8152 |
| `arcface` | **0,4882** | **0,6117** | 0,7319 | 0,8238 |

Résultat à noter dès maintenant : **l'entraînement n'améliore presque pas** la référence ImageNet. Le triplet est même *moins bon* (0,460 contre 0,478 en R@1). ArcFace gagne ≈ 1 point en R@1 et 0,6 point en R@2, mais il est à égalité en R@4 et un peu en dessous en R@8.

### 4.2 Courbes : Recall@1 de validation, perte, ancres actives

![Courbes d'entraînement CUB](img/ex4_courbes_train_cub.png)

![Ancres actives et perte](img/ex4_active_frac_loss.png)

![Recall@1 et @2 de validation](img/ex4_val_recall_1_2.png)

![Recall@4 et @8 de validation](img/ex4_val_recall_4_8.png)

**Meilleure époque (`best_epoch`)** : **13 pour le triplet** et **5 pour ArcFace**. ArcFace atteint son meilleur R@1 de validation tôt (0,866 à l'époque 5), puis il *redescend* (0,838 à l'époque 15) alors que sa perte continue de baisser (de 6 à 1,6) : il se met à sur‑apprendre les 80 classes d'entraînement. Les courbes de validation du triplet sont bruitées, autour de 0,84 à 0,855.

**Ancres actives du triplet** (proportion d'ancres dont le coût est non nul) : elles restent à **100 % pendant environ 8 époques**, puis descendent jusqu'à **≈ 70 %** à l'époque 15. Pourquoi ? Au début, les embeddings ImageNet ne sont pas organisés par espèce pour ce coût « batch hard » : pour presque chaque ancre, le positif le plus éloigné est plus loin que le négatif le plus proche (moins la marge), donc la marge n'est jamais respectée. Quand le réseau commence à séparer les espèces, de plus en plus d'ancres respectent la marge, leur coût devient nul et elles « s'éteignent ». À la fin, il reste ≈ 30 % d'ancres satisfaites, ce qui veut aussi dire que les gradients se concentrent sur moins d'exemples.

### 4.3 Entraînement, validation, test

| Modèle | R@1 classes d'**entraînement** | R@1 **validation** (20 classes jamais vues) | R@1 **test** (100 classes jamais vues) |
|---|---|---|---|
| imagenet | 0,6098 | 0,8641 | 0,4784 |
| triplet | 0,8343 | 0,8557 | 0,4600 |
| arcface | 0,8729 | 0,8658 | 0,4882 |

Ce que mesurent ces écarts :

- **Entraînement (classes vues)** : les modèles entraînés passent de 0,61 à 0,83 et 0,87. Ils ont bien appris à reconnaître les 80 espèces d'entraînement. Mais ce n'est pas ce qu'on veut : un moteur de recherche doit marcher sur des espèces *nouvelles*.
- **Test (classes jamais vues)** : là, le gain disparaît (0,46 à 0,49, contre 0,478 sans entraînement). La capacité à bien retrouver des espèces vues ne se transfère presque pas à des espèces nouvelles.
- **Validation vs test** : la validation paraît beaucoup plus haute (0,86 contre 0,48) uniquement parce qu'elle ne contient que **20 classes**. Trouver un voisin de la bonne espèce parmi 20 espèces est beaucoup plus facile que parmi 100. On ne peut donc pas comparer ces deux colonnes entre elles. La validation sert seulement à **choisir l'époque**, pas à estimer la performance finale.

**Pourquoi la perte d'entraînement ne suffit pas à choisir l'époque ?** Parce qu'elle baisse tout le temps (6 → 1,6 pour ArcFace, 0,21 → 0,13 pour le triplet) alors que la performance sur des classes inconnues stagne ou baisse. La perte mesure la qualité sur les classes déjà vues, pas la capacité à généraliser.

### 4.4 Le recouvrement avec ImageNet biaise‑t‑il la comparaison ?

**Oui.** Le ResNet‑18 est pré‑entraîné sur ImageNet, qui contient des dizaines de classes d'oiseaux, et probablement des photos proches ou identiques à celles de CUB (les deux viennent en partie du web). Donc :

- Mes classes de test ne sont **pas vraiment « jamais vues »** pour le réseau de départ. Ça concerne **tous mes chiffres CUB** : `imagenet`, `triplet`, `arcface` et les variantes, puisque tous partent des poids ImageNet. Ça explique en partie pourquoi `imagenet` est déjà si bon, et pourquoi les entraînements ajoutent si peu.
- Le **classement entre triplet et ArcFace** est moins touché (les deux partent du même point), mais les **valeurs absolues** et l'écart par rapport à `imagenet` le sont.

**Protocole sans ce biais :** pré‑entraîner (ou prendre un backbone pré‑entraîné) sur un jeu qui ne contient *aucune* classe d'oiseaux ni image de CUB (ImageNet privé des classes d'oiseaux, par exemple), ou évaluer sur un domaine totalement différent des données de pré‑entraînement.

### 4.5 Seconde graine et marge d'ArcFace

| Modèle | Graine 0 | Graine 1 | Écart entre graines |
|---|---|---|---|
| triplet (R@1 test) | 0,4600 | 0,4620 | 0,0020 |
| arcface (R@1 test) | 0,4882 | 0,4745 | 0,0137 |
| **ArcFace − triplet** | **+0,0282** | **+0,0125** | |

**L'écart entre triplet et ArcFace est‑il plus grand que l'écart entre deux graines d'une même méthode ?** Pas clairement. L'écart ArcFace − triplet (+1,25 à +2,8 points) est du *même ordre* que l'écart entre deux graines d'ArcFace (1,4 point). ArcFace est meilleur dans les deux graines, ce qui va dans son sens, mais avec seulement deux graines et un test d'environ 6000 images (incertitude de l'ordre de ±0,7 point sur chaque mesure), **je ne peux pas affirmer qu'ArcFace est meilleur**. Je dirais seulement qu'il y a une légère tendance en sa faveur. Il faudrait au moins 5 graines et des intervalles de confiance.

**Marge d'ArcFace :**

| m | R@1 validation | R@1 test |
|---|---|---|
| 0,3 (par défaut) | **0,8658** | 0,4882 |
| 0,5 | 0,8624 | 0,4868 |

Si je choisis d'après la **validation** (la règle correcte, car le test ne doit pas servir à choisir), je garde **m = 0,3** (0,8658 contre 0,8624). Mais la différence (0,3 point en validation, 0,1 point en test) est dans le bruit : **la marge n'a pas d'effet mesurable ici**.

### 4.6 Taux d'apprentissage de l'encodeur : 10⁻⁴ contre 3·10⁻⁵

| Modèle | lr 10⁻⁴ : R@1 test | lr 3·10⁻⁵ : R@1 test | R@1 val (3·10⁻⁵) | Référence `imagenet` |
|---|---|---|---|---|
| triplet | 0,4600 | **0,4899** | 0,8591 | 0,4784 (val 0,8641) |
| arcface | 0,4882 | **0,5042** | 0,8742 | 0,4784 (val 0,8641) |

**Comparé à la référence `imagenet`** : avec le petit taux d'apprentissage, le triplet passe de *moins bon* à *un peu meilleur* (+1,2 point en R@1) et ArcFace gagne +2,6 points. En revanche, en validation, le triplet à 3·10⁻⁵ (0,859) reste sous la référence ImageNet (0,864), ce qui montre que ces gains sont fragiles.

**Le faible gain vient‑il d'un mauvais réglage ?** En partie, oui : baisser le taux d'apprentissage a aidé (+3,0 points pour le triplet, +1,6 pour ArcFace). Avec 10⁻⁴, le réseau « oublie » une partie de ce qu'il savait déjà (les features ImageNet sont déjà bonnes pour les oiseaux). Mais même avec 3·10⁻⁵, le gain reste petit. Ce qui limite l'apport du fine‑tuning :

1. **Le point de départ est déjà très bon.** ImageNet contient des oiseaux : peu de marge pour progresser.
2. **Très peu de données et de classes** : 80 espèces seulement. Le réseau apprend ces 80 espèces (R@1 d'entraînement à 0,83‑0,87) sans apprendre une notion générale de « ressemblance entre oiseaux ».
3. **Entraînement court** (15 époques, environ 1 minute) avec un meilleur modèle trouvé dès l'époque 5 pour ArcFace.

**Ce que j'essaierais :** un taux d'apprentissage encore plus petit (10⁻⁵) ou des taux différents par couche (couches du début gelées), plus de classes d'entraînement, des augmentations plus riches (le TP n'utilise que recadrage et retournement, pas de couleur), un backbone plus grand (ResNet‑50), plusieurs graines et une sélection par validation sur davantage de classes.

---

## Exercice 5 – Visualiser et analyser les échecs

Les captures viennent du projector de TensorBoard (t‑SNE 2D, perplexité 30 sauf indication, arrêt vers l'itération 300 à 500, couleur par étiquette). Pour CIFAR‑10, 2000 images de test par encodeur.

### 5.1 CIFAR‑10 : quatre encodeurs

**Encodeur aléatoire** – tout est mélangé, aucune structure par classe :

![t-SNE encodeur aléatoire](img/ex5_cifar_random.png)

**Mon SimCLR (30 époques)** – les véhicules commencent à se regrouper, les animaux restent très mélangés :

![t-SNE SimCLR 30 époques](img/ex5_cifar_simclr_e30.png)

**SimCLR de l'enseignant (500 époques)** – beaucoup mieux séparé :

![t-SNE enseignant 500 époques](img/ex5_cifar_teacher_ep500.png)

**Supervisé (30 époques)** – amas compacts, grands espaces vides :

![t-SNE supervisé](img/ex5_cifar_sup_e30.png)

**Quelles classes se mélangent, et pour quel encodeur ?**

| Encodeur | Ce que je vois |
|---|---|
| Aléatoire | Tout est mélangé. Seules quelques petites zones de même couleur dominante apparaissent. |
| SimCLR 30 époques | Bateau, camion, auto et avion forment des zones à peu près identifiables. Les **animaux (chat, chien, cerf, cheval, grenouille) sont mélangés** dans une grande zone. |
| Enseignant 500 époques | Presque toutes les classes sont séparées. Seuls **chat, chien et cerf** se touchent encore. |
| Supervisé 30 époques | Amas nets, séparés par du vide. Le **chat et le chien** se mélangent, et quelques chiens sont collés aux cerfs. |

**Qu'apprend‑on que les chiffres de l'exercice 2 ne disaient pas ?** Les chiffres disent « 78 % » ou « 87,5 % ». Les captures montrent *où* sont les erreurs et *comment* l'espace est organisé :

- Les erreurs **ne sont pas réparties au hasard** : elles se concentrent entre classes qui se ressemblent vraiment (chat/chien/cerf).
- SimCLR apprend **d'abord les grandes familles** (véhicules d'un côté, animaux de l'autre), puis, avec plus d'entraînement, il sépare les espèces à l'intérieur d'une famille.
- Le supervisé crée des **îlots bien isolés** (parce qu'on lui demande explicitement de séparer les classes), alors que SimCLR 500 époques produit un espace plus continu.

### 5.2 CUB : triplet et ArcFace

Pour ne pas me fier à la taille des amas, j'ai regardé le **voisinage d'une même espèce, « Baird Sparrow »** : j'ai cliqué sur une image, TensorBoard a sélectionné ses 100 plus proches voisins, et j'ai isolé ces 101 points avant de relancer le t‑SNE.

**Triplet** (perplexité 5) :

![voisinage Baird Sparrow, triplet](img/ex5_cub_triplet_baird.png)

**ArcFace** (perplexité 10) :

![voisinage Baird Sparrow, ArcFace](img/ex5_cub_arcface_baird.png)

- **Triplet** : les voisins d'un Baird Sparrow sont presque tous de petits oiseaux bruns d'allure similaire (Fox, House, Brewer, Black‑throated, Clay‑colored Sparrow…, mais aussi des espèces qui ne sont pas des moineaux : Sayornis, Western Wood Pewee, American Pipit…). Les espèces sont **très mélangées**, sans amas clairs par espèce, seulement quelques regroupements locaux.
- **ArcFace** : on voit des **groupes locaux plus nets** : les Fox Sparrow ensemble à droite, les Black‑throated Sparrow en haut à gauche, les Sayornis à gauche, les Western Wood Pewee en bas à gauche. Il reste des intrus (American Pipit, Geococcyx, Common Raven, Chipping Sparrow) et les frontières se touchent.

Un autre exemple pour ArcFace (voisinage d'un Horned Puffin) donne des amas **compacts et très séparés** : un amas de macareux, puis des corbeaux (Common Raven et White‑necked Raven mélangés, deux espèces qui se ressemblent beaucoup) :

![voisinage Horned Puffin, ArcFace](img/ex5_cub_arcface_macareux.png)

**Conclusion prudente :** les voisinages d'ArcFace sont **plus regroupés par espèce** que ceux du triplet, ce qui est cohérent avec l'idée qu'ArcFace rapproche chaque image du « centre » de sa classe. Mais attention : ces deux captures n'ont pas la **même perplexité** (5 et 10) ni la même image de départ, donc c'est une illustration qualitative, pas une preuve. Les chiffres de Recall@k (écart de 1 à 3 points, non concluant sur 2 graines) ne montrent pas une grande différence.

### 5.3 Classer les échecs

Ces grilles montrent des requêtes **ratées en Recall@1** : cadre **bleu** = la requête, puis ses 5 plus proches voisins, cadre **vert** = même espèce, cadre **rouge** = autre espèce. Par construction, le premier voisin est toujours rouge. (Les deux grilles ne montrent pas les mêmes requêtes : chaque modèle a tiré au hasard 8 requêtes parmi *ses* échecs.)

**Triplet** (`failures_triplet.png`) – 10 voisins corrects sur 40 :

![échecs du triplet](failures_triplet.png)

**ArcFace** (`failures_arcface.png`) – 13 voisins corrects sur 40 :

![échecs d'ArcFace](failures_arcface.png)

J'ai classé chaque requête à l'œil, d'après l'aspect des images (je n'ai pas vérifié les noms d'espèces ligne par ligne).

| Catégorie | Triplet (sur 8 requêtes) | ArcFace (sur 8 requêtes) | Exemple |
|---|---|---|---|
| **Espèces très proches** | 5 (troglodytes, viréos, bruants, parulines) | 4 (parulines jaunes, sternes) | Bruants à tête rayée ; sternes entre elles |
| **Arrière‑plan dominant** | 2 (ciel bleu ; paysage) | 2 (gravier ; photos « oiseau tenu en main ») | Un petit oiseau brun sur le même gravier que la requête |
| **Occultation / sujet minuscule** | 2 (oiseau caché dans les branches ; oiseau sombre minuscule) | 3 (buisson épineux ; conifère ; feuilles) | Petit oiseau presque invisible dans un buisson |
| **Pose** | 0 | 1 (sterne ailes levées au sol) | Requête ailes levées, voisins en vol |
| **Couleur dominante (autre)** | 0 | 1 (hirondelle noir/blanc/roux → pics noir/blanc/rouge) | Même palette, famille différente |
| **Mâle / femelle différents** | non identifié | non identifié | Je n'ai pas pu le montrer avec certitude |

(Certaines requêtes cumulent deux causes, par exemple un bruant caché dans les branches : j'ai compté la cause qui me paraît principale. Les totaux d'une colonne dépassent donc 8 à cause de ces doubles causes.)

**Hypothèses et remèdes, par catégorie :**

1. **Espèces très proches** (la catégorie la plus fréquente). *Hypothèse :* les différences entre espèces sont très fines (petit détail du bec, du masque, des ailes), alors que l'embedding capte surtout l'allure générale et la couleur. *Remèdes :* images à plus haute résolution, backbone plus puissant, plus de classes d'entraînement, mines de négatifs plus difficiles, attention aux parties de l'oiseau (tête, bec).
2. **Arrière‑plan dominant** (gravier, ciel bleu, main qui tient l'oiseau). *Hypothèse :* le réseau compare le décor autant que l'oiseau. Dans ArcFace, trois voisins sur cinq de la première requête sont des oiseaux tenus à la main : c'est le contexte, pas l'espèce, qui les rapproche. *Remèdes :* recadrer sur l'oiseau (CUB fournit des boîtes englobantes), augmentations qui changent le fond (copier‑coller de l'oiseau sur d'autres fonds, effacement aléatoire).
3. **Occultation / petit sujet.** *Hypothèse :* peu de pixels utiles et beaucoup de branches ; le recadrage central à 224 ne cible pas l'oiseau. *Remèdes :* détecteur d'oiseau puis recadrage avant l'embedding, résolution plus élevée, moyenne de plusieurs recadrages au test.
4. **Pose** (ailes levées, vol, vue de dos). *Hypothèse :* l'apparence change beaucoup avec la pose, et l'entraînement ne voit que recadrage et retournement. *Remèdes :* augmentations géométriques (rotation, perspective), davantage d'exemples par pose.
5. **Couleur dominante.** *Hypothèse :* le réseau utilise la palette de couleurs comme raccourci (comme le raccourci de couleur vu à l'exercice 3). Le coût CUB n'inclut **aucune augmentation de couleur** (seulement recadrage et retournement). *Remède :* ajouter une distorsion de couleur ou du niveau de gris.
6. **Mâle / femelle d'aspect différent.** *Hypothèse (non vérifiée ici) :* les deux sexes d'une même espèce peuvent différer beaucoup et se retrouver loin l'un de l'autre. *Remède :* utiliser plusieurs prototypes par classe (sous‑centres) et vérifier avec les noms d'espèces.

**Comparaison des deux grilles (à ne pas sur‑interpréter) :** sur ces 8 requêtes, ArcFace a un peu plus de bons voisins (13 sur 40) que le triplet (10 sur 40), mais ce sont des requêtes différentes tirées au hasard parmi des échecs : cela ne prouve rien de plus que ce que disent les Recall@k.

### 5.4 Les limites de t‑SNE et d'UMAP

Ces cartes sont très utiles pour *regarder*, mais pas pour *mesurer* :

- **La taille des amas et les distances entre amas ne veulent rien dire** : t‑SNE conserve les voisinages locaux, pas les distances globales.
- **Le résultat dépend des réglages** (perplexité, nombre d'itérations, initialisation aléatoire). Ci‑dessous, le *même* encodeur (SimCLR 30 époques) avec une perplexité de 12 au lieu de 30 donne une carte d'allure différente :

![t-SNE SimCLR 30 époques, perplexité 12](img/ex5_cifar_simclr_perplexite12.png)

- **On peut voir des amas qui n'existent pas**, ou rater des structures qui existent. Je me suis arrêté vers l'itération 300 à 500 : c'est arbitraire.
- **On ne regarde qu'un petit échantillon** : 2000 images CIFAR, 20 espèces CUB (1165 images).
- **La PCA** est linéaire et honnête sur ce qu'elle montre, mais avec seulement deux axes sur 128 elle écrase presque toute la structure. Sur ArcFace, elle donne un nuage dense sans amas :

![PCA ArcFace](img/ex5_cub_arcface_pca.png)

- **UMAP** dépend aussi de ses paramètres (nombre de voisins, distance minimale) et ne garantit pas la structure globale.

C'est pourquoi je me suis appuyé sur les **voisinages** (qui sont les plus fiables) et sur les chiffres (k‑NN, Recall@k), pas sur l'aspect général des nuages.

---

## Rapport final

### A. Tous les encodeurs CIFAR‑10

| Encodeur | Étiquettes | k‑NN | Sonde linéaire | Coût GPU (pré‑entraînement) |
|---|---|---|---|---|
| Aléatoire | 100 % | 0,3901 | 0,4264 | 0 |
| Aléatoire | 10 % | 0,3227 | 0,3774 | 0 |
| Aléatoire | 1 % | 0,2489 | 0,2645 | 0 |
| SimCLR mon run (30 ép., h) | 100 % | 0,7800 | 0,8110 | 9,3 min (MIG) |
| SimCLR mon run (30 ép., h) | 10 % | 0,7405 | 0,7744 | 9,3 min |
| SimCLR mon run (30 ép., h) | 1 % | 0,6791 | 0,6890 | 9,3 min |
| SimCLR mon run (30 ép., z) | 100 % | 0,7693 | 0,7612 | 9,3 min |
| SimCLR mon run (30 ép., z) | 10 % | 0,7367 | 0,7423 | 9,3 min |
| SimCLR mon run (30 ép., z) | 1 % | 0,6876 | 0,6531 | 9,3 min |
| Enseignant, époque 10 | 100 % | 0,6687 | 0,7315 | (fourni) |
| Enseignant, époque 25 | 100 % | 0,7034 | 0,7593 | (fourni) |
| Enseignant, époque 50 | 100 % | 0,7264 | 0,7700 | (fourni) |
| Enseignant, époque 100 | 100 % | 0,7140 | 0,7751 | (fourni) |
| Enseignant, époque 200 | 100 % | 0,7503 | 0,7957 | (fourni) |
| Enseignant, époque 500 (h) | 100 % | 0,8753 | 0,8887 | 51 min (GPU entier) |
| Enseignant, époque 500 (h) | 10 % | 0,8576 | 0,8733 | idem |
| Enseignant, époque 500 (h) | 1 % | 0,8088 | 0,8070 | idem |
| Enseignant, époque 500 (z) | 10 % | 0,8581 | 0,8638 | idem |
| Enseignant, époque 500 (z) | 1 % | 0,8109 | 0,7957 | idem |
| Supervisé (30 ép.) | 100 % | 0,9271 | 0,9270 | 3,8 min |
| Supervisé (30 ép.) | 10 % | 0,6382 | 0,6526 | 0,6 min |

(Précision de la tête propre du supervisé : 0,926 à 100 %, 0,6456 à 10 %.)

### B. Toutes les configurations CUB (Recall@k sur le test)

| Config | Perte | Graine | lr enc. | Marge | best_epoch | R@1 | R@2 | R@4 | R@8 | R@1 val | R@1 classes vues |
|---|---|---|---|---|---|---|---|---|---|---|---|
| imagenet | aucune | 0 | – | – | 0 | 0,4784 | 0,6055 | 0,7326 | 0,8385 | 0,8641 | 0,6098 |
| triplet | triplet | 0 | 1e‑4 | 0,2 | 13 | 0,4600 | 0,5885 | 0,7097 | 0,8152 | 0,8557 | 0,8343 |
| triplet‑s1 | triplet | 1 | 1e‑4 | 0,2 | 6 | 0,4620 | 0,5982 | 0,7206 | 0,8219 | 0,8523 | 0,7594 |
| triplet‑lr3e5 | triplet | 0 | 3e‑5 | 0,2 | 11 | 0,4899 | 0,6190 | 0,7367 | 0,8322 | 0,8591 | 0,7489 |
| arcface | ArcFace | 0 | 1e‑4 | m = 0,3 | 5 | 0,4882 | 0,6117 | 0,7319 | 0,8238 | 0,8658 | 0,8729 |
| arcface‑s1 | ArcFace | 1 | 1e‑4 | m = 0,3 | 4 | 0,4745 | 0,6008 | 0,7203 | 0,8145 | 0,8725 | 0,8427 |
| arcface‑m05 | ArcFace | 0 | 1e‑4 | m = 0,5 | 5 | 0,4868 | 0,6074 | 0,7205 | 0,8229 | 0,8624 | 0,8624 |
| arcface‑lr3e5 | ArcFace | 0 | 3e‑5 | m = 0,3 | 8 | **0,5042** | **0,6296** | **0,7465** | **0,8422** | 0,8742 | 0,8476 |

Tous ont été entraînés 15 époques (≈ 1,2 à 1,7 minute). Le meilleur : **ArcFace avec lr 3·10⁻⁵** (R@1 0,504). Il bat `imagenet` de 2,6 points en R@1 et de 0,4 point en R@8, donc le gain reste modeste.

### C. Analyse des courbes et des visualisations

**Convergence de SimCLR.** La perte descend régulièrement (6,90 → 3,08) et le k‑NN grimpe sans plafonner : à 30 époques, le réseau est loin d'avoir convergé. Les checkpoints de l'enseignant le confirment : on gagne environ 10 points entre 30 et 500 époques, dont une grosse partie dans la dernière phase, quand le taux d'apprentissage devient très petit (0,75 → 0,875 entre l'époque 200 et 500).

**Effet de la température et des augmentations.** τ = 0,2 est la meilleure valeur testée (k‑NN 0,702) ; trop basse (0,05) on est gêné par les faux négatifs, trop haute (0,5 ; 1) les négatifs difficiles sont dilués. Sans distorsion de couleur ou sans recadrage, le k‑NN s'effondre (0,46 et 0,43) alors que la perte est plus basse : le réseau triche avec des raccourcis. Les mesures d'alignement et d'uniformité ne repèrent pas ce problème.

**Triplets actifs.** La proportion d'ancres actives reste à 100 % pendant 8 époques puis tombe à ≈ 70 % : la marge est enfin respectée pour une partie des ancres, signe que les espèces commencent à se séparer. Avec un lr plus petit (3·10⁻⁵), elle reste à 100 % et la perte baisse à peine (0,21 → 0,199) : le réseau change très lentement, et pourtant son résultat de test est meilleur, ce qui montre à quel point ImageNet est déjà un bon point de départ.

**Organisation des espaces.** Pour CIFAR, les captures montrent des familles (véhicules, animaux) qui se forment d'abord, puis des espèces qui se séparent avec l'entraînement. Pour CUB, les voisinages d'ArcFace sont plus regroupés par espèce que ceux du triplet, mais la différence en Recall@k reste petite et pas démontrée. Les échecs viennent surtout d'espèces très proches, de décors dominants et d'oiseaux petits ou cachés.

### D. Deux recommandations concrètes

**1. J'ai 1 million d'images sans étiquettes et 5000 images étiquetées. Que ferais‑je ?**

Je pré‑entraînerais d'abord un encodeur avec SimCLR sur le million d'images sans étiquettes, puis je mesurerais (k‑NN, sonde linéaire) ou j'affinerais avec les 5000 étiquettes. Mes résultats le soutiennent : avec 10 % des étiquettes de CIFAR‑10 (justement 5000 images), SimCLR atteint 0,873 contre 0,646 pour le supervisé, soit plus de 20 points d'écart.

Points d'attention, tirés de mes expériences :

- **Garder des augmentations fortes** : recadrage *et* distorsion de couleur (les supprimer fait chuter le k‑NN de 24 à 27 points).
- **Température autour de 0,2**, et un **grand batch** (≥ 512) : l'accumulation de gradients ne remplace pas de vrais négatifs.
- **Utiliser la représentation h** (avant la tête de projection), pas z.
- **Prévoir un gros budget de calcul** : sur CIFAR, 500 époques valent bien mieux que 30. Avec 1 million d'images, une époque coûte 20 fois plus qu'une époque CIFAR ; il faut donc compter en nombre d'itérations plutôt qu'en époques.
- **Surveiller le chargement des données** : mes entraînements étaient limités par le CPU (les augmentations), pas par le GPU. Avec un million d'images, il faudrait plus de workers ou des augmentations sur GPU.
- **Toujours comparer à une base solide** : sur CUB, les poids ImageNet de départ étaient presque aussi bons que tout ce que j'ai entraîné. Si un modèle pré‑entraîné public existe pour mon domaine d'images, je commencerais par lui.
- Mesurer sur un petit jeu de validation étiqueté, pas sur les mêmes 5000 étiquettes d'entraînement.

**2. Un moteur de recherche de produits par image.**

Ce que je ferais, d'après ce TP :

- Partir d'un **backbone pré‑entraîné** et l'affiner avec une perte de métrique (**ArcFace** si on a plusieurs photos par référence produit, **triplet batch‑hard** avec échantillonnage P×K sinon). Mes résultats ne permettent pas de dire lequel est meilleur (écart de 1 à 3 points non concluant sur 2 graines) ; ArcFace converge plus vite (meilleure époque à 4‑5). Je choisirais sur la validation de *mes* données.
- Utiliser un **petit taux d'apprentissage** pour le backbone (3·10⁻⁵ a été meilleur que 10⁻⁴ pour les deux pertes).
- **Valider sur des produits jamais vus** (classes disjointes), puisque le catalogue évolue : la bonne métrique est le Recall@k sur des produits nouveaux. C'est ce qui sépare un bon moteur d'un moteur qui a seulement appris par cœur le catalogue d'entraînement (R@1 entraînement 0,87 contre 0,49 pour de nouvelles classes).
- **Choisir l'époque sur la validation**, pas avec la perte d'entraînement (ArcFace atteint son meilleur à l'époque 5 puis se dégrade).
- **Recadrer sur le produit** et ajouter des augmentations de fond et de couleur pour limiter les erreurs liées au décor.
- **Plusieurs graines** pour savoir si une amélioration est réelle.
- Stocker les embeddings normalisés et chercher avec un index de plus proches voisins.

---

## Ce que je retiens

- SimCLR apprend de bonnes features **sans étiquettes**, mais il lui faut beaucoup de calcul. Son grand intérêt, c'est quand les étiquettes sont rares.
- Les **augmentations** ne sont pas un détail : ce sont elles qui définissent ce que le réseau doit ignorer. Sans elles, il prend des raccourcis.
- Une **perte qui baisse ne veut pas dire un bon modèle** : il faut regarder des mesures sur des données jamais vues.
- Les **visualisations** aident à comprendre où le modèle se trompe, mais il ne faut pas les croire à la lettre.
- Limites de mon travail : une seule graine pour presque toutes les expériences, des ablations à 10 époques seulement, un test d'environ 6000 images (incertitude de l'ordre de ±0,7 point) et un classement des échecs fait à l'œil.

---

## Annexe : sortie brute de `summarize.py`

### results_cub.csv

| tag | loss | epochs | best_epoch | seed | margin | arc_s | arc_m | R1_val | R@1 | R@2 | R@4 | R@8 | R1_train_classes | total_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| imagenet | none | 0 | 0 | 0 | 0.2 | 30.0 | 0.3 | 0.8641 | 0.4784 | 0.6055 | 0.7326 | 0.8385 | 0.6098 | 0.2 |
| triplet | triplet | 15 | 13 | 0 | 0.2 | 30.0 | 0.3 | 0.8557 | 0.46 | 0.5885 | 0.7097 | 0.8152 | 0.8343 | 1.3 |
| arcface | arcface | 15 | 5 | 0 | 0.2 | 30.0 | 0.3 | 0.8658 | 0.4882 | 0.6117 | 0.7319 | 0.8238 | 0.8729 | 1.2 |
| triplet-s1 | triplet | 15 | 6 | 1 | 0.2 | 30.0 | 0.3 | 0.8523 | 0.462 | 0.5982 | 0.7206 | 0.8219 | 0.7594 | 1.6 |
| arcface-s1 | arcface | 15 | 4 | 1 | 0.2 | 30.0 | 0.3 | 0.8725 | 0.4745 | 0.6008 | 0.7203 | 0.8145 | 0.8427 | 1.3 |
| arcface-m05 | arcface | 15 | 5 | 0 | 0.2 | 30.0 | 0.5 | 0.8624 | 0.4868 | 0.6074 | 0.7205 | 0.8229 | 0.8624 | 1.2 |
| triplet-lr3e5 | triplet | 15 | 11 | 0 | 0.2 | 30.0 | 0.3 | 0.8591 | 0.4899 | 0.619 | 0.7367 | 0.8322 | 0.7489 | 1.3 |
| arcface-lr3e5 | arcface | 15 | 8 | 0 | 0.2 | 30.0 | 0.3 | 0.8742 | 0.5042 | 0.6296 | 0.7465 | 0.8422 | 0.8476 | 1.7 |

### results_eval.csv

| tag | kind | ckpt_epoch | space | label_frac | knn | probe |
|---|---|---|---|---|---|---|
| random | random | — | h | 1.0 | 0.3901 | 0.4264 |
| random | random | — | h | 0.1 | 0.3227 | 0.3774 |
| random | random | — | h | 0.01 | 0.2489 | 0.2645 |
| teacher-ep10 | simclr | 10 | h | 1.0 | 0.6687 | 0.7315 |
| teacher-ep25 | simclr | 25 | h | 1.0 | 0.7034 | 0.7593 |
| teacher-ep50 | simclr | 50 | h | 1.0 | 0.7264 | 0.77 |
| teacher-ep100 | simclr | 100 | h | 1.0 | 0.714 | 0.7751 |
| teacher-ep200 | simclr | 200 | h | 1.0 | 0.7503 | 0.7957 |
| teacher-ep500 | simclr | 500 | h | 1.0 | 0.8753 | 0.8887 |
| teacher-ep500 | simclr | 500 | h | 0.1 | 0.8576 | 0.8733 |
| teacher-ep500 | simclr | 500 | h | 0.01 | 0.8088 | 0.807 |
| teacher-ep500 | simclr | 500 | z | 0.1 | 0.8581 | 0.8638 |
| teacher-ep500 | simclr | 500 | z | 0.01 | 0.8109 | 0.7957 |
| sup-e30 | sup | 30 | h | 1.0 | 0.9271 | 0.927 |
| sup-e30-frac10 | sup | 30 | h | 0.1 | 0.6382 | 0.6526 |
| e30 | simclr | 30 | h | 1.0 | 0.78 | 0.811 |
| e30 | simclr | 30 | h | 0.1 | 0.7405 | 0.7744 |
| e30 | simclr | 30 | h | 0.01 | 0.6791 | 0.689 |
| e30 | simclr | 30 | z | 1.0 | 0.7693 | 0.7612 |
| e30 | simclr | 30 | z | 0.1 | 0.7367 | 0.7423 |
| e30 | simclr | 30 | z | 0.01 | 0.6876 | 0.6531 |

### results_simclr.csv

| tag | epochs | batch | accum | tau | aug | seed | loss_init | loss_final | knn | align | uniform | epoch_s | total_min | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e30 | 30 | 512 | 1 | 0.2 | full | 0 | 6.8997 | 3.0804 | 0.7804 | 0.2962 | -3.7672 | 18.9 | 9.3 | 2.64 |
| abl-ref | 10 | 256 | 1 | 0.2 | full | 0 | 6.217 | 2.6971 | 0.7019 | 0.3566 | -3.6965 | 12.6 | 2.7 | 1.42 |
| abl-tau005 | 10 | 256 | 1 | 0.05 | full | 0 | 8.1834 | 0.713 | 0.6763 | 0.3767 | -3.4433 | 22.0 | 2.9 | 1.42 |
| abl-tau05 | 10 | 256 | 1 | 0.5 | full | 0 | 6.1509 | 4.6796 | 0.6697 | 0.2796 | -3.2921 | 20.4 | 3.6 | 1.42 |
| abl-tau1 | 10 | 256 | 1 | 1.0 | full | 0 | 6.1792 | 5.4327 | 0.6225 | 0.2391 | -2.7925 | 13.0 | 2.8 | 1.42 |
| abl-nocolor | 10 | 256 | 1 | 0.2 | no-color | 0 | 5.505 | 2.0166 | 0.459 | 0.1596 | -3.843 | 6.5 | 1.2 | 1.42 |
| abl-nocrop | 10 | 256 | 1 | 0.2 | no-crop | 0 | 6.0211 | 1.6042 | 0.4332 | 0.0202 | -3.9248 | 17.8 | 2.9 | 1.42 |
| abl-b64 | 10 | 64 | 1 | 0.2 | full | 0 | 4.8386 | 1.4962 | 0.6974 | 0.3501 | -3.6699 | 15.4 | 3.0 | 0.82 |
| abl-b64-acc4 | 10 | 64 | 4 | 0.2 | full | 0 | 4.8386 | 1.5188 | 0.694 | 0.3523 | -3.6556 | 13.3 | 2.3 | 0.87 |

### results_sup.csv

| tag | epochs | label_frac | seed | test_acc | total_min |
|---|---|---|---|---|---|
| e30 | 30 | 1.0 | 0 | 0.926 | 3.8 |
| e30-frac10 | 30 | 0.1 | 0 | 0.6456 | 0.6 |
