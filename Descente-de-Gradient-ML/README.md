# La descente de gradient pour l'apprentissage automatique

Implémentation complète **« à la main » avec NumPy** des principaux algorithmes d'optimisation et d'apprentissage supervisé. La bibliothèque `scikit-learn` n'est utilisée que pour charger les jeux de données réels et **vérifier** la justesse numérique de nos implémentations.

---

## Sommaire

1. [Structure du dépôt](#structure-du-dépôt)
2. [Jeux de données utilisés](#jeux-de-données-utilisés)
3. [Explication des méthodes](#explication-des-méthodes)
4. [Quand utiliser ces méthodes en recherche et en pratique ?](#quand-utiliser-ces-méthodes-en-recherche-et-en-pratique-)
5. [Exemples d'utilisation](#exemples-dutilisation)
6. [Vérification des résultats](#vérification-des-résultats)
7. [Résultats graphiques](#résultats-graphiques)
8. [Installation et exécution](#installation-et-exécution)

---

## Structure du dépôt

```text
Descente-de-Gradient-ML/
├── descente_de_gradient_apprentissage.ipynb   # Notebook Jupyter complet et exécuté
├── figures/                                   # Graphiques extraits du notebook (PNG haute résolution)
│   ├── pb_p1_pas.png
│   ├── pb_p2_ridge.png
│   ├── pb_p3_chemin_lasso.png
│   ├── pb_p4_bilan.png
│   ├── ex2_noyau_1D.png
│   ├── ex2_noyau_convergence.png
│   ├── ex3_logistique.png
│   ├── ex4_svm.png
│   └── ex5_softmax.png
├── .gitignore
└── README.md
```

---

## Jeux de données utilisés

| Partie | Jeu de données | Taille | Tâche |
|---|---|---|---|
| **Problème (parties 1 à 4)** | *Diabetes* | 442 patients (353 train / 89 test), 10 variables | Régression linéaire, Ridge, Lasso (Huber), Elastic Net |
| **Exercice 2** | *Diabetes* | 442 patients, 1 puis 10 variables | Régression non linéaire par noyaux (*Kernel Ridge*) |
| **Exercices 3 et 4** | *Breast Cancer Wisconsin* | 569 tumeurs (426 train / 143 test), 30 variables | Classification binaire : régression logistique, SVM linéaire |
| **Exercice 5** | *Wine* | 178 vins (124 train / 54 test), 13 variables, 3 classes | Classification multiclasse : régression softmax |

---

## Explication des méthodes

### 1. Descente de gradient (GD) et descente stochastique (SGD)
- **Descente de gradient à pas fixe** (`descente_gradient`) : met à jour le vecteur de paramètres selon $w_{k+1} = w_k - \eta \nabla J(w_k)$ jusqu'à ce que $\|\nabla J(w_k)\| < \text{tol}$. Pour une fonction $L$-lisse, la convergence est garantie si $0 < \eta < \frac{2}{L}$, et le pas optimal théorique est souvent $\eta = \frac{1}{L}$.
- **Descente stochastique / mini-lots** (`descente_stochastique`) : à chaque époque, les données sont mélangées puis découpées en lots de taille `taille_lot` ($1$ pour SGD pure, $32$ pour mini-lots, $m$ pour gradient complet). Cela réduit fortement le coût par mise à jour sur les grands jeux de données.

### 2. Régression linéaire et régularisations (Problème, parties 1 à 4)
- **Moindres carrés ordinaires (MCO)** : minimise $J(w) = \frac{1}{2m}\|y - Aw\|_2^2$.
- **Ridge ($\ell_2$)** : ajoute la pénalité $\frac{\lambda}{2}\sum_{j \ge 1} w_j^2$ (le biais $w_0$ n'est pas pénalisé). Elle améliore le conditionnement et réduit la variance sans annuler les coefficients.
- **Lasso lissé par Huber ($\ell_1$)** : remplace la valeur absolue $|w_j|$ (non différentiable en $0$) par la fonction de Huber $H_\varepsilon(w_j)$, différentiable partout, permettant d'appliquer la descente de gradient classique avec un pas $1 / L$ où $L = \lambda_{\max}(B^\top B / m) + \lambda / \varepsilon$.
- **Elastic Net ($\ell_1 + \ell_2$)** : combine les pénalités Lasso ($\lambda \alpha$) et Ridge ($\lambda(1 - \alpha)$). Elle sélectionne les variables tout en gérant l'**effet de groupe** lorsque plusieurs variables sont fortement corrélées (ex. `s1` et `s2`, corrélées à `0,89`).

### 3. Régression non linéaire par noyaux (*Kernel Ridge*)
Utilise le noyau gaussien (RBF) :

$$k(x_i, x_j) = \exp\!\left(-\frac{\|x_i - x_j\|_2^2}{2\sigma^2}\right)$$

La solution exacte est $\alpha^* = (K + m\lambda I)^{-1} y_c$. Le notebook compare :
- la descente de gradient **simple** (très mal conditionnée : $\kappa = 6{,}4 \times 10^{11}$),
- la descente de gradient **préconditionnée** (conditionnement réduit à $\kappa = 773$, convergence spectaculaire).

### 4. Régression logistique (Classification binaire)
Minimise l'entropie croisée binaire régularisée $\ell_2$, écrite de manière numériquement stable avec `np.logaddexp(0, z) - y * z`. La constante de Lipschitz est bornée par $L = \frac{1}{4}\lambda_{\max}(C^\top C / m) + \lambda$.

### 5. SVM linéaire à marge souple
Minimise la perte charnière (*hinge loss*) régularisée :
- **Charnière lissée** (`svm_lisse`) : remplace $\max(0, 1 - z)$ par une version $\mathcal{C}^1$ paramétrée par $h \in \{1{,}0 ; 0{,}1 ; 0{,}01\}$. Plus $h$ est petit, plus l'approximation est fidèle mais plus la convergence est lente.
- **Pegasos** : algorithme stochastique utilisant directement le sous-gradient avec un pas décroissant $\eta_t = \frac{1}{\lambda t}$. La moyenne des itérés de la seconde moitié stabilise fortement la solution.

### 6. Régression softmax (Classification multiclasse)
Généralise la régression logistique à $K = 3$ classes via la fonction softmax numériquement stable (soustraction du maximum ligne par ligne) et minimise l'entropie croisée multiclasse.

---

## Quand utiliser ces méthodes en recherche et en pratique ?

| Méthode | Quand l'utiliser ? | Points forts | Limites |
|---|---|---|---|
| **Descente de gradient (GD)** | Problèmes lisses de taille petite à moyenne | Stable, déterministe, convergence monotone avec pas $1/L$ | Coûteuse par itération si $m$ est très grand |
| **SGD / Mini-lots** | Grands jeux de données, apprentissage profond, flux en ligne | Très rapide pour atteindre une bonne solution approchée | Bruit autour de l'optimum, réglage du pas délicat |
| **Ridge ($\ell_2$)** | Variables corrélées, multicolinéarité, surapprentissage | Solution stable, préservation de toutes les variables | Ne fait pas de sélection de variables |
| **Lasso ($\ell_1$)** | Recherche de modèles parcimonieux (génomique, biomarqueurs) | Annule les coefficients inutiles, interprétable | Instable face aux groupes de variables corrélées |
| **Elastic Net** | Haute dimension ($p \gg m$) avec variables corrélées | Sélection de variables + stabilité de groupe | Deux hyperparamètres ($\lambda, \alpha$) à régler |
| **Kernel Ridge** | Relations fortement non linéaires sur petits/moyens jeux | Très flexible et précis sans ingénierie manuelle de features | Matrice $K$ de taille $m \times m$ coûteuse si $m$ est grand |
| **Régression logistique** | Classification binaire calibrée (santé, scoring, finance) | Donne des probabilités interprétables, rapide, convexe | Frontière de décision linéaire |
| **SVM (charnière / Pegasos)** | Classification à grande marge, données de grande dimension | Robuste, ne dépend que des vecteurs de support | Pas de probabilités natives |
| **Softmax** | Classification multiclasse linéaire (baseline solide) | Simple, convexe, sortie probabiliste sur $K$ classes | Limité aux frontières linéaires |

---

## Exemples d'utilisation

### Exécuter une descente de gradient générique
```python
w_gd, hist_gd, k_gd = descente_gradient(
    grad_mc,
    np.zeros(n),
    pas=1 / L,
    n_iter=20000,
    tol=1e-6,
    cout=cout_mc
)
```

### Lancer Elastic Net et comparer avec `scikit-learn`
```python
w_en, _, k_en = elastic_net(A_tr, y_tr, lam=1.0, alpha=0.5)
ref = ElasticNet(alpha=1.0, l1_ratio=0.5, tol=1e-10, max_iter=100000).fit(X_tr, y_tr)
ecart = np.max(np.abs(w_en[1:] - ref.coef_))  # ~ 0.001
```

### Comparer gradient simple vs préconditionné pour *Kernel Ridge*
```python
a_s, err_s = kernel_ridge_gd(K, y_c, lam_kr, 20000, preconditionne=False, K_test=K_te, y_test=y_te, b=b_moy)
a_p, err_p = kernel_ridge_gd(K, y_c, lam_kr, 20000, preconditionne=True, K_test=K_te, y_test=y_te, b=b_moy)
```

---

## Vérification des résultats

Toutes les implémentations « à la main » ont été **vérifiées** face aux solutions analytiques exactes ou à `scikit-learn` :

| Méthode | Référence de vérification | Écart / Performance mesurée | Statut |
|---|---|---|---|
| **MCO (*Diabetes*, 10 var.)** | Équations normales (`np.linalg.solve`) | Écart max `7.49e-05` (`5679` pas, `RMSE = 58.52`, `R² = 0.332`) | Validé |
| **Ridge (*Diabetes*, poly.)** | Solution analytique Ridge | Écart max `7.51e-07` (`290` pas, $\lambda = 0.5623$, `MSE test = 5066`) | Validé |
| **Lasso Huber (*Diabetes*, poly.)** | Validation croisée 5 blocs | $\lambda = 3.162$, `MSE test = 5097`, `21` variables actives | Validé |
| **Elastic Net (*Diabetes*, 10 var.)** | `sklearn.linear_model.ElasticNet` | Écart max `0.001` (`13801` pas, `MSE test poly = 5049`) | Validé |
| **Kernel Ridge (*Diabetes*, 10 var.)** | `sklearn.kernel_ridge.KernelRidge` | Écart max `3.0e-12` ($\sigma = 6$, $\lambda = 0.001$, `MSE test = 3365`) | Validé |
| **Kernel Ridge (GD précond.)** | Solution exacte $\alpha^*$ | Écart max `2.3e-09` après `20000` pas (vs `3.9e+02` sans précond.) | Validé |
| **Régression logistique (*Breast Cancer*)** | `sklearn.linear_model.LogisticRegression` | Écart max `4.26e-05` (`2475` pas, exactitude test `95,1 %`) | Validé |
| **SVM lissé ($h=0.01$)** | `sklearn.svm.LinearSVC` | Exactitude test identique : `95,8 %` (`34` vecteurs de support / `426`) | Validé |
| **SVM Pegasos (moy. 2e moitié)** | Charnière exacte / `LinearSVC` | `J = 0.0568`, exactitude test `95,1 %` | Validé |
| **Softmax (*Wine*, 3 classes)** | Matrice de confusion sur test | Exactitude test **`100,0 %` (`54/54`)**, `J = 0.0122` | Validé |

### Bilan comparatif sur *Diabetes* (MSE sur le jeu de test, 89 patients)

| Modèle | MSE test | Variables actives |
|---|---|---|
| MCO (10 variables) | `3424` | `10` |
| **Kernel Ridge ($\sigma = 6, \lambda = 0{,}001$)** | **`3365`** | noyau RBF |
| Elastic Net ($\lambda = 1, \alpha = 0{,}5$) | `5049` | `46` |
| Ridge ($\lambda = 0{,}562$) | `5066` | `55` (affichées 65) |
| Lasso ($\lambda = 3{,}16$) | `5097` | `21` |
| MCO (polynomiales) | `5200` | `55` (affichées 65) |

> **Note de vérification sur le code source :** La fonction `monomes_degre2(X)` génère les produits $x_i x_j$ pour $i \le j$, soit $\frac{10 \times 11}{2} = 55$ variables quadratiques (les 10 termes linéaires $x_j$ sont absents). Les libellés du notebook mentionnent encore « 65 variables », ce qui explique l'affichage `nombre de variables polynomiales : 55`. Pour inclure les 65 termes complets, il suffit de concaténer `X` aux produits quadratiques.

---

## Résultats graphiques

### 1. Influence du pas sur la convergence (*Diabetes*)
![Influence du pas](figures/pb_p1_pas.png)

### 2. Régression Ridge sur variables polynomiales (*Diabetes*)
![Ridge polynomiales](figures/pb_p2_ridge.png)

### 3. Chemin de régularisation du Lasso (Huber, $\varepsilon = 10^{-3}$)
![Chemin Lasso](figures/pb_p3_chemin_lasso.png)

### 4. Bilan comparatif des régularisations (*Diabetes*)
![Bilan régularisations](figures/pb_p4_bilan.png)

### 5. Régression à noyau gaussien en 1D sur l'IMC (*Diabetes*)
![Kernel Ridge 1D](figures/ex2_noyau_1D.png)

### 6. Convergence de *Kernel Ridge* : gradient simple vs préconditionné
![Convergence Kernel Ridge](figures/ex2_noyau_convergence.png)

### 7. Régression logistique : gradient complet, mini-lots et stochastique (*Breast Cancer*)
![Régression logistique](figures/ex3_logistique.png)

### 8. Pertes de classification et marges du SVM (*Breast Cancer*)
![SVM marges et pertes](figures/ex4_svm.png)

### 9. Convergence de la régression softmax (*Wine*, 3 classes)
![Softmax Wine](figures/ex5_softmax.png)

---

## Installation et exécution

```bash
git clone <url-du-depot>
cd Descente-de-Gradient-ML
pip install numpy matplotlib scikit-learn jupyter
jupyter notebook descente_de_gradient_apprentissage.ipynb
```
