# Partie P2 — code d'entraînement + stratégie multi-5

## Où est quoi
| Fichier | Rôle |
|---|---|
| `src/config.py` | Protocole commun : seed 42, batch 32, 30 epochs max, patience 5, learning rates, split 70/15/15, chemin du dataset |
| `src/p2_data.py` | `build_splits()` -> `splits/splits.csv` ; `load_split(split, strategy)` ; `compute_class_weights(strategy)` ; les 3 stratégies `binary`, `multi5`, `multi4` |
| `src/models.py` | `build_cnn_scratch()` (CNN maison), `build_transfer_model("vgg19"/"inception_v3")`, `unfreeze_top_layers()` |
| `src/train_utils.py` | `run_experiment()` (entraîne, courbes, matrice de confusion, JSON, TensorBoard), `plot_architecture()`, `evaluate_on_test()`, `show_misclassified()` |
| `strategies/multi5/01_5class_home_made_CNN_Architecture.ipynb` | CNN maison, sans / avec class_weight (+ bonus data augmentation) |
| `strategies/multi5/02_5class_transfer_learning_architecture_model_1.ipynb` | VGG19 (transfer learning), sans / avec class_weight (+ bonus fine-tuning) |
| `strategies/multi5/03_5class_transfer_learning_architecture_model_2.ipynb` | placeholder de l'équipe, libre (ex. InceptionV3 en 299x299) |
| `strategies/multi5/04_5class_synthese_strategie.ipynb` | Tableau, F1 par classe, confusions pour la stratégie |
| `synthese_globale_et_test_set.ipynb` | Tableau global (toutes stratégies), biais/variance, méthodes d'amélioration, choix, **test set** |
| `00_livrable_1_final.ipynb` | notebook final lu par le prof (P1) : y reprendre les résultats des notebooks ci-dessus |

## Le mail du prof, point par point
| Exigence | Où |
|---|---|
| 2 architectures (maison + transfer learning) | notebooks 01 et 02 |
| Stratégies binaire / multi-5 / multi-4 (optionnelle) | variable `STRATEGY` en tête de chaque notebook |
| class_weight / pas class_weight | 2 runs par modèle dans 01 et 02 |
| Schéma de l'architecture | `plot_architecture()` -> `results/figures/*_architecture.png` |
| Courbes accuracy / val_accuracy et loss / val_loss | `results/figures/<run>_curves.png` |
| Matrice de confusion | `results/figures/<run>_confusion.png` |
| Courbes dans TensorBoard | `logs/<stratégie>/<run>/` (+ matrice de confusion par epoch dans l'onglet Images) |
| Tableau architecture / stratégie / accuracy / F1 | `synthese_globale_et_test_set.ipynb` -> `results/tableau_synthese.csv` et `.md` |
| Analyse des résultats et choix | `synthese_globale_et_test_set.ipynb` (sections à rédiger) |
| Résultat sur le test set du modèle choisi | même notebook -> `evaluate_on_test()` -> `results/TEST_<run>.json` |

## Pour les autres stratégies (P1 binaire, P3 multi-4)
Copier le contenu de mes notebooks 01 et 02 dans vos fichiers `01_Binary_...` / `02_Binary_...` (ou `..._4class_...`) et **changer une seule ligne** : `STRATEGY = "binary"` (ou `"multi4"`).
Classes, poids, noms de runs et JSON s'adaptent. Le `splits/splits.csv` doit être le même pour tous.

## Lancer (conteneur Docker du prof)
1. Le dataset est lu dans `data/raw/dataset_livrable_1` (voir `src/config.py`). Le projet doit être dans un dossier monté dans le conteneur.
2. **Ne pas faire `pip install -r requirements.txt`** dans le conteneur : il fixe TensorFlow 2.16.1 alors que l'image du prof utilise la dernière version. Installer seulement ce qui manque : `pip install scikit-learn pillow tensorboard pandas matplotlib`.
3. Exécuter 01, 02, 04, puis `synthese_globale_et_test_set`. **Une seule personne** génère `splits/splits.csv` (1re exécution de `build_splits()`) et le committe ; les autres le récupèrent.
4. TensorBoard : voir la section dédiée des notebooks (le conteneur ne publie que le port 8888).

## Règles
- Les métriques des runs sont calculées sur la **validation**. Le **test set** n'est utilisé qu'une fois (`evaluate_on_test`, qui refuse un second modèle).
- Les checkpoints `*.keras` ne passent pas par Git (`.gitignore`) : à transmettre autrement pour le test set.
- Test rapide sans GPU ni vrai dataset : `python src/make_fake_dataset.py data/fake_dataset` puis
  `LEYENDA_DATA_DIR=data/fake_dataset LEYENDA_IMG_SIZE=64 LEYENDA_EPOCHS=3 LEYENDA_WEIGHTS=none` (jamais pour les vrais runs).
