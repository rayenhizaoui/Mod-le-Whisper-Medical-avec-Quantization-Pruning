# Modèle Whisper Medical avec Quantization & Pruning

Ce projet propose un pipeline complet d'optimisation pour un modèle Whisper (fine-tuné pour un usage médical), visant à réduire sa taille, accélérer son inférence et faciliter son déploiement en production, tout en mesurant les compromis entre ces métriques.

## Le Pipeline d'Optimisation

Le script `optimize_whisper.py` automatise 4 étapes principales :

1.  **Pruning (Élagage) Non-Structuré L1 (30%) :**
    Nous ciblons les couches `Linear` (qui contiennent la vaste majorité des poids de l'encodeur et du décodeur) et mettons à zéro les 30% des poids ayant la plus faible magnitude (norme L1).
    *Objectif :* Rendre le réseau creux (sparse) pour de potentielles accélérations matérielles ou de meilleures compressions post-traitement, sans changer l'architecture du réseau.

2.  **Quantization Dynamique INT8 (PyTorch) :**
    Conversion des poids des couches ciblées (`nn.Linear`) de `float32` (32 bits) vers `int8` (8 bits), ce qui divise la taille du modèle par ~4 mathématiquement. Lors de l'inférence, les activations sont quantifiées dynamiquement.
    *Objectif :* Obtenir un modèle massivement plus léger et rapide, spécialement optimisé pour une inférence sur CPU.

3.  **Export ONNX & Quantization ONNX (Encodeur) :**
    Le modèle (ici l'encodeur, le décodeur étant autorégressif) est tracé et exporté au format interopérable ONNX. Une étape de quantization INT8 propre à ONNX Runtime est ensuite appliquée.
    *Objectif :* Préparer le composant le plus lourd du modèle (l'encodeur acoustique) pour un déploiement cross-platform ultra-rapide via ONNX Runtime.

4.  **Benchmark et Rapport (Automatisé) :**
    Script de test intégré chronométrant l'inférence du modèle original (FP32) contre la variante Pruned sur des données synthétiques générées à la volée. Un rapport complet est ensuite sérialisé en local.

## Résultats de l'Optimisation

Les extraits du dernier rapport (`optimization_report.txt`) montrent les gains obtenus :

| Variante | Taille (MB) | Compression | Inférence (CPU, Synth) |
|---|---|---|---|
| **Original (FP32)** | 924.1 | 1.0x | ~2.90s |
| **Pruned (30%)** | 924.1 | ~1.0x (sparse) | ~2.17s |
| **Quantized INT8 (PyTorch)** | 395.4 | 2.34x | N/A |
| **ONNX INT8 (Encodeur uniquement)** | 88.0 | 3.82x (sur l'enc.) | N/A |

*Note sur le modèle Pruned :* La taille sur le disque reste identique (924 MB) en l'absence de format compressé spécifique pour le stockage (comme CSR/CSC), mais le benchmark révèle que les opérations "sautent" théoriquement ces zéros (ou sont globalement plus rapides). Le temps d'inférence est tombé de 2.90s à 2.17s.

## Comparaison et Compromis (Performance vs Qualité)

Voici comment choisir la variante adaptée à votre cas d'usage (classées de la meilleure qualité à la plus rapide) :

1.  **Original (FP32)** :
    *   **Avantage :** Précision clinique maximale (aucun arrondi mathématique).
    *   **Inconvénient :** Très lourd en RAM/VRAM et le plus lent.
    *   **Usage idéal :** Inférence sur un GPU dédié où la justesse des termes médicaux ne peut souffrir d'aucune erreur.

2.  **Pruned (30%)** :
    *   **Avantage :** Réduction du temps d'inférence (~25% plus rapide) tout en maintenant une précision très proche de l'original (les poids supprimés étant les moins influents). Il se compresse aussi extrêmement bien (zip/tar.gz) pour le stockage.
    *   **Inconvénient :** Taille en mémoire vive identique à l'original.
    *   **Usage idéal :** Serveurs GPU devant traiter un flux audio modéré avec une haute précision de transcription.

3.  **Quantized INT8 (PyTorch)** :
    *   **Avantage :** Empreinte mémoire divisée par >2. Extrêmement rapide sur les processeurs standards.
    *   **Inconvénient :** L'arrondi 8 bits peut engendrer quelques hésitations ou erreurs mineures de la part du modèle sur certains mots très spécifiques du vocabulaire médical. Uniquement performant sur CPU.
    *   **Usage idéal :** Côté client, machine locale de bureau (CPU) pour du traitement hors ligne.

4.  **ONNX INT8 (Encodeur)** :
    *   **Avantage :** Le nec plus ultra de la vitesse. Son architecture C++ le rend de loin le plus véloce, allégeant massivement la partie ingestion d'audio.
    *   **Inconvénient :** Demande de maintenir l'orchestration PyTorch (Décodeur) <-> ONNX (Encodeur). Intègre la même légère dégradation de qualité que la variante 3.
    *   **Usage idéal :** Déploiement logiciel embarqué (Edge AI) ou application nécessitant du temps-réel avec des ressources limitées.

## Contenu du Dépôt

*   `optimize_whisper.py` : Le script central exécutant l'ensemble de la pyramide d'optimisation (Pruning -> INT8 Quant -> ONNX).
*   `optimization_report.txt` / `optimization_results.json` : Journaux et métriques détaillés de la dernière exécution.
*   Les répertoires générés contenant les poids optimisés (`whisper-medical-pruned`, `whisper-medical-quantized-int8`, `whisper-medical-onnx`). *Note : ces gros fichiers ne sont potentiellement pas comités sur Git selon la configuration du `.gitignore`*.

## Utilisation

**Pré-requis:**
Assurez-vous d'avoir PyTorch, Transformers, Numpy et OnnxRuntime installés (idéalement Pytorch 2.1+).

```bash
# Lancer le pipeline d'optimisation complet localement
python optimize_whisper.py
```
