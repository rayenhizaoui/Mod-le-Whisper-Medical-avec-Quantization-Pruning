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
