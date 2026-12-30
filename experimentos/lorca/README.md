# lorca & lorca-suave (Generación del 27 · Parámetro Minigolfo)

Implementación autocontenida de `lorca` (**1,0235 BPB** puro, sin reponderado) y `lorca-suave` (**1,0203 BPB** con rampa progresiva suave por idioma/dominio) bajo el presupuesto de **3 × 10¹⁷ FLOPs** (`500 M` tokens, semilla `101`, evaluación congelada `spanislm_bpb_heldout` v1.2, `lm-eval==0.4.13`, `prefix_token_id=1`, `FP32`).

## Arquitectura (`modeling_gen27.py`)

Transformer causal denso de **97,64 M** parámetros (`16` capas, `d=640`, GQA `10Q / 5KV`, `head_dim=64`, `ffn=2560`, contexto `1000`):

- **MLP Spline-KAN cuadrática `C1` por canal:** `z * (a + b * relu(z) + c * relu(-z))`, inicializada a `[0, 1, 0]` (`ReLU²` exacta en paso 0; 3 coeficientes aprendidos por canal, 0 matmuls extra).
- **Atención y conexiones residuales:** RoPE completo (`θ=10000`), QK-RMSNorm + ganancia por cabeza, XSA (exclusive self-attention), Gated Attention, Value Residual (`v0` por cabeza KV), U-Net skips simétricos, mezcla residual desde embedding inicial y Canon-A/C (`k=4`, depthwise causal, init identidad).
- **Memoria léxica y fronteras de documento:** embeddings *untied*, `lag` + `lag2`, doble tabla coprima de bigramas (`65521×32 + 65519×32`), con reset estricto en `<eos>=1` para atención, Canon, `lag/lag2`, bigramas, puntero `pkey` y sufijos.
- **Salida adaptativa en 6 ramas:** puerta contextual aprendida sobre `[generación, puntero neuronal, sufijo 1-gram, 2-gram, 3-gram, 4-gram]` con decaimiento de recencia aprendido por orden, puntero con 32 *buckets* logarítmicos de distancia relativa, sesgo por frecuencia causal y *null-key*, más calibración afín de logits y `z_loss=1e-4`.

## Optimización (`optim_gen27.py`)

- **NorMuon V4 + Cautious Weight Decay** (`wd=0,025`) en matrices 2D ocultas (Q partido en 2 grupos de cabezas, K y V por separado, normalización de varianza $v^{-0,25}$ y *trust cap* del 2 %).
- **AdamW desacoplado** con **`wd=0,0`** en `tokens.weight`, tablas de bigramas, puertas y parámetros 1D (`lr_tokens=0,0075`, `lr_pairs=0,006`, `lr_head=0,0015`, `lr_scalar=0,006`, $\beta_2 = 0,96^{32/100}$).
- Lote global `B=32` (`15.625` pasos = `500 M` tokens), schedule WSD `1-sqrt` (`decay_frac=0,25`, `floor=0,03`) y EMA `0,005`.
- En **`lorca-suave`** se añade únicamente una rampa progresiva lineal `0 → 1` en el 55 % inicial hacia `lang_alpha=0,45`, `byte_lang_beta=0,35`, `wiki_boost=1,30` (ratio ~2,4×, media normalizada a `1,0`, orden secuencial estricto sin descartar ni repetir filas).

## Contabilidad de FLOPs (`flops_audit.py`)

- Parámetros totales y activos: **`97.641.562`**
- `6 × N_act × D`: **`2,9292 × 10¹⁷`** FLOPs
- Ampliado causal exacto (`FlopCounterMode` causal `T+1` + puntero completo + Canon `6N` + NorMuon V4 NS-5 + EMA + índices): **`2,9483 × 10¹⁷`** FLOPs (**+1,72 %** de margen bajo `3 × 10¹⁷`).

## Resultados (`spanislm_bpb_heldout` v1.2, semilla `101`)

| Modelo | `ck_010` | `ck_025` | `ck_050` | `ck_075` | **`ck_100`** | ES / CA / GL / EU (`ck_100`) |
|---|---:|---:|---:|---:|---:|---|
| **`lorca`** (puro) | 1,2377 | 1,1406 | 1,0890 | 1,0667 | **1,0235** | `0,9212 / 1,0220 / 1,0759 / 1,1775` |
| **`lorca-suave`** (rampa) | 1,2362 | 1,1388 | 1,0864 | 1,0648 | **1,0203** | `0,9269 / 1,0137 / 1,0724 / 1,1618` |

## Reproducción

```bash
# 1) Verificación de integridad y presupuesto FLOPs
python test_integrity.py

# 2) Entrenamiento en Modal (H200, ~39 min por run)
modal run modal_app.py::prepare_data
modal run modal_app.py::run_full --preset lorca
modal run modal_app.py::run_full --preset lorca --smooth-ramp
```
