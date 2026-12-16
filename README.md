# Authenticity Lab

**Forensic AI-generated image detector combining transfer-learned CNN classification, a real-only MobileNetV2 autoencoder, DCGAN unseen-generator evaluation, Grad-CAM explainability, and EXIF/C2PA provenance checks in a dark/light glassmorphic Streamlit app.**

## Architecture

1. **Image Classifier (`models/clf.keras`)** — ImageNet pre-trained **EfficientNetB0** fine-tuned as a real-vs-AI classifier across diverse datasets.
2. **Real-Only Autoencoder (`models/ae.keras`)** — Pre-trained **MobileNetV2** encoder (`block_13_expand_relu`) + convolutional decoder trained exclusively on real photographs to extract reconstruction-error anomaly features (`mean_err`, `p95_err`).
3. **DCGAN Unseen-Generator Benchmark** — A 64×64 DCGAN trained from scratch on real faces to synthesize unseen generator fakes for generalization testing.
4. **Fusion Classifier (`models/fusion.joblib`)** — `StandardScaler` + `MLPClassifier` combining the CNN logit and autoencoder reconstruction errors into a single probability score.

## Datasets (Kaggle)

Trained and evaluated across four complementary datasets (`128×128`):
- `xhlulu/140k-real-and-fake-faces` (FFHQ real faces vs. StyleGAN)
- `muhammadbilal6305/200k-real-vs-ai-visuals-by-mbilal` (GRAVEX-200K modern AI visuals & deepfakes)
- `cashbowman/ai-generated-images-vs-real-images` (AiArt vs. RealArt)
- `birdy654/cifake-real-and-ai-generated-synthetic-images` (CIFAKE Stable Diffusion)

## Held-Out Test Results

| Split | Fusion Accuracy | Fusion AUC |
|---|---:|---:|
| Combined Multi-Generator Test | 90.55% | 0.9671 |
| Faces (StyleGAN) | 92.10% | 0.9732 |
| GRAVEX-200K (Modern AI Visuals) | 87.37% | 0.9501 |
| CIFAKE (Stable Diffusion) | 94.00% | 0.9844 |
| AiArt vs. RealArt | 73.95% | 0.7899 |

## Web App Features (`app.py`)

- **Upload or Camera Input** (`JPG`, `JPEG`, `PNG`, `WEBP`, or live webcam via `st.camera_input`)
- **4-Card Forensic Summary:** Verdict (`REAL` / `AI-GENERATED` / `UNCERTAIN`), animated Confidence %, Classifier score, and Autoencoder error
- **Visual Explainability:** Interactive **Grad-CAM** attention heatmap and **Autoencoder reconstruction-error map** (`384×384` LANCZOS) with adjustable heatmap strength
- **Provenance & Case Reports:** Inspects EXIF camera/software tags, PNG AI-generator text chunks, C2PA Content Credentials (`c2pa-python`), and SHA-256 hash, with downloadable **HTML** and **JSON** forensic reports
- **Robustness Tab:** Stress-test predictions under JPEG compression and Gaussian noise
- **Dark & Light Themes:** Floating pill taskbar with cached dual backgrounds (`assets/bg_dark.jpg`, `assets/bg_light.jpg`)

## Run Locally

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
streamlit run app.py
```
**Live App:** [real-vs-ai-mini-project-3.streamlit.app](https://real-vs-ai-mini-project-3.streamlit.app/)

## Training Notebook

See `Authenticity_Lab_Training.ipynb` for the full training, evaluation, robustness, and model export workflow.
