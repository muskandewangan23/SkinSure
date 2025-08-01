# SkinSure - AI-Based Skin Disease Detection

SkinSure is a web-based AI application that detects 8 common skin diseases by analyzing 4 images of an affected area (e.g., leg, hand) along with user-reported symptoms. It uses a hybrid Vision Transformer (ViT) and symptom encoder model to provide accurate predictions with explainability.

---

## Features

- Upload 4 skin images from different angles
- Select symptoms from a checklist
- AI model trained on Vision Transformer + symptom vector
- Confidence scores for predictions
- Predicts one of 8 skin diseases or returns "Disease Not Found"

---

## Diseases Detected

- **Bacterial Infections:**
  - Cellulitis
  - Impetigo  
- **Fungal Infections:**
  - Athlete’s Foot
  - Nail Fungus
  - Ringworm  
- **Parasitic Infections:**
  - Cutaneous Larva Migrans  
- **Viral Infections:**
  - Chickenpox
  - Shingles

---

## Tech Stack

- **Frontend:** Streamlit
- **Backend Model:** PyTorch (Vision Transformer)
- **Deployment:** Streamlit Cloud
- **Model Storage:** Google Drive (Download-on-demand)
- **Image Processing:** Torchvision Transforms

---

## Setup Instructions

1. Clone the repo:
   ```bash
   git clone https://github.com/yourusername/skinsure.git
   cd skinsure
