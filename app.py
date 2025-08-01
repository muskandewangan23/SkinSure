import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os
import requests
import numpy as np

# -----------------------------
# 1. Download model from Google Drive
# -----------------------------
def download_model():
    model_url = 'https://drive.google.com/uc?id=1lCrwl67dqlBDtgnkNGB1q2FNtBqKZkPw'  # 🔁 Replace with your file ID
    model_dir = 'model'
    model_path = os.path.join(model_dir, 'best_model.pth')

    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    if not os.path.exists(model_path):
        st.info("Downloading model from Google Drive...")
        response = requests.get(model_url)
        with open(model_path, 'wb') as f:
            f.write(response.content)
        st.success("Model downloaded!")

    return model_path

# -----------------------------
# 2. Class names and symptoms
# -----------------------------
class_names = [
    "BA-cellulitis", "BA-impetigo", "FU-athlete-foot", "FU-nail-fungus",
    "FU-ringworm", "PA-cutaneous-larva-migrans", "VI-chickenpox", "VI-shingles"
]

symptom_list = [
    "Redness", "Swelling", "Pus or Discharge", "Itching", "Pain", "Crusting",
    "Blisters", "Peeling", "Thickened Skin", "Rash", "Burning", "Hair Loss",
    "Fluid-filled bumps", "Lesions", "Fever", "Fatigue", "Scaly patches",
    "Inflammation", "Tingling"
]

symptom_to_idx = {s: i for i, s in enumerate(symptom_list)}

# -----------------------------
# 3. Define model
# -----------------------------
from timm import create_model

class ViTWithSymptoms(nn.Module):
    def __init__(self, embed_dim=768, symptom_dim=19, num_classes=8):
        super(ViTWithSymptoms, self).__init__()
        self.vit = create_model("vit_base_patch16_224", pretrained=True)
        self.vit.head = nn.Identity()
        self.symptom_fc = nn.Linear(symptom_dim, 128)
        self.classifier = nn.Linear(embed_dim + 128, num_classes)

    def forward(self, x, symptoms):
        x = self.vit(x)
        s = torch.relu(self.symptom_fc(symptoms))
        combined = torch.cat((x, s), dim=1)
        out = self.classifier(combined)
        return out

# -----------------------------
# 4. Prediction Function
# -----------------------------
def predict_skin_disease(model, image_paths, selected_symptoms, transform, device):
    images = []
    for path in image_paths:
        img = Image.open(path).convert("RGB")
        img = transform(img)
        images.append(img)

    batch = torch.stack(images).to(device)

    # Average features across all 4 images
    symptom_vector = torch.zeros(len(symptom_list))
    for s in selected_symptoms:
        symptom_vector[symptom_to_idx[s]] = 1.0
    symptom_vector = symptom_vector.to(device)

    symptom_vector = symptom_vector.unsqueeze(0).repeat(batch.size(0), 1)

    model.eval()
    with torch.no_grad():
        outputs = model(batch, symptom_vector)
        outputs = torch.softmax(outputs, dim=1)
        avg_output = outputs.mean(dim=0)

    pred_idx = torch.argmax(avg_output).item()
    confidence = avg_output[pred_idx].item()

    return class_names[pred_idx], confidence

# -----------------------------
# 5. Streamlit App
# -----------------------------
st.title("SkinSure - Skin Disease Diagnosis")
st.markdown("Upload 4 images of the infected area and select your symptoms.")

uploaded_files = st.file_uploader("Upload 4 skin images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

selected_symptoms = st.multiselect("Select symptoms", options=symptom_list)

if st.button("Predict"):
    if len(uploaded_files) != 4:
        st.error("Please upload exactly 4 images.")
    elif not selected_symptoms:
        st.error("Please select at least one symptom.")
    else:
        with st.spinner("Loading model and predicting..."):
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model_path = download_model()

            model = ViTWithSymptoms(embed_dim=768, symptom_dim=len(symptom_to_idx), num_classes=len(class_names))
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.to(device)

            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5])
            ])

            predicted_disease, confidence = predict_skin_disease(
                model, uploaded_files, selected_symptoms, transform, device
            )

        st.success(f"Prediction: **{predicted_disease}**")
        st.info(f"Confidence: **{confidence * 100:.2f}%**")
