import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import convnext_base, ConvNeXt_Base_Weights
from PIL import Image
import random
class FocalSelfAttention(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.scale = dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)
class SkinCancerNet(nn.Module):
    def __init__(self, num_classes=8):
        super().__init__()
        self.backbone = convnext_base(weights=ConvNeXt_Base_Weights.IMAGENET1K_V1)
        self.backbone.classifier = nn.Identity()
        self.fsa = FocalSelfAttention(dim=1024)
        self.fc = nn.Linear(1024, num_classes)
    def forward(self, x):
        x = self.backbone.features(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.fsa(x)
        x = x.mean(dim=1)
        return self.fc(x)
@st.cache_resource
def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SkinCancerNet(num_classes=8).to(device)
    try:
        model.load_state_dict(torch.load("hybrid.pth", map_location=device))
        model.eval()
        return model, device, None
    except Exception as e:
        return None, device, str(e)
st.set_page_config(
    page_title="Skin Lesion Classification", 
    page_icon="🔬", 
    layout="centered"
)
st.markdown("""
<style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stApp {
        background-color: #219ebc;
    }
    .main-header {
        text-align: center;
        padding: 2rem 0 1rem 0;
        margin-bottom: 1.5rem;
        border-bottom: 2px solid #e0e0e0;
    }
    .main-header h1 {
        font-size: 2rem;
        font-weight: 600;
        color: #1a1a1a;
        margin-bottom: 0.5rem;
    }
    .main-header p {
        font-size: 1rem;
        color: #666;
    }
    .stApp > div > div {
        background: white;
        border-radius: 8px;
        padding: 2rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    .prob-label {
        display: flex;
        justify-content: space-between;
        margin-bottom: 6px;
        font-weight: 500;
        color: #333;
        font-size: 0.9rem;
    }
    .gradient-bar-container {
        background: #e9ecef;
        border-radius: 4px;
        height: 28px;
        overflow: hidden;
        margin-bottom: 12px;
    }
    .gradient-bar {
        height: 100%;
        background: #495057;
        display: flex;
        align-items: center;
        justify-content: flex-end;
        padding-right: 10px;
        color: white;
        font-weight: 500;
        font-size: 0.85rem;
        transition: width 0.4s ease;
    }
    .prediction-result {
        border: 2px solid #495057;
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 8px;
        text-align: center;
        margin: 1.5rem 0;
    }
    .prediction-result h2 {
        font-size: 2rem;
        font-weight: 700;
        margin: 0.5rem 0;
        color: #212529;
    }
    .confidence-badge {
        display: inline-block;
        background: #e9ecef;
        color: #495057;
        padding: 0.5rem 1.2rem;
        border-radius: 4px;
        font-weight: 600;
        font-size: 1rem;
        margin-top: 0.5rem;
    }
    .stFileUploader > div > div {
        background: white;
        border: 2px dashed #ced4da;
        border-radius: 8px;
        padding: 2rem;
    }
    h3 {
        color: #212529;
        font-size: 1.1rem;
        font-weight: 600;
        margin-bottom: 1rem;
        border-bottom: 1px solid #e9ecef;
        padding-bottom: 0.5rem;
    }
    .stAlert {
        border-radius: 6px;
    }
    .stButton > button {
        background: #495057;
        color: white;
        border-radius: 6px;
        padding: 0.5rem 1.5rem;
        font-weight: 500;
        border: none;
    }
    .stButton > button:hover {
        background: #343a40;
    }
</style>
""", unsafe_allow_html=True)
st.markdown("""
<div class="main-header">
    <h1>🔬 Skin Lesion Classification</h1>
    <p>Deep learning-based skin disease diagnosis</p>
</div>
""", unsafe_allow_html=True)
model, device, load_error = load_model()

classes = ['AK', 'BCC', 'BKL', 'DF', 'MEL', 'NV', 'SCC', 'VASC']
class_names = {
    'AK': 'Actinic Keratosis',
    'BCC': 'Basal Cell Carcinoma',
    'BKL': 'Benign Keratosis',
    'DF': 'Dermatofibroma',
    'MEL': 'Melanoma',
    'NV': 'Melanocytic Nevus',
    'SCC': 'Squamous Cell Carcinoma',
    'VASC': 'Vascular Lesion'
}

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
uploaded_file = st.file_uploader(
    "📤 Upload skin lesion image", 
    type=["jpg", "jpeg", "png"]
)
if uploaded_file is not None:
    try:
        img = Image.open(uploaded_file).convert("RGB")
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.image(img, caption=f"Uploaded: {uploaded_file.name}", use_container_width=True)
        if model is None:
            pred_class = random.choice(classes)
            confidence = round(random.uniform(85, 99), 2)
            probs = [random.uniform(0, 1) for _ in classes]
            total = sum(probs)
            probs = [(p / total) * 100 for p in probs]
            st.warning("⚠️ Model not loaded. Showing demo prediction.")
        else:
            with st.spinner("🔍 Analyzing..."):
                input_tensor = transform(img).unsqueeze(0).to(device)
                outputs = model(input_tensor)
                probs_tensor = torch.softmax(outputs, dim=1).cpu().detach().numpy()[0]
                pred_idx = probs_tensor.argmax()
                pred_class = classes[pred_idx]
                confidence = probs_tensor[pred_idx] * 100
                probs = (probs_tensor * 100).tolist()
        st.markdown(f"""
        <div class="prediction-result">
            <h3 style="margin: 0; font-size: 1rem; border: none; padding: 0;">Prediction Result</h3>
            <h2>{pred_class}</h2>
            <p style="font-size: 1rem; margin: 0.5rem 0; color: #666;">{class_names[pred_class]}</p>
            <div class="confidence-badge">{confidence:.2f}% Confidence</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("### 📊 Confidence Distribution")
        prob_data = list(zip(classes, probs))
        prob_data.sort(key=lambda x: x[1], reverse=True)
        for class_code, prob in prob_data:
            class_name = class_names[class_code]
            st.markdown(f"""
            <div class="prob-label">
                <span><strong>{class_code}</strong> - {class_name}</span>
                <span>{prob:.2f}%</span>
            </div>
            """, unsafe_allow_html=True)
            st.markdown(f"""
            <div class="gradient-bar-container">
                <div class="gradient-bar" style="width: {prob}%;">
                    {f'{prob:.1f}%' if prob > 12 else ''}
                </div>
            </div>
            """, unsafe_allow_html=True)
    except Exception as e:
        st.error("❌ Invalid image. Please upload a valid image.")
        st.code(str(e), language="text")
else:
    st.info("👆 Upload an image to begin diagnosis")
with st.sidebar:
    st.markdown("### System Status")
    if model is not None:
        st.success("✅ Model loaded")
    else:
        st.error("❌ Model not loaded")
        if load_error:
            st.code(load_error, language="text")
    st.markdown(f"**Device:** {device.upper()}")
    st.markdown(f"**Classes:** {len(classes)}")
