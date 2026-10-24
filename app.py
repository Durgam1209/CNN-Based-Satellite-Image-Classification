
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
from src.gradcam import GradCAM
from pathlib import Path
import matplotlib.pyplot as plt
from torchvision.models import MobileNet_V3_Small_Weights

from src.model import create_model

st.set_page_config(
    page_title="TerraVision AI",
    page_icon="🌍",
    layout="wide",
)

st.title("🌍 TerraVision AI")
st.subheader("AI-powered satellite image classification")

st.write(
    "Upload a satellite image to identify its likely land-cover type."
)

@st.cache_resource
def load_classifier():
    device = torch.device("cpu")
    checkpoint_path = "models/terravision_mobilenetv3_best.pth"

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    class_names = checkpoint["class_names"]
    model = create_model(num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    transform = MobileNet_V3_Small_Weights.DEFAULT.transforms()

    return model, transform, class_names, device



st.subheader("🛰️ Test TerraVision AI")

image_source = st.radio(
    "Choose how to test",
    ["Try a sample image", "Upload your own image"],
    horizontal=True,
)

image = None

if image_source == "Try a sample image":
    sample_dir = Path("sample_images")
    sample_files = sorted(sample_dir.glob("*.jpg"))

    if sample_files:
        selected_sample = st.selectbox(
            "Choose a satellite image",
            sample_files,
            format_func=lambda path: path.stem.replace("_", " ").title(),
        )
        image = Image.open(selected_sample).convert("RGB")
    else:
        st.warning("No sample images found. Run export_samples.py first.")

else:
    uploaded_file = st.file_uploader(
        "Upload a satellite image",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

if image is not None:


    left, right = st.columns(2)

    with left:
        st.image(
            image,
            caption="Uploaded satellite image",
            use_container_width=True,
        )

    with st.spinner("Analyzing satellite image..."):
        try:
            model, transform, class_names, device = load_classifier()
            image_tensor = transform(image).unsqueeze(0).to(device)

            with torch.inference_mode():
                logits = model(image_tensor)
                probabilities = F.softmax(logits, dim=1)[0]

            predicted_index = probabilities.argmax().item()
            predicted_class = class_names[predicted_index]
            confidence = probabilities[predicted_index].item() * 100

            with right:
                st.success("Classification complete")
                st.metric("Predicted land-cover type", predicted_class)
                st.metric("Model confidence", f"{confidence:.2f}%")

                st.subheader("Top 3 predictions")
                top_values, top_indices = torch.topk(
                    probabilities,
                    k=min(3, len(class_names)),
                )

                for probability, index in zip(
                    top_values.tolist(),
                    top_indices.tolist(),
                ):
                    st.write(f"**{class_names[index]}**")
                    st.progress(probability)
                    st.caption(f"{probability * 100:.2f}%")
            
            st.divider()
            st.subheader("🔍 Why did the model make this prediction?")
            st.write(
                "Grad-CAM highlights image regions that influence "
                "the selected class score."
            )

            with st.spinner("Generating Grad-CAM explanation..."):
                gradcam = GradCAM(model, model.features[-1])

                try:
                    heatmap, _ = gradcam.generate(
                        image_tensor,
                        class_index=predicted_index,
                    )
                finally:
                    gradcam.close()

            # Convert the normalized model input back to RGB.
            mean = torch.tensor(
                [0.485, 0.456, 0.406]
            ).view(3, 1, 1)

            std = torch.tensor(
                [0.229, 0.224, 0.225]
            ).view(3, 1, 1)

            display_tensor = (
                image_tensor[0].cpu() * std + mean
            ).clamp(0, 1)

            display_image = display_tensor.permute(
                1, 2, 0
            ).numpy()

            heatmap_np = heatmap.numpy()

            fig, axes = plt.subplots(1, 3, figsize=(12, 4))

            axes[0].imshow(display_image)
            axes[0].set_title("Model Input")

            axes[1].imshow(
                heatmap_np,
                cmap="jet",
                vmin=0,
                vmax=1,
            )
            axes[1].set_title("Grad-CAM Heatmap")

            axes[2].imshow(display_image)
            axes[2].imshow(
                heatmap_np,
                cmap="jet",
                alpha=0.35,
                vmin=0,
                vmax=1,
            )
            axes[2].set_title("Explanation Overlay")

            for ax in axes:
                ax.axis("off")

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)


        except Exception as error:
            st.error(f"Could not classify this image: {error}")
