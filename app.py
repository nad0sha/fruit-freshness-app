import os
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision.models import efficientnet_b0
from transformers import CLIPModel, CLIPProcessor

st.set_page_config(page_title="AI Fruit Freshness", page_icon="🍎", layout="centered")
torch.set_num_threads(2)

FRUITS = ["apple fruit", "banana", "orange fruit", "mango", "strawberry", "grapes",
    "watermelon", "cantaloupe melon", "honeydew melon", "pineapple", "pomegranate",
    "guava", "pear", "peach", "apricot", "plum", "cherry", "kiwi", "lemon", "lime",
    "grapefruit", "fig", "date fruit", "papaya", "avocado", "tomato", "coconut",
    "blueberry", "raspberry", "blackberry", "mulberry", "cranberry", "lychee",
    "dragon fruit", "passion fruit", "persimmon", "loquat", "quince", "nectarine",
    "star fruit", "jackfruit", "durian", "rambutan", "mangosteen", "custard apple",
    "longan", "kumquat", "tamarind", "prickly pear", "cape gooseberry",
    "gooseberry", "soursop"]
OTHERS = ["company logo", "icon or symbol", "cartoon drawing", "person", "animal",
    "vegetable", "cooked meal", "electronic device", "car", "building",
    "piece of furniture", "text document", "screenshot"]
SIX = ["Apple", "Banana", "Mango", "Orange", "Strawberry", "Tomato"]
THREE = ["Banana", "Orange", "Papaya", "Pineapple", "Tomato"]   # fruits covered by the Fresh / Semi-Fresh / Rotten model
THREE_LABELS = ["Fresh", "Semi-Fresh", "Rotten"]
SURE = 0.70   # below this the three-class model answers "not sure"
STORAGE = {"Cold (10°C)": 0, "20°C": 1, "Ambient room conditions": 2}
LOG_COLUMNS = ["fruit_id", "time", "storage", "predicted_days"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class ShelfLifeNet(nn.Module):
    def __init__(self):
        super().__init__()
        net = efficientnet_b0()
        self.features, self.pool = net.features, net.avgpool
        self.head = nn.Sequential(nn.Linear(1283, 256), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(256, 1))

    def forward(self, x, s):
        f = self.pool(self.features(x)).flatten(1)
        return self.head(torch.cat([f, s], 1)).squeeze(1)


def load_weights(model, path):
    model.load_state_dict(torch.load(path, map_location="cpu")["model"])
    return model.eval()


@st.cache_resource(show_spinner="Loading models (the first time takes a while)...")
def load_models():
    cond = efficientnet_b0()
    cond.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 2))
    cond = load_weights(cond, "condition6_best.pt")
    life = load_weights(ShelfLifeNet(), "shelf_life_best.pt")
    name = "openai/clip-vit-base-patch32"
    clip = CLIPModel.from_pretrained(name).eval()
    processor = CLIPProcessor.from_pretrained(name)
    tri = None
    if os.path.exists("condition3_best.pt"):
        tri = efficientnet_b0()
        tri.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 3))
        tri = load_weights(tri, "condition3_best.pt")
    return cond, life, clip, processor, tri


def recognize(photo, clip, processor):
    labels = FRUITS + OTHERS
    inputs = processor(text=[f"a photo of a {x}." for x in labels],
                       images=photo, return_tensors="pt", padding=True)
    with torch.no_grad():
        probs = clip(**inputs).logits_per_image.softmax(1)[0].tolist()
    ranked = sorted(zip(labels, probs), key=lambda r: r[1], reverse=True)
    fruit_total = sum(p for label, p in ranked if label in FRUITS)
    is_fruit = ranked[0][0] in FRUITS and fruit_total >= 0.5
    return ranked, is_fruit


def nice(label):
    if label in ("apple fruit", "orange fruit"):
        label = label.replace(" fruit", "")
    return label.title()


def to_input(photo):
    small = photo.resize((224, 224))
    x = torch.from_numpy(np.array(small)).permute(2, 0, 1).unsqueeze(0).float() / 255
    return small, (x - MEAN) / STD


def condition_with_gradcam(photo, cond, labels=("Fresh", "Rotten")):
    small, x = to_input(photo)
    x.requires_grad_(True)
    activations = cond.features(x)
    logits = cond.classifier(cond.avgpool(activations).flatten(1))
    probs = logits.softmax(1)[0]
    k = int(probs.argmax())
    grad = torch.autograd.grad(logits[0, k], activations)[0]
    cam = torch.relu((grad.mean((2, 3), keepdim=True) * activations).sum(1))[0].detach()
    cam = (cam / (cam.max() + 1e-8)).numpy()
    cam = Image.fromarray((cam * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)
    heat = matplotlib.colormaps["jet"](np.array(cam) / 255)[..., :3] * 255
    overlay = (0.6 * np.array(small) + 0.4 * heat).astype(np.uint8)
    return labels[k], float(probs[k].detach()), overlay, [float(v) for v in probs.detach()]


def photo_picker(key):
    source = st.radio("Photo source", ["Upload", "Camera"], horizontal=True, key=f"src_{key}")
    if source == "Upload":
        file = st.file_uploader("Photo of one fruit", type=["jpg", "jpeg", "png", "webp"],
                                key=f"up_{key}")
    else:
        file = st.camera_input("Take a photo", key=f"cam_{key}")
    if file is None:
        return None
    try:
        photo = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    except Exception:
        st.error("Could not read this image. Try a JPG or PNG file.")
        return None
    if source == "Upload":
        st.image(photo, width=320)
    return photo


st.title("🍎 AI Fruit Freshness & Shelf-Life")
st.caption("Visual estimates only. This is not a food safety test.")

if "log" not in st.session_state:
    st.session_state.log = pd.DataFrame(columns=LOG_COLUMNS)

tab_check, tab_life, tab_models, tab_about = st.tabs(
    ["🔍 Freshness", "🥑 Avocado Shelf-Life", "🧪 5 ML Models", "📊 About"])

with tab_check:
    st.write("Recognition covers a list of 50+ fruits. Condition covers: " + ", ".join(SIX) + ". "
             "Banana, orange, papaya, pineapple and tomato also get a Semi-Fresh class when the three-class model file is present.")
    photo = photo_picker("check")
    if photo is not None and st.button("Analyze", type="primary"):
        cond, life, clip, processor, tri = load_models()
        ranked, is_fruit = recognize(photo, clip, processor)
        if not is_fruit:
            st.warning("No fruit recognized. Use a clear photo of one fruit.")
        elif ranked[0][1] < 0.35:
            guesses = [nice(label) for label, _ in ranked if label in FRUITS][:3]
            st.info("Not sure. Possible fruits: " + ", ".join(guesses))
        else:
            name = nice(ranked[0][0])
            use_tri = tri is not None and name in THREE
            if name not in SIX and not use_tri:
                st.subheader(name)
                st.info("Recognition only. Condition check is not supported for this fruit yet.")
            else:
                if use_tri:
                    state, confidence, overlay, probs = condition_with_gradcam(photo, tri, THREE_LABELS)
                    order = sorted(range(3), key=lambda i: probs[i], reverse=True)
                    if confidence < SURE:
                        st.warning(f"{name}: not sure. Closest: {THREE_LABELS[order[0]]} "
                                   f"({probs[order[0]]:.0%}) or {THREE_LABELS[order[1]]} "
                                   f"({probs[order[1]]:.0%})")
                    elif state == "Fresh":
                        st.success(f"{name}: Fresh")
                    elif state == "Semi-Fresh":
                        st.warning(f"{name}: Semi-Fresh")
                    else:
                        st.error(f"{name}: Rotten")
                    st.write("Probabilities: " + " | ".join(f"{THREE_LABELS[i]} {probs[i]:.0%}" for i in range(3)))
                    st.caption("Three-class model (Fresh / Semi-Fresh / Rotten). Below 70% confidence "
                               "the app says not sure. Not a freshness score.")
                else:
                    state, confidence, overlay, _ = condition_with_gradcam(photo, cond)
                    if state == "Fresh":
                        st.success(f"{name}: Fresh")
                    else:
                        st.error(f"{name}: Rotten")
                    st.write(f"Condition model confidence: {confidence:.0%} (not a freshness score)")
                st.image(overlay, width=320,
                         caption="Grad-CAM: warm colors influenced the decision most")

with tab_life:
    st.write("For **Hass avocado** only. Estimates days until the end of optimal ripeness.")

    with st.expander("Restore a saved tracking log"):
        old = st.file_uploader("Upload a log CSV you downloaded before", type=["csv"], key="old")
        if old is not None and st.button("Restore"):
            try:
                data = pd.read_csv(old, dtype={"fruit_id": str})[LOG_COLUMNS]
                merged = pd.concat([data, st.session_state.log], ignore_index=True)
                st.session_state.log = merged.drop_duplicates().reset_index(drop=True)
                st.success("Log restored.")
            except Exception:
                st.error("This file is not a tracking log from this app.")

    photo = photo_picker("life")
    storage = st.selectbox("Storage condition", list(STORAGE), index=None,
                           placeholder="Choose...")
    fruit_id = st.text_input("Fruit ID (example: A1)").strip()

    if st.button("Predict", type="primary"):
        if photo is None or storage is None or not fruit_id:
            st.warning("Please add a photo, storage condition and fruit ID.")
        else:
            cond, life, clip, processor, tri = load_models()
            ranked, is_fruit = recognize(photo, clip, processor)
            if not is_fruit or "avocado" not in [label for label, _ in ranked[:3]]:
                st.warning("This does not look like an avocado.")
            else:
                _, x = to_input(photo)
                s = torch.zeros(1, 3)
                s[0, STORAGE[storage]] = 1
                with torch.no_grad():
                    days = max(life(x, s).item(), 0)
                st.metric("Estimated days left", f"{days:.1f}")
                st.write(f"Likely range: {max(days - 2.1, 0):.1f} to {days + 2.1:.1f} days")
                row = pd.DataFrame([{
                    "fruit_id": fruit_id,
                    "time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                    "storage": storage,
                    "predicted_days": round(days, 1)}])
                st.session_state.log = pd.concat([st.session_state.log, row], ignore_index=True)

    log = st.session_state.log
    if len(log):
        st.subheader("Tracking history (UTC)")
        chosen = st.selectbox("Show fruit", sorted(log["fruit_id"].astype(str).unique()))
        history = log[log["fruit_id"].astype(str) == chosen].sort_values("time")
        st.dataframe(history, hide_index=True)
        if len(history) > 1:
            chart = history.assign(time=pd.to_datetime(history["time"]))
            st.line_chart(chart, x="time", y="predicted_days")
        st.download_button("Download my log (CSV)", log.to_csv(index=False),
                           "tracking_log.csv", "text/csv")
        st.caption("The log lasts for this visit only. Download it to keep it.")

with tab_models:
    st.subheader("Five supervised models: Fresh / Semi-Fresh / Rotten")
    st.caption("AgriFreshNET, 5 fruits (banana, orange, papaya, pineapple, tomato), "
               "530 unseen test images. Image features from a pretrained EfficientNet-B0; "
               "each model's settings were chosen on a separate validation set, "
               "and the test set was opened once.")
    # Real results from our Colab run (test set, 530 images).
    # counts: safe judged safe, safe judged at risk, at-risk judged safe, at-risk judged at risk
    M = {
        "SVM":                 dict(acc=0.891, f1=0.887, c=(194, 4, 36, 296)),
        "Logistic Regression": dict(acc=0.879, f1=0.877, c=(190, 8, 37, 295)),
        "Random Forest":       dict(acc=0.851, f1=0.846, c=(193, 5, 57, 275)),
        "KNN":                 dict(acc=0.811, f1=0.805, c=(189, 9, 50, 282)),
        "Decision Tree":       dict(acc=0.719, f1=0.714, c=(159, 39, 66, 266)),
    }
    table = pd.DataFrame([
        {"Model": k, "Accuracy": f"{v['acc']*100:.1f}%", "Macro-F1": v["f1"],
         "Safe judged safe": v["c"][0], "False alarms": v["c"][1],
         "At-risk missed": v["c"][2], "At-risk caught": v["c"][3]}
        for k, v in M.items()])
    best = max(M, key=lambda k: M[k]["acc"])
    st.success(f"Highest accuracy: **{best}** at **{M[best]['acc']*100:.1f}%**")
    st.dataframe(table, hide_index=True)
    st.bar_chart(pd.DataFrame({"Accuracy (%)": [v["acc"]*100 for v in M.values()]},
                              index=list(M.keys())))
    st.markdown("#### Safe vs at risk (4 squares)")
    st.caption("Safe = Fresh. At risk = Semi-Fresh or Rotten. Rows are the real condition, "
               "columns are what the model predicted. The bottom-left square is the dangerous "
               "mistake: a fruit that is at risk but was judged safe.")
    pick = st.selectbox("Model", list(M.keys()), index=list(M.keys()).index(best))
    tn, fp, fn, tp = M[pick]["c"]
    cm = np.array([[tn, fp], [fn, tp]])
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Safe", "At risk"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Safe", "At risk"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"{pick}  (3-class accuracy {M[pick]["acc"]*100:.1f}%)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=18,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    st.pyplot(fig)
    st.info(f"{pick}: {tn + tp} of 530 judged correctly as safe / at risk, "
            f"{fp} false alarms, {fn} at-risk fruits judged safe "
            f"({fn / (fn + tp) * 100:.1f}% of the at-risk images).")
    st.warning("Same-dataset images, not phone photos. The fine-tuned EfficientNet-B0 "
               "(macro-F1 0.921) is still higher than all five. Baseline: 0.502.")

with tab_about:
    st.subheader("Models")
    st.markdown(
        "- **Recognition:** pretrained CLIP (not trained by us). "
        "Its accuracy has not been measured for this project.\n"
        "- **Condition:** EfficientNet-B0, transfer learning, 6 fruits, Fresh / Rotten.\n"
        "- **Shelf life:** EfficientNet-B0 with storage condition, Hass avocado.")
    st.subheader("Test results")
    st.markdown(
        "**Condition** (1,012 test images): macro-F1 **0.995**. "
        "Near-duplicate images were grouped before splitting.\n\n"
        "**Shelf life** (unseen avocados): mean absolute error **1.30 days**. "
        "Storage-only baseline: 3.16 days. Elapsed-days baseline: 1.44 days. "
        "54.8% of predictions were within 1 day. "
        "The ±2.1 day range contained the true value for 82.3% of test images.")
    st.warning("These results come from images similar to the training data. "
               "Performance on phone or web photos has not been measured and may be lower.")
    st.subheader("Data sources")
    st.markdown(
        "- [Fruits and Vegetables dataset (Kaggle, M. Mukhiddinov)]"
        "(https://www.kaggle.com/datasets/muhriddinmuxiddinov/fruits-and-vegetables-dataset)\n"
        "- [Hass Avocado Ripening Photographic Dataset, Xavier, Rodrigues & Silva, CC BY 4.0]"
        "(https://data.mendeley.com/datasets/3xd9n945v8/1)")
