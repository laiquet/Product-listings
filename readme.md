# 🏷️ Faster Product Listing — AI-Powered Fashion Attribute Extraction

> Automate luxury fashion product tagging with deep learning. Upload a product image and instantly get predicted **category, sub-category, color, material, and brand** — powered by an ensemble of four CNN models.

Built at [Init ML (ClipDrop)](https://clipdrop.co/) for [Vestiaire Collective](https://www.vestiairecollective.com/).

---

## ✨ Features

- **Multi-Attribute Prediction** — Simultaneously predicts 5 product attributes from a single image
- **Top-3 Ranked Results** — Each attribute returns 3 ranked predictions for maximum accuracy
- **Human-in-the-Loop** — Override any prediction via dropdown selectors from the full taxonomy
- **95 Luxury Brands** — Recognizes brands from Zara to Hermès, Chanel, and Louis Vuitton
- **35 Sub-Categories** — Covers footwear, apparel, and accessories
- **Cloud-Ready** — Configured for Google App Engine Flexible Environment

---

## 🧠 ML Pipeline

Four independent Keras/TensorFlow CNN models run in parallel on each uploaded image:

| Model | Output Classes | Weights Size |
|---|---|---|
| **Classifier** (Sub-Category → Category) | 35 sub-categories → 3 categories | ~2.3 GB |
| **Color** | 23 colors | ~251 MB |
| **Material** | 30 materials | ~251 MB |
| **Brand** | 95 luxury brands | ~252 MB |

**Input**: 227×227 RGB images (AlexNet-derived architecture)  
**Inference**: `tf.nn.top_k(k=3)` returns top-3 predictions per attribute  
**Total model footprint**: ~3 GB

### Taxonomy

<details>
<summary><b>Categories (3)</b></summary>

Shoes · Clothing · Bags

</details>

<details>
<summary><b>Sub-Categories (35)</b></summary>

**Shoes**: Ankleboots · Balletflats · Boots · Espadrilles · Flats · Heels · Laceups · Mulesclogs · Sandals · Trainers

**Clothing**: Bikerjackets · Coats · Dresses · Jackets · Jeans · Jumpsuits · Knitwear · Lingerie · Poloshirts · Shirts · Shorts · Skirts · Suits · Swimwear · Tops · Trenchcoats · Trousers · Tshirts

**Bags**: Backpacks · Clutchbags · Crossbodybags · Handbags · Satchels · Totes · Travelbags

</details>

<details>
<summary><b>Colors (23)</b></summary>

Anthracite · Beige · Black · Blue · Brown · Burgundy · Camel · Ecru · Gold · Green · Grey · Khaki · Metallic · Multicolour · Navy · Orange · Pink · Purple · Red · Silver · Turquoise · White · Yellow

</details>

<details>
<summary><b>Materials (30)</b></summary>

Cashmere · Cloth · Cotton · Denim · Exotic · Faux · Fur · Glitter · Lace · Leather · Linen · Lycra · Metal · Patent Leather · Plastic · Polyamide · Polyester · Ponystyle · Rubber · Silk · Spandex · Sponge · Suede · Synthetic · Tweed · Vegan · Velvet · Viscose · Wicker · Wool

</details>

<details>
<summary><b>Brands (95)</b></summary>

APC · Acne Studios · Adidas · Alaïa · Alexander McQueen · Alexander Wang · Ami · Anine Bing · Balenciaga · Bally · Balmain · Berluti · Bottega Veneta · Brunello Cucinelli · Burberry · Calvin Klein · Celine · Chanel · Chloé · Christian Louboutin · Claudie Pierlot · Coach · Comme Des Garcons · Diane Von Furstenberg · Dior · Dior Homme · Dolce & Gabbana · Dries Van Noten · Dsquared2 · Elisabetta Franchi · Fendi · Fratelli Rossetti · Ganni · Givenchy · Golden Goose · Gucci · H&M · Helmut Lang · Hermès · Iro · Isabel Marant · Isabel Marant Etoile · Issey Miyake · Jacquemus · Jean Paul Gaultier · Jil Sander · Jimmy Choo · Joseph · Kenzo · Lacoste · Levi's · Levi's Vintage Clothing · Loewe · Loro Piana · Louis Vuitton · MM6 · MSGM · Maison Martin Margiela · Maje · Marc Jacobs · Marni · Max Mara · Michael Kors · Missoni · Miu Miu · Moncler · Moschino · Mulberry · Neil Barrett · Nike · Off-White · Polo Ralph Lauren · Prada · Proenza Schouler · Ralph Lauren · Rouje · Saint Laurent · Salvatore Ferragamo · Sandro · See by Chloé · Sonia Rykiel · Stella McCartney · Stone Island · Supreme · Sézane · The Kooples · Tod's · Valentino Garavani · Versace · Vivienne Westwood · Yohji Yamamoto · Yves Saint Laurent · Zadig & Voltaire · Zara · Zimmermann

</details>

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Backend** | Python 3.7 · Flask 2.0.1 |
| **ML Framework** | TensorFlow 2.3.0 · Keras 2.4.3 |
| **Image Processing** | scikit-image 0.18.0 · NumPy 1.18.5 |
| **Frontend** | Bootstrap 4 · jQuery 3.6 · Jinja2 |
| **Deployment** | Google App Engine Flex · Gunicorn |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.7+
- [Conda](https://docs.conda.io/) (recommended) or virtualenv

### Installation

1. **Clone the repository**

   ```bash
   git clone <repository-url>
   cd innvo_ml
   ```

2. **Create and activate a virtual environment**

   ```bash
   conda create -n innov_week python=3.7.10
   conda activate innov_week
   ```

3. **Install dependencies**

   ```bash
   python -m pip install -r requirements.txt
   ```

4. **Download the pre-trained model weights** from Google Drive and place them in `static/models/`:

   📥 **[Download Model Weights (~3 GB)](https://drive.google.com/drive/folders/1JJ1LLPVHZItGChDj05PSHgu8OaETiceU?usp=sharing)**

   After downloading, your `static/models/` directory should contain:

   ```
   static/models/
   ├── model_classifier.json    # Classifier architecture
   ├── classifier_weights.h5    # Classifier weights (~2.3 GB)
   ├── model_color.json         # Color model architecture
   ├── colors_weights.h5        # Color weights (~251 MB)
   ├── model_material.json      # Material model architecture
   ├── materials_weights.h5     # Material weights (~251 MB)
   ├── model_brand.json         # Brand model architecture
   └── brands_weights.h5        # Brand weights (~252 MB)
   ```

### Running Locally

```bash
python main.py
```

The app will start on `http://127.0.0.1:5000`. Upload a product image (`.png`, `.jpg`, or `.jpeg`) with a white background from the Vestiaire Collective dataset.

### Deploying to Google Cloud

```bash
gcloud app deploy app.yaml
```

> **Note**: The App Engine Flex configuration allocates 8 vCPUs, 20 GB RAM, and 150 GB disk to accommodate the ~3 GB model payload. GPU is disabled — inference runs on CPU.

---

## 📁 Project Structure

```
innvo_ml/
├── main.py                     # Flask app + ML inference pipeline
├── app.yaml                    # GCP App Engine Flex configuration
├── requirements.txt            # Python dependencies
├── readme.md                   # This file
├── .gcloudignore               # GCloud deploy ignore rules
│
├── templates/
│   ├── index.html              # Base layout (navbar, JS helpers)
│   └── upload.html             # Upload form + prediction results
│
└── static/
    ├── css/
    │   ├── bootstrap.css       # Bootstrap 4
    │   └── stylesheet.css      # Custom styles
    ├── js/
    │   ├── bootstrap.*.js      # Bootstrap JS + bundle
    │   └── jquery-3.6.0.js     # jQuery
    ├── images/
    │   └── favicon.jpg         # Site favicon
    ├── models/                 # Pre-trained CNN weights (~3 GB)
    └── upload/                 # Runtime image upload directory
```

---

## ⚙️ How It Works

1. **Upload** — User submits a product image via the web form
2. **Preprocess** — Image is read with `skimage`, resized to 227×227, and normalized to uint8
3. **Predict** — Each of the 4 CNN models runs independently, producing a probability distribution
4. **Rank** — `tf.nn.top_k(k=3)` extracts the top-3 predictions per attribute
5. **Derive** — Parent category (Shoes / Clothing / Bags) is inferred from the top-1 sub-category
6. **Display** — Results render in the UI with editable dropdowns for human correction

---

## 📄 License

This project was developed during an innovation week at Init ML.

---

<p align="center">
  Powered by <a href="https://clipdrop.co/">Init ML</a>
</p>