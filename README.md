<div align="center">
  <img src="https://img.shields.io/badge/Status-Active-brightgreen?style=for-the-badge" alt="Status" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/AWS_S3-232F3E?style=for-the-badge&logo=amazon-aws&logoColor=white" alt="AWS S3" />
  <h1>🔬 TNBC Pathology Intelligence Engine (WSI-MCP)</h1>
  <p>
    <em>A robust, AI-powered inference platform for advanced Triple-Negative Breast Cancer (TNBC) pathology analysis, featuring tissue segmentation, CPS++ scoring, PD-L1 prediction, and clustering pipelines.</em>
  </p>
</div>

---

## 📖 Overview

The **TNBC Pathology Intelligence Engine** is a comprehensive backend architecture designed for the automated analysis of H&E-stained Whole Slide Images (WSI). Operating on a modern Client-Server model (FastAPI + Python Requests), the platform orchestrates deep learning convolutional neural networks (CNNs) alongside large vision-language models (LLMs) to automatically download, segment, and summarize pathology slides directly from the cloud.

The platform provides crucial quantitative metrics designed to support precision oncology research, including tissue compartment percentages, advanced Combined Positive Score (CPS++) computations, and autonomous PD-L1 staining predictions.

---

## ✨ Key Features

- **🧠 Deep Tissue Segmentation:** PyTorch-based inference pipeline (`cnn_utils.py`) that categorizes tissue regions into *Tumor*, *Immune*, *Stroma*, and *Background* compartments using continuous soft-probability mapping for maximum precision.
- **📊 Automated CPS++ Scoring:** Calculates accurate spatial evaluation metrics based on tissue constituency to determine immunotherapy viability.
- **🧬 PD-L1 Status Prediction:** Dedicated neural network modules assessing the slide for PD-L1 positivity directly from standard H&E staining.
- **☁️ Cloud-Native S3 Automation:** An active observer (`s3_watcher.py`) that seamlessly triggers processing pipelines immediately upon new slide ingestion into an AWS S3 bucket.
- **📝 LLM Pathology Summarization:** Integrates state-of-the-art Generative AI (Vision-capable LLMs via `llm_models.py`) to output comprehensive medical captions summarizing slide findings.
- **🔗 Upcoming: Spatial Clustering & Phenotyping:** (In Development) Unsupervised clustering modules to map the spatial organization of the Tumor Microenvironment (TME) and automatically identify unique cellular clusters and phenotypic groups.

---

## 🛠️ Architecture & Tech Stack

| Component | Technology | Description |
| :--- | :--- | :--- |
| **Backend API** | FastAPI, Uvicorn | High-performance, asynchronous REST API serving as the Master Control Plane (MCP). |
| **Deep Learning** | PyTorch, Torchvision | Executes the heavy tensor computations for semantic segmentation and regression models. |
| **Cloud Storage** | AWS S3, Boto3 | Secure, scalable storage for multi-gigabyte WSI datasets. |
| **Image Processing** | OpenCV, Albumentations | Handles localized tile extraction, mask synthesis, and complex augmentations. |
| **Orchestration** | Python Subprocess / PS1 | Automated runner environments (`run.py` & `run.ps1`) for launching and syncing background environments. |

---

## 📂 Project Structure

```text
📦 TNBC-Pathology-Engine
 ┣ 📂 TNBC                 # Core deep-learning model architectures and training logic
 ┣ 📂 venv                 # Local Python Virtual Environment
 ┣ 📜 server.py            # Primary FastAPI Application (WSI-MCP)
 ┣ 📜 client.py            # Automated invocation and logging workflow script
 ┣ 📜 cnn_utils.py         # PyTorch inference wrapper for segmentation and CPS++
 ┣ 📜 pdl1_utils.py        # PD-L1 quantification inference logic
 ┣ 📜 llm_models.py        # AI Vision API connectors (OpenAI / HuggingFace)
 ┣ 📜 wsi_utils.py         # Whole Slide Image tiling and thumbnailing
 ┣ 📜 s3_utils.py          # Boto3 client abstraction for AWS
 ┣ 📜 s3_watcher.py        # Daemon script that monitors S3 for new uploads
 ┣ 📜 run.py               # Platform orchestrator (Boots Server + Client sync)
 ┣ 📜 run.ps1              # PowerShell orchestration equivalent
 ┣ 📜 .env                 # Secret configurations (AWS keys, OpenAI keys, Model paths)
 ┗ 📜 requirements.txt     # Python dependencies
```

---

## 🚀 Getting Started

### 1. Prerequisites
- **Python 3.10+**
- Active AWS IAM credentials with S3 Read/Write permissions.
- Pre-trained PyTorch checkpoint files (`.pth` / `.pt`) for the segmentation and PD-L1 models.

### 2. Installation
Clone the repository and prepare your virtual environment:
```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Environment Configuration
Create a `.env` file in the root directory (matching the parameters required in the application):
```env
AWS_ACCESS_KEY_ID=your_aws_key
AWS_SECRET_ACCESS_KEY=your_aws_secret
AWS_REGION=ap-south-1

S3_BUCKET=your-pathology-bucket
S3_PREFIX=slides/

OPENAI_API_KEY=your_openai_key

CNN_MODEL_PATH="D:/path/to/segmentation_model.pth"
PDL1_MODEL_PATH="D:/path/to/pdl1_model.pt"
```

### 4. Running the Platform
To effortlessly spin up both the FastAPI backend and execute the client analysis workflow in one command:
```bash
python run.py
```
*(Alternatively, execute `.\run.ps1` on a compatible Windows PowerShell terminal).*

**Running the Cloud Watcher independently:**
If you want the system to continuously monitor S3 and trigger pipelines dynamically:
```bash
python s3_watcher.py
```

---

## 🔮 Roadmap: Unsupervised Clustering (Coming Soon)

We are actively developing an advanced **Clustering Module** to enhance the analytical depth of the TNBC Engine. This upcoming feature will introduce:

1. **Tumor Microenvironment (TME) Clustering:** Utilizing clustering algorithms (e.g., K-Means, DBSCAN, or HDBSCAN) directly on the CNN feature embeddings to identify highly specific phenotypic cellular neighborhoods.
2. **Spatial Interaction Networks:** Mapping distances and spatial correlations between Tumor and Immune clusters to better quantify tissue-level immune responses.
3. **Automated Cohort Grouping:** Stratifying overall slide data into broader TNBC prognostic groups based on multi-dimensional clustering results.

*Keep an eye on the repository for the `clustering_utils.py` module drop in our next major release.*

---

<div align="center">
  <p><i>Developed for advanced oncological analysis and deep learning pathology research.</i></p>
</div>
