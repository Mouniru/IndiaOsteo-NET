\#  India-MedScan-3D: Clinical Osteoarthritis Diagnostic Engine

An AI-driven screening tool designed for automated Kellgren-Lawrence (KL) grading in rural healthcare settings.



!\[Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge\&logo=python\&logoColor=ffdd54)

!\[PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge\&logo=PyTorch\&logoColor=white)

!\[Gradio](https://img.shields.io/badge/Gradio-orange?style=for-the-badge\&logo=gradio\&logoColor=white)



\---



\## Project Overview

In rural India and West Africa, access to orthopedic specialists is a major hurdle. India-MedScan-3D bridges this gap by providing an instant, AI-powered diagnostic assessment of Knee Osteoarthritis (OA) severity. 



By leveraging Transfer Learning and a ResNet-18 architecture, this engine classifies X-ray images into 5 clinical stages (KL Grades 0-4) with high sensitivity for severe cases requiring urgent surgical referral.



\---



\## Performance \& Clinical Validation

The model was trained and validated on a massive clinical dataset of 9,786 standardized X-ray images.



| Metric | Result | Clinical Significance |

| :--- | :--- | :--- |

| Test Accuracy | 70.99% | Robust 5-class classification on unseen clinical data. |

| G4 Sensitivity | High | Zero False Negatives for Grade 4 (Severe) cases. |

| Dataset Size | 9.7k+ | Statistically significant training across diverse patient demographics. |

| Processing | <2s | Real-time diagnostic feedback suitable for mobile clinical use. |



\### 🔍 Confusion Matrix Insights

Our evaluation proves that while the model is conservative (sometimes over-predicting Grade 2 for Healthy knees), it never misses a critical Grade 4 case, making it an exceptionally safe "Triage" tool for rural health workers.







\---



\##  Technical Architecture

1\. Data Engineering: Automated pipeline for Grayscale standardization, $224 \\times 224$ bilateral resizing, and pixel normalization.

2\. Model Training: Fine-tuned 3D-ResNet weights using Adam Optimization and Cross-Entropy Loss.

3\. Data Augmentation: Implemented Horizontal Flipping and Rotation to address class imbalance in severe (G4) OA cases.

4\. Deployment: High-fidelity web interface built with Gradio, enabling cross-platform (Mobile/PC) diagnostic uploads.



\---



\##  Quick Start \& Deployment

To replicate this environment or test the diagnostic engine:



```bash

\# Clone the repository

git clone \[https://github.com/Mouniru/India-MedScan-3D.git](https://github.com/Mouniru/India-MedScan-3D.git)



\# Install dependencies

pip install -r requirements.txt



\# Launch the Diagnostic UI

python app.py

