# 📘 Aspect-Based Sentiment Analysis for Bangla Datasets  

A transformer-based **Aspect-Based Sentiment Analysis (ABSA)** system for Bangla-language reviews across multiple domains:  
**Cars, Mobile Phones, Movies, and Restaurants**.

The project evaluates the performance of four transformer models:  **mBERT, BanglaBERT, XLM-RoBERTa, GPT-2**,  and uses **LIME** for interpretability.

---

## 🚀 Features  
- Multi-domain Bangla ABSA  
- Extraction of aspect terms (e.g., camera, price, food)  
- Sentiment classification (positive, negative, neutral)  
- Multi-hot encoded multi-label classification  
- Model explainability with LIME  
- Extensive evaluation using multiple transformer models  

---

## 📂 Dataset  

The project uses the **BANGLA-ABSA** dataset with a total of **3,725** Bangla reviews.

### Domain Distribution  
| Domain | Entries |
|--------|---------|
| Car | 1,149 |
| Mobile Phone | 975 |
| Movie | 800 |
| Restaurant | 801 |

### Example Aspect Categories  
- **Car:** performance, others, comfort, practicality, exterior, safety, accessories, interior
- **Mobile Phone:** others, performance, battery, value_for_money, camera, design, display, storage
- **Movie:** story, miscellaneous, music, performance
- **Restaurant:** food, price, service, ambiance, miscellaneous  

Each review may contain multiple **{aspect, sentiment}** pairs.

---

## 🔧 Preprocessing Workflow  
- **Typo correction** and canonical mapping  
- **Extraction** of all aspect–sentiment pairs  
- **Tokenization** using model-specific tokenizers  
- **Multi-hot label encoding** for multi-label classification  

Example Multi-hot Encoding:
For a record with **{(food, positive), (price, negative)}**, a possible matrix with:

- **A = 3 aspects:** (food, price, service)  
- **S = 2 sentiments:** (positive, negative)

would be:

Y = [
  [1, 0],
  [0, 1],
  [0, 0]
]

The resulting matrix **Y** is then **flattened into a 1D vector**, yielding a well-structured multi-label
target suitable for training deep learning architectures in a supervised fashion.


---

## 🤖 Models Used  

### **1. mBERT**
- Multilingual Transformer encoder  
- Handles cross-lingual transfer  
- Strong performance across all domains  

### **2. BanglaBERT**
- Trained exclusively on Bangla  
- Captures Bangla linguistic nuances  
- Efficient for Bangla-only tasks  

### **3. XLM-RoBERTa**
- Trained on 100 languages  
- Large multilingual corpus  
- **Best performing model overall**

### **4. GPT-2**
- Decoder-only architecture  
- Used with classifier head  
- Weakest performance for ABSA  

---

## 🧪 Experimental Setup  

### **Hardware**
- Kaggle GPU: **NVIDIA Tesla P100**

### **Software**
- Python 3.11.11  
- Hugging Face Transformers  
- NumPy, Pandas, Scikit-learn  
- LIME  
- Jupyter Notebook  

### **Training Hyperparameters**
| Parameter | Value |
|----------|--------|
| Learning Rate | 2×10⁻⁵ |
| Batch Size | 4 |
| Max Epochs | 25 |
| Max Sequence Length | 128 |
| Optimizer | AdamW |
| Loss | Binary Cross Entropy |
| Dropout | 0.3 |
| Threshold | 0.5 |
| Early Stopping | Patience 5 |

### **Data Split (70-10-20)**
- Train: 2,608  
- Validation: 372  
- Test: 745  

---

## 📊 Performance Results  

### **Car_ABSA**
| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|-----|
| mBERT | 94.43% | 0.8695 | 0.8584 | 0.8638 |
| BanglaBERT | 92.53% | 0.8381 | 0.7745 | 0.8017 |
| **XLM-R** | **95.43%** | **0.8936** | **0.8841** | **0.8887** |
| GPT-2 | 88.23% | 0.4412 | 0.5000 | 0.4687 |

### **Mobile_phone_ABSA**
| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|-----|
| mBERT | 92.82% | 0.8380 | 0.8274 | 0.8326 |
| BanglaBERT | 92.34% | 0.8340 | 0.7970 | 0.8139 |
| **XLM-R** | **96.28%** | **0.9184** | **0.9091** | **0.9137** |
| GPT-2 | 87.56% | 0.4378 | 0.5000 | 0.4668 |

### **Movie_ABSA**
| Model        | Accuracy | Precision | Recall  | F1-Score |
|-------------|----------|-----------|--------|----------|
| mBERT       | 91.87%   | 0.8509    | 0.8396 | 0.8451   |
| BanglaBERT  | 88.49%   | 0.7897    | 0.7554 | 0.7707   |
| XLM-RoBERTa | 91.56%   | 0.8472    | 0.8284 | 0.8373   |
| GPT-2       | 84.17%   | 0.4208    | 0.5000 | 0.4570   |

### **Restaurant_ABSA**
| Model        | Accuracy | Precision | Recall  | F1-Score |
|-------------|----------|-----------|--------|----------|
| mBERT       | 91.84%   | 0.8251    | 0.8066 | 0.8154   |
| BanglaBERT  | 92.46%   | 0.8454    | 0.8075 | 0.8248   |
| XLM-RoBERTa | 94.66%   | 0.8883    | 0.8725 | 0.8802   |
| GPT-2       | 87.08%   | 0.7042    | 0.5547 | 0.5669   |

---

## 🔍 Explainability (LIME)  
LIME was used to highlight influential tokens in Bangla reviews.  
It provided:  
- Token weight visualizations  
- Clear explanations for aspect–sentiment predictions  
- Evidence for model decisions (e.g., food_positive, price_positive)

---

## 💻 Model Prediction Screenshots
<img width="572" height="213" alt="image" src="https://github.com/user-attachments/assets/080c403d-2f36-43fc-a1c9-2a96e0c61bd0" />

---

## 📈 Loss Curves

### Car_ABSA
<img src="https://github.com/user-attachments/assets/7334a885-4062-4280-a8e9-432a8168be20" width="400"/>

### Mobile_phone_ABSA
<img src="https://github.com/user-attachments/assets/2f0a9928-e17a-4230-9a83-5d4970e2b203" width="400"/>

### Movie_ABSA
<img src="https://github.com/user-attachments/assets/4f9f6ac8-2a1d-44b4-9ce2-3d34c97e02a1" width="400"/>

### Restaurant_ABSA
<img src="https://github.com/user-attachments/assets/69309f02-0142-4f62-bd61-1fd0698407b8" width="400"/>


---

## 📝 Analysis  

### **Key Observations**
- **XLM-RoBERTa** achieves the best performance in almost every domain  
- **mBERT** performs strongly in Movie_ABSA  
- **BanglaBERT** is consistent but slightly weaker  
- **GPT-2** underperforms due to decoder-only architecture  

### **Trade-offs**
- XLM-R: High accuracy, high computational cost  
- BanglaBERT: Lightweight, less accurate  
- mBERT: Balanced performance  

### **Limitations**
- Struggles with slang and informal language  
- Does not handle comparative sentences  
- Predefined aspect categories  
- Dataset size limits generalization  

---

## 📌 Conclusion  
The project successfully builds a robust ABSA system for Bangla across four major domains.  
**XLM-RoBERTa** achieved the best overall accuracy, peaking at **96.28%** for Mobile Phone reviews.

The study establishes a strong baseline for ABSA in Bangla and demonstrates the value of multilingual transformer architectures.

---

## 🔮 Future Work  
- Domain adaptation techniques  
- Ensemble methods  
- Larger and more diverse Bangla datasets  
- Real-time API deployment  
- Lightweight models for mobile devices  
- Zero-shot and few-shot learning  
- Multi-modal (text + images) ABSA  

---

## 📚 Dataset Reference

The dataset used in this project:

**BANGLA-ABSA Dataset**  
Hasan, Mahmudul; Ghani, Md. Rashedul; Hasan, K. M. Azharul. (2024). *BANGLA-ABSA: Unique Aspect Based Sentiment Analysis datasets in Bangla Language* (Version 2) [Data set]. Mendeley Data.  
🔗 [https://doi.org/10.17632/998m4jy3m9.2](https://doi.org/10.17632/998m4jy3m9.2)



