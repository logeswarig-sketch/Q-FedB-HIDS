# Q-FedB-HIDS: Quantum-Federated Blockchain-Based Hybrid Intrusion Detection System

## Description
This repository contains the implementation of the proposed Q-FedB-HIDS framework for intrusion detection in IoT networks. The system integrates quantum-inspired multi-objective feature selection (Q-MOFS), federated learning, blockchain-based trust mechanisms, and a hybrid classification model combining Graph Neural Networks (GNN), Temporal Convolutional Networks (TCN), and ensemble learning.

The framework ensures high detection accuracy, privacy preservation, and tamper-resistant model updates in distributed IoT environments.

## Dataset Information
The datasets used in this study are publicly available:

- TON_IoT Dataset: https://research.unsw.edu.au/projects/toniot-datasets  
- IoT-23 Dataset: https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/  
- UNSW-NB15 Dataset: https://research.unsw.edu.au/projects/unsw-nb15-dataset  

Due to size constraints, datasets are not included in this repository.

## Code Information
- preprocessing.py → Data preprocessing  
- q_mofs.py → Feature selection  
- federated.py → Federated learning  
- blockchain.py → Blockchain trust layer  
- model.py → Hybrid model  
- main.py → Execution pipeline  

## Usage Instructions
1. Download datasets  
2. Place in /data folder  
3. Install dependencies:
   pip install -r requirements.txt  
4. Run:
   python main.py  

## Requirements
Python 3.8+, NumPy, Pandas, Scikit-learn, TensorFlow/PyTorch

## Methodology
Preprocessing → Feature Selection → Federated Learning → Blockchain Verification → Hybrid Classification

## License
Academic use only
