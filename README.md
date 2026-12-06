# Pipeline Digital Twin - Machine Learning Fault Detection


## 1. Project Overview



This project develops a Python-based Machine Learning component for a virtual pipeline digital twin.



The model analyses two input parameters:

- Pressure (`P_all`)

- Flow rate (`Q_all`)



Using these inputs, the model classifies pipeline operating conditions into four categories: Normal, Leakage, Blockage, and Pressure Surge.



The project uses simulation-generated baseline data and synthetic fault scenarios. It is intended as a prototype for pipeline fault detection.



## 2. Fault Classification



| Label | Fault condition |

|---|---|

| 0 | Normal |

| 1 | Leakage |

| 2 | Blockage |

| 3 | Pressure Surge |



## 3. Technologies Used



- Python 3.11

- NumPy

- Pandas

- Scikit-learn

- Matplotlib

- Seaborn

- Joblib

- Random Forest Classifier



## 4. Dataset Description



The original baseline pressure and flow data were obtained from the Simulink pipeline simulation.



The existing simulation provides normal operating data. Since it does not directly generate all four fault conditions, synthetic fault scenarios were created in Python.



The generated dataset contains:



- 75,764 records

- 2 input features used for training: pressure and flow rate

- 4 classification labels

- 31 scenarios in total



### Data distribution



| Condition | Records |

|---|---:|

| Normal | 2,444 |

| Leakage | 24,440 |

| Blockage | 24,440 |

| Pressure Surge | 24,440 |



\*\*Note:\*\* Synthetic fault patterns are simplified assumptions for prototype development. They have not been independently validated against real pipeline fault measurements.



## 5. Project Structure



```text

Pipeline_Digital_Twin_ML/

â”‚

â”œâ”€â”€ dataset/

â”‚   â”œâ”€â”€ pipeline_fault_dataset_v3.csv

â”‚   â””â”€â”€ synthetic_fault_scenarios_v3.csv

â”‚

â”œâ”€â”€ models/

â”‚   â”œâ”€â”€ pipeline_model_v3.joblib

â”‚   â”œâ”€â”€ model_metrics_v3.json

â”‚   â”œâ”€â”€ confusion_matrix_v3.png

â”‚   â”œâ”€â”€ fault_distribution_v3.png

â”‚   â””â”€â”€ prediction_test_results.csv

â”‚

â”œâ”€â”€ generate_fault_data.py

â”œâ”€â”€ train_model.py

â”œâ”€â”€ predict.py

â”œâ”€â”€ test_predictions.py

â”œâ”€â”€ requirements.txt

â””â”€â”€ README.md

```



## 6. Model Training



A Random Forest Classifier was used for four-class fault classification.



Model configuration:

- Number of estimators: 400

- Random state: 42

- Class weighting: balanced_subsample

- Minimum samples per leaf: 2



A scenario-aware train-test split was used. Synthetic scenarios were separated between training and testing to reduce scenario leakage.



The original Normal sequence was split chronologically.



## 7. Model Evaluation



The model achieved the following results on the held-out test data:



| Evaluation Metric | Result |

|---|---:|

| Accuracy | 61.04% |

| Balanced Accuracy | 68.79% |

| Macro Precision | 68.64% |

| Macro Recall | 68.79% |

| Macro F1-score | 68.22% |



The confusion matrix and other evaluation outputs are saved in the `models` folder.



### Performance limitations



Leakage, Blockage, and Pressure Surge predictions sometimes overlap because the model uses only instantaneous pressure and flow measurements.



The Normal class has only one original simulation sequence. Therefore, the model's performance should not be interpreted as proof of reliable real-world pipeline fault detection.



## 8. Installation



Create and activate a Python virtual environment:



```powershell

python -m venv venv

.\\venv\\Scripts\\Activate.ps1

```



Install the required packages:



```powershell

pip install -r requirements.txt

```



## 9. Generate the Dataset



Run:



```powershell

python generate_fault_data.py

```



This generates the synthetic fault scenarios and the combined dataset.



## 10. Train the Model



Run:



```powershell

python train_model.py

```



The trained model and evaluation outputs are saved in the `models` directory.



## 11. Run Fault Prediction



Run:



```powershell

python predict.py

```



Enter the pressure and flow-rate values when prompted.



The program returns:

- Predicted numerical label

- Detected pipeline condition



## 12. Test Model Predictions



Run:



```powershell

python test_predictions.py

```



This evaluates the model on the held-out scenarios and saves detailed prediction results.



## 13. Future Scope



Possible future improvements include:

- Validation using real pipeline fault data

- Integration with live or streaming simulation outputs

- Time-series and sequential fault analysis

- Predictive maintenance and early fault warnings

- Integration with the complete digital twin system



## 14. Disclaimer



This is an academic prototype developed using simulation-based baseline data and Python-generated synthetic fault scenarios. Its predictions are experimental and should not be used as the sole basis for real-world pipeline safety or operational decisions.




