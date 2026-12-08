Engine Sensor Anomaly Detection
Project overview
This project explores engine sensor data and applies statistical and machine-learning techniques to identify potentially abnormal engine operating conditions. The analysis is contained in a Jupyter Notebook and compares three anomaly-detection approaches:
- Interquartile Range (IQR) outlier detection
- One-Class Support Vector Machine (One-Class SVM)
- Isolation Forest
The notebook also creates an ensemble anomaly label based on agreement between the three methods.
Dataset
The notebook loads engine.csv directly from the following GitHub URL:

https://raw.githubusercontent.com/fourthrevlxd/cam_dsb/main/engine.csv

The dataset contains 19,535 rows and 6 sensor features:
Feature	Description
Engine rpm	Engine revolutions per minute
Lub oil pressure	Lubricating oil pressure
Fuel pressure	Fuel pressure
Coolant pressure	Coolant pressure
lub oil temp	Lubricating oil temperature
Coolant temp	Coolant temperature


The notebook's initial inspection reports no missing values and no duplicate rows.
Project workflow
1. Load the data – Read the CSV file into a pandas DataFrame.
2. Explore and inspect – Review the dataset structure and descriptive statistics.
3. Visualise distributions – Plot histograms with KDE curves and boxplots for the sensor features.
4. Explore correlations – Calculate and visualise the feature correlation matrix using a heatmap.
5. Detect statistical outliers – Calculate IQR bounds for each feature and create per-feature outlier flags.
6. Scale the features – Apply StandardScaler before fitting the machine-learning models.
7. Apply One-Class SVM – Fit an RBF-kernel One-Class SVM and examine different nu and gamma settings.
8. Apply Isolation Forest – Test different contamination settings.
9. Visualise model results – Use Principal Component Analysis (PCA) to project the scaled data into two dimensions and display anomaly labels.
10. Combine predictions – Add the method labels to the DataFrame and create an ensemble label where at least two of the three methods flag a row.
Methods
IQR outlier detection
For each sensor feature, the notebook calculates the first quartile (Q1), third quartile (Q3), and interquartile range (IQR):
- Lower bound = Q1 − 1.5 × IQR
- Upper bound = Q3 + 1.5 × IQR
A value outside these bounds is flagged for that feature. The notebook also counts how many sensor features are flagged in each row.

The notebook's written decision rule describes a sample as anomalous when at least two sensor variables are outside their IQR bounds. Its later ensemble preparation creates iqr_anomaly when any feature-level IQR flag is present. These are two different thresholds, so keep this distinction in mind when interpreting the results.
One-Class SVM
The notebook uses an RBF-kernel One-Class SVM on the standardised features. It initially uses nu=0.02 and gamma='scale', then tests:
- nu: 0.01, 0.02, 0.03, 0.05
- gamma: scale, auto
The selected configuration is the one whose detected anomaly percentage is closest to 3%.
Isolation Forest
Isolation Forest is fitted to the same standardised features. The notebook tests contamination values of 0.01, 0.02, 0.03, and 0.05, selecting the result closest to a 3% anomaly rate.
PCA visualisation
PCA reduces the scaled sensor features to two components for plotting. The resulting scatter plots colour observations by their predicted anomaly label. PCA is used for visualisation; the anomaly models are fitted using the full scaled feature set.
Ensemble label
The notebook adds these columns to the original DataFrame:
- iqr_anomaly
- svm_anomaly
- iso_anomaly
- ensemble_anomaly
The ensemble is labelled as an anomaly (1) when at least two of the three method labels are 1; otherwise it is labelled as normal (0).
Selected notebook observations
The saved notebook outputs show:
- The dataset has 19,535 observations and six numeric sensor features.
- No missing values or duplicate rows were found during the initial checks.
- The IQR outlier count distribution includes 14,899 rows with no feature-level IQR outliers, 4,214 with one, 411 with two, and 11 with three.
- The initial One-Class SVM run (nu=0.02, gamma='scale') flagged 400 rows, approximately 2.05%.
- In the One-Class SVM parameter search, nu=0.03 produced approximately 2.995% anomalies.
- In the Isolation Forest parameter search, contamination 0.03 produced approximately 3.005% anomalies.
The notebook's written interpretation says Isolation Forest gave stable anomaly proportions and clearer separation in the PCA plots than One-Class SVM. These are exploratory findings from this analysis, not verified diagnoses of engine faults.
Tools and libraries
- Python
- Jupyter Notebook
- NumPy
- pandas
- Matplotlib
- Seaborn
- scikit-learn
How to run the project
1. Clone or download this repository.
2. Make sure Python is installed.
3. Install the required libraries:
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
4. Start Jupyter Notebook:
   jupyter notebook
5. Open Patel_Mohammed_CAM_C101_W5_Mini-project.ipynb.
6. Run the notebook cells in order.
An internet connection is required because the notebook downloads the dataset from GitHub when it runs.
Repository structure
.
├── README.md
└── Patel_Mohammed_CAM_C101_W5_Mini-project.ipynb
Limitations and further work
- The notebook uses unsupervised anomaly-detection methods; it does not compare predictions against confirmed engine-fault labels.
- The target anomaly rates are selected through nu and contamination settings. A rate close to 3% does not, by itself, establish that the flagged observations are true faults.
- IQR is applied feature by feature and does not model relationships between sensor readings.
- PCA plots provide a two-dimensional view of the data and may not show every relationship present in the original six-dimensional feature space.
- The ensemble uses a simple majority vote. Its results depend on the labels and threshold definitions used by each method.
Possible next steps include validating flagged observations against labelled fault records, reviewing the IQR threshold inconsistency described above, comparing the methods using suitable evaluation metrics when ground-truth labels are available, and saving the final labelled dataset for further analysis.
Author
Mohammed Patel
