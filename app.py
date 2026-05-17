import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from evidently import Dataset
from evidently import DataDefinition
from evidently import Report
from evidently.presets import DataDriftPreset
from evidently.presets import ClassificationPreset
from evidently import BinaryClassification

# Generowanie zbioru historycznego
X_train, y_train = make_classification(
    n_samples=1000,
    n_features=5,
    random_state=42
)

df_train = pd.DataFrame(
    X_train,
    columns=[f"feature_{i}" for i in range(5)]
)

df_train["target"] = y_train


# Generowanie zbioru produkcyjnego
X_prod, y_prod = make_classification(
    n_samples=300,
    n_features=5,
    random_state=999
)

df_prod = pd.DataFrame(
    X_prod,
    columns=[f"feature_{i}" for i in range(5)]
)

df_prod["target"] = y_prod

# Wyświetlenie wygenerowanych zbiorów
print("Dane historyczne:")
print(df_train.head())

print("\nDane produkcyjne:")
print(df_prod.head())


# Trenowanie modelu klasyfikacyjnego
model = RandomForestClassifier(random_state=42)

model.fit(
    df_train.drop("target", axis=1),
    df_train["target"]
)

# Uzyskanie predykcji na zbiorze historycznym
df_train["prediction"] = model.predict(
    df_train.drop("target", axis=1)
)
# Uzyskanie predykcji na zbiorze produkcyjnym
df_prod["prediction"] = model.predict(
    df_prod.drop("target", axis=1)
)

# Wyświetlenie danych produkcyjnych z predykcją
print("\nDane produkcyjne z predykcją:")
print(df_prod.head())


#Wstępna analiza danych

print("\nLiczba rekordów w zbiorze historycznym:")
print(len(df_train))

print("\nLiczba rekordów w zbiorze produkcyjnym:")
print(len(df_prod))

print("\nTypy danych w zbiorze historycznym:")
print(df_train.dtypes)

print("\nTypy danych w zbiorze produkcyjnym:")
print(df_prod.dtypes)

print("\nPodstawowe statystyki zbioru historycznego:")
print(df_train.describe())

print("\nPodstawowe statystyki zbioru produkcyjnego:")
print(df_prod.describe())


# Wykrywanie driftu danych z biblioteką Evidently AI
# Lista cech, które będziemy porównywać
feature_columns = [f"feature_{i}" for i in range(5)]

# Definicja danych
data_definition = DataDefinition(
    numerical_columns=feature_columns
)
# Dane historyczne
reference_data = Dataset.from_pandas(
    df_train[feature_columns],
    data_definition=data_definition
)
# Dane produkcyjne
current_data = Dataset.from_pandas(
    df_prod[feature_columns],
    data_definition=data_definition
)

# Utworzenie raportu
data_drift_report = Report([
    DataDriftPreset()
])

# Uruchomienie raportu
data_drift_result = data_drift_report.run(
    current_data=current_data,
    reference_data=reference_data
)

# Zapis raportu do HTML
data_drift_result.save_html("data_drift_report.html")

print("\nRaport Data Drift został zapisany do pliku: data_drift_report.html")


# Analiza jakości predykcji po wdrożeniu
# Definicja danych dla raportu klasyfikacji
classification_data_definition = DataDefinition(
    classification=[
        BinaryClassification(
            target="target",
            prediction_labels="prediction",
            pos_label=1
        )
    ],
    numerical_columns=feature_columns,
    categorical_columns=["target", "prediction"]
)

# Zbiór historyczny z targetem i predykcją
reference_classification_data = Dataset.from_pandas(
    df_train[feature_columns + ["target", "prediction"]],
    data_definition=classification_data_definition
)

# Zbiór produkcyjny z targetem i predykcją
current_classification_data = Dataset.from_pandas(
    df_prod[feature_columns + ["target", "prediction"]],
    data_definition=classification_data_definition
)

# Utworzenie raportu jakości klasyfikacji
classification_report = Report([
    ClassificationPreset()
])

# Uruchomienie raportu
classification_result = classification_report.run(
    current_data=current_classification_data,
    reference_data=reference_classification_data
)

# Zapis raportu do pliku HTML
classification_result.save_html("classification_report.html")