import joblib
from src.data_loader import load_data
from src.preprocess import preprocess_data
from src.train import train_model
from src.evaluate import evaluate_model 

def main():
    df = load_data("data/dataset.csv")
    X_train, X_test, y_train, y_test, scalar = preprocess_data(df)
    model = train_model(X_train, y_train)
    accuracy, report = evaluate_model(model , X_test, y_test)
    print("Accuracy:", accuracy)
    print(report)

    joblib.dump(model, "models/model.pkl")
    joblib.dump(scalar, "models/scalar.pkl")

if __name__ == "__main__":
    main()