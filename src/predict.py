import joblib 

def load_data(model_path):
    return joblib.load(model_path)
def make_prediction(model, scalar, data):
    data = scalar.transform(data)
    return model.predict(data)