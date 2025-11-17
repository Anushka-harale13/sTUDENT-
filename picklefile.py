import pickle

with open("models/student_dropout_model.pkl", "rb") as f:
    model = pickle.load(f)

print(model.feature_names_in_)
