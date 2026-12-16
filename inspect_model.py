
from ml.predictor import load_model

model = load_model()

print("MODEL TYPE")
print(type(model))

print("\nPIPELINE STEPS")
if hasattr(model, "named_steps"):
    for name, step in model.named_steps.items():
        print(f"{name}: {type(step)}")
else:
    print("The model is not a Pipeline.")

print("\nMODEL CAPABILITIES")
print("Has predict:", hasattr(model, "predict"))
print("Has predict_proba:", hasattr(model, "predict_proba"))
print("Has decision_function:", hasattr(model, "decision_function"))

print("\nCLASSES")
if hasattr(model, "classes_"):
    print(model.classes_)

print("\nTEST DECISION SCORES")
if hasattr(model, "decision_function"):
    examples = [
        "This restaurant was absolutely amazing!",
        "Terrible food and very bad service.",
        "The restaurant was okay, nothing special."
    ]

    scores = model.decision_function(examples)

    for review, score in zip(examples, scores):
        print(f"\nReview: {review}")
        print(f"Decision score: {score:.4f}")
