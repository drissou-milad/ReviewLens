
import joblib

# Charger le modèle final sauvegardé
MODEL_PATH = "models/reviewlens_final.joblib"

print("=" * 55)
print("REVIEWLENS - FINAL MODEL TEST")
print("=" * 55)

print("\nLoading final model...")
model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")

# Avis de test
reviews = [
    "The food was absolutely delicious and the service was excellent!",
    "Terrible experience. The staff was rude and the food was cold.",
    "The restaurant was okay, nothing special.",
    "I really loved this place. I will definitely come back!",
    "Worst experience ever. I will never return."
]

# Effectuer les prédictions
predictions = model.predict(reviews)

labels = {
    0: "Negative",
    1: "Positive"
}

print("\n===== PREDICTIONS =====")

for i, (review, prediction) in enumerate(
    zip(reviews, predictions), start=1
):
    print(f"\nReview {i}:")
    print(f"Text: {review}")
    print(f"Prediction: {labels[prediction]}")

print("\n" + "=" * 55)
print("MODEL TEST COMPLETED!")
print("=" * 55)
