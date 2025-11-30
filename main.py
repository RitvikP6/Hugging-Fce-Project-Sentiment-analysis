# Use a pipeline as a high-level helper
from transformers import pipeline

pipe = pipeline("text-classification", model="DT12the/distilbert-sentiment-analysis")

# Load model directly
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tokenizer = AutoTokenizer.from_pretrained("DT12the/distilbert-sentiment-analysis")
model = AutoModelForSequenceClassification.from_pretrained("DT12the/distilbert-sentiment-analysis")

from transformers import pipeline

# --- Configuration ---
EMOTION_MODEL_NAME = "bhadresh-savani/distilbert-base-uncased-emotion"

print("🤖 Initializing Emotion Classifier...")

# Load the emotion classification model once
# top_k=1 ensures the pipeline only returns the single most likely emotion
pipe = pipeline("text-classification", model=EMOTION_MODEL_NAME, top_k=1)

print("✅ Model loaded! Enter your sentences below.")
print("   Type **'exit'** or **'q'** to quit the program.")
print("-" * 50)

# --- Interactive Loop ---
while True:
    try:
        # 1. Get input from the user
        input_text = input("Enter a sentence: ")

        # 2. Check for the exit command
        if input_text.lower() in ('exit', 'q'):
            print("👋 Thank you for using the classifier. Goodbye!")
            break

        # Check for empty input
        if not input_text.strip():
            print("Please enter some text.")
            continue

        # 3. Classify the sentence
        # The output is a list of lists: [[{'label': 'joy', 'score': 0.98}]]
        result = pipe(input_text)
        
        # Extract the label and score from the result
        emotion = result[0][0]['label'].upper()
        score = result[0][0]['score']

        # 4. Print the formatted output
        print(f"Emotion: **{emotion}** (Confidence: {score:.2%})")
        
    except Exception as e:
        print(f"An error occurred: {e}")
        # Continue the loop even if an error occurs, unless it's critical

    print("-" * 50)

    