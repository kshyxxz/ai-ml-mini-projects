import nltk
import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from ollama import chat

nltk.download('punkt')
nltk.download("punkt_tab")  
nltk.download('stopwords')

def clean_text(text):
	# Convert to lowercase
	text = text.lower()
	# Remove punctuation and special characters
	text = re.sub(r'[^a-zA-Z\s]', '', text)
	# Tokenize the text
	tokens = word_tokenize(text)
	# Remove stopwords
	stop_words = set(stopwords.words('english'))
	tokens = [word for word in tokens if word not in stop_words]
	return " ".join(tokens)

def ai_chatbot(user_input):
    response = chat(
        model="qwen2.5-coder:7b",		# i used qwen2.5 because it was available locally for me, you can use any model available to you
        messages=[
            {"role": "user", "content": user_input}
        ]
    )
    return response["message"]["content"]

def chatbot_system():
	print("Chatbot: Hello! Type 'exit' to end the conversation.")
	while True:
		user_input = input("You: ")
		if user_input.lower() in ['exit', 'quit']:
			print("Chatbot: Goodbye! Have a great day!")
			break
		response = ai_chatbot(user_input)
		print(f"Chatbot: {response}")

if __name__ == "__main__":
	chatbot_system()