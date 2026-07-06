import speech_recognition as sr
import pyttsx3
from datetime import datetime
import wikipedia

def speak(text):
	engine = pyttsx3.init()
	engine.say(text)
	engine.runAndWait()

def get_time():
	time = datetime.now().strftime("%I:%M %p")
	speak(f"Current time is: {time}")
	print(f"Current time is: {time}")

def search_wikipedia(query):
	try:
		result = wikipedia.summary(query, sentences=2)
		speak(result)
		print(result)
	except Exception as e:
		speak(f"Error: {e}")

def process_command(command):
	if "time" in command:
		get_time()
	elif "wikipedia" in command:
		speak("What do you want to search in Wikipedia?")
		query = recognize_speech()
		if query:
			search_wikipedia(query)
	elif "exit" in command or "stop" in command:
		speak("Goodbye!")
		exit()
	else:
		speak("Sorry! I don't understand the command.")

# speak("Hello, How can I assist you?")

def recognize_speech():
	recognizer = sr.Recognizer()
	with sr.Microphone() as source:
		print("Listening...")
		recognizer.adjust_for_ambient_noise(source)
		audio = recognizer.listen(source)
	try:
		text = recognizer.recognize_google(audio)
		print(f"User said: {text}")
		return text.lower()
	except sr.UnknownValueError:
		print("Sorry, I could not understand.")
		return None
	except sr.RequestError:
		print("Could not connect to Google Speech Recognition.")
		return None
	
def start_voice_assistant():
	speak("Hello! I am you voice assistant. How can I help you?")
	while True:
		command = recognize_speech()
		if command:
			process_command(command)

start_voice_assistant()