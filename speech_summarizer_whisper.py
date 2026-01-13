# ========================================
# 🔧 STEP 1: INSTALL DEPENDENCIES
# ========================================
# !pip install yt-dlp
# !pip install -q openai-whisper
# !pip install -q gtts transformers torchaudio pydub
# !apt-get install -y ffmpeg

# ========================================
# 📥 STEP 2: UPLOAD AUDIO FILE
# ========================================

from gtts import gTTS
from IPython.display import Audio
import whisper
from google.colab import files
uploaded = files.upload()
audio_path = next(iter(uploaded))

# ========================================
# 🧠 STEP 3: TRANSCRIBE AUDIO
# ========================================

def transcribe_translate_audio(audio_path):
    print("🔍 Transcribing...")
    model = whisper.load_model("medium")
    result = model.transcribe(audio_path, task="translate")
    return result['text'], result['language']  # also returns detected language

transcript, detected_lang = transcribe_translate_audio(audio_path)
print(f"\n📝 Transcript ({detected_lang}):\n", transcript)


# ========================================
# 🧠 STEP 4: SUMMARIZE
# ========================================
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

def summarize_text(text):
    print("🧠 Summarizing...")
    if len(text) > 3000:
        text = text[:3000]
    summary = summarizer(text, max_length=150, min_length=40, do_sample=False)
    return summary[0]['summary_text']

summary_en = summarize_text(transcript)
print("\n📌 English Summary:\n", summary_en)

# ========================================
# 🌐 STEP 6: TRANSLATE SUMMARY BACK TO ORIGINAL LANGUAGE
# ========================================
def translate_from_english(text, target_lang_code):
    target_lang_code='ur'
    if target_lang_code == "en":
        return text
    print(f"🌐 Translating summary back to '{target_lang_code}'...")
    model_name = f"Helsinki-NLP/opus-mt-en-{target_lang_code}"
    translator = pipeline("translation", model=model_name)
    return translator(text)[0]['translation_text']

summary_translated = translate_from_english(summary_en, detected_lang)
print(f"\n📌 Final Summary ({detected_lang}):\n", summary_translated)

# ========================================
# 🔊 STEP 7: TEXT-TO-SPEECH
# ========================================


def speak_summary(text, filename="summary.mp3"):
    print("🔈 Converting summary to speech...")
    tts = gTTS(text, lang=detected_lang)
    tts.save(filename)
    return filename

audio_file = speak_summary(summary_translated)
Audio(audio_file)