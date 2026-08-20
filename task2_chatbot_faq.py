"""
=====================================================================
TASK 2: CHATBOT FOR FAQs
=====================================================================
CodeAlpha - Artificial Intelligence Internship

Description:
    A chatbot that answers a user's question by matching it against a
    stored set of Frequently Asked Questions (FAQs), using classic NLP
    text preprocessing + cosine similarity (TF-IDF) for intent
    matching. Includes a simple Tkinter chat UI (optional feature
    mentioned in the task sheet).

How it works:
    1. Collect FAQs           -> stored in FAQ_DATA (question: answer)
    2. Preprocess text        -> NLTK: lowercase, tokenize, remove
                                  stopwords, lemmatize
    3. Match user question    -> TF-IDF vectorization + cosine
                                  similarity against every FAQ question
    4. Display best answer    -> highest-similarity FAQ's answer is
                                  returned (with a fallback message if
                                  similarity is too low)
    5. Optional               -> simple Tkinter chat window UI

-------------------------------------------------------------------
INSTALLATION (run once):
    pip install nltk scikit-learn

    (the script auto-downloads the small NLTK corpora it needs the
     first time it runs: punkt, stopwords, wordnet)

RUN:
    python task2_chatbot_faq.py            -> opens the GUI chat window
    python task2_chatbot_faq.py --console   -> runs in terminal instead
-------------------------------------------------------------------
"""

import sys
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------------------------- #
# 1. FAQ DATA — sample knowledge base (swap this for any domain/product)
# --------------------------------------------------------------------- #
FAQ_DATA = {
    "What is your return policy?":
        "You can return any product within 30 days of purchase for a full refund, "
        "as long as it is unused and in its original packaging.",
    "How do I track my order?":
        "Once your order ships, you'll receive a tracking link by email. "
        "You can also track it anytime from the 'My Orders' section of your account.",
    "Do you offer international shipping?":
        "Yes, we ship to over 50 countries. Shipping costs and delivery times "
        "are calculated at checkout based on your location.",
    "How can I reset my password?":
        "Go to the login page, click 'Forgot Password', and follow the instructions "
        "sent to your registered email address.",
    "What payment methods do you accept?":
        "We accept credit/debit cards, PayPal, and major mobile wallets.",
    "How do I contact customer support?":
        "You can reach our support team via email at support@example.com or through "
        "the live chat button on our website, available 24/7.",
    "Can I cancel my order after placing it?":
        "Orders can be cancelled within 1 hour of placement from the 'My Orders' page. "
        "After that, the order may already be processing for shipment.",
    "Do you have a mobile app?":
        "Yes! Our app is available for free on both the Apple App Store and Google Play Store.",
    "Is my personal information secure?":
        "Absolutely. We use industry-standard encryption and never share your data "
        "with third parties without your consent.",
    "How long does delivery take?":
        "Standard delivery takes 3-5 business days domestically, and 7-14 business "
        "days for international orders.",
}


# --------------------------------------------------------------------- #
# 2. NLP PREPROCESSING
# --------------------------------------------------------------------- #
def _ensure_nltk_data():
    """Downloads required NLTK corpora quietly if not already present."""
    packages = ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]
    for pkg in packages:
        try:
            nltk.data.find(f"tokenizers/{pkg}") if "punkt" in pkg else nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass  # If offline, we fall back to a simpler tokenizer below.


_ensure_nltk_data()
_lemmatizer = WordNetLemmatizer()

try:
    _stopwords = set(stopwords.words("english"))
except LookupError:
    _stopwords = set()


def preprocess(text: str) -> str:
    """
    Cleans and normalizes text:
    lowercase -> remove punctuation -> tokenize -> remove stopwords -> lemmatize
    """
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    try:
        tokens = nltk.word_tokenize(text)
    except LookupError:
        tokens = text.split()  # simple fallback if NLTK data unavailable

    cleaned = [
        _lemmatizer.lemmatize(tok) for tok in tokens
        if tok not in _stopwords and tok.strip()
    ]
    return " ".join(cleaned)


# --------------------------------------------------------------------- #
# 3. MATCHING ENGINE (TF-IDF + cosine similarity)
# --------------------------------------------------------------------- #
class FAQChatbot:
    def __init__(self, faq_data: dict, similarity_threshold: float = 0.25):
        self.questions = list(faq_data.keys())
        self.answers = list(faq_data.values())
        self.similarity_threshold = similarity_threshold

        self.processed_questions = [preprocess(q) for q in self.questions]

        self.vectorizer = TfidfVectorizer()
        self.question_vectors = self.vectorizer.fit_transform(self.processed_questions)

    def get_response(self, user_input: str) -> str:
        cleaned_input = preprocess(user_input)
        if not cleaned_input.strip():
            return "Could you please rephrase your question?"

        user_vector = self.vectorizer.transform([cleaned_input])
        similarities = cosine_similarity(user_vector, self.question_vectors).flatten()

        best_idx = similarities.argmax()
        best_score = similarities[best_idx]

        if best_score < self.similarity_threshold:
            return ("I'm not sure I understood that. Could you rephrase, or ask "
                    "about topics like returns, shipping, payments, or order tracking?")

        return self.answers[best_idx]

    def matched_question(self, user_input: str):
        """Utility used by the GUI to show which FAQ matched (for transparency)."""
        cleaned_input = preprocess(user_input)
        user_vector = self.vectorizer.transform([cleaned_input])
        similarities = cosine_similarity(user_vector, self.question_vectors).flatten()
        best_idx = similarities.argmax()
        return self.questions[best_idx], similarities[best_idx]


# --------------------------------------------------------------------- #
# 4a. CONSOLE MODE
# --------------------------------------------------------------------- #
def run_console():
    bot = FAQChatbot(FAQ_DATA)
    print("=" * 60)
    print(" FAQ Chatbot (console mode) — type 'quit' to exit")
    print("=" * 60)
    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in {"quit", "exit"}:
            print("Bot: Goodbye! 👋")
            break
        response = bot.get_response(user_input)
        print(f"Bot: {response}")


# --------------------------------------------------------------------- #
# 4b. GUI MODE (Tkinter chat window)
# --------------------------------------------------------------------- #
def run_gui():
    import tkinter as tk
    from tkinter import ttk

    bot = FAQChatbot(FAQ_DATA)

    root = tk.Tk()
    root.title("FAQ Chatbot | CodeAlpha")
    root.geometry("480x600")
    root.configure(bg="#f4f6fb")

    ttk.Label(root, text="💬 FAQ Chatbot", font=("Segoe UI", 16, "bold"),
              background="#f4f6fb").pack(pady=10)

    chat_frame = tk.Frame(root, bg="#f4f6fb")
    chat_frame.pack(fill="both", expand=True, padx=10)

    chat_log = tk.Text(chat_frame, state="disabled", wrap="word",
                        font=("Segoe UI", 10), bg="white", relief="solid", borderwidth=1)
    chat_log.pack(fill="both", expand=True, side="left")

    scrollbar = ttk.Scrollbar(chat_frame, command=chat_log.yview)
    scrollbar.pack(side="right", fill="y")
    chat_log.config(yscrollcommand=scrollbar.set)

    chat_log.tag_config("user", foreground="#1a5fb4", font=("Segoe UI", 10, "bold"))
    chat_log.tag_config("bot", foreground="#26a269", font=("Segoe UI", 10, "bold"))

    def add_message(sender, text, tag):
        chat_log.config(state="normal")
        chat_log.insert("end", f"{sender}: ", tag)
        chat_log.insert("end", f"{text}\n\n")
        chat_log.config(state="disabled")
        chat_log.see("end")

    def send_message(event=None):
        user_text = entry.get().strip()
        if not user_text:
            return
        add_message("You", user_text, "user")
        entry.delete(0, "end")
        response = bot.get_response(user_text)
        add_message("Bot", response, "bot")

    input_frame = tk.Frame(root, bg="#f4f6fb")
    input_frame.pack(fill="x", padx=10, pady=10)

    entry = ttk.Entry(input_frame, font=("Segoe UI", 11))
    entry.pack(side="left", fill="x", expand=True, padx=(0, 5))
    entry.bind("<Return>", send_message)
    entry.focus()

    ttk.Button(input_frame, text="Send", command=send_message).pack(side="right")

    add_message("Bot", "Hi! Ask me about returns, shipping, payments, orders, "
                        "or account help.", "bot")

    root.mainloop()


if __name__ == "__main__":
    if "--console" in sys.argv:
        run_console()
    else:
        run_gui()
