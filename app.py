"""
FAQ Chatbot — Flask Web Application

Serves a beautiful chat UI and exposes REST API endpoints for the
NLP-powered FAQ matching engine.
"""

from flask import Flask, render_template, request, jsonify
from chatbot import FAQChatbot

app = Flask(__name__)
bot = FAQChatbot()


@app.route("/")
def index():
    """Serve the main chat interface."""
    categories = bot.get_categories()
    return render_template("index.html", categories=categories)


@app.route("/api/chat", methods=["POST"])
def chat():
    """Handle a user message and return the chatbot response."""
    data = request.get_json(silent=True) or {}
    user_message = data.get("message", "").strip()
    response = bot.get_response(user_message)
    return jsonify(response)


@app.route("/api/categories", methods=["GET"])
def categories():
    """Return all FAQ categories."""
    return jsonify({"categories": bot.get_categories()})


@app.route("/api/faqs/<category>", methods=["GET"])
def faqs_by_category(category):
    """Return all FAQs for a given category."""
    faqs = bot.get_faqs_by_category(category)
    return jsonify({"category": category, "faqs": faqs})


if __name__ == "__main__":
    print("\n*  FAQ Chatbot is running at  http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)
