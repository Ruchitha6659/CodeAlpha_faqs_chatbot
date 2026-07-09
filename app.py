from flask import Flask, request, jsonify, render_template
from chatbot import FAQChatbot

app = Flask(__name__)
bot = FAQChatbot("data/faqs.csv")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json.get("message", "")
    answer, matched_q, score = bot.get_response(user_message)
    return jsonify({"answer": answer, "matched": matched_q, "score": float(score)})


if __name__ == "__main__":
    app.run(debug=True, port=5000)