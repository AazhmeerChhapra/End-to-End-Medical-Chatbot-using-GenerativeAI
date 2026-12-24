"""Flask web app: serves the chat page and answers questions with the RAG chain."""
from flask import Flask, render_template, request

from src.chain import MedicalQA

app = Flask(__name__, template_folder="template")
qa = MedicalQA()


@app.route("/")
def index():
    return render_template("chat.html")


@app.route("/get", methods=["GET", "POST"])
def chat():
    msg = request.form.get("msg") or request.args.get("msg", "")
    if not msg.strip():
        return "Please type a question."
    result = qa.ask(msg)
    print("Question:", msg)
    print("Response:", result["answer"])
    return result["answer"]


if __name__ == "__main__":
    # debug=False: the debug reloader would load the models twice
    app.run(host="127.0.0.1", port=8080, debug=False)
