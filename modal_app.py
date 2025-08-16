from modal import Image, App, asgi_app, Secret
from asgiref.wsgi import WsgiToAsgi

app = App("hd")

image = (
    Image.debian_slim()
    .pip_install(
        "flask",
        "requests",
        "PyMuPDF",
        "python-dotenv",
        "langchain-community",
        "langchain-groq",
        "faiss-cpu",
        "sentence-transformers",
        "gunicorn",
        "asgiref"
    )
    .add_local_dir(".", remote_path="/root")
)

@app.function(image=image, secrets=[Secret.from_name("hackrx-secrets")])
@asgi_app()
def flask_app():
    from app import app as flask_application
    return WsgiToAsgi(flask_application)