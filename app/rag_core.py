import os
import google.generativeai as genai

API_KEY = os.getenv("GEMINI_API_KEY")
if API_KEY:
    genai.configure(api_key=API_KEY)


# Modèle rapide/éco
def _model():
    try:
        return genai.GenerativeModel("gemini-2.5-flash")
    except Exception:
        return None

_model_inst = _model()

DOCS = [
    "Le RAG combine la recherche de passages pertinents et la génération de texte.",
    "Cloud Run est un service serverless de Google pour déployer des conteneurs.",
    "Qdrant est une base de vecteurs pour stocker et rechercher des embeddings."
]

def retrieve_topk(question: str, k: int = 2):
    # Tolérant: si question vide, renvoyer les 2 premiers docs
    if not question:
        return DOCS[:k]
    toks = set(question.lower().split())
    scored = []
    for d in DOCS:
        overlap = len(toks.intersection(set(d.lower().split())))
        scored.append((overlap, d))
    scored.sort(reverse=True, key=lambda x: x[0])
    out = [d for _, d in scored if _ > 0][:k]
    if len(out) < k:
        out += [x for x in DOCS if x not in out][: (k - len(out))]
    return out[:k]

def generate_with_gemini(prompt: str) -> str:
    # Si pas de clé ou modèle indisponible, renvoyer le prompt (diagnostic)
    if not API_KEY or _model_inst is None:
        return "(No LLM configured)\n\n" + prompt
    resp = _model_inst.generate_content(prompt)
    return resp.text or "(Réponse vide du modèle)"

def answer_question(question: str) -> str:
    try:
        ctx = retrieve_topk(question, k=2)
        c1 = ctx[0] if len(ctx) > 0 else "(contexte vide)"
        c2 = ctx[1] if len(ctx) > 1 else "(contexte vide)"
        prompt = f"""Tu es un assistant concis.
Contexte:
- {c1}
- {c2}

Question: {question or "(question vide)"} 
Réponds en 3 phrases max, cite le contexte si utile.
"""
        return generate_with_gemini(prompt)
    except Exception as e:
        # Message d'erreur explicite côté client
        return f"(Erreur côté serveur) {type(e).__name__}: {e}"
