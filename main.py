import json
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from openai import OpenAI

# -----------------------------
# 🚀 Configuração inicial
# -----------------------------
load_dotenv()
app = FastAPI(title="API Equipe Atlas.AI", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# -----------------------------
# 📄 Leitura do arquivo equipe.json
# -----------------------------
try:
    with open("equipe.json", "r", encoding="utf-8") as f:
        equipe_data = json.load(f)["equipe"]
except Exception as e:
    raise RuntimeError(f"Erro ao carregar equipe.json: {e}")

# -----------------------------
# 📥 Modelo de entrada
# -----------------------------
class PerguntaRequest(BaseModel):
    pergunta: str

# -----------------------------
# 🧠 Função de raciocínio com OpenAI
# -----------------------------
def gerar_resposta(pergunta: str):
    contexto = (
        "Você é um assistente que conhece todos os membros da equipe Atlas.AI.\n"
        "Abaixo estão os dados da equipe em formato JSON:\n\n"
        f"{json.dumps(equipe_data, ensure_ascii=False, indent=2)}\n\n"
        "Com base nisso, responda à pergunta do usuário. "
        "Se for sobre quem tem experiência em algo ou quem é mais indicado para uma vaga, "
        "diga o(s) nome(s) e justifique de forma breve e clara, explicando o porquê da escolha. "
        "Sempre use informações reais do JSON. "
        "Responda em português e de forma natural.\n\n"
        f"Pergunta: {pergunta}"
    )

    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Você é um assistente inteligente especializado em perfis de equipe."},
            {"role": "user", "content": contexto},
        ],
        temperature=0.7,
    )

    return completion.choices[0].message.content.strip()

# -----------------------------
# 🧩 Endpoint principal
# -----------------------------
@app.post("/perguntar")
async def perguntar(req: PerguntaRequest):
    try:
        resposta = gerar_resposta(req.pergunta)
        return {"pergunta": req.pergunta, "resposta": resposta}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

