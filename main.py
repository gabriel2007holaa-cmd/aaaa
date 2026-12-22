from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Literal
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(
    title="MENTEALERTA AI API",
    description="API educativa de orientación sobre hábitos estudiantiles. No realiza diagnósticos.",
    version="2.0.0",
)

# Desarrollo local: restringir los orígenes al frontend local.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500", "http://localhost:5500"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

class CheckIn(BaseModel):
    workload: Literal["light", "medium", "high"]
    rest: Literal["good", "regular", "low"]
    support: Literal["yes", "sometimes", "unsure"]

@app.get("/api/health")
def health():
    return {"status": "ok", "service": "mentealerta-ai", "version": "2.0.0"}

@app.post("/api/checkin")
def checkin(data: CheckIn):
    """Devuelve orientación general basada en hábitos; no es un diagnóstico ni un modelo ML."""
    flags = []
    if data.workload == "high":
        flags.append("carga_academica_elevada")
    if data.rest == "low":
        flags.append("descanso_insuficiente")
    elif data.rest == "regular":
        flags.append("descanso_irregular")
    if data.support == "unsure":
        flags.append("red_de_apoyo_por_identificar")
    elif data.support == "sometimes":
        flags.append("red_de_apoyo_variable")

    if len(flags) >= 2:
        level = "varios_aspectos_para_cuidar"
        recommendation = (
            "Elige un paso pequeño: prioriza una tarea, reserva un momento para descansar "
            "o conversa con una persona adulta o de confianza. Si la preocupación continúa, "
            "busca orientación en tu centro educativo o con un profesional."
        )
    elif len(flags) == 1:
        level = "un_aspecto_para_cuidar"
        recommendation = (
            "Prueba un ajuste concreto durante los próximos días y observa si te ayuda. "
            "Puedes dividir tareas, cuidar tu rutina de descanso o pedir apoyo."
        )
    else:
        level = "recursos_identificados"
        recommendation = (
            "Mantén los hábitos que te funcionan y recuerda que pedir apoyo también es válido."
        )

    return {
        "orientation": level,
        "observations": flags,
        "recommendation": recommendation,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "notice": "Orientación educativa general. No es diagnóstico, evaluación psicológica ni predicción clínica.",
    }


# =====================================================================
# MoodAI: reconocimiento de emociones en texto (TF-IDF + Regresión Logística)
# El modelo se entrenó ANTES (en Colab) y aquí solo se carga, no se entrena.
# =====================================================================
MODEL_PATH = Path(__file__).parent / "model" / "mood_model.joblib"

try:
    MOOD = joblib.load(MODEL_PATH)
    print("MoodAI: modelo cargado.")
except Exception as error:  # archivo ausente o versión de scikit-learn distinta
    MOOD = None
    print(f"MoodAI: no se pudo cargar el modelo ({error}).")

NOMBRES_ES = {
    "anger": "enojo", "disgust": "disgusto", "fear": "miedo",
    "joy": "alegría", "sadness": "tristeza", "surprise": "sorpresa",
}

# Misma limpieza que se usó al entrenar (si cambia aquí, hay que reentrenar).
def limpiar(t: str) -> str:
    t = t.lower()
    t = re.sub(r"@<username>|@\w+", " usuario ", t)
    t = re.sub(r"http\S+", " enlace ", t)
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

# Aviso de seguridad por palabras clave. NO es un detector clínico: solo una red de seguridad simple.
PATRON_ALERTA = re.compile(
    r"suicid|matarme|quitarme la vida|quitarse la vida|no quiero vivir|no quiero seguir viviendo|"
    r"hacerme da[ñn]o|autolesi|cortarme las venas|acabar con mi vida|terminar con mi vida",
    re.IGNORECASE,
)
AVISO_SEGURIDAD = (
    "Si estás pensando en hacerte daño o sientes que no puedes más, no estás solo/a. "
    "Habla ahora con una persona de confianza o busca ayuda profesional. "
    "En Perú puedes llamar a la Línea 113 del Minsa (opción 5, salud mental). "
    "Si hay peligro inmediato, llama al 105 (Policía) o acude a emergencias."
)

class MoodIn(BaseModel):
    text: str = Field(min_length=3, max_length=500)

@app.get("/api/mood/status")
def mood_status():
    return {"model_loaded": MOOD is not None}

@app.post("/api/mood")
def mood(data: MoodIn):
    """Devuelve una interpretación orientativa de las emociones del texto. No es un diagnóstico."""
    if MOOD is None:
        raise HTTPException(
            status_code=503,
            detail="El modelo de MoodAI no está disponible. Revisa que exista backend/model/mood_model.joblib.",
        )

    texto = data.text.strip()
    proba = MOOD["modelo"].predict_proba([limpiar(texto)])[0]
    emociones = MOOD["emociones"]
    umbral = MOOD["umbral"]

    orden = sorted(range(len(emociones)), key=lambda i: proba[i], reverse=True)
    detectadas = [i for i in orden if proba[i] >= umbral]
    baja_seguridad = len(detectadas) == 0
    if baja_seguridad:
        detectadas = [orden[0]]  # siempre se muestra la más probable

    nombres = [NOMBRES_ES[emociones[i]] for i in detectadas]
    lista = " y ".join(nombres) if len(nombres) <= 2 else ", ".join(nombres[:-1]) + " y " + nombres[-1]
    explicacion = (
        f"El modelo encontró en tu texto palabras o expresiones que suelen aparecer en mensajes con {lista}."
    )
    if baja_seguridad:
        explicacion += " Aun así, ninguna emoción destacó con claridad, así que toma este resultado con mucha cautela."
    if len(texto.split()) < 4:
        explicacion += " El texto es muy corto; con más contexto el resultado puede cambiar."

    return {
        "emotions": [NOMBRES_ES[emociones[i]] for i in detectadas],
        "ranking": [{"emotion": NOMBRES_ES[emociones[i]], "score": round(float(proba[i]), 3)} for i in orden],
        "low_confidence": baja_seguridad,
        "explanation": explicacion,
        "safety_notice": AVISO_SEGURIDAD if PATRON_ALERTA.search(texto) else None,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "notice": "Interpretación orientativa de un modelo de IA. Puede equivocarse y no es un diagnóstico.",
    }
