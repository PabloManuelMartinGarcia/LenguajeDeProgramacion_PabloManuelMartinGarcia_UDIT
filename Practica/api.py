from __future__ import annotations

import json
import logging
import re
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from produccion import RUTA_MODELO, configurar_log, ErrorValidacion, ServicioSuperventas


logger = configurar_log()
servicio = ServicioSuperventas(RUTA_MODELO, logger)

app = FastAPI(
    title="API de predicción de superventas",
    description="Predice si un videojuego puede superar 1 millón de copias vendidas.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PrediccionRequest(BaseModel):
    Name: str | None = None
    Year: int = Field(ge=1970, le=2035)
    Platform: str
    Genre: str
    Publisher: str


class ChatRequest(BaseModel):
    message: str
    Name: str | None = None
    Year: int | None = None
    Platform: str | None = None
    Genre: str | None = None
    Publisher: str | None = None


def extraer_datos(mensaje: str, request: ChatRequest) -> dict[str, Any]:
    datos: dict[str, Any] = {
        "Name": request.Name,
        "Year": request.Year,
        "Platform": request.Platform,
        "Genre": request.Genre,
        "Publisher": request.Publisher,
    }
    datos = {clave: valor for clave, valor in datos.items() if valor is not None}

    try:
        json_data = json.loads(mensaje)
        if isinstance(json_data, dict):
            datos.update(json_data)
    except json.JSONDecodeError:
        pass

    patrones = {
        "Year": r"(?:año|ano|year)\s*(?:es|=|:)?\s*(\d{4})",
        "Platform": r"(?:plataforma|platform)\s*(?:es|=|:)?\s*([A-Za-z0-9]+)",
        "Genre": r"(?:género|genero|genre)\s*(?:es|=|:)?\s*([A-Za-z][A-Za-z0-9_-]*)",
        "Publisher": r"(?:editora|publisher|desarrolladora)\s*(?:es|=|:)?\s*([A-Za-z][A-Za-z0-9 &._-]*)",
        "Name": r"(?:nombre|name)\s*(?:es|=|:)?\s*(.+)",
    }
    for campo, patron in patrones.items():
        coincidencia = re.search(patron, mensaje, re.IGNORECASE)
        if coincidencia and campo not in datos:
            valor: Any = coincidencia.group(1).strip()
            if campo == "Year":
                valor = int(valor)
            datos[campo] = valor

    if "Year" not in datos:
        coincidencia = re.search(r"(?<!\d)(?:19|20)\d{2}(?!\d)", mensaje)
        if coincidencia:
            datos["Year"] = int(coincidencia.group())

    for campo in ("Platform", "Genre", "Publisher"):
        if campo in datos:
            continue
        valores = servicio.categorias_conocidas.get(campo, set())
        coincidencias = [
            valor
            for valor in valores
            if re.search(
                rf"(?<!\w){re.escape(str(valor))}(?!\w)",
                mensaje,
                re.IGNORECASE,
            )
        ]
        if coincidencias:
            longitud_maxima = max(len(str(valor)) for valor in coincidencias)
            mejores = [
                valor for valor in coincidencias
                if len(str(valor)) == longitud_maxima
            ]
            if len(mejores) == 1:
                datos[campo] = mejores[0]

    return datos


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def chat_page() -> str:
    return CHAT_HTML


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": "modelo_superventas.pkl"}


@app.get("/options")
def options() -> dict[str, list[str]]:
    return {
        campo: sorted(valores)
        for campo, valores in servicio.categorias_conocidas.items()
    }


@app.post("/predict")
def predict(request: PrediccionRequest) -> dict[str, Any]:
    resultado = servicio.predecir(request.model_dump())
    if resultado["estado"] == "error":
        raise HTTPException(status_code=422, detail=resultado["detalle"])
    return resultado


@app.post("/chat")
def chat(request: ChatRequest) -> dict[str, Any]:
    datos = extraer_datos(request.message, request)
    faltantes = [
        campo
        for campo in ("Year", "Platform", "Genre", "Publisher")
        if campo not in datos
    ]
    if faltantes:
        return {
            "estado": "necesita_datos",
            "faltantes": faltantes,
            "datos": datos,
            "mensaje": "Necesito estos datos: " + ", ".join(faltantes),
            "opciones": {
                campo: sorted(servicio.categorias_conocidas[campo])
                for campo in faltantes
                if campo in servicio.categorias_conocidas
            },
        }

    resultado = servicio.predecir(datos)
    if resultado["estado"] == "error":
        raise HTTPException(status_code=422, detail=resultado["detalle"])

    probabilidad = resultado["probabilidad"]
    return {
        "estado": "ok",
        "mensaje": (
            f"{resultado['Name'] or 'El juego'} es probable que sea "
            f"{resultado['prediccion'].lower()} con una probabilidad del "
            f"{probabilidad:.1%}."
        ),
        "resultado": resultado,
    }


CHAT_HTML = r"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Chat - Superventas</title>
  <style>
    :root { font-family: Segoe UI, Arial, sans-serif; color: #172033; background: #eef3f8; }
    body { margin: 0; }
    main { max-width: 760px; margin: 0 auto; padding: 24px 16px; }
    h1 { color: #12345a; }
    #chat { height: 60vh; min-height: 380px; overflow-y: auto; background: white;
      border: 1px solid #dbe4ef; border-radius: 14px; padding: 16px; }
    .message { max-width: 82%; margin: 8px 0; padding: 10px 12px; border-radius: 12px; line-height: 1.45; }
    .bot { background: #edf4fb; }
    .user { background: #12345a; color: white; margin-left: auto; }
    form { display: grid; grid-template-columns: 1fr auto; gap: 8px; margin-top: 12px; }
    input { border: 1px solid #bdc9d8; border-radius: 8px; padding: 12px; font-size: 1rem; }
    button { border: 0; border-radius: 8px; padding: 12px 18px; background: #eb6834;
      color: white; font-weight: 700; cursor: pointer; }
  </style>
</head>
<body>
<main>
  <h1>Predicción por chat</h1>
  <div id="chat">
    <div class="message bot">Indica el año, plataforma, género y editora. Ejemplo: año 2016, plataforma PS4, género Shooter, editora Activision.</div>
  </div>
  <form id="form">
    <input id="message" aria-label="Mensaje" placeholder="Escribe los datos del juego" autocomplete="off">
    <button type="submit">Enviar</button>
  </form>
</main>
<script>
  const chat = document.getElementById("chat");
  const form = document.getElementById("form");
  const input = document.getElementById("message");
  let datos = {};
  function add(text, type) {
    const div = document.createElement("div");
    div.className = "message " + type;
    div.textContent = text;
    chat.appendChild(div);
    chat.scrollTop = chat.scrollHeight;
  }
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!input.value.trim()) return;
    add(input.value, "user");
    const body = { message: input.value, ...datos };
    input.value = "";
    try {
      const response = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body)
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Error en la predicción");
      if (data.estado === "necesita_datos") {
        datos = data.datos;
        add(data.mensaje, "bot");
        if (Object.keys(data.opciones).length) {
          add("Opciones: " + JSON.stringify(data.opciones), "bot");
        }
      } else {
        add(data.mensaje, "bot");
        datos = {};
      }
    } catch (error) {
      add(error.message, "bot");
    }
  });
</script>
</body>
</html>"""
