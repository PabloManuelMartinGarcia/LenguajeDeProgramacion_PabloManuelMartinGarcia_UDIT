from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import pandas as pd
from pydantic import BaseModel, Field

from produccion import RUTA_MODELO, configurar_log, ErrorValidacion, ServicioSuperventas


logger = configurar_log()
servicio = ServicioSuperventas(RUTA_MODELO, logger)
CAMPOS_JUEGO = ("Year", "Platform", "Genre", "Publisher")
ETIQUETAS_CAMPOS = {
    "Year": "Año",
    "Platform": "Plataforma",
    "Genre": "Género",
    "Publisher": "Editorial",
}
RUTA_DATOS = Path(__file__).resolve().parent / "vgsales.csv"
datos_juegos = pd.read_csv(RUTA_DATOS, usecols=["Name", *CAMPOS_JUEGO])
CATEGORIAS_DATOS = {
    campo: set(datos_juegos[campo].dropna().astype(str))
    for campo in ("Platform", "Genre", "Publisher")
}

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

    abreviado = re.fullmatch(
        r"\s*(\d{4})\s+(\S+)\s+(\S+)\s+(.+?)\s*",
        mensaje,
    )
    if abreviado:
        for campo, valor in zip(
            ("Year", "Platform", "Genre", "Publisher"),
            abreviado.groups(),
        ):
            if campo not in datos:
                datos[campo] = int(valor) if campo == "Year" else valor.strip()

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
        "Publisher": r"(?:editorial|editora|publisher|desarrolladora)\s*(?:es|=|:)?\s*([A-Za-z][A-Za-z0-9 &,._-]*)",
        "Name": r"(?:nombre|name)\s*(?:es|=|:)?\s*(.+)",
    }
    for campo, patron in patrones.items():
        coincidencia = re.search(patron, mensaje, re.IGNORECASE)
        if coincidencia and campo not in datos:
            valor: Any = coincidencia.group(1).strip().rstrip(" ,.;")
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
        valores = CATEGORIAS_DATOS[campo]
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


def filtrar_juegos(datos: dict[str, Any]) -> pd.DataFrame:
    coincidencias = datos_juegos
    for campo in CAMPOS_JUEGO:
        if campo not in datos:
            continue
        if campo == "Year":
            valores_ano = pd.to_numeric(coincidencias[campo], errors="coerce")
            coincidencias = coincidencias[valores_ano == int(datos[campo])]
        else:
            valores = coincidencias[campo].astype("string")
            coincide = valores.str.casefold().eq(str(datos[campo]).casefold()).fillna(False)
            coincidencias = coincidencias[coincide]
    return coincidencias


def sugerir_valores(
    coincidencias: pd.DataFrame,
    campos_faltantes: list[str],
) -> dict[str, list[str | int]]:
    sugerencias: dict[str, list[str | int]] = {}
    for campo in campos_faltantes:
        valores = coincidencias[campo].dropna()
        if campo == "Year":
            sugerencias[campo] = sorted(
                {int(valor) for valor in pd.to_numeric(valores, errors="coerce").dropna()}
            )
        else:
            sugerencias[campo] = sorted(
                {str(valor) for valor in valores if str(valor).strip()},
                key=str.casefold,
            )
            if campo == "Genre":
                sugerencias[campo] = [
                    valor
                    for valor in sugerencias[campo]
                    if valor in servicio.categorias_conocidas[campo]
                ]
    return sugerencias


def completar_nombre(datos: dict[str, Any], coincidencias: pd.DataFrame) -> list[str]:
    nombres = sorted(
        {
            str(nombre).strip()
            for nombre in coincidencias["Name"].dropna()
            if str(nombre).strip()
        },
        key=str.casefold,
    )
    if not datos.get("Name"):
        datos["Name"] = "; ".join(nombres) or "Juego identificado por los datos"
    return nombres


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
    datos = request.model_dump()
    completar_nombre(datos, filtrar_juegos(datos))
    resultado = servicio.predecir(datos)
    if resultado["estado"] == "error":
        raise HTTPException(status_code=422, detail=resultado["detalle"])
    return resultado


@app.post("/chat")
def chat(request: ChatRequest) -> dict[str, Any]:
    if not request.message.strip():
        raise HTTPException(
            status_code=422,
            detail="El mensaje está vacío. Indica año, plataforma, género y editora.",
        )

    datos_anteriores = {
        campo: getattr(request, campo)
        for campo in ("Year", "Platform", "Genre", "Publisher")
        if getattr(request, campo) is not None
    }
    datos = extraer_datos(request.message, request)

    ano = datos.get("Year")
    if ano is not None:
        try:
            ano = int(ano)
        except (TypeError, ValueError):
            raise HTTPException(
                status_code=422,
                detail=f"El año debe ser un número entero (recibido: {ano}).",
            ) from None
        if not 1970 <= ano <= 2035:
            raise HTTPException(
                status_code=422,
                detail=f"El año debe estar entre 1970 y 2035 (recibido: {ano}).",
            )
        datos["Year"] = ano

    for campo in ("Platform", "Genre", "Publisher"):
        if campo not in datos:
            continue
        opciones = CATEGORIAS_DATOS[campo]
        if campo == "Genre":
            opciones = opciones.intersection(servicio.categorias_conocidas[campo])
        valor = str(datos[campo]).strip()
        coincidencia = next(
            (opcion for opcion in opciones if str(opcion).casefold() == valor.casefold()),
            None,
        )
        if coincidencia is None:
            raise HTTPException(
                status_code=422,
                detail=f"{campo} no válido: {valor}. Introduce un valor válido.",
            )
        datos[campo] = coincidencia

    faltantes = [
        campo
        for campo in ("Year", "Platform", "Genre", "Publisher")
        if campo not in datos
    ]
    datos_nuevos = any(
        campo in datos
        and (campo not in datos_anteriores or datos[campo] != datos_anteriores[campo])
        for campo in ("Year", "Platform", "Genre", "Publisher")
    )
    if faltantes and not datos_nuevos:
        raise HTTPException(
            status_code=422,
            detail=(
                "No se reconocieron datos en el mensaje. Usa «2016 PS4 Shooter "
                "Activision» o «año 2016, plataforma PS4, género Shooter, "
                "editora Activision»."
            ),
        )

    coincidencias = filtrar_juegos(datos)
    if coincidencias.empty:
        return {
            "estado": "sin_coincidencias",
            "datos": datos,
            "mensaje": "No hay ningún dato con esas características.",
        }

    if faltantes:
        sugerencias = sugerir_valores(coincidencias, faltantes)
        lineas_mensaje = []
        for campo in faltantes:
            lineas_mensaje.append(f"Falta {ETIQUETAS_CAMPOS[campo].lower()}:")
            valores = sugerencias[campo]
            if valores:
                lineas_mensaje.extend(f"- {valor}" for valor in valores)
            else:
                lineas_mensaje.append("- No hay valores para esta combinación.")
            lineas_mensaje.append("")
        return {
            "estado": "necesita_datos",
            "faltantes": faltantes,
            "datos": datos,
            "sugerencias": sugerencias,
            "mensaje": "\n".join(lineas_mensaje).rstrip(),
        }

    nombre_indicado = datos.get("Name")
    nombres_juegos = completar_nombre(datos, coincidencias)

    resultado = servicio.predecir(datos)
    if resultado["estado"] == "error":
        raise HTTPException(status_code=422, detail=resultado["detalle"])

    probabilidad = resultado["probabilidad"]
    if nombre_indicado:
        mensaje_prediccion = f"{nombre_indicado} es probable que sea"
    elif len(nombres_juegos) == 1:
        mensaje_prediccion = f"{nombres_juegos[0]} es probable que sea"
    elif nombres_juegos:
        mensaje_prediccion = (
            f"Los juegos coincidentes ({'; '.join(nombres_juegos)}) "
            "probablemente sean"
        )
    else:
        mensaje_prediccion = "El juego identificado por esos datos es probable que sea"

    return {
        "estado": "ok",
        "mensaje": (
            f"{mensaje_prediccion} {resultado['prediccion'].lower()} con una probabilidad del "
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
    .bot { background: #edf4fb; white-space: pre-line; }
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
    <div class="message bot">Indica año, plataforma, género y editorial. Puedes escribir «2016 PS4 Shooter Activision» o «año 2016, plataforma PS4, género Shooter, editorial Activision».</div>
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
