# API de predicción de videojuegos superventas

Este proyecto expone el modelo `modelo_superventas.pkl` mediante una API REST y una interfaz de chat.

## Ejecutar con Docker

Desde la raíz del repositorio:

```powershell
docker compose up --build
```

También puedes entrar en `Practica` y ejecutar allí el mismo comando:

```powershell
cd .\Practica
docker compose up --build
```

Abre:

- Chat: `http://localhost:8000`
- Documentación Swagger: `http://localhost:8000/docs`
- Estado: `http://localhost:8000/health`
- Opciones válidas: `http://localhost:8000/options`

## Endpoint de predicción

```powershell
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"Name\":\"Shooter de Activision\",\"Year\":2016,\"Platform\":\"PS4\",\"Genre\":\"Shooter\",\"Publisher\":\"Activision\"}"
```

## Chat

Puedes enviar toda la información en un mensaje:

```json
{"message":"año 2016, plataforma PS4, género Shooter, editora Activision"}
```

También puedes responder paso a paso a los datos que solicite el chat.

También se acepta el formato abreviado, en este orden: año, plataforma, género y editora:

```json
{"message":"2016 PS4 Shooter Activision"}
```

También puedes hacerlo con JSON:

```json
{"message":"{\"Year\":2016,\"Platform\":\"PS4\",\"Genre\":\"Shooter\",\"Publisher\":\"Activision\"}"}
```
