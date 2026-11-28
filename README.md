# AI Gateway

Capa entre tu aplicación y cualquier LLM, centrada en **seguridad** y **costo**.

Pipeline por petición:

1. **Autenticación** por API key (comparación en tiempo constante) + **rate limit** por cliente.
2. **Guard anti prompt-injection**: normaliza (acentos, full-width, caracteres invisibles) y aplica una cadena de reglas ES/EN — anular instrucciones, exfiltrar el prompt, cambio de rol, delimitadores falsos, payloads codificados. Lo bloqueado **nunca llega al modelo** (0 tokens).
3. **Aislamiento**: el texto del usuario viaja envuelto en `<user_input>` y el system prompt lo declara dato no confiable.
4. **Presupuesto**: límite de tokens de entrada estimado localmente antes de pagar; `max_tokens` fijo de salida.
5. **Recorte de contexto**: solo los turnos recientes que caben en el presupuesto.
6. **Caché de respuestas** (TTL + LRU): preguntas repetidas cuestan 0 tokens.
7. **Proveedor intercambiable** (`LLMProvider`):
   - `OllamaProvider` — modelo local, sin costo por token, los datos no salen del servidor.
   - `ClaudeProvider` — SDK oficial de Anthropic, system prompt con *prompt caching*, `effort` bajo para Q&A rutinario y *fallback* del lado del servidor ante rechazos.

```bash
pip install -e ".[dev]" && pytest -q
cp .env.example .env    # LLM_PROVIDER=ollama | claude
uvicorn app.main:create_app --factory --reload

curl -X POST localhost:8000/v1/chat -H 'x-api-key: change-me-1' -H 'content-type: application/json' \
     -d '{"prompt":"¿Cuánto tarda el envío?"}'
```

El modelo de Claude se configura con `CLAUDE_MODEL` (por defecto `claude-opus-5-5`); para tráfico de alto volumen y bajo costo puedes usar `claude-haiku-5-5`.

La demo "AI Guard" del portafolio usa las mismas reglas portadas a TypeScript (`web/src/core/ai-guard`).
