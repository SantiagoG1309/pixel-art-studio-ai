"""Cliente HTTP minimo para Ollama (solo stdlib).

Se usa ``urllib`` en lugar de dependencias externas para mantener el
empaquetado ligero y sin binarios. Todo el trafico es local.
"""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Iterator

DEFAULT_HOST = "http://127.0.0.1:11434"


class OllamaError(RuntimeError):
    """Error generico de Ollama."""


class OllamaUnavailable(OllamaError):
    """No se puede contactar con el servicio (no arrancado / puerto cerrado)."""


class OllamaRequestError(OllamaError):
    """El servicio responde pero rechaza la peticion (modelo ausente, etc.)."""


@dataclass
class ModelInfo:
    """Modelo instalado en Ollama y sus capacidades detectadas."""

    name: str
    size: int = 0
    digest: str = ""
    modified_at: str = ""
    family: str = ""
    families: list[str] = field(default_factory=list)
    parameter_size: str = ""
    quantization: str = ""
    capabilities: list[str] = field(default_factory=list)
    context_length: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def size_gb(self) -> float:
        return round(self.size / (1024**3), 2)

    @property
    def supports_vision(self) -> bool:
        caps = {c.lower() for c in self.capabilities}
        fams = {f.lower() for f in self.families}
        if "vision" in caps or "image" in caps:
            return True
        vision_markers = (
            "clip",
            "mllama",
            "llava",
            "vision",
            "qwen2vl",
            "qwen2.5vl",
            "qwen3vl",
        )
        return any(any(m in f for m in vision_markers) for f in fams)

    @property
    def supports_tools(self) -> bool:
        return "tools" in {c.lower() for c in self.capabilities}

    @property
    def supports_json(self) -> bool:
        # Prácticamente todos los modelos recientes de Ollama aceptan format=json.
        return True

    def label(self) -> str:
        tags = []
        if self.parameter_size:
            tags.append(self.parameter_size)
        if self.supports_vision:
            tags.append("vision")
        if self.supports_tools:
            tags.append("tools")
        extra = f" ({', '.join(tags)})" if tags else ""
        return f"{self.name}{extra}"


class OllamaClient:
    """Cliente sincrono. Es seguro usarlo desde un hilo de trabajo."""

    def __init__(self, host: str = DEFAULT_HOST, timeout: int = 240) -> None:
        self.host = host.rstrip("/")
        self.timeout = int(timeout)

    # ------------------------------------------------------------------
    def _url(self, path: str) -> str:
        return f"{self.host}{path}"

    def _request(
        self,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout: int | None = None,
        method: str | None = None,
    ) -> dict[str, Any]:
        url = self._url(path)
        data = None
        headers = {"Content-Type": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers=headers,
            method=method or ("POST" if data else "GET"),
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:  # respuesta del servidor
            body = ""
            try:
                body = exc.read().decode("utf-8", "replace")
            except Exception:  # pragma: no cover - defensivo
                pass
            message = body or str(exc)
            try:
                parsed = json.loads(body)
                message = parsed.get("error", message)
            except (json.JSONDecodeError, AttributeError):
                pass
            if exc.code == 404:
                raise OllamaRequestError(
                    f"Modelo o ruta no encontrada: {message}"
                ) from exc
            raise OllamaRequestError(f"Ollama respondio {exc.code}: {message}") from exc
        except (urllib.error.URLError, ConnectionError, socket.timeout) as exc:
            reason = getattr(exc, "reason", exc)
            raise OllamaUnavailable(
                f"No se puede conectar con Ollama en {self.host}: {reason}"
            ) from exc
        if not raw:
            return {}
        try:
            return json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise OllamaError("Respuesta de Ollama no es JSON valido") from exc

    # ------------------------------------------------------------------
    def version(self) -> str:
        return str(self._request("/api/version", timeout=8).get("version", "?"))

    def is_available(self) -> bool:
        try:
            self.version()
            return True
        except OllamaError:
            return False

    def list_models(self) -> list[ModelInfo]:
        data = self._request("/api/tags", timeout=15)
        models = []
        for entry in data.get("models", []):
            details = entry.get("details", {}) or {}
            models.append(
                ModelInfo(
                    name=entry.get("name", ""),
                    size=int(entry.get("size", 0) or 0),
                    digest=entry.get("digest", ""),
                    modified_at=entry.get("modified_at", ""),
                    family=details.get("family", ""),
                    families=list(details.get("families", []) or []),
                    parameter_size=details.get("parameter_size", ""),
                    quantization=details.get("quantization_level", ""),
                    details=details,
                )
            )
        models.sort(key=lambda m: m.name)
        return models

    def show(self, model: str) -> dict[str, Any]:
        return self._request("/api/show", {"model": model}, timeout=30)

    def enrich(self, info: ModelInfo) -> ModelInfo:
        """Completa capacidades consultando /api/show (una vez por modelo)."""
        try:
            data = self.show(info.name)
        except OllamaError:
            return info
        info.capabilities = list(data.get("capabilities", []) or [])
        info.details = data.get("details", info.details) or info.details
        if info.details:
            info.family = info.family or info.details.get("family", "")
            info.families = info.families or list(
                info.details.get("families", []) or []
            )
            info.parameter_size = info.parameter_size or info.details.get(
                "parameter_size", ""
            )
            info.quantization = info.quantization or info.details.get(
                "quantization_level", ""
            )
        model_info = data.get("model_info", {}) or {}
        for key, value in model_info.items():
            if key.endswith(".context_length") and isinstance(value, int):
                info.context_length = max(info.context_length, value)
        return info

    def running(self) -> list[dict[str, Any]]:
        data = self._request("/api/ps", timeout=10)
        return list(data.get("models", []) or [])

    def unload(self, model: str) -> None:
        try:
            self._request(
                "/api/generate",
                {"model": model, "keep_alive": 0, "prompt": ""},
                timeout=30,
            )
        except OllamaError:
            pass

    def unload_all(self, keep: str | None = None) -> list[str]:
        removed = []
        try:
            for entry in self.running():
                name = entry.get("name") or entry.get("model")
                if name and name != keep:
                    self.unload(name)
                    removed.append(name)
        except OllamaError:
            pass
        return removed

    # ------------------------------------------------------------------
    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        json_format: bool = False,
        temperature: float = 0.4,
        num_ctx: int = 4096,
        num_predict: int = 1200,
        keep_alive: str | int = "10m",
        timeout: int | None = None,
        images: list[str] | None = None,
        think: bool | None = None,
    ) -> dict[str, Any]:
        """Una llamada de chat sin streaming. ``images`` = base64 PNG."""
        msgs = [dict(m) for m in messages]
        if images:
            if not msgs:
                msgs.append({"role": "user", "content": ""})
            msgs[-1] = dict(msgs[-1])
            msgs[-1]["images"] = list(images)
        payload: dict[str, Any] = {
            "model": model,
            "messages": msgs,
            "stream": False,
            "keep_alive": keep_alive,
            "options": {
                "temperature": temperature,
                "num_ctx": num_ctx,
                "num_predict": num_predict,
                "top_p": 0.9,
            },
        }
        if json_format:
            payload["format"] = "json"
        if think is not None:
            payload["think"] = bool(think)
        return self._request("/api/chat", payload, timeout=timeout)

    def chat_text(self, model: str, messages, **kwargs) -> str:
        data = self.chat(model, messages, **kwargs)
        message = data.get("message", {})
        return str(message.get("content", ""))

    def chat_stream(
        self, model: str, messages: list[dict[str, Any]], **kwargs
    ) -> Iterator[str]:
        """Genera fragmentos de texto (para la UI)."""
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {"temperature": kwargs.pop("temperature", 0.4)},
        }
        if kwargs.get("json_format"):
            payload["format"] = "json"
        kwargs.pop("json_format", None)
        payload.update(
            {k: v for k, v in kwargs.items() if k in ("keep_alive", "options")}
        )
        req = urllib.request.Request(
            self._url("/api/chat"),
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for line in resp:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line.decode("utf-8"))
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("error"):
                        raise OllamaRequestError(chunk["error"])
                    piece = chunk.get("message", {}).get("content", "")
                    if piece:
                        yield piece
                    if chunk.get("done"):
                        break
        except (urllib.error.URLError, ConnectionError) as exc:
            raise OllamaUnavailable(str(exc)) from exc

    # ------------------------------------------------------------------
    def pull(self, model: str, on_progress=None) -> None:
        """Descarga un modelo emitiendo progreso ``(status, pct)``."""
        req = urllib.request.Request(
            self._url("/api/pull"),
            data=json.dumps({"model": model, "stream": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            for line in resp:
                line = line.strip()
                if not line:
                    continue
                try:
                    chunk = json.loads(line.decode("utf-8"))
                except json.JSONDecodeError:
                    continue
                if chunk.get("error"):
                    raise OllamaRequestError(chunk["error"])
                if on_progress:
                    total = chunk.get("total") or 0
                    completed = chunk.get("completed") or 0
                    pct = int(completed * 100 / total) if total else 0
                    on_progress(str(chunk.get("status", "")), pct)
                if chunk.get("status") == "success":
                    break
