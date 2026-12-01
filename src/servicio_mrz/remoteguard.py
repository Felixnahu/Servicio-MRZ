"""Acceso remoto SOLO a los diagnosticos.

El servicio transmite imagenes de documentos (`/camara/stream`, `/camara/frame`, WebSocket),
por eso escucha solo en loopback. Con DIAG_REMOTE=true escucha en toda la red, pero este filtro
rechaza (403) cualquier peticion que no venga del propio equipo salvo las dos rutas de diagnostico,
que ademas exigen X-Admin-Token. Se decide por la direccion del cliente TCP, no por cabeceras.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

Scope = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[MutableMapping[str, Any]]]
Send = Callable[[MutableMapping[str, Any]], Awaitable[None]]

LOCAL = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})
REMOTE_ALLOWED = frozenset({"/diagnostico/trazas", "/diagnostico/log"})


class RemoteGuard:
    def __init__(self, app: Callable[[Scope, Receive, Send], Awaitable[None]]) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in ("http", "websocket"):
            client = (scope.get("client") or ("", 0))[0]
            if client not in LOCAL:
                allowed = scope["type"] == "http" and scope.get("path") in REMOTE_ALLOWED
                if not allowed:
                    await self._reject(scope, send)
                    return
        await self.app(scope, receive, send)

    @staticmethod
    async def _reject(scope: Scope, send: Send) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        body = b'{"codigo":"SOLO_LOCAL","mensaje":"Solo diagnosticos desde la red"}'
        await send(
            {
                "type": "http.response.start",
                "status": 403,
                "headers": [(b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode())],
            }
        )
        await send({"type": "http.response.body", "body": body})
