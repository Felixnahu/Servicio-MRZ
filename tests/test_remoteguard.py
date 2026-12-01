import asyncio

import pytest

from servicio_mrz.remoteguard import RemoteGuard


def _call(path: str, client: str, kind: str = "http"):
    sent: list[dict] = []
    reached: list[str] = []

    async def inner(scope, receive, send):
        reached.append(scope["path"])

    async def send(message):
        sent.append(message)

    async def receive():
        return {}

    scope = {"type": kind, "path": path, "client": (client, 5000)}
    asyncio.run(RemoteGuard(inner)(scope, receive, send))
    return reached, sent


@pytest.mark.parametrize("path", ["/diagnostico/trazas", "/diagnostico/log"])
def test_remote_can_read_diagnostics(path):
    reached, sent = _call(path, "192.168.1.50")
    assert reached == [path] and not sent


@pytest.mark.parametrize(
    "path", ["/camara/frame", "/camara/stream", "/mrz/leer", "/diagnostico", "/health"]
)
def test_remote_cannot_reach_anything_else(path):
    reached, sent = _call(path, "192.168.1.50")
    assert not reached and sent[0]["status"] == 403


def test_remote_websocket_is_closed():
    reached, sent = _call("/ws", "192.168.1.50", kind="websocket")
    assert not reached and sent[0]["type"] == "websocket.close"


@pytest.mark.parametrize("client", ["127.0.0.1", "::1"])
def test_local_client_reaches_everything(client):
    reached, _ = _call("/camara/stream", client)
    assert reached == ["/camara/stream"]


def test_remote_mode_requires_a_token():
    from servicio_mrz.app import create_app
    from servicio_mrz.config import Settings

    with pytest.raises(ValueError, match="ADMIN_TOKEN"):
        create_app(Settings(diag_remote=True, admin_token="", camera_enabled=False, _env_file=None))
