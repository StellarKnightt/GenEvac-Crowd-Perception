"""WebSocket connection manager for live analysis progress updates."""
from __future__ import annotations

from typing import Any
from fastapi import WebSocket


class ConnectionManager:
    def __init__(self) -> None:
        self._connections: dict[str, list[WebSocket]] = {}

    async def connect(self, analysis_id: str, websocket: WebSocket) -> None:
        await websocket.accept()
        self._connections.setdefault(analysis_id, []).append(websocket)

    def disconnect(self, analysis_id: str, websocket: WebSocket) -> None:
        conns = self._connections.get(analysis_id, [])
        if websocket in conns:
            conns.remove(websocket)
        if not conns and analysis_id in self._connections:
            del self._connections[analysis_id]

    async def broadcast(self, analysis_id: str, message: dict[str, Any]) -> None:
        conns = list(self._connections.get(analysis_id, []))
        for ws in conns:
            try:
                await ws.send_json(message)
            except Exception:
                self.disconnect(analysis_id, ws)


ws_manager = ConnectionManager()

