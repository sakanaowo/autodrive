"""Server tests talk to the app as the browser does: Host 127.0.0.1 (the app refuses other Host headers)."""

from fastapi.testclient import TestClient

_init = TestClient.__init__


def _init_local(self, *args, **kwargs):
    kwargs.setdefault("base_url", "http://127.0.0.1")
    _init(self, *args, **kwargs)


TestClient.__init__ = _init_local
