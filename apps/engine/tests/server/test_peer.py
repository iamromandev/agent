import socket

import pytest

from engine.server.peer import peer_uid


def test_a_non_unix_socket_is_refused() -> None:
    class Fake:
        family = socket.AF_INET

    with pytest.raises(OSError):
        peer_uid(Fake())  # ty: ignore[invalid-argument-type]
