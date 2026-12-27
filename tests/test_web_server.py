"""Tests of the web server itself, apart from what the labs compute."""

import http.client
import socket
import sys
import threading

import pytest

from levisim.web import server as web


@pytest.fixture
def running_server():
    """A server on a free port that notes the errors its request threads would print, and these errors."""
    server, errors = web.create_server('127.0.0.1', 0), []
    server.daemon_threads = False                       # so that server_close() waits for the request threads
    server.handle_error = lambda request, address: errors.append(sys.exc_info()[1])
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    yield server, errors
    server.shutdown()
    server.server_close()
    thread.join()


def test_request_that_the_page_cancels_is_not_an_error(monkeypatch, running_server):
    """A slider that moves on, or a closed tab, drops its request: no traceback, and the next request is answered."""
    server, errors = running_server
    client_is_gone, answered = threading.Event(), threading.Event()

    def slow_answer(*args, **kwargs):
        client_is_gone.wait(10)
        answered.set()
        return 200, 'application/octet-stream', bytes(20_000_000), 'no-store'     # more than the socket can buffer

    monkeypatch.setattr(web, 'dispatch_request', slow_answer)
    try:
        client = socket.create_connection(server.server_address)
    except PermissionError:
        pytest.skip('loopback connections are blocked by the sandbox')
    with client:
        client.sendall(b'GET / HTTP/1.1\r\nHost: localhost\r\n\r\n')
    client_is_gone.set()
    assert answered.wait(10)
    monkeypatch.undo()

    connection = http.client.HTTPConnection(*server.server_address, timeout=10)
    connection.request('GET', '/api/health')
    assert connection.getresponse().status == 200
    connection.close()
    server.shutdown()
    server.server_close()                               # joins the request threads
    assert errors == []
