"""Low-copy scatter/gather helpers for the local inference socket."""

import struct
import time


# Both workers limit images to 16 million pixels. Preserve the original eight
# bytes for ordinary requests and use a reserved bit only after negotiation.
REFINE_PROTOCOL = "same_rgb_v1"
_REFINE_BIT = 1 << 31


def frame_header(width, height, *, refine=False):
    if width < 1 or height < 1 or width * height > 16_000_000:
        raise ValueError("Invalid inference image dimensions")
    return struct.pack("!II", width | (_REFINE_BIT if refine else 0), height)


def read_frame_header(connection):
    field, height = struct.unpack("!II", recv_exact(connection, 8))
    if field == height == 0:
        return None
    width = field & ~_REFINE_BIT
    if width < 1 or height < 1 or width * height > 16_000_000:
        raise ValueError("Invalid inference image dimensions")
    return width, height, bool(field & _REFINE_BIT)


class DeadlineSocket:
    """Keep partial writes and reads within one frame's remaining budget."""

    def __init__(self, connection, timeout):
        self.connection = connection
        self.deadline = time.monotonic() + timeout

    def check(self):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Stem refinement deadline expired")
        self.connection.settimeout(remaining)

    def sendmsg(self, views):
        self.check()
        return self.connection.sendmsg(views)

    def recv_into(self, view):
        self.check()
        return self.connection.recv_into(view)


def send_iov_all(connection, buffers):
    """Send buffers in order without joining large image/mask payloads.

    SOCK_STREAM sendmsg may accept only a prefix, so continue from the exact
    byte offset. Inputs must stay alive until this synchronous call returns.
    """
    views = []
    for buffer in buffers:
        view = memoryview(buffer)
        if not view.contiguous:
            view = memoryview(view.tobytes())
        if view.ndim != 1 or view.format != "B":
            view = view.cast("B")
        if view:
            views.append(view)
    if not views:
        return

    sendmsg = getattr(connection, "sendmsg", None)
    if sendmsg is None:
        connection.sendall(b"".join(bytes(view) for view in views))
        return

    while views:
        sent = sendmsg(views)
        if sent <= 0:
            raise ConnectionError("Inference socket closed during scatter/gather send")
        offset = sent
        first = 0
        while first < len(views) and offset >= len(views[first]):
            offset -= len(views[first])
            first += 1
        if first == len(views):
            views.clear()
        else:
            views = views[first:]
            if offset:
                views[0] = views[0][offset:]


def recv_exact(connection, length):
    """Receive an exact packet into one buffer, avoiding a chunks+join copy."""
    if length < 0:
        raise ValueError("receive length cannot be negative")
    buffer = bytearray(length)
    if length == 0:
        return buffer
    recv_into = getattr(connection, "recv_into", None)
    if recv_into is not None:
        view = memoryview(buffer)
        offset = 0
        while offset < length:
            received = recv_into(view[offset:])
            if not received:
                raise ConnectionError("Inference socket disconnected mid-packet")
            offset += received
        return buffer

    chunks = []
    remaining = length
    while remaining:
        chunk = connection.recv(remaining)
        if not chunk:
            raise ConnectionError("Inference socket disconnected mid-packet")
        chunks.append(chunk)
        remaining -= len(chunk)
    buffer[:] = b"".join(chunks)
    return buffer
