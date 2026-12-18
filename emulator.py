"""Host-side emulator control over gRPC: fast framebuffer reads and touch injection.

SECURITY_NOTE: the emulator gRPC endpoint is bound to localhost only and the
channel never leaves this machine; no credentials are used or stored.
"""
import sys
import time
from pathlib import Path

import grpc
import numpy as np

sys.path.insert(0, str(Path(__file__).with_name("emu_proto")))
import emulator_controller_pb2 as pb  # noqa: E402
import emulator_controller_pb2_grpc as pbg  # noqa: E402

GAS = (1135, 590)
BRAKE = (143, 590)


class Emulator:
    def __init__(self, address="127.0.0.1:8554", width=360, height=640):
        self.channel = grpc.insecure_channel(address, options=[("grpc.max_receive_message_length", 32 << 20)])
        self.stub = pbg.EmulatorControllerStub(self.channel)
        self.width, self.height = width, height
        self.pressed = {}

    def frame(self):
        """Landscape RGB frame scaled host-side to (height, width, 3)."""
        fmt = pb.ImageFormat(format=pb.ImageFormat.RGB888, width=self.width, height=self.height)
        image = self.stub.getScreenshot(fmt, timeout=10)
        w, h = image.format.width, image.format.height
        pixels = np.frombuffer(image.image, dtype=np.uint8).reshape(h, w, 3)
        if h > w:  # portrait framebuffer while the game draws landscape
            pixels = np.rot90(pixels, 1 if image.format.rotation.rotation != 3 else -1)
        return np.ascontiguousarray(pixels)

    def _touch(self, points):
        """points: {identifier: (x, y, pressure)} in the 1280x720 landscape space."""
        touches = []
        for ident, (x, y, pressure) in points.items():
            # Device is natively portrait 720x1280; landscape (x, y) maps to (720 - y, x).
            touches.append(pb.Touch(x=int(720 - y), y=int(x), identifier=ident, pressure=pressure))
        self.stub.sendTouch(pb.TouchEvent(touches=touches), timeout=5)

    def hold(self, pedal):
        """pedal: 'gas', 'brake' or None. Keeps at most one pedal pressed."""
        wanted = {"gas": GAS, "brake": BRAKE}.get(pedal)
        updates = {}
        for ident, point in list(self.pressed.items()):
            if point != wanted:
                updates[ident] = (*point, 0)
                del self.pressed[ident]
        if wanted is not None and wanted not in self.pressed.values():
            ident = 1 if pedal == "gas" else 2
            self.pressed[ident] = wanted
            updates[ident] = (*wanted, 1024)
        if updates:
            self._touch(updates)

    def tap(self, x, y, hold=0.08):
        self._touch({5: (x, y, 1024)})
        time.sleep(hold)
        self._touch({5: (x, y, 0)})

    def release(self):
        self.hold(None)

    def refresh(self):
        """Lifts and re-presses the held pedal: a press the game dropped (e.g. one sent during
        the restart transition) would otherwise stay lost for the whole run."""
        if self.pressed:
            self._touch({i: (*p, 0) for i, p in self.pressed.items()})
            self._touch({i: (*p, 1024) for i, p in self.pressed.items()})


if __name__ == "__main__":
    emu = Emulator()
    t = time.time()
    for _ in range(10):
        img = emu.frame()
    print(img.shape, f"{(time.time() - t) / 10 * 1000:.0f} ms/frame")
    if len(sys.argv) > 1:
        from PIL import Image
        Image.fromarray(img).save(sys.argv[1])
