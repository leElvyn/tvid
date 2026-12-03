import cv2
import numpy as np
import numpy.typing as npt
import time
from typing import Tuple
import os
from numba import njit, uint8
import numba
import time

FRAMERATE = 24 
FIELD_PERIOD = 1.0 / (2 * FRAMERATE)
PIC_FLAG_TOP_FIELD_FIRST = 8
PIC_FLAG_PROGRESSIVE_FRAME = 16
PIC_FLAG_COMPOSITE_DISPLAY = 32
PIC_FLAG_SKIP = 64
PIC_FLAG_TAGS = 128
PIC_FLAG_REPEAT_FIRST_FIELD = 256

@njit(inline="always")
def clamp(x: int, l: int, u: int):
    return l if x < l else u if x > u else x

@njit(parallel=True, fastmath=False)
def convert_frame_to_rgb_bob_dein(image: npt.NDArray[np.uint8], out_buffer_top: npt.NDArray[np.uint8], out_buffer_bot: npt.NDArray[np.uint8], dims: Tuple[int, int]):
    l = dims[0] * dims[1]
    v_to_u_offset = (dims[0] // 2)

    for row in numba.prange(dims[1]):
        u_id_y = row // 2
        out_buffer = out_buffer_top if row % 2 == 0 else out_buffer_bot
        for col in numba.prange(dims[0]):
            u_id_x = col // 2
            component_row_id = l + ((u_id_y) * dims[0]) + u_id_x
            u_id = component_row_id + v_to_u_offset
            v_id = component_row_id

            idk = row - (row % 2)
            i = (idk * dims[0]) + col
            y = image[i]    - 16
            u = image[u_id] - 128
            v = image[v_id] - 128

            out_buffer[i * 3] = clamp(round(y + 1.139 * u), 0, 255)
            out_buffer[i * 3 + 1] = clamp(round(y - 0.39465 * u -  0.58060 * v), 0, 255)
            out_buffer[i * 3 + 2] = clamp(round(y + 2.03211 * v), 0, 255)

            i = ((idk + 1) * dims[0]) + col
            out_buffer[i * 3] = clamp(round(y + 1.139 * u), 0, 255)
            out_buffer[i * 3 + 1] = clamp(round(y - 0.39465 * u -  0.58060 * v), 0, 255)
            out_buffer[i * 3 + 2] = clamp(round(y + 2.03211 * v), 0, 255)

def read_pgm(path: str):
    in_f = open(path, "rb")

    in_f.readline()
    dims = tuple(map(int, in_f.readline().replace(b"\n", b"").split(b" ")))

    dims = (dims[0], dims[1] * 2 // 3) # Assume aspect ratio

    _ = int(in_f.readline()) # depth
    flags = int(in_f.readline())
    image = np.frombuffer(in_f.read(), dtype=np.uint8)
    in_f.close()
    return dims, image, flags


def display_image(dims: Tuple[int, int], out_buffer: npt.NDArray[np.uint8]):
    img = out_buffer.reshape(dims[1], dims[0], 3)
    cv2.imshow("fb", img[:, :, ::-1])

def wait_until(t):
    while (d := t - time.perf_counter()) > 0.002:
        time.sleep(d - 0.001)          # coarse sleep
    while time.perf_counter() < t:
        pass                           # short spin for sub-ms precision

def show(dims, buf):
    display_image(dims, buf)
    cv2.waitKey(1)                     # pumps the GUI; imshow draws here

def play_image_stack(path: str):
    files = [os.path.join(path, f) for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))]
    dims, _, _ = read_pgm(files[0])
    out_buffer_top = np.ndarray(dims[0] * dims[1] * 3, dtype=np.uint8)
    out_buffer_bot = np.ndarray(dims[0] * dims[1] * 3, dtype=np.uint8)

    t_next = time.perf_counter()
    for file in files:
        dims, image, flags = read_pgm(file)
        convert_frame_to_rgb_bob_dein(image, out_buffer_top, out_buffer_bot, dims)

        if flags & PIC_FLAG_TOP_FIELD_FIRST:
            first, second = out_buffer_top, out_buffer_bot
        else:
            first, second = out_buffer_bot, out_buffer_top

        fields = [first, second]
        if flags & PIC_FLAG_REPEAT_FIRST_FIELD:
            fields.append(first)

        for buf in fields:
            wait_until(t_next)
            show(dims, buf)
            t_next += FIELD_PERIOD

        if time.perf_counter() - t_next > FIELD_PERIOD:
            t_next = time.perf_counter()

def convert_to_ppm(out_path: str, dims: Tuple[int, int], out_buffer: bytearray):
    out_f = open(out_path, "wb")

    out_f.write(b"P6\n")
    out_f.write(" ".join(map(str, dims)).encode() + b"\n")
    out_f.write(str(255).encode() + b"\n") # HARDCODED

    out_f.write(out_buffer)

    out_f.close()


if __name__ == "__main__":
    # dims, image = read_pgm("files/63.pgm")
    play_image_stack("files")

