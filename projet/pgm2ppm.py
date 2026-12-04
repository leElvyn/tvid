import cv2
import numpy as np
import numpy.typing as npt
import time
from typing import Tuple
import os
from numba import njit, uint8, types
import numba
import time
from dataclasses import dataclass
import argparse
import sys
from pathlib import Path

DEFAULT_FRAMERATE = 25

FIELD_ZONE_SIZE = 8

PIC_FLAG_TOP_FIELD_FIRST = 8
PIC_FLAG_PROGRESSIVE_FRAME = 16
PIC_FLAG_COMPOSITE_DISPLAY = 32
PIC_FLAG_SKIP = 64
PIC_FLAG_TAGS = 128
PIC_FLAG_REPEAT_FIRST_FIELD = 256

ro_u8 = types.Array(types.uint8, 1, "C", readonly=True)  # np.frombuffer(bytes)
rw_u8 = types.Array(types.uint8, 1, "C")  # np.frombuffer(bytearray)
dims_t = types.UniTuple(types.int64, 2)


@dataclass
class FrameData:
    frame_period: int | None
    flags: int
    depth: int
    dims: Tuple[int, int]


@njit(inline="always")
def clamp(x: int, l: int, u: int):
    return l if x < l else u if x > u else x


@njit(
    [types.void(ro_u8, rw_u8, rw_u8, dims_t), types.void(rw_u8, rw_u8, rw_u8, dims_t)],
    parallel=True,
    fastmath=False,
    cache=True,
)
def convert_frame_to_rgb_bob_dein(
    image: npt.NDArray[np.uint8],
    out_buffer_top: npt.NDArray[np.uint8],
    out_buffer_bot: npt.NDArray[np.uint8],
    dims: Tuple[int, int],
):
    l = dims[0] * dims[1]
    v_to_u_offset = dims[0] // 2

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
            y = image[i] - 16
            u = image[u_id] - 128
            v = image[v_id] - 128

            out_buffer[i * 3] = clamp(round(y + 1.139 * u), 0, 255)
            out_buffer[i * 3 + 1] = clamp(round(y - 0.39465 * u - 0.58060 * v), 0, 255)
            out_buffer[i * 3 + 2] = clamp(round(y + 2.03211 * v), 0, 255)

            i = ((idk + 1) * dims[0]) + col
            out_buffer[i * 3] = clamp(round(y + 1.139 * u), 0, 255)
            out_buffer[i * 3 + 1] = clamp(round(y - 0.39465 * u - 0.58060 * v), 0, 255)
            out_buffer[i * 3 + 2] = clamp(round(y + 2.03211 * v), 0, 255)


@njit(
    # [types.void(ro_u8, rw_u8, rw_u8, dims_t), types.void(rw_u8, rw_u8, rw_u8, dims_t)],
    parallel=True,
    fastmath=False,
    cache=True,
)
def spatial_deinterlace(
    buffer_fn: npt.NDArray[np.uint8],
    buffer_fc: npt.NDArray[np.uint8],
    buffer_pn: npt.NDArray[np.uint8],
    buffer_pc: npt.NDArray[np.uint8], # FN = field next, FC = field current, PN = Previous field next, PC = previous field current
    fc_parity: int, # 0 = FC is a top field, 1 = FC is a bottom field
    dims: Tuple[int, int],
):
    # Here both out buffers are the bobbed decoded buffers, and prev are the already deinterlaced previous buffers
    # The idea is : step(FC) = max(|FN − PN|, |FC − PC|)
    threashold = FIELD_ZONE_SIZE * FIELD_ZONE_SIZE * 3 * 8
    n_off = (1 - fc_parity) * dims[0] # Row offset of FN/PN real lines (= FC missing lines)
    c_off = fc_parity * dims[0]       # Row offset of FC/PC real lines
    for row in numba.prange(dims[1] // (2 * FIELD_ZONE_SIZE)):
        for col in numba.prange(dims[0] // FIELD_ZONE_SIZE):
            i = (row * 2 * FIELD_ZONE_SIZE * dims[0]) + col * FIELD_ZONE_SIZE
            ZiN_accumulator = 0
            ZiC_accumulator = 0
            for x in range(FIELD_ZONE_SIZE):
                for y in range(FIELD_ZONE_SIZE):
                    idn = (i + y + n_off) * 3
                    idc = (i + y + c_off) * 3
                    for c in range(3):
                        ZiN_accumulator += abs(np.int32(buffer_fn[idn + c]) - np.int32(buffer_pn[idn + c]))
                        ZiC_accumulator += abs(np.int32(buffer_fc[idc + c]) - np.int32(buffer_pc[idc + c]))
                i += dims[0] * 2 # The buffers are full frames, bobbed or de-interlaced
            i = (row * 2 * FIELD_ZONE_SIZE * dims[0]) + col * FIELD_ZONE_SIZE
            if max(ZiN_accumulator, ZiC_accumulator) < threashold:
                for x in range(FIELD_ZONE_SIZE):
                    for y in range(FIELD_ZONE_SIZE):
                        id = (i + y + n_off) * 3
                        buffer_fc[id]     = buffer_pn[id]
                        buffer_fc[id + 1] = buffer_pn[id + 1]
                        buffer_fc[id + 2] = buffer_pn[id + 2]
                    i += dims[0] * 2 # The buffers are full frames, bobbed or de-interlaced
            # else: # Not needed as in theory it's already bobbed
            #     for x in range(FIELD_ZONE_SIZE):
            #         i += dims[0] * 2 # The buffers are full frames, bobbed or de-interlaced
            #         for y in range(FIELD_ZONE_SIZE):
            #             buffer_fc[i + y + dims[0]] = buffer_fc[i + y]
@njit(
    [types.void(ro_u8, rw_u8, dims_t), types.void(rw_u8, rw_u8, dims_t)],
    parallel=True,
    fastmath=False,
    cache=True,
)
def convert_frame_to_rgb_no_dein(
    image: npt.NDArray[np.uint8],
    out_buffer: npt.NDArray[np.uint8],
    dims: Tuple[int, int],
):
    l = dims[0] * dims[1]
    v_to_u_offset = dims[0] // 2

    for row in numba.prange(dims[1]):
        u_id_y = row // 2
        for col in numba.prange(dims[0]):
            u_id_x = col // 2
            component_row_id = l + ((u_id_y) * dims[0]) + u_id_x
            u_id = component_row_id + v_to_u_offset
            v_id = component_row_id

            i = (row * dims[0]) + col
            y = image[i] - 16
            u = image[u_id] - 128
            v = image[v_id] - 128

            out_buffer[i * 3] = clamp(round(y + 1.139 * u), 0, 255)
            out_buffer[i * 3 + 1] = clamp(round(y - 0.39465 * u - 0.58060 * v), 0, 255)
            out_buffer[i * 3 + 2] = clamp(round(y + 2.03211 * v), 0, 255)


def read_pgm(path: str) -> Tuple[npt.NDArray, FrameData]:
    in_f = open(path, "rb")

    in_f.readline()
    dims = tuple(map(int, in_f.readline().replace(b"\n", b"").split(b" ")))

    dims = (dims[0], dims[1] * 2 // 3)

    depth = int(in_f.readline())  # depth
    metadata = tuple(map(int, in_f.readline().replace(b"\n", b"").split(b" ")))
    flags, frame_period = (None, None)
    if len(metadata) == 2:
        flags, frame_period = metadata
    else:
        flags = metadata[0]
    meta = FrameData(frame_period, flags, depth, dims)
    image = np.frombuffer(in_f.read(), dtype=np.uint8)
    in_f.close()
    return image, meta


def display_image(dims: Tuple[int, int], out_buffer: npt.NDArray[np.uint8]):
    img = out_buffer.reshape(dims[1], dims[0], 3)
    cv2.imshow("fb", img[:, :, ::-1])


def wait_until(t):
    while (d := t - time.perf_counter()) > 0.002:
        time.sleep(d - 0.001)  # coarse sleep
    while time.perf_counter() < t:
        pass  # short spin for sub-ms precision


def show(dims, buf):
    display_image(dims, buf)
    cv2.waitKey(1)  # pumps the GUI; imshow draws here


def play_image_stack(path: str, fps: float, loop: bool, ppm_dir: Path | None = None):
    files = [
        os.path.join(path, f)
        for f in os.listdir(path)
        if os.path.isfile(os.path.join(path, f))
    ]
    image, meta = read_pgm(files[0])
    dims = meta.dims

    next_buffer_top = np.zeros(dims[0] * dims[1] * 3, dtype=np.uint8)
    next_buffer_bot = np.zeros(dims[0] * dims[1] * 3, dtype=np.uint8)
    curr_buffer_top = np.zeros(dims[0] * dims[1] * 3, dtype=np.uint8)
    curr_buffer_bot = np.zeros(dims[0] * dims[1] * 3, dtype=np.uint8)
    prev_buffer_top = np.zeros(dims[0] * dims[1] * 3, dtype=np.uint8)
    prev_buffer_bot = np.zeros(dims[0] * dims[1] * 3, dtype=np.uint8)

    if ppm_dir is not None:
        ppm_dir.mkdir(parents=True, exist_ok=True)
    out_idx = 0  # index of the next PPM to write

    curr_meta = None
    t_next = time.perf_counter()
    for file in files:
        image, meta = read_pgm(file)
        print(file, "PROG: ", meta.flags & PIC_FLAG_PROGRESSIVE_FRAME, " TFF: ", meta.flags & PIC_FLAG_TOP_FIELD_FIRST, " RFF: ", meta.flags & PIC_FLAG_REPEAT_FIRST_FIELD)

        np.copyto(prev_buffer_bot, curr_buffer_bot)
        np.copyto(prev_buffer_top, curr_buffer_top)
        np.copyto(curr_buffer_bot, next_buffer_bot)
        np.copyto(curr_buffer_top, next_buffer_top)
        if meta.flags & PIC_FLAG_PROGRESSIVE_FRAME:
            convert_frame_to_rgb_no_dein(image, next_buffer_bot, dims)
            np.copyto(next_buffer_top, next_buffer_bot)
        else:
            convert_frame_to_rgb_bob_dein(image, next_buffer_top, next_buffer_bot, dims)

        if curr_meta is not None:
            period = (
                0.5 / fps
                if fps != None
                else (
                    0.5 / (27_000_000 / curr_meta.frame_period)
                    if curr_meta.frame_period != None
                    else 0.5 / DEFAULT_FRAMERATE
                )
            )
            # period = 0.5 / (27_000_000 / meta.frame_period) if meta.frame_period != None else 1.0 / (2 * (fps if fps != None else DEFAULT_FRAMERATE))

            if curr_meta.flags & PIC_FLAG_PROGRESSIVE_FRAME:
                first, second = curr_buffer_bot, curr_buffer_bot
            elif curr_meta.flags & PIC_FLAG_TOP_FIELD_FIRST:
                spatial_deinterlace(curr_buffer_bot, curr_buffer_top, prev_buffer_bot, prev_buffer_top, 0, dims) # Deinterlacing to curr_buffer_top
                spatial_deinterlace(next_buffer_top, curr_buffer_bot, curr_buffer_top, prev_buffer_bot, 1, dims) # Deinterlacing to curr_buffer_bot
                first, second = curr_buffer_top, curr_buffer_bot
            else:
                spatial_deinterlace(curr_buffer_top, curr_buffer_bot, prev_buffer_top, prev_buffer_bot, 1, dims) # Deinterlacing to curr_buffer_bot
                spatial_deinterlace(next_buffer_bot, curr_buffer_top, curr_buffer_bot, prev_buffer_top, 0, dims) # Deinterlacing to curr_buffer_top
                first, second = curr_buffer_bot, curr_buffer_top

            fields = [first, second]
            if curr_meta.flags & PIC_FLAG_REPEAT_FIRST_FIELD:
                fields.append(first)

            for buf in fields:
                if ppm_dir is not None:
                    convert_to_ppm(str(ppm_dir / f"{out_idx:06d}.ppm"), dims, buf)
                    out_idx += 1
                    continue

                wait_until(t_next)
                show(dims, buf)
                t_next += period

            if ppm_dir is None and time.perf_counter() - t_next > period:
                t_next = time.perf_counter()

        curr_meta = meta


def convert_to_ppm(out_path: str, dims: Tuple[int, int], out_buffer: bytearray):
    out_f = open(out_path, "wb")

    out_f.write(b"P6\n")
    out_f.write(" ".join(map(str, dims)).encode() + b"\n")
    out_f.write(str(255).encode() + b"\n")  # HARDCODED

    out_f.write(out_buffer)

    out_f.close()


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="myffplay",
        description="Play pgm files generated by mpeg2dec",
    )
    p.add_argument(
        "directory",
        type=Path,
        help="directory containing .pgm frames"
    )
    p.add_argument(
        "-r",
        "--fps",
        type=float,
        default=None,
        help="frame rate in frames/s (default: 25)",
    )
    p.add_argument(
        "-o",
        "--ppm-dir",
        type=Path,
        default=None,
        help="write each output frame as a PPM (P6, RGB) file in this dir"
    )
    return p.parse_args(argv)


if __name__ == "__main__":
    argv = None
    args = parse_args(argv)

    if not args.directory.is_dir():
        sys.exit(f"error: not a directory: {args.directory}")
    if args.fps and args.fps <= 0:
        sys.exit("error: --fps must be > 0")

    if args.ppm_dir is None:
        cv2.namedWindow("fb", flags=cv2.WINDOW_GUI_NORMAL)
    play_image_stack(args.directory, fps=args.fps, loop=False, ppm_dir=args.ppm_dir)
