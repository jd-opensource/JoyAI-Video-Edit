"""Drive the streaming server from a video file with a source-blend setting.

Sends a video to a running server (deploy/run_server.sh) frame by frame, the
way the browser client sends a file, and saves the server's recording of the
edited frames (GET /download_last) as an mp4.

    python deploy/examples/source_blend_demo.py \
        --input texture.mp4 --output out.mp4 \
        --prompt "Transform the input video into ..." --blend 0.036

--blend mixes that fraction of the encoded input chunk into each chunk's
starting noise (0.0 = unchanged model; useful range is roughly 0.01..0.1).
--schedule changes the blend while the stream runs, without a session reset:

    --schedule "0:0.0,8:0.016,14:0.064"     # seconds of input : blend

Requires: websockets, av, pillow (all in deploy/requirements.txt).
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import av
import websockets
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xvideo.serving.source_blend import validate_blend  # noqa: E402


def parse_schedule(text: str) -> list[tuple[float, float]]:
    points = []
    for item in filter(None, (part.strip() for part in text.split(","))):
        seconds, blend = item.split(":")
        points.append((float(seconds), validate_blend(float(blend))))
    return sorted(points)


def read_frames(path: str, width: int, height: int, fps: float, limit_s: float):
    """Yield (time in seconds, JPEG bytes), resampled to the requested fps."""
    with av.open(path) as container:
        stream = container.streams.video[0]
        next_t, sent = 0.0, 0
        for frame in container.decode(stream):
            t = float(frame.pts * stream.time_base) if frame.pts is not None else sent / fps
            if limit_s and t >= limit_s:
                return
            if t + 1e-6 < next_t:
                continue
            image = frame.to_image().convert("RGB").resize((width, height), Image.LANCZOS)
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=95)
            yield t, buffer.getvalue()
            sent += 1
            next_t = sent / fps


async def run(args) -> None:
    blend = validate_blend(args.blend)
    schedule = parse_schedule(args.schedule) if args.schedule else []

    sent = 0
    acked = 0                            # frames the server has taken in ("frames_in")
    started = asyncio.Event()
    finalized: asyncio.Future = asyncio.get_running_loop().create_future()
    events = open(args.events, "w", encoding="utf-8") if args.events else None
    clock = time.monotonic()

    def log_event(direction: str, event: dict) -> None:
        if events is not None:
            record = {"t": round(time.monotonic() - clock, 3), "dir": direction, "sent": sent}
            events.write(json.dumps({**record, **event}) + "\n")

    async with websockets.connect(args.url, max_size=None, ping_interval=None) as ws:
        async def receiver() -> None:
            # File input is answered with a recording, not with frames on the socket.
            nonlocal acked
            async for message in ws:
                if isinstance(message, bytes):
                    continue
                event = json.loads(message)
                log_event("in", event)
                kind = event.get("type")
                if isinstance(event.get("frames_in"), (int, float)):
                    acked = max(acked, int(event["frames_in"]))
                if kind == "started":
                    started.set()
                elif kind == "queue_position":
                    print(f"waiting in queue, position {event.get('position')}", flush=True)
                elif kind == "source_blend":
                    print(f"source blend now {event['blend']:.4f}", flush=True)
                elif kind == "session_reset":
                    print(f"server reset the session: {event}", flush=True)
                elif kind == "recording_finalized" and not finalized.done():
                    finalized.set_result(event)
                elif kind == "error":
                    raise RuntimeError(event.get("message"))

        receive_task = asyncio.create_task(receiver())
        start = {
            "type": "start",
            "source": "file",            # reliable input and a near-lossless recording of the output
            "prompt": args.prompt,
            "width": args.width,
            "height": args.height,
            "fps": args.fps,
            "seed": args.seed,
            "detection_mode": "off",     # the input need not contain a person
            "freeze_kv_on_static": False,
            "use_pe": False,             # send the prompt as written
            "source_blend": blend,
        }
        if args.kv_reset_frames is not None:
            start["kv_reset_frames"] = args.kv_reset_frames  # 0 = never reset the session
        log_event("out", start)
        await ws.send(json.dumps(start))
        waiter = asyncio.create_task(started.wait())
        await asyncio.wait({waiter, receive_task}, return_when=asyncio.FIRST_COMPLETED)
        if not started.is_set():
            receive_task.result()
            raise RuntimeError("server closed the connection before the session started")

        for t, jpeg in read_frames(args.input, args.width, args.height, args.fps, args.seconds):
            # Keep at most --max-pending frames unacknowledged, as the browser client does. Sending
            # faster only queues frames in the socket, where they also hold up the keepalive pings.
            while sent - acked >= args.max_pending:
                if receive_task.done():
                    receive_task.result()
                    raise RuntimeError("server closed the connection")
                await asyncio.sleep(0.005)
            while schedule and t >= schedule[0][0]:
                _, new_blend = schedule.pop(0)
                change = {"type": "set_source_blend", "blend": new_blend}
                log_event("out", {**change, "input_t": t})
                await ws.send(json.dumps(change))
            # Media time, so the recording keeps the input's timing.
            await ws.send(json.dumps({"type": "frame_meta", "seq": sent + 1, "t_capture_ms": round(t * 1000.0, 3)}))
            await ws.send(jpeg)
            sent += 1
        print(f"sent {sent} frames; waiting for the recording", flush=True)
        log_event("out", {"type": "finalize_recording"})
        await ws.send(json.dumps({"type": "finalize_recording"}))
        waiter = asyncio.ensure_future(finalized)
        await asyncio.wait({waiter, receive_task}, timeout=args.drain_timeout, return_when=asyncio.FIRST_COMPLETED)
        if not finalized.done():
            if receive_task.done():
                receive_task.result()
            raise RuntimeError(f"no recording_finalized within {args.drain_timeout:.0f} s")
        result = finalized.result()
        await ws.send(json.dumps({"type": "stop"}))
        receive_task.cancel()

    if events is not None:
        events.close()
    if not result.get("ok"):
        raise RuntimeError(f"recording failed: {result.get('message')}")
    base = urllib.parse.urlsplit(args.url)
    scheme = "https" if base.scheme == "wss" else "http"
    query = urllib.parse.urlencode({"rec": result["rec"]})
    with urllib.request.urlopen(f"{scheme}://{base.netloc}/download_last?{query}", timeout=300) as response:
        Path(args.output).write_bytes(response.read())
    print(f"wrote {args.output} (recording {result['rec']}, {sent} input frames)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="ws://127.0.0.1:8080/ws")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--blend", type=float, default=0.0, help="source blend in [0, 0.5]; 0.0 is the unchanged model")
    parser.add_argument("--schedule", default="", help='blend changes during the run, e.g. "0:0.0,8:0.016,14:0.064"')
    parser.add_argument("--width", type=int, default=840)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seconds", type=float, default=0.0, help="use only this much of the input (0 = all)")
    parser.add_argument("--drain-timeout", type=float, default=120.0,
                        help="seconds to wait for the server to finish the last frames and close the recording")
    parser.add_argument("--max-pending", type=int, default=32, help="frames sent but not yet taken in by the server")
    parser.add_argument("--kv-reset-frames", type=int, default=None,
                        help="restart the session every N input frames (server default 600; 0 = never)")
    parser.add_argument("--events", default="", help="write every JSON message, both ways, to this .jsonl file")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
