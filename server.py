import argparse
import asyncio
import base64
import json
import logging
import os
import threading
from asyncio import create_task
from typing import Optional

from aiohttp import web
from aiortc import RTCSessionDescription, MediaStreamTrack
from av import AudioFrame

from audio_utils import Whisper, Bark
from chain import Chain
from state import State

# --- NEW: libsodium / PyNaCl imports ---
import nacl.signing
import nacl.bindings
import nacl.public

logger = logging.getLogger("pc")
ROOT = os.path.dirname(__file__)

pcs = set()

whisper: Optional[Whisper] = None
bark: Optional[Bark] = None
chain: Optional[Chain] = None

# Global sodium keys (Ed25519 + converted Curve25519 for sealed boxes)
_signing_key: Optional[nacl.signing.SigningKey] = None
_verify_key: Optional[nacl.signing.VerifyKey] = None
_curve_private: Optional[nacl.public.PrivateKey] = None
_curve_public: Optional[nacl.public.PublicKey] = None


# -----------------------------
# Utility: load/save Ed25519 seed
# -----------------------------
SEED_B64_HDR = "ED25519-SEED-B64:\n"


def _load_or_create_ed25519_seed(path: Optional[str]) -> nacl.signing.SigningKey:
    """Load an Ed25519 SigningKey from a base64 seed file, or create and save one."""
    if path:
        try:
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    data = f.read()
                if not data.startswith(SEED_B64_HDR):
                    raise ValueError("Bad seed file header")
                b64 = data[len(SEED_B64_HDR):].strip()
                seed = base64.b64decode(b64)
                if len(seed) != 32:
                    raise ValueError("Seed must be 32 bytes")
                return nacl.signing.SigningKey(seed)
        except Exception as e:
            logger.warning("Failed to load Ed25519 seed from %s: %s; generating new.", path, e)
    # generate new
    sk = nacl.signing.SigningKey.generate()
    if path:
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(SEED_B64_HDR)
                f.write(base64.b64encode(bytes(sk)).decode("ascii"))
            os.chmod(path, 0o600)
        except Exception as e:
            logger.warning("Could not save Ed25519 seed to %s: %s", path, e)
    return sk


def _derive_curve25519_from_ed25519(sk: nacl.signing.SigningKey) -> tuple[nacl.public.PrivateKey, nacl.public.PublicKey]:
    """Convert Ed25519 (signing) keys to Curve25519 (box) keys using libsodium conversions."""
    ed25519_sk_bytes = bytes(sk)  # 32-byte seed
    ed25519_pk_bytes = bytes(sk.verify_key)  # 32-byte public key

    # Convert via libsodium bindings
    curve_sk_bytes = nacl.bindings.crypto_sign_ed25519_sk_to_curve25519(ed25519_sk_bytes)
    curve_pk_bytes = nacl.bindings.crypto_sign_ed25519_pk_to_curve25519(ed25519_pk_bytes)

    return nacl.public.PrivateKey(curve_sk_bytes), nacl.public.PublicKey(curve_pk_bytes)


# -----------------------------
# HTTP Handlers (Static)
# -----------------------------
async def index(request):
    content = open(os.path.join(ROOT, "index.html"), "r", encoding="utf-8").read()
    return web.Response(content_type="text/html", text=content)


async def javascript(request):
    content = open(os.path.join(ROOT, "client.js"), "r", encoding="utf-8").read()
    return web.Response(content_type="application/javascript", text=content)


async def css(request):
    content = open(os.path.join(ROOT, "styles.css"), "r", encoding="utf-8").read()
    return web.Response(content_type="text/css", text=content)


# -----------------------------
# NEW: publish Curve25519 public key for clients (base64)
# -----------------------------
async def sodium_public_key(request):
    global _curve_public
    if _curve_public is None:
        return web.Response(status=500, text="Sodium not initialized")
    b64 = base64.b64encode(bytes(_curve_public)).decode("ascii")
    return web.Response(content_type="text/plain", text=b64)


# -----------------------------
# Offer/Answer flow over sealed boxes
# -----------------------------
async def offer(request):
    """
    Expected request body: raw bytes of crypto_box_seal(message, server_curve25519_public_key)
    Where `message` is JSON: {"sdp": ..., "type": ...}

    Response body: raw bytes of crypto_box_seal(answer_json, server_curve25519_public_key)
    """
    from nacl.bindings import crypto_box_seal_open, crypto_box_seal

    global whisper, bark, chain, _curve_private, _curve_public

    # Read sealed box from client
    sealed_body: bytes = await request.read()
    if not sealed_body:
        return web.Response(status=400, text="Empty body")

    # Decrypt with server keys
    try:
        decrypted = crypto_box_seal_open(
            sealed_body,
            bytes(_curve_public),
            bytes(_curve_private),
        )
        params = json.loads(decrypted.decode("utf-8"))
    except Exception as e:
        logger.exception("Failed to decrypt client offer")
        return web.Response(status=400, text=f"Decryption failed: {e}")

    # Regular WebRTC flow
    offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])

    state = State()
    pcs.add(state)

    state.log_info("Created for %s", request.remote)

    state.pc.addTrack(state.response_player)

    @state.pc.on("iceconnectionstatechange")
    async def on_iceconnectionstatechange():
        state.log_info("ICE connection state is %s", state.pc.iceConnectionState)
        if state.pc.iceConnectionState == "failed":
            await state.pc.close()

    async def record():
        track = state.track
        state.log_info("Recording %s", state.filename)
        while True:
            frame: AudioFrame = await track.recv()
            if state.recording:
                state.append_frame(frame)
            await asyncio.sleep(0)

    @state.pc.on("track")
    async def on_track(track: MediaStreamTrack):
        state.log_info("Track %s received", track.kind)

        if track.kind == "audio":
            state.log_info("Received %s", track.kind)
            state.track = track
            state.task = create_task(record())

        @track.on("ended")
        async def on_ended():
            state.log_info("Track %s ended", track.kind)
            state.task.cancel()
            track.stop()

    # handle offer
    await state.pc.setRemoteDescription(offer)

    # send answer
    answer = await state.pc.createAnswer()
    await state.pc.setLocalDescription(answer)

    @state.pc.on("datachannel")
    async def on_datachannel(channel):
        state.log_info("DataChannel")
        state.response_player.channel = channel

        @channel.on("message")
        async def on_message(message):
            state.log_info("Received message on channel: %s", message)
            if message == "get_response":
                state.response_player.response_ready = True
            if message == "get_silence":
                state.response_player.response_ready = False
            if message == "start_recording":
                state.log_info("Start Recording")
                state.response_player.response_ready = False
                state.buffer = []
                state.recording = True
                state.counter += 1
                state.filename = f"{state.id}_{state.counter}.wav"
            if message == "stop_recording":
                state.log_info("Stop Recording")
                state.recording = False
                await asyncio.sleep(0.5)
                data = state.flush_audio()
                process_loop = create_bg_loop()
                asyncio.run_coroutine_threadsafe(process_request(data), process_loop)
            if message[0:7] == "preset:":
                preset = message[7:]
                bark.set_voice_preset(preset)
                state.log_info("Changed voice preset to %s", preset)
            if message[0:6] == "model:":
                model = message[6:]
                chain.set_model(model)
                state.log_info("Changed model to %s", model)

        async def process_request(data):
            continue_to_synthesize, response = await transcribe_request(data)
            if continue_to_synthesize:
                response = response.strip().split("\n")[0]
                state.log_info(response)
                await synthesize_response(response)
            try:
                loop = asyncio.get_running_loop()
                loop.stop()
            finally:
                pass

        async def transcribe_request(data):
            response = None
            transcription = whisper.transcribe(data)
            channel.send(f"Human: {transcription[0]}")
            state.log_info(transcription[0])
            await asyncio.sleep(0)
            try:
                response = chain.get_chain().invoke({"human_input": transcription[0]})
                continue_to_synthesize = True
            except Exception as e:
                channel.send("AI: Error communicating with Ollama")
                channel.send(f"AI: {e}")
                channel.send("playing: response")
                channel.send("playing: silence")
                continue_to_synthesize = False
            return continue_to_synthesize, response

        async def synthesize_response(response):
            if len(response.strip()) > 0:
                channel.send(f"AI: {response}")
                await asyncio.sleep(0)
                bark.synthesize(response)
                state.response_player.response_ready = True
            else:
                channel.send("playing: response")
                channel.send("playing: silence")
            await asyncio.sleep(0)

    # Build answer JSON
    answer_payload = json.dumps(
        {"sdp": state.pc.localDescription.sdp, "type": state.pc.localDescription.type}
    ).encode("utf-8")

    # Encrypt back to client using server public key (sealed boxes are anonymous sender)
    sealed = crypto_box_seal(answer_payload, bytes(_curve_public))

    return web.Response(body=sealed, content_type="application/octet-stream")


async def on_shutdown(app):
    # close peer connections
    coros = [state.pc.close() for state in pcs]
    for state in pcs:
        deleteFile(state.filename)
    await asyncio.gather(*coros)


def deleteFile(filename):
    try:
        os.remove(filename)
    except OSError:
        pass


# https://gist.github.com/ultrafunkamsterdam/8be3d55ac45759aa1bd843ab64ce876d
def create_bg_loop():
    def to_bg(loop):
        asyncio.set_event_loop(loop)
        try:
            loop.run_forever()
        except asyncio.CancelledError as e:
            print('CANCELLEDERROR {}'.format(e))
        finally:
            for task in asyncio.all_tasks(loop):
                task.cancel()
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.stop()
            loop.close()

    new_loop = asyncio.new_event_loop()
    t = threading.Thread(target=to_bg, args=(new_loop,))
    t.start()
    return new_loop


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WebRTC AI Voice Chat (libsodium transport)")
    parser.add_argument(
        "--host", default="0.0.0.0", help="Host for HTTP server (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--port", type=int, default=8080, help="Port for HTTP server (default: 8080)"
    )
    parser.add_argument(
        "--ollama-host", default="http://localhost:11434", help="Ollama API Server (default: http://localhost:11434)"
    )
    parser.add_argument(
        "--whisper-model", default="openai/whisper-small", help="Whisper model (default: openai/whisper-small)"
    )
    parser.add_argument(
        "--bark-model", default="suno/bark-small", help="Bark model (default: suno/bark-small)"
    )
    parser.add_argument(
        "--ed25519-seed-file", default=None, help="Path to persist server Ed25519 seed (base64). If absent, a new key is generated each run."
    )
    parser.add_argument("--verbose", "-v", action="count")

    args = parser.parse_args()

    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)

    # Initialize chain + models
    chain = Chain()
    if args.ollama_host:
        chain.set_ollama_host(args.ollama_host)

    whisper = Whisper(model_name=args.whisper_model) if args.whisper_model else Whisper()
    bark = Bark(model_name=args.bark_model) if args.bark_model else Bark()

    # Initialize sodium keys
    _signing_key = _load_or_create_ed25519_seed(args.ed25519_seed_file)
    _verify_key = _signing_key.verify_key
    try:
        _curve_private, _curve_public = _derive_curve25519_from_ed25519(_signing_key)
    except Exception as e:
        # Fallback: direct Curve25519 keys (shouldn't happen, but keeps server alive)
        logger.warning("Ed25519→Curve25519 conversion failed (%s). Falling back to native curve25519 keys.", e)
        _curve_private = nacl.public.PrivateKey.generate()
        _curve_public = _curve_private.public_key

    # Log/publicize the Curve25519 public key (base64) for clients
    curve_b64 = base64.b64encode(bytes(_curve_public)).decode("ascii")
    logger.info("Curve25519 public key (base64): %s", curve_b64)

    app = web.Application()
    app.on_shutdown.append(on_shutdown)
    app.router.add_get("/", index)
    app.router.add_get("/client.js", javascript)
    app.router.add_get("/styles.css", css)
    app.router.add_get("/pk", sodium_public_key)  # NEW: fetch server curve25519 public key (base64)
    app.router.add_post("/offer", offer)

    # Run plain HTTP (no TLS). Payload confidentiality relies on sealed boxes.
    web.run_app(app, host=args.host, port=args.port)
