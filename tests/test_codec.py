from arcmagickian.mesh.codec import PAYLOAD_MAX, Reassembler, addressed_locally, encode_frames


def test_single_frame_round_trip():
    payload = b"ping"
    frames = encode_frames(payload)
    assert len(frames) == 1
    assert len(frames[0]) <= 320
    assert Reassembler().push(frames[0]) == payload
    assert Reassembler().push(encode_frames(b"")[0]) == b""


def test_chunks_reassemble_out_of_order_and_expire():
    payload = b"A" * (PAYLOAD_MAX * 3 + 10)
    frames = encode_frames(payload)
    assert len(frames) == 4
    assert all(len(frame) <= 320 for frame in frames)
    rebuilt = Reassembler()
    assert rebuilt.push(frames[2]) is None
    assert rebuilt.push(frames[0]) is None
    assert rebuilt.push(frames[3]) is None
    assert rebuilt.push(frames[1]) == payload

    partial = Reassembler(ttl=5)
    assert partial.push(frames[0], now=0) is None
    partial.expire(now=10)
    assert partial.push(frames[1], now=10) is None
    assert partial.push(frames[0], now=10) is None


def test_rejects_garbage_and_local_addressing():
    assert Reassembler().push(b"nope") is None
    assert Reassembler().push(b"AR1\x02short") is None
    assert addressed_locally(None, "hub") is True
    assert addressed_locally("hub", "hub") is True
    assert addressed_locally("research1", "hub") is False
