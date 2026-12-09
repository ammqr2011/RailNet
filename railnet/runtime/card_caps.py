"""The card's capability registers: what a RailNet card is, read back by its driver.

A card built with two tiles per codebook, a coded weight stream or 256 rails is driven
differently from one without, and a driver told the wrong configuration gets wrong numbers,
not an error (tests/hardware/test_shared_codebook.py). So every card carries its
configuration in read-only registers of BAR0, fixed at synthesis:

=========  ==========================================================================
0x60       ``CARD_ID``: 0x524E43 ("RNC") and the layout version (1)
0x64       tiles [0:9], lanes [9:13], rails [13:24], route_w [24:30], codebook_share [30:32]
0x68       fp16_rails [0], overlap [1], prog_block [2], weight_stream [3], prog_engine [4],
           layer_sequencer [5], route_code_short [6:11], codebook_banks [11:13],
           act_w [13:19], term_w [19:24], max_terms [24:28], weight_port [28:30],
           prog_port [30:32] (0 none, 1 on-chip, 2 external)
0x6C       codebook_depth [0:17], route_depth [17:32]
0x70       resident_words
0x74       x_depth [0:16], prog_words [16:32]
0x78       word_w [0:13], load_w [13:26]
0x7C       stream_width [0:16], datapath [16] (1: BF16-weight), rail_share [17],
           route_code_groups [18:22] (coded-stream decoders; 0 on a card without the code),
           batch [22:26] (tokens per weight pass; 0 on a card built before batching: one),
           abort [26] (CTRL bit 1 aborts a layer and the card reports what it is doing at
           0xA0 / 0xA4, hardware/rtl/resident.py), acc_lanes [27:29] (accumulator lanes
           when fewer than ``lanes``: two-lane tiles defer a route's third term; 0 on a
           card built before), defer_depth [29:32] (log2 of their FIFO's entries; 0: none)
0xA8       prog_entries [0:5] (codebook entries or rails the programming engine writes a
           cycle, packed that many to a program word; 0 on a card built before: one),
           topk [5:11] (entries of the top-k unit on the results: REG_TOPK makes a
           layer's dispatch return its k largest results and their rows; 0: none),
           prog_overlap [11] (the programming engine loads a layer's codebook into the
           bank the tiles do not read while the layer before runs; CTRL bit 6 swaps),
           result_words [12:16] (results out of the tile array a beat on the card's own
           path to its layer sequencer; 0 on a card built before: one), k_split [16:20]
           (the parts a row's inputs are summed in, each by its own tiles, a beat carrying
           one activation word a part; 0 on a card built before: one), acc_w [20:26] (the
           tiles' Stage A accumulator width; 0 on a card built before: 48 -- the driver refuses
           a layer whose rail sums need more, railnet/compiler/acc_width.py), cb_side [26:31]
           (log2 of the codebook side table's entries: two terms a codebook word, the third
           terms of a layer's last cb_side entries in the table -- the driver puts each
           layer's three-term routes last and refuses a layer with more; 0: three-term words)
=========  ==========================================================================

The keys are the driver's ``hw_caps`` keys (railnet/runtime/pcie.py). The RTL builds these
words from its own parameters (``hw_caps()`` on RailNetTop / ResidentWeightTop); the driver
decodes them and checks any configuration it is given against them (``check_caps``).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

REG_CARD_ID = 0x60
LEGACY_ACC_W = 48  # a BF16-weight card that does not report its accumulator width
REG_CAPS = (0x64, 0x68, 0x6C, 0x70, 0x74, 0x78, 0x7C, 0xA8)
CARD_ID = 0x524E4301  # "RNC", layout version 1

_PORTS = (None, "onchip", "external")
_DATAPATHS = ("int8", "bf16w")

# key: (register, lsb, width, kind); kind: int, bool, port, datapath, width (0 = None)
_FIELDS: Dict[str, tuple] = {
    "num_tiles": (0x64, 0, 9, "int"),
    "lanes": (0x64, 9, 4, "int"),
    "rails": (0x64, 13, 11, "int"),
    "route_w": (0x64, 24, 6, "int"),
    "codebook_share": (0x64, 30, 2, "int"),
    "fp16_rails": (0x68, 0, 1, "bool"),
    "overlap": (0x68, 1, 1, "bool"),
    "prog_block": (0x68, 2, 1, "bool"),
    "weight_stream": (0x68, 3, 1, "bool"),
    "prog_engine": (0x68, 4, 1, "bool"),
    "layer_sequencer": (0x68, 5, 1, "bool"),
    "route_code_short": (0x68, 6, 5, "int"),
    "codebook_banks": (0x68, 11, 2, "int"),
    "act_w": (0x68, 13, 6, "int"),
    "term_w": (0x68, 19, 5, "int"),
    "max_terms": (0x68, 24, 4, "int"),
    "weight_port": (0x68, 28, 2, "port"),
    "prog_port": (0x68, 30, 2, "port"),
    "codebook_depth": (0x6C, 0, 17, "int"),
    "route_depth": (0x6C, 17, 15, "int"),
    "resident_words": (0x70, 0, 32, "int"),
    "x_depth": (0x74, 0, 16, "int"),
    "prog_words": (0x74, 16, 16, "int"),
    "word_w": (0x78, 0, 13, "width"),
    "load_w": (0x78, 13, 13, "width"),
    "stream_width": (0x7C, 0, 16, "int"),
    "datapath": (0x7C, 16, 1, "datapath"),
    "rail_share": (0x7C, 17, 1, "bool"),
    "route_code_groups": (0x7C, 18, 4, "int"),
    "batch": (0x7C, 22, 4, "int"),
    "abort": (0x7C, 26, 1, "bool"),
    "acc_lanes": (0x7C, 27, 2, "int"),
    "defer_depth": (0x7C, 29, 3, "log2"),
    "prog_entries": (0xA8, 0, 5, "int"),
    "topk": (0xA8, 5, 6, "int"),
    "prog_overlap": (0xA8, 11, 1, "bool"),
    "result_words": (0xA8, 12, 4, "int"),
    "k_split": (0xA8, 16, 4, "int"),
    "acc_w": (0xA8, 20, 6, "width"),
    "cb_side": (0xA8, 26, 5, "log2"),
}
CAPS_KEYS = tuple(_FIELDS)

# How a configuration the driver is given may differ from what the card reports:
# geometry must match; a feature may be left off, never claimed; a size may be smaller.
_EXACT = (
    "num_tiles",
    "lanes",
    "rails",
    "route_w",
    "codebook_share",
    "codebook_banks",
    "act_w",
    "term_w",
    "weight_port",
    "prog_port",
    "word_w",
    "load_w",
    "stream_width",
    "datapath",
)
_FEATURES = (
    "fp16_rails",
    "overlap",
    "prog_block",
    "weight_stream",
    "prog_engine",
    "layer_sequencer",
    "rail_share",
    "abort",
    "prog_overlap",
)
_AT_MOST = (
    "topk",
    "max_terms",
    "codebook_depth",
    "route_depth",
    "resident_words",
    "x_depth",
    "prog_words",
    "defer_depth",  # the driver's bubbles keep a FIFO of at most the card's depth
)


def _to_int(key: str, value: Any, kind: str) -> int:
    if kind == "bool":
        return int(bool(value))
    if kind == "port":
        if value not in _PORTS:
            raise ValueError(f"{key}={value!r}: expected one of {_PORTS}")
        return _PORTS.index(value)
    if kind == "datapath":
        if value not in _DATAPATHS:
            raise ValueError(f"{key}={value!r}: expected one of {_DATAPATHS}")
        return _DATAPATHS.index(value)
    if kind == "width":
        return 0 if value is None else int(value)
    if kind == "log2":  # a power of two, or 0 / None for none
        v = int(value or 0)
        if v & (v - 1) or v == 1:
            raise ValueError(f"{key}={value!r}: expected a power of two above 1, or 0")
        return v.bit_length() - 1 if v else 0
    return int(value or 0)


def _from_int(value: int, kind: str) -> Any:
    if kind == "bool":
        return bool(value)
    if kind == "port":
        return _PORTS[value] if value < len(_PORTS) else f"unknown({value})"
    if kind == "datapath":
        return _DATAPATHS[value]
    if kind == "width":
        return value or None
    if kind == "log2":
        return 1 << value if value else 0
    return value


def encode_caps(caps: Dict[str, Any]) -> Dict[int, int]:
    """The register words (address -> 32-bit value) that describe ``caps``, CARD_ID included.
    A value that does not fit its field is an error, never truncated."""
    words = {REG_CARD_ID: CARD_ID, **{reg: 0 for reg in REG_CAPS}}
    for key, (reg, lsb, width, kind) in _FIELDS.items():
        v = _to_int(key, caps.get(key), kind)
        if not 0 <= v < (1 << width):
            raise ValueError(f"{key}={caps.get(key)!r} does not fit its {width}-bit field")
        words[reg] |= v << lsb
    return words


def decode_caps(read: Callable[[int], int]) -> Optional[Dict[str, Any]]:
    """The configuration a card reports (``read`` is a 32-bit register read), or None when
    the card has no capability registers (CARD_ID does not read back)."""
    if int(read(REG_CARD_ID)) != CARD_ID:
        return None
    words = {reg: int(read(reg)) for reg in REG_CAPS}
    return {
        key: _from_int((words[reg] >> lsb) & ((1 << width) - 1), kind)
        for key, (reg, lsb, width, kind) in _FIELDS.items()
    }


def check_caps(card: Dict[str, Any], claimed: Dict[str, Any]) -> List[str]:
    """Where ``claimed`` (a configuration given to the driver) contradicts what the card
    reports: every key the driver would use wrongly, as a message; [] if none."""
    problems = []
    for key, value in claimed.items():
        if key not in card:
            continue
        have = card[key]
        if key in _EXACT:
            bad = value != have
        elif key in _FEATURES:
            bad = bool(value) and not have
        elif key == "route_code_short":
            bad = bool(value) and value != have
        elif key == "acc_w":  # None (a card built before the field): 48
            bad = value is not None and int(value) != (int(have) if have else LEGACY_ACC_W)
        elif key == "cb_side":  # the codebook order the driver writes depends on it
            bad = value is not None and int(value or 0) != int(have or 0)
        elif key in ("route_code_groups", "batch", "prog_entries", "result_words", "k_split"):
            bad = value is not None and (int(value) or 1) != (int(have) or 1)
        elif key == "acc_lanes":  # 0 (an older card): as many as its lanes
            bad = value is not None and (
                (int(value) or claimed.get("lanes", card.get("lanes")))
                != (int(have or 0) or card.get("lanes"))
            )
        elif key in _AT_MOST:
            bad = value is not None and int(value) > int(have)
        else:
            bad = False
        if bad:
            problems.append(f"{key}={value!r} but the card reports {have!r}")
    return problems


__all__ = [
    "CARD_ID",
    "CAPS_KEYS",
    "LEGACY_ACC_W",
    "REG_CAPS",
    "REG_CARD_ID",
    "check_caps",
    "decode_caps",
    "encode_caps",
]
