"""A PCIe host at the TLP level, for simulating LitePCIe gateware: host memory, a chipset
that answers the endpoint's memory reads with completions (split and reordered as a real
root complex may) and takes its memory writes, and the PHY's TLP streams.

From LitePCIe's own test models (test/model/{tlp,phy,chipset,host}.py, LitePCIe 2024.12;
not in its PyPI package), merged into one file. Changes: the PHY packs a TLP's dwords into
beats of any width (LitePCIe's model indexed them as 64-bit beats only, ``dwords[2*n+i]``;
the Acorn's x4 PHY is 128 bits wide); a 64-bit request's address is decoded whole (the
model read one dword of it, so only addresses below 4 GB worked); host memory is a numpy
array of 32-bit words, read back as Python ints; the debug printing is gone.

Copyright (c) 2015-2024 Florent Kermarrec <florent@enjoy-digital.fr>, EnjoyDigital.
SPDX-License-Identifier: BSD-2-Clause

Redistribution and use in source and binary forms, with or without modification, are
permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of
   conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this list of
   conditions and the following disclaimer in the documentation and/or other materials
   provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS
OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED
OF THE POSSIBILITY OF SUCH DAMAGE.
"""

# ruff: noqa: N801
from __future__ import annotations

import math
import random

import numpy as np
from litepcie.common import get_bar_mask, phy_layout
from litepcie.tlp.common import (
    fmt_type_dict as _fmt_types,
)
from litepcie.tlp.common import (
    tlp_common_header,
    tlp_completion_header,
    tlp_request_header,
)
from litex.gen import LiteXModule
from litex.soc.interconnect import stream
from migen import Signal
from migen.sim import passive

# TLPs ------------------------------------------------------------------------------------


def get_field_data(field, dwords):
    return (dwords[field.byte // 4] >> field.offset) & (2**field.width - 1)


_HEADERS = {
    "RD32": tlp_request_header,
    "WR32": tlp_request_header,
    "RD64": tlp_request_header,
    "WR64": tlp_request_header,
    "CPLD": tlp_completion_header,
    "CPL": tlp_completion_header,
}


class TLP:
    def __init__(self, name, dwords, header_dwords=3):
        self.name = name
        self.header = dwords[:header_dwords]
        self.data = dwords[header_dwords:]
        self.dwords = self.header + self.data
        self.header_dwords = header_dwords
        for k, v in _HEADERS[self.name].fields.items():
            setattr(self, k, get_field_data(v, self.header))

    def encode_dwords(self, data=()):
        self.header = [0] * self.header_dwords
        for k, field in _HEADERS[self.name].fields.items():
            self.header[field.byte // 4] |= getattr(self, k) << field.offset
        self.data = list(data)
        self.dwords = self.header + self.data
        return self.dwords


class RD32(TLP):
    def __init__(self, dwords=(0, 0, 0)):
        TLP.__init__(self, "RD32", list(dwords))


class WR32(TLP):
    def __init__(self, dwords=(0, 0, 0)):
        TLP.__init__(self, "WR32", list(dwords))


class RD64(TLP):
    def __init__(self, dwords=(0, 0, 0, 0)):
        d = list(dwords)
        d[2], d[3] = dwords[3], dwords[2]  # the address's LSB / MSB dwords (LitePCIe's model)
        TLP.__init__(self, "RD64", d, header_dwords=4)
        self.address = (dwords[2] << 32) | dwords[3]  # all 64 bits (the model kept 32)


class WR64(TLP):
    def __init__(self, dwords=(0, 0, 0, 0)):
        d = list(dwords)
        d[2], d[3] = dwords[3], dwords[2]
        TLP.__init__(self, "WR64", d, header_dwords=4)
        self.address = (dwords[2] << 32) | dwords[3]


class CPLD(TLP):
    def __init__(self, dwords=(0, 0, 0)):
        TLP.__init__(self, "CPLD", list(dwords))


class CPL(TLP):
    def __init__(self, dwords=(0, 0, 0)):
        TLP.__init__(self, "CPL", list(dwords))


class Unknown:
    pass


_PARSE = {
    _fmt_types["mem_rd32"]: (RD32, 3),
    _fmt_types["mem_wr32"]: (WR32, 4),
    _fmt_types["mem_rd64"]: (RD64, 4),
    _fmt_types["mem_wr64"]: (WR64, 5),
    _fmt_types["cpld"]: (CPLD, 4),
    _fmt_types["cpl"]: (CPL, 3),
}


def parse_dwords(dwords):
    f = get_field_data(tlp_common_header.fields["fmt"], dwords)
    t = get_field_data(tlp_common_header.fields["type"], dwords)
    cls, min_len = _PARSE.get((f << 5) | t, (None, 0))
    return cls(dwords) if cls is not None and len(dwords) >= min_len else Unknown()


# PHY -------------------------------------------------------------------------------------


class PHYPacket:
    def __init__(self, dat=None, be=None):
        self.dat = dat if dat is not None else []
        self.be = be if be is not None else []
        self.start = 1
        self.done = 0


class PHYSource(LiteXModule):
    def __init__(self, data_width):
        self.source = stream.Endpoint(phy_layout(data_width))
        self.packets = []
        self.packet = PHYPacket()
        self.packet.done = 1

    def send(self, packet):
        self.packets.append(packet)

    def send_blocking(self, packet):
        self.send(packet)
        while packet.done == 0:
            yield

    @passive
    def generator(self):
        while True:
            if len(self.packets) and self.packet.done:
                self.packet = self.packets.pop(0)
            if self.packet.start and not self.packet.done:
                yield self.source.valid.eq(1)
                yield self.source.last.eq(len(self.packet.dat) == 1)
                yield self.source.dat.eq(self.packet.dat.pop(0))
                yield self.source.be.eq(self.packet.be.pop(0))
                self.packet.start = 0
            elif (yield self.source.valid) == 1 and (yield self.source.ready) == 1:
                yield self.source.last.eq(len(self.packet.dat) == 1)
                if len(self.packet.dat) > 0:
                    yield self.source.valid.eq(1)
                    yield self.source.dat.eq(self.packet.dat.pop(0))
                    yield self.source.be.eq(self.packet.be.pop(0))
                else:
                    self.packet.done = 1
                    yield self.source.valid.eq(0)
            yield


class PHYSink(LiteXModule):
    def __init__(self, data_width):
        self.sink = stream.Endpoint(phy_layout(data_width))
        self.packet = PHYPacket()
        self.first = True

    @passive
    def generator(self):
        while True:
            self.packet.done = 0
            yield self.sink.ready.eq(1)
            if (yield self.sink.valid) == 1 and self.first:
                self.packet.start = 1
                self.packet.dat = [(yield self.sink.dat)]
                self.packet.be = [(yield self.sink.be)]
                self.first = False
            elif (yield self.sink.valid):
                self.packet.start = 0
                self.packet.dat.append((yield self.sink.dat))
                self.packet.be.append((yield self.sink.be))
            if (yield self.sink.valid) == 1 and (yield self.sink.last) == 1:
                self.packet.done = 1
                self.first = True
            yield


class PHY(LiteXModule):
    def __init__(self, data_width, id, bar0_size, max_request_size=512, max_payload_size=128):
        self.data_width = data_width
        self.id = id
        self.bar0_size = bar0_size
        self.bar0_mask = get_bar_mask(bar0_size)
        self.max_request_size = Signal(10, reset=max_request_size)
        self.max_payload_size = Signal(8, reset=max_payload_size)
        self.phy_source = PHYSource(data_width)
        self.phy_sink = PHYSink(data_width)
        self.source = self.phy_source.source
        self.sink = self.phy_sink.sink

    def dwords2packet(self, dwords):
        ratio = self.data_width // 32
        length = math.ceil(len(dwords) / ratio)
        dat, be = [0] * length, [0] * length
        for n in range(length):
            for i in reversed(range(ratio)):
                dat[n] <<= 32
                be[n] <<= 4
                if ratio * n + i < len(dwords):  # LitePCIe's model: dwords[2*n+i] (64 bits)
                    dat[n] |= dwords[ratio * n + i]
                    be[n] |= 0xF
        return dat, be

    def send(self, dwords):
        self.phy_source.send(PHYPacket(*self.dwords2packet(dwords)))

    def send_blocking(self, dwords):
        yield from self.phy_source.send_blocking(PHYPacket(*self.dwords2packet(dwords)))

    def packet2dwords(self, p_dat, p_be):
        ratio = self.data_width // 32
        dwords = []
        for dat, be in zip(p_dat, p_be):
            for i in range(ratio):
                if (be >> (4 * i)) & 0xF == 0xF:
                    dwords.append((dat >> (32 * i)) & 0xFFFFFFFF)
        return dwords

    def receive(self):
        if self.phy_sink.packet.done:
            self.phy_sink.packet.done = 0
            return self.packet2dwords(self.phy_sink.packet.dat, self.phy_sink.packet.be)
        return None


# Chipset ---------------------------------------------------------------------------------


class Chipset(LiteXModule):
    """The root complex: hands the endpoint's requests to the host, sends completions back
    (``with_reordering``: completions of different tags in random order)."""

    def __init__(self, phy, root_id, with_reordering=False, rng=None):
        self.phy = phy
        self.root_id = root_id
        self.with_reordering = with_reordering
        self.rng = rng or random.Random(0)
        self.cmp_queue = []
        self.en = False
        self.host_callback = None

    def set_host_callback(self, callback):
        self.host_callback = callback

    def enable(self):
        self.en = True

    def cmp(self, req_id, data, byte_count=None, lower_address=0, tag=0, with_split=False):
        if with_split:  # a completion split in 64, 128 or 256-byte pieces
            d = self.rng.choice([64, 128, 256])
            n = byte_count // d
            if n == 0:
                self.cmp(req_id, data, byte_count=byte_count, tag=tag)
            else:
                for i in range(n):
                    piece = data[i * byte_count // (4 * n) : (i + 1) * byte_count // (4 * n)]
                    self.cmp(req_id, piece, byte_count=byte_count - i * byte_count // n, tag=tag)
            return
        cpl = CPLD() if len(data) else CPL()
        cpl.fmt = 0b10 if len(data) else 0b00
        cpl.type = 0b01010
        cpl.length = len(data)
        cpl.lower_address = lower_address
        cpl.requester_id = req_id
        cpl.completer_id = self.root_id
        cpl.byte_count = len(data) * 4 if byte_count is None else byte_count
        cpl.tag = tag
        dwords = cpl.encode_dwords(data) if len(data) else cpl.encode_dwords()
        self.cmp_queue.append((tag, dwords))

    def _cmp_callback(self):
        if not self.cmp_queue:
            return
        if self.with_reordering:
            tags = []
            for tag, _ in self.cmp_queue:
                if tag not in tags:
                    tags.append(tag)
            tag = self.rng.choice(tags)
            n = next(i for i, (t, _) in enumerate(self.cmp_queue) if t == tag)
            _, dwords = self.cmp_queue.pop(n)
        else:
            _, dwords = self.cmp_queue.pop(0)
        self.phy.send(dwords)

    @passive
    def generator(self):
        while True:
            if self.en:
                dwords = self.phy.receive()
                if dwords is not None:
                    self.host_callback(parse_dwords(dwords))
                self._cmp_callback()
            yield


# Host ------------------------------------------------------------------------------------


class Host(LiteXModule):
    """Host memory behind the chipset: the endpoint's memory writes land in it, its reads
    are answered from it."""

    def __init__(
        self,
        data_width,
        root_id,
        endpoint_id,
        bar0_size=1 << 20,
        chipset_split=False,
        chipset_reordering=False,
        max_request_size=512,
        max_payload_size=128,
        seed=0,
    ):
        self.chipset_split = chipset_split
        self.phy = PHY(data_width, endpoint_id, bar0_size, max_request_size, max_payload_size)
        self.chipset = Chipset(self.phy, root_id, chipset_reordering, random.Random(seed))
        self.chipset.set_host_callback(self.callback)
        self.rd_queue = []
        self.base = 0
        self.buffer = np.zeros(0, dtype=np.uint32)
        self.reads = 0
        self.writes = 0

    def malloc(self, base, length):
        self.base = base
        self.buffer = np.zeros(length // 4, dtype=np.uint32)

    def write_mem(self, adr, data):
        a = (adr - self.base) // 4
        self.buffer[a : a + len(data)] = np.asarray(data, dtype=np.uint32)

    def read_mem(self, adr, length=4):
        a = (adr - self.base) // 4
        return [int(v) for v in self.buffer[a : a + length // 4]]

    def callback(self, msg):
        if isinstance(msg, (WR32, WR64)):
            self.writes += 1
            self.write_mem(msg.address, msg.data)
        elif isinstance(msg, (RD32, RD64)):
            self.reads += 1
            self.rd_queue.append(msg)

    @passive
    def generator(self):
        while True:
            if self.rd_queue:
                msg = self.rd_queue.pop(0)
                length = msg.length * 4
                self.chipset.cmp(
                    msg.requester_id,
                    self.read_mem(msg.address, length),
                    byte_count=length,
                    tag=msg.tag,
                    with_split=self.chipset_split,
                )
            yield

    def generators(self):
        return [
            self.generator(),
            self.chipset.generator(),
            self.phy.phy_sink.generator(),
            self.phy.phy_source.generator(),
        ]


__all__ = ["CPL", "CPLD", "Chipset", "Host", "PHY", "RD32", "RD64", "TLP", "WR32", "WR64"]
