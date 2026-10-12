"""A model's linears on a RailNet card, through the PCIe driver.

``CardDevice`` is the runtime's card backend for a real card: it loads an INT8 card
image (``railnet pack-card``) into card memory once -- weights, and each layer's rails
and codebook -- and runs every linear there with ``RailNetPCIeDriver.dispatch_layer``
(six register writes, one activation vector and one result vector per call). The host
side is the same as ``CardEmulator``'s -- per-vector int16 activations and the same
dequantization -- so where the card returns the emulator's integers, the model's
output is bit-identical:

    driver = RailNetPCIeDriver(bridge=CardDmaBridge(transport, hw_caps))
    model.attach_card(CardDevice(driver, "model.rncard"))
    model.generate(prompt, backend="card")

Today the only card is the RTL in simulation (``hardware.rtl.cosim``); on a board the
same class runs over that board's ``DmaTransport`` (docs/CARD_INTERFACE.md).
"""

from __future__ import annotations

import numpy as np

from railnet.runtime.card_emulator import dequantize, quantize_activations


class CardDevice:
    """``linear(name, x)`` on a card, for ``RailNetModel.attach_card``."""

    def __init__(self, driver, image, act_max: int = 32767):
        from railnet.artifacts.card_image import CardImage

        if not 0 < act_max <= 32767:
            raise ValueError("act_max must fit int16")
        self.driver = driver
        self.image = image if isinstance(image, CardImage) else CardImage(str(image))
        self.act_max = int(act_max)
        self.names = driver.load_card_image(self.image)
        self._scale = {
            name: np.asarray(self.image.layer(name).scale, dtype=np.float64) for name in self.names
        }
        self.calls = 0  # linears run on the card
        self.vectors = 0  # activation vectors sent

    def integer_linear(self, name: str, x16: np.ndarray) -> np.ndarray:
        """The card's int32 results for int16 activations ([T, in] or [in])."""
        return self.driver.dispatch_layer(name, x16, dequantize=False)

    def linear(self, name: str, x: np.ndarray) -> np.ndarray:
        """Float in, float out: quantize on the host, the integer linear on the card, dequantize."""
        if name not in self._scale:
            raise KeyError(f"{name} is not in the card image")
        x16, xs = quantize_activations(x, self.act_max)
        acc = np.atleast_2d(self.integer_linear(name, x16))
        self.calls += 1
        self.vectors += int(x16.shape[0])
        return dequantize(acc, xs, self._scale[name])


class ExactCardDevice:
    """``linear(name, x)`` on the BF16-weight (exact) card, for ``RailNetModel.attach_card``.

    Loads every linear of a compiled RailNet model -- its own BF16 rails and routes, the
    lossless compile -- into card memory (``RailNetPCIeDriver.load_resident``; with
    ``prog_port="external"`` the codebooks go to card DRAM too), then runs each linear there
    with ``dispatch_linear``: per-vector 32-bit block-fixed activations, the exact integer sum
    of the checkpoint's BF16 weights times them, rounded once to float32 on the card, and two
    powers of two on the host. That is what ``Bf16wCardEmulator`` computes from the weight
    bits, so the two agree bit for bit.
    """

    def __init__(self, driver, model):
        from railnet.runtime.transformer import _weight_name

        caps = driver.hw_caps()
        if caps.get("datapath") != "bf16w":
            raise ValueError("ExactCardDevice needs a BF16-weight card (datapath='bf16w')")
        self.driver = driver
        self._tensors = {}
        for b in range(model.n_layers):
            for role, compiled in model._linears[b].items():
                driver.load_resident(compiled)
                self._tensors[_weight_name(b, role)] = compiled
        self.names = list(self._tensors)
        # the LM head, when it was compiled and the card has a top-k unit: lm_head_topk
        self.topk = int(caps.get("topk") or 0)
        self._head = model.lm_head_linear() if self.topk else None
        if self._head is not None:
            driver.load_resident(self._head)
            self.lm_head_name = model._lm_head.name
        self.calls = 0
        self.vectors = 0

    def linear(self, name: str, x: np.ndarray) -> np.ndarray:
        if name not in self._tensors:
            raise KeyError(f"{name} is not loaded on the card")
        x2 = np.atleast_2d(np.asarray(x, dtype=np.float64))
        y = self.driver.dispatch_linear(x2, self._tensors[name])
        self.calls += 1
        self.vectors += int(x2.shape[0])
        return y

    def lm_head_topk(self, name: str, x: np.ndarray, k: int) -> tuple:
        """The LM head on the card, its top-k unit's ``k`` largest logits of each row of
        ``x``: ``(ids, values)``, (n, k) each, largest first (``dispatch_linear_topk``)."""
        if self._head is None or name != self.lm_head_name:
            raise KeyError(f"{name} is not on the card as its LM head")
        if not 0 < k <= self.topk:
            raise ValueError(f"k = {k}: the card's top-k unit keeps {self.topk}")
        pairs = [
            self.driver.dispatch_linear_topk(row, self._head)
            for row in np.atleast_2d(np.asarray(x, dtype=np.float64))
        ]
        return np.stack([i[:k] for i, _ in pairs]), np.stack([v[:k] for _, v in pairs])


__all__ = ["CardDevice", "ExactCardDevice"]
