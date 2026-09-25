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
        self._scale = {name: np.asarray(self.image.layer(name).scale, dtype=np.float64) for name in self.names}
        self.calls = 0      # linears run on the card
        self.vectors = 0    # activation vectors sent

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


__all__ = ["CardDevice"]
