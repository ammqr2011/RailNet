"""Runtime hata hiyerarsisi. Sessiz gecis yok: bilinmeyen op / eksik agirlik /
bozuk shape her zaman yukseltir.
"""


class RuntimeError(Exception):
    pass


class UnknownOpError(RuntimeError):
    pass


class MissingWeightError(RuntimeError):
    pass


class ShapeMismatchError(RuntimeError):
    pass


class UnsupportedConfigError(RuntimeError):
    pass
