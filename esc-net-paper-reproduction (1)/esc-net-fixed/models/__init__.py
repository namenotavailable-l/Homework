__all__ = ["ESCNet"]


def __getattr__(name):
    # Keep lightweight component imports usable without eagerly importing CLIP/SAM.
    if name == "ESCNet":
        from .esc_net import ESCNet

        return ESCNet
    raise AttributeError(name)
