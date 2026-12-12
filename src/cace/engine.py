import torch


def _check(model, x):
    if any(layer.training for layer in model.modules()):
        raise ValueError("call model.eval() first")
    if x.ndim < 2 or not len(x) or x.dtype != torch.float32:
        raise ValueError("expected nonempty FP32 batch")


def _forward(model, x):
    logits = model(x)
    if logits.shape != (len(x), 2):
        raise ValueError("expected two logits per sample")
    return logits.softmax(1)


def _finish(chunks):
    result = torch.cat(chunks)
    if not result.isfinite().all():
        raise ValueError("nonfinite probabilities")
    return result


@torch.inference_mode()
def serial(model, x):
    _check(model, x)
    return _finish([_forward(model, row.unsqueeze(0)) for row in x])


@torch.inference_mode()
def predict(model, x, batch):
    _check(model, x)
    if type(batch) is not int or batch <= 0:
        raise ValueError("expected positive batch size")
    return _finish([_forward(model, part) for part in x.split(batch)])
