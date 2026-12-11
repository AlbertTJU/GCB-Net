import torch
import torch.nn as nn
import torch.nn.functional as F


class Loss(nn.Module):
    """Mixed loss function for edge detection (Eq. (3)-(5) in the paper).

    L(P, G) = L_T(P, G) + alpha * L_CE(P, G)

    where L_T is the improved Tversky loss that emphasizes false negative
    edge pixels, L_CE is the standard cross-entropy loss, and alpha = 0.001
    balances the two terms.
    """

    def __init__(self, loss_function="Mixed"):
        super(Loss, self).__init__()
        self.name = loss_function

    def forward(self, preds, labels):
        if self.name == "Mixed":
            return mixed_loss(preds, labels)
        else:
            raise NameError("Unknown loss function: {}".format(self.name))


def bce_loss(preds, labels):
    bce_loss = F.binary_cross_entropy(preds, labels, reduction="sum")

    return bce_loss


def improved_tversky_loss(preds, labels, beta: float = 0.9, max_loss: float = 50.0):
    """Improved Tversky loss (Eq. (3) in the paper).

    The Tversky index T(P, G) = |PG| / (|PG| + gamma*|P\G| + beta*|G\P|)
    controls the trade-off between false positives (gamma) and false
    negatives (beta), with gamma + beta = 1. A large beta emphasizes the
    learning of false negatives, which guides the network to generate
    crisp boundaries. The loss is computed image-level, avoiding
    pixel-level weighting.

    Args:
        preds: predicted edge maps in [0, 1], shape (N, 1, H, W).
        labels: binary groundtruth edge maps, shape (N, 1, H, W).
        beta: weight of false negatives; gamma = 1 - beta.
        max_loss: upper bound used to clamp the per-image loss.
    """
    tversky_loss = 0.0
    alpha = 1.0 - beta
    C = 0.000001
    n = preds.shape[0]
    for i in range(n):
        tp = torch.sum(preds[i, :, :, :] * labels[i, :, :, :])
        fp = torch.sum(torch.square(preds[i, :, :, :]) * torch.square(1 - labels[i, :, :, :]))
        fn = torch.sum(torch.square(1 - preds[i, :, :, :]) * torch.square(labels[i, :, :, :]))
        temp_loss = (tp + alpha * fp + beta * fn + C) / (tp + C)
        if temp_loss.data.item() > max_loss:
            temp_loss = torch.clamp(temp_loss, max=max_loss)

        tversky_loss = tversky_loss + temp_loss

    return tversky_loss


def mixed_loss(preds, labels, alpha: float = 0.001, beta: float = 0.9):
    """Mixed loss: improved Tversky loss + alpha * cross-entropy loss."""
    return improved_tversky_loss(preds, labels, beta=beta) + alpha * bce_loss(preds, labels)


if __name__ == "__main__":
    pass
