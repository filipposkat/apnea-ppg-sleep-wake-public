"""
Positional encoding module for sequence models.

This module provides a PyTorch implementation of the standard sinusoidal
positional encoding mechanism proposed in [1]. It is used to inject
sequence order information into input embeddings for models that lack
inherent sequence awareness, such as Transformers.

1. A. Vaswani et al., "Attention Is All You Need," in Advances in Neural
   Information Processing Systems, 2017, pp. 5998-6008.
"""


import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """
    A module that injects sequence order information into input
    embeddings.

    This class implements the standard sinusoidal positional encoding
    using sine and cosine functions of different frequencies. The
    positional encodings are precomputed up to a specified maximum
    sequence length and added to the input tensor. A dropout layer
    is applied to the final result to prevent overfitting.

    Attributes:
        pe (torch.Tensor): A buffer containing the precomputed
            positional encodings of shape `(1, max_len, d_model)`.
        dropout (nn.Dropout): The dropout layer applied after adding
            the positional encodings.
    """

    pe: torch.Tensor

    def __init__(
        self,
        d_model: int,
        dropout: float = 0.1,
        max_len: int = 3000
    ) -> None:
        """
        Initializes the `PositionalEncoding` class.

        Precomputes the positional encodings based on the model
        dimension and maximum sequence length and sets up the dropout
        layer.

        Args:
            d_model (int): The dimensionality of the input embeddings.
            dropout (float, optional): The dropout probability. Defaults
                to `0.1`.
            max_len (int, optional): The maximum sequence length to
                precompute encodings for. Defaults to `3000`.
        """

        super().__init__()

        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(1, max_len, d_model)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (- math.log(10000) / d_model)
        )

        theta = position * div_term
        pe[0, :, 0::2] = torch.sin(theta)
        pe[0, :, 1::2] = torch.cos(theta)

        self.register_buffer('pe', pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the forward pass of the positional encoding layer.

        Slices the precomputed positional encodings to match the current
        sequence length of the input tensor, adds them in-place and
        finally applies dropout.

        Args:
            x (torch.Tensor): The input tensor of shape
                `(batch_size, sequence_length, d_model)`.

        Returns:
            torch.Tensor: The input tensor with positional encodings
                added and dropout applied.
        """

        x.add_(self.pe[:, :x.size(1), :])
        return self.dropout(x)
